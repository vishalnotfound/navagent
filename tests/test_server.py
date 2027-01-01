"""The web app's HTTP interface, on a real socket."""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time

import pytest

from conftest import ONE_BLOCK, SHORTEST, assert_schema_valid
from navagent.config import Settings
from navagent.server import SAMPLE_SCENES, SceneLibrary, create_app

SCENE = json.loads(ONE_BLOCK.read_text(encoding="utf-8"))


@pytest.fixture
def app(tmp_path):
    server = create_app(port=0, scenes=tmp_path / "scenes", settings=Settings(retry_backoff_s=0.0))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def call(app):
    def _call(method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection(*app.server_address[:2], timeout=60)
        data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        conn.request(method, path, data, {"Content-Type": "application/json", **(headers or {})})
        res = conn.getresponse()
        payload = res.read()
        conn.close()
        return res, payload

    return _call


def _lines(payload: bytes) -> list[dict]:
    return [json.loads(line) for line in payload.splitlines()]


def test_pages_are_served_with_a_strict_policy(call):
    for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/theme.js", "text/javascript"), ("/app.css", "text/css"), ("/icon.svg", "image/svg+xml")):
        res, body = call("GET", path)
        assert res.status == 200 and body and res.headers["Content-Type"].startswith(kind)
        assert "default-src 'self'" in res.headers["Content-Security-Policy"]


@pytest.mark.parametrize("path", ["/../config.py", "/%2e%2e/config.py", "/..%5cconfig.py", "/web/app.js", "/nope.js", "/api/nope"])
def test_nothing_else_is_served(call, path):
    assert call("GET", path)[0].status == 404


def test_status_reports_providers_without_secrets(app, call):
    app.settings.openai_model, app.settings.openai_api_key = "m", "sk-secret"
    _, body = call("GET", "/api/status")
    providers = {p["id"]: p for p in json.loads(body)["providers"]}
    assert providers["builtin"]["setup"] is None and providers["openai"]["model"] == "m"
    assert b"sk-secret" not in body


def test_scene_library_round_trip(call):
    res, body = call("POST", "/api/scenes", {"scene": SCENE})
    assert res.status == 200 and json.loads(body)["key"] == "one-block"
    assert call("POST", "/api/scenes", {"scene": SCENE})[0].status == 409  # never overwrites by accident
    moved = {**SCENE, "id": "Renamed", "clearance": 1}
    assert call("POST", "/api/scenes", {"scene": moved, "replaces": "one-block"})[0].status == 200
    (entry,) = json.loads(call("GET", "/api/scenes")[1])["scenes"]
    assert entry["key"] == "renamed" and entry["scene"]["clearance"] == 1
    assert call("DELETE", "/api/scenes/renamed")[0].status == 200
    assert call("DELETE", "/api/scenes/renamed")[0].status == 404
    assert call("DELETE", "/api/scenes/..%2F..%2Fx")[0].status == 404


def test_scene_names_cannot_leave_the_library(app, call):
    res, body = call("POST", "/api/scenes", {"scene": {**SCENE, "id": "../../evil"}})
    assert res.status == 200 and json.loads(body)["key"] == "evil"
    assert [p.name for p in app.library.folder.iterdir()] == ["evil.json"]
    assert call("POST", "/api/scenes", {"scene": {**SCENE, "id": "../"}})[0].status == 400


def test_bad_input_is_explained(call):
    res, body = call("POST", "/api/check", {"scene": {"id": "x"}})
    assert res.status == 400 and "missing required field" in json.loads(body)["error"]
    assert call("POST", "/api/plan", raw=b"{nope")[0].status == 400
    assert call("POST", "/api/plan", raw=b"[]")[0].status == 400
    assert call("POST", "/api/plan", {"scene": SCENE, "request": "x", "provider": "other"})[0].status == 400
    crowd = [{"id": str(i), "min": [0, 0, 0], "max": [1, 1, 1]} for i in range(201)]
    assert call("POST", "/api/check", {"scene": {**SCENE, "obstacles": crowd}})[0].status == 400


def test_other_sites_cannot_use_the_app(call):
    assert call("GET", "/api/scenes", headers={"Host": "evil.example"})[0].status == 403
    assert call("POST", "/api/scenes", {"scene": SCENE}, headers={"Origin": "http://evil.example"})[0].status == 403
    assert call("POST", "/api/scenes", {"scene": SCENE}, headers={"Content-Type": "text/plain"})[0].status == 415


def test_check_reports_impossible_scenes(call):
    assert json.loads(call("POST", "/api/check", {"scene": SCENE})[1])["proven_infeasible"] is False
    blocked = json.loads(call("POST", "/api/check", {"scene": {**SCENE, "start": [5, 5, 2]}})[1])
    assert blocked["proven_infeasible"] and "inside obstacle O1" in blocked["reason"]


def test_plan_streams_progress_and_continues_a_session(call):
    res, body = call("POST", "/api/plan", {"scene": SCENE, "request": SHORTEST})
    lines = _lines(body)
    assert res.status == 200 and lines[-1]["type"] == "result"
    assert {"llm_response", "validation"} <= {line["event"] for line in lines[:-1]}
    first = lines[-1]
    assert_schema_valid(first["result"])
    assert first["result"]["status"] == "ok"

    # the scene on screen wins over the one stored in the session
    edited = {**SCENE, "max_altitude": 4}
    second = _lines(call("POST", "/api/plan", {"scene": edited, "request": "Keep 1 m clearance", "session": first["session"]})[1])[-1]
    applied = second["result"]["constraints_applied"]
    assert applied["max_altitude"] == 4 and applied["clearance"] == 1
    assert [h["request"] for h in second["session"]["history"]] == [SHORTEST, "Keep 1 m clearance"]


def test_errors_arrive_as_results(call):
    last = _lines(call("POST", "/api/plan", {"scene": SCENE, "request": " "})[1])[-1]
    assert last["result"]["error"]["code"] == "MALFORMED_INPUT" and last["session"] is None
    last = _lines(call("POST", "/api/plan", {"scene": SCENE, "request": "x", "provider": "openai"})[1])[-1]
    assert last["result"]["error"]["code"] == "LLM_FAILURE"


def test_hanging_up_cancels_the_plan(app):
    body = json.dumps({"scene": SCENE, "request": "Find the safest route"}).encode()
    with socket.create_connection(app.server_address[:2]) as s:
        s.sendall(b"POST /api/plan HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                  + str(len(body)).encode() + b"\r\n\r\n" + body)
        s.recv(100)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if app.slots._value == 2:  # both planning slots are free again
            return
        time.sleep(0.05)
    raise AssertionError("the abandoned request still holds a planning slot")


def test_a_new_library_starts_with_the_sample_scenes(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVAGENT_HOME", str(tmp_path / "home"))
    assert len(SceneLibrary().list()) == len(list(SAMPLE_SCENES.glob("*.json"))) >= 3
    broken = SceneLibrary().folder / "broken.json"
    broken.write_text('{"id": "Broken", "obstacles": 3}')
    assert "Broken" not in [s["scene"]["id"] for s in SceneLibrary().list()]


def test_a_scene_keeps_its_mission(call):
    mission = {"stops": [{"over": "O1", "hover_s": 5}, {"id": "Gate", "at": [8, 1, 2]}], "return_to_start": True,
               "speed": 8, "battery_min": 12, "battery_reserve": 30}
    assert call("POST", "/api/scenes", {"scene": {**SCENE, "id": "Tour", **mission}})[0].status == 200
    (entry,) = json.loads(call("GET", "/api/scenes")[1])["scenes"]
    saved = entry["scene"]
    assert saved["stops"] == [{"id": "O1", "over": "O1", "hover_s": 5.0}, {"id": "Gate", "at": [8.0, 1.0, 2.0], "hover_s": 0.0}]
    assert {k: saved[k] for k in list(mission)[1:]} == {k: v for k, v in mission.items() if k != "stops"}


def test_stops_are_put_in_the_best_order(call):
    scene = json.loads((SAMPLE_SCENES / "flooded-town.json").read_text(encoding="utf-8"))
    best = [s["id"] for s in scene["stops"]]
    res, payload = call("POST", "/api/order", {"scene": {**scene, "stops": scene["stops"][::-1]}})
    answer = json.loads(payload)
    assert res.status == 200 and answer["order"] == best and answer["saved_m"] > 0
    assert json.loads(call("POST", "/api/order", {"scene": scene})[1]) == {"order": best, "saved_m": 0.0}
    assert call("POST", "/api/order", {"scene": {}})[0].status == 400
