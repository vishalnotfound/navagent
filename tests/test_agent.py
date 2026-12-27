"""End-to-end planning with the built-in planner and scripted models, fully offline."""
from __future__ import annotations

import json

import pytest

from conftest import (
    ONE_BLOCK,
    SEALED_WALL,
    SHORTEST,
    GAP_AND_CAP,
    MOST_CLEARANCE,
    independent_check,
    ScriptedLLM,
    literal_distinct,
    log_events,
)
from navagent.errors import LLMError
from navagent.planning import Candidate


def _assert_ranked(result: dict) -> None:
    routes = result["routes"]
    assert [r["rank"] for r in routes] == list(range(1, len(routes) + 1))
    assert result["recommended_route_id"] == routes[0]["id"]
    key = "length_m" if result["preference"] == "shortest" else "min_clearance_m"
    sign = 1 if result["preference"] == "shortest" else -1
    for a, b in zip(routes, routes[1:]):
        assert sign * (a[key] - b[key]) <= 0.001 + 1e-9


# ------------------------------------------------------------------ success


def test_successful_run(run, tmp_path):
    r = run(ONE_BLOCK, SHORTEST)
    assert r["status"] == "ok"
    assert r["scene_id"] == "One block" and r["request"] == SHORTEST and r["preference"] == "shortest"
    assert len(r["routes"]) == 3
    _assert_ranked(r)
    for route in r["routes"]:
        independent_check(route, r["constraints_applied"])
    wps = [x["waypoints"] for x in r["routes"]]
    assert literal_distinct(wps[0], wps[1]) and literal_distinct(wps[0], wps[2]) and literal_distinct(wps[1], wps[2])
    assert r["routes"][0]["length_m"] < 10.0  # near-optimal
    assert 1 <= r["attempts"] <= 12
    assert r["agent"]["llm_provider"] == "builtin"
    assert "R1" in r["explanation"] and f"{r['routes'][0]['length_m']:.3f}" in r["explanation"]
    events = {e["event"] for e in log_events(tmp_path)}
    assert {"tool_call", "validation", "llm_response", "decision", "run_end"} <= events


# ------------------------------------------------------------ invalid route


def test_invalid_route_is_rejected_and_the_agent_retries(run, monkeypatch):
    import navagent.agent.tools as tools

    real = tools.generate
    calls = {"n": 0}

    def flaky_generator(strategy, cons, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:  # the first two attempts only produce a route straight through O1
            return [Candidate([cons.start, (5.0, 5.0, 2.0), cons.goal], strategy)]
        return real(strategy, cons, **kw)

    monkeypatch.setattr(tools, "generate", flaky_generator)
    r = run(ONE_BLOCK, SHORTEST)
    assert r["status"] == "ok"
    through = [x for x in r["rejected_routes"] if [5.0, 5.0, 2.0] in x["waypoints"]]
    assert through and all(x["failed_checks"] == ["obstacle_clearance"] for x in through)
    assert all([5.0, 5.0, 2.0] not in route["waypoints"] for route in r["routes"])
    assert r["attempts"] >= 3


# ------------------------------------------------------------- infeasible


def test_infeasible_scene(run):
    r = run(SEALED_WALL, SHORTEST)
    assert r["status"] == "infeasible"
    assert r["routes"] == [] and r["recommended_route_id"] is None
    assert r["shortfall"]["kind"] == "proven"
    assert r["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
    assert "wall" in r["shortfall"]["reason"].lower()


def test_start_inside_obstacle_is_proven_infeasible(run, tmp_path):
    scene = json.loads(ONE_BLOCK.read_text())
    scene["start"] = [5, 5, 2]
    path = tmp_path / "case_x.json"
    path.write_text(json.dumps(scene))
    r = run(path, SHORTEST)
    assert r["status"] == "infeasible"
    assert r["shortfall"]["code"] == "START_OR_GOAL_INVALID"


def test_no_proof_means_not_found_not_infeasible(run):
    # a model that only ever tries the (invalid) straight line exhausts the budget without a proof
    script = [[("generate_routes", {"strategy": "direct"})]] * 14 + [[("finish", {"summary": "stop"})]] * 2
    r = run(ONE_BLOCK, SHORTEST, llm=ScriptedLLM(script))
    assert r["status"] == "not_found"
    assert r["attempts"] == 12
    assert r["shortfall"]["kind"] == "budget_exhausted"
    assert r["feasibility"]["proven_infeasible"] is False


# --------------------------------------------------------- malformed input


@pytest.mark.parametrize(
    "content, needle",
    [
        ("{ this is not json", "not valid JSON"),
        (json.dumps({"id": "M", "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]}}), "missing required field"),
        (json.dumps({**json.loads(ONE_BLOCK.read_text()), "start": [1, 5]}), "three numbers"),
        (json.dumps({**json.loads(ONE_BLOCK.read_text()), "clearance": "wide"}), "must be a number"),
        (
            json.dumps({**json.loads(ONE_BLOCK.read_text()), "obstacles": [{"id": "O1", "min": [6, 3, 0], "max": [4, 7, 5]}]}),
            "greater than",
        ),
        (json.dumps({**json.loads(ONE_BLOCK.read_text()), "max_distance": 0}), "greater than 0"),
        (json.dumps([1, 2, 3]), "JSON object"),
    ],
)
def test_malformed_scene(run, tmp_path, content, needle):
    path = tmp_path / "bad.json"
    path.write_text(content)
    r = run(path, SHORTEST)
    assert r["status"] == "error"
    assert r["error"]["code"] == "MALFORMED_INPUT"
    assert needle in r["error"]["message"]
    assert r["routes"] == [] and r["constraints_applied"] is None


def test_missing_scene_file_and_empty_request(run, tmp_path):
    assert run(tmp_path / "nope.json", SHORTEST)["error"]["code"] == "MALFORMED_INPUT"
    assert run(ONE_BLOCK, "   ", name="empty.json")["error"]["code"] == "MALFORMED_INPUT"


def test_corrupt_session_is_malformed_input(run, tmp_path):
    session = tmp_path / "session.json"
    session.write_text("{broken")
    r = run(ONE_BLOCK, SHORTEST, session=session)
    assert r["error"]["code"] == "MALFORMED_INPUT"
    assert session.read_text() == "{broken"  # never overwritten by a failed request


# ----------------------------------------------------------- tool failures


def _break(monkeypatch, name, times=float("inf")):
    """Make a planner function raise on its first calls."""
    import navagent.agent.tools as tools

    real, calls = getattr(tools, name), []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) <= times:
            raise RuntimeError("planner crashed")
        return real(*args, **kwargs)

    monkeypatch.setattr(tools, name, flaky)


def test_tool_failure_is_retried(run, tmp_path, monkeypatch):
    _break(monkeypatch, "generate", times=2)
    r = run(ONE_BLOCK, SHORTEST)
    assert r["status"] == "ok"
    assert len(r["agent"]["tool_failures"]) == 2
    retries = [e for e in log_events(tmp_path) if e["event"] == "tool_retry"]
    assert len(retries) == 2
    assert r["attempts"] == 2
    assert [e["attempt"] for e in log_events(tmp_path) if e["event"] == "attempt"] == [1, 2]


def test_persistent_tool_failure_gives_error_result(run, tmp_path, monkeypatch):
    _break(monkeypatch, "generate")
    r = run(ONE_BLOCK, SHORTEST)
    assert r["status"] == "error"
    assert r["error"]["code"] == "TOOL_FAILURE"
    assert r["attempts"] == 0
    failures = [e for e in log_events(tmp_path) if e["event"] in ("tool_retry", "tool_failure")]
    assert [e["failed_try"] for e in failures] == [1, 2, 3, 4]  # at most 3 retries per call


def test_feasibility_tool_failure_recovers(run, monkeypatch):
    _break(monkeypatch, "analyze", times=1)
    r = run(SEALED_WALL, SHORTEST)
    assert r["status"] == "infeasible"


def test_llm_failure_after_bounded_retries(run, tmp_path):
    llm = ScriptedLLM([LLMError("connection refused")] * 4)
    r = run(ONE_BLOCK, SHORTEST, llm=llm)
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"
    assert llm.calls == 4  # one call + 3 retries
    assert "after 3 retries" in r["error"]["message"]


def test_llm_recovers_after_a_transient_failure(run):
    from navagent.llm import BuiltinPlanner

    class Flaky(BuiltinPlanner):
        failed = False

        def chat(self, messages, tools):
            if not self.failed:
                self.failed = True
                raise LLMError("timeout")
            return super().chat(messages, tools)

    assert run(ONE_BLOCK, SHORTEST, llm=Flaky())["status"] == "ok"


def test_unconfigured_provider_is_an_llm_failure(tmp_path):
    from navagent.agent import run_request
    from navagent.config import Settings

    out = tmp_path / "r.json"
    r = run_request(scene_path=str(ONE_BLOCK), request=SHORTEST, out_path=out, settings=Settings(provider="openai"), log_dir=None)
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"
    assert "OPENAI_MODEL" in r["error"]["message"]


# --------------------------------------------------------- agent mechanics


def test_bad_tool_calls_are_reported_back_to_the_model(run):
    llm = ScriptedLLM(
        [
            [("no_such_tool", {})],
            [("generate_routes", "{not json")],
            [("generate_routes", {"strategy": "teleport"})],
            [("update_constraints", {"max_distance": -5})],
            [("generate_routes", {"strategy": "visibility_graph", "num_routes": 3})],
            [("rank_routes", {})],
            [("finish", {"summary": "three routes found"})],
        ]
    )
    r = run(ONE_BLOCK, SHORTEST, llm=llm)
    assert r["status"] == "ok"
    assert r["attempts"] == 1  # only the valid generator call counts
    tool_results = [json.loads(m["content"]) for m in llm.seen[-1] if m["role"] == "tool"]
    assert sum(not t["ok"] for t in tool_results) == 4
    assert r["constraints_applied"]["max_distance"] == 30


def test_exact_clearance_and_extra_margin_are_exclusive(run):
    llm = ScriptedLLM(
        [
            [("generate_routes", {"strategy": "visibility_graph", "exact_clearance": True, "extra_margin": 1})],
            [("generate_routes", {"strategy": "visibility_graph", "exact_clearance": "yes"})],
            [("finish", {"summary": "x"})],
            [("finish", {"summary": "x"})],
        ]
    )
    r = run(ONE_BLOCK, SHORTEST, llm=llm)
    results = [json.loads(m["content"]) for m in llm.seen[-1] if m["role"] == "tool"]
    assert not results[0]["ok"] and "exclude" in results[0]["error"]
    assert not results[1]["ok"] and r["attempts"] == 0


def test_attempt_budget_is_enforced(run):
    script = [[("generate_routes", {"strategy": "grid_astar", "num_routes": 1})]] * 13 + [[("finish", {"summary": "x"})]] * 2
    r = run(ONE_BLOCK, SHORTEST, llm=ScriptedLLM(script))
    assert r["attempts"] == 12


def test_finish_warns_when_the_request_was_not_applied(run):
    llm = ScriptedLLM([[("finish", {"summary": "nothing to do"})], [("finish", {"summary": "stop"})]])
    run(ONE_BLOCK, "Limit altitude to 4 m and recommend the shortest route.", llm=llm)
    warning = json.loads([m for m in llm.seen[1] if m["role"] == "tool"][-1]["content"])
    assert warning["accepted"] is False
    assert any("max_altitude" in w for w in warning["warnings"])


def test_partial_result_is_labelled_honestly(run):
    llm = ScriptedLLM(
        [
            [("generate_routes", {"strategy": "visibility_graph", "num_routes": 1})],
            [("finish", {"summary": "one is enough"})],
            [("finish", {"summary": "stop anyway"})],
        ]
    )
    r = run(ONE_BLOCK, SHORTEST, llm=llm)
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"
    assert r["attempts"] == 1 and not r["routes"] and "shortfall" not in r


def test_search_stops_when_no_new_corridor_turns_up(run):
    calls = [[("generate_routes", {"strategy": "visibility_graph", "num_routes": 1})]]
    calls += [[("generate_routes", {"strategy": "direct"})]] * 4
    r = run(ONE_BLOCK, SHORTEST, llm=ScriptedLLM(calls + [[("finish", {})]]))
    assert r["status"] == "partial" and len(r["routes"]) == 1
    assert r["shortfall"]["kind"] == "converged" and r["attempts"] == 5
    assert "only route found" in r["explanation"]


def test_partial_after_full_budget(run):
    calls = [[("generate_routes", {"strategy": "direct"})]] * 11
    calls += [[("generate_routes", {"strategy": "visibility_graph", "num_routes": 1})]]
    r = run(ONE_BLOCK, SHORTEST, llm=ScriptedLLM(calls + [[("finish", {})]]))
    assert r["status"] == "partial" and len(r["routes"]) == 1
    assert r["shortfall"]["kind"] == "budget_exhausted"
    assert r["attempts"] == 12


def test_text_only_model_is_nudged_then_stopped(run):
    r = run(ONE_BLOCK, SHORTEST, llm=ScriptedLLM(["I think the route is fine."] * 5))
    assert r["agent"]["stop_reason"] == "the model stopped calling tools"
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"
    assert r["attempts"] == 0 and not r["routes"]


# ---------------------------------------------------------------- session


def test_session_replans_and_keeps_other_constraints(run, tmp_path):
    session = tmp_path / "session.json"
    a = run(ONE_BLOCK, SHORTEST, session=session, name="a.json")
    b = run(ONE_BLOCK, GAP_AND_CAP, session=session, name="b.json")
    ca, cb = a["constraints_applied"], b["constraints_applied"]
    assert cb["obstacle_ids"] == ["O1", "O2"] and cb["max_altitude"] == 4
    for key in ("start", "goal", "max_distance", "clearance"):
        assert cb[key] == ca[key]
    assert b["preference"] == "shortest" and b["status"] == "ok"
    _assert_ranked(b)
    # the 1 m gap between O1 and O2 is exactly 2 x clearance: passable only at exactly 0.5 m
    assert b["feasibility"]["tight_passages"][0]["between"] == ["O1", "O2"]
    assert b["routes"][0]["min_clearance_m"] == 0.5 and b["routes"][0]["length_m"] < 9.91
    assert "gap between O1 and O2" in b["routes"][0]["passes"]
    for route in b["routes"]:
        independent_check(route, cb)
    # routes from request A that break the new constraints are re-validated and rejected
    carried = [x for x in b["rejected_routes"] if "carried over" in x["origin"]]
    assert carried and {c for x in carried for c in x["failed_checks"]} <= {"altitude", "obstacle_clearance"}

    c = run(ONE_BLOCK, MOST_CLEARANCE, session=session, name="c.json")
    assert c["preference"] == "clearance" and c["status"] == "ok"
    assert {k: v for k, v in c["constraints_applied"].items()} == cb
    _assert_ranked(c)
    assert c["routes"][0]["min_clearance_m"] >= 2.9
    for route in c["routes"]:
        independent_check(route, c["constraints_applied"])
    history = json.loads(session.read_text())["history"]
    assert [h["request"] for h in history] == [SHORTEST, GAP_AND_CAP, MOST_CLEARANCE]


def test_repeated_finish_cannot_bypass_altitude_or_save_invalid_session(run, tmp_path):
    session = tmp_path / "session.json"
    llm = ScriptedLLM([
        [("generate_routes", {"strategy": "visibility_graph", "num_routes": 3})],
        [("finish", {"summary": "done"})],
        [("finish", {"summary": "still done"})],
    ])
    r = run(ONE_BLOCK, "Limit altitude to 1 m.", llm=llm, session=session)
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"
    assert "max_altitude" in r["error"]["message"]
    assert not r["routes"] and not session.exists()


def test_finish_can_recover_after_applying_missing_constraint(run):
    llm = ScriptedLLM([
        [("finish", {"summary": "done"})],
        [("update_constraints", {"max_altitude": 1})],
        [("check_feasibility", {})],
        [("finish", {"summary": "start above cap"})],
    ])
    r = run(ONE_BLOCK, "Limit altitude to 1 m.", llm=llm)
    assert r["status"] == "infeasible" and r["constraints_applied"]["max_altitude"] == 1


def test_early_finish_after_invalid_route_is_not_budget_exhaustion(run):
    llm = ScriptedLLM([[("generate_routes", {"strategy": "direct"})]] + [[("finish", {})]] * 2)
    r = run(ONE_BLOCK, SHORTEST, llm=llm)
    assert r["attempts"] == 1 and r["status"] == "error"
    assert r["error"]["code"] == "LLM_FAILURE" and "shortfall" not in r


@pytest.mark.parametrize("key,value", [
    ("route_counter", "bad"), ("route_counter", -1), ("route_counter", True),
    ("history", [42]), ("routes", 1),
])
def test_malformed_session_metadata(run, tmp_path, key, value):
    session = tmp_path / "session.json"
    data = {"session_version": 1, "scene_id": "One block", "constraints": json.loads(ONE_BLOCK.read_text()), key: value}
    session.write_text(json.dumps(data))
    r = run(ONE_BLOCK, SHORTEST, session=session)
    assert r["status"] == "error" and r["error"]["code"] == "MALFORMED_INPUT"
    assert key in r["error"]["message"]
    assert json.loads(session.read_text()) == data


def test_obstacle_replacement_with_same_id_and_different_coordinates(run, tmp_path):
    scene = tmp_path / "one-block.json"
    scene.write_bytes(ONE_BLOCK.read_bytes())
    wall = json.loads(SEALED_WALL.read_text())
    wall["obstacles"][0]["id"] = "O1"
    (tmp_path / "sealed-wall.json").write_text(json.dumps(wall))
    r = run(scene, "Use the sealed wall obstacles.")
    assert r["status"] == "infeasible"
    assert r["constraints_applied"]["obstacles"] == wall["obstacles"]


def test_request_for_a_missing_scene_is_malformed_input(run):
    r = run(ONE_BLOCK, "Use scene D obstacles.")
    assert r["status"] == "error" and r["error"]["code"] == "MALFORMED_INPUT"
    assert "scene D" in r["error"]["message"] and not r["routes"]


def test_unapplied_request_stops_after_bounded_finish_refusals(run):
    llm = ScriptedLLM([[("finish", {"summary": "done"})]] * 10)
    r = run(ONE_BLOCK, "Limit altitude to 1 m.", llm=llm)
    assert llm.calls == 3  # refused twice, then accepted as an error instead of looping to the step limit
    assert r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"
    assert "max_altitude" in r["error"]["message"]


def test_distance_from_obstacles_is_read_as_clearance(run):
    r = run(ONE_BLOCK, "Keep a distance of 2 m from obstacles and find the shortest route.")
    assert r["status"] == "ok" and r["constraints_applied"]["clearance"] == 2
    assert r["constraints_applied"]["max_distance"] == 30
    assert all(x["min_clearance_m"] >= 2 for x in r["routes"])


def test_scene_without_obstacles_explains_unbounded_clearance(run):
    r = run(ONE_BLOCK, "Remove O1 and find the shortest route.")
    assert r["status"] in ("ok", "partial") and r["routes"][0]["length_m"] == 8.0
    assert "no obstacle to keep clear of" in r["explanation"]


def test_rounded_clearance_is_not_exact_contact(run):
    llm = ScriptedLLM([[("generate_routes", {"strategy": "visibility_graph", "exact_clearance": True})],
                       [("finish", {})]])
    r = run(ONE_BLOCK, SHORTEST, llm=llm)
    assert r["status"] == "ok"
    assert "R3 keeps exactly" in r["explanation"]
    assert "R1, R2" not in r["explanation"]


def test_failure_after_completed_attempt_is_still_tool_failure(run, monkeypatch):
    from navagent.agent import tools
    original = tools.generate

    def fail_after_direct(strategy, *args, **kwargs):
        if strategy == "direct":
            return original(strategy, *args, **kwargs)
        raise RuntimeError("planner unavailable")

    monkeypatch.setattr(tools, "generate", fail_after_direct)
    result = run(ONE_BLOCK, SHORTEST)
    assert result["attempts"] == 1
    assert result["error"]["code"] == "TOOL_FAILURE"
    assert len(result["agent"]["tool_failures"]) == 4
