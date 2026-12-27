"""Shared fixtures. Everything runs offline."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from navagent.llm.base import LLMClient, LLMResponse, ToolCall

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
ONE_BLOCK = FIXTURES / "one-block.json"  # a single 4 x 4 x 5 m block between start and goal
NARROW_GAP = FIXTURES / "narrow-gap.json"  # two blocks with a gap exactly 2 x clearance wide
SEALED_WALL = FIXTURES / "sealed-wall.json"  # no way through
SCHEMA = json.loads((ROOT / "navagent" / "schema" / "result.schema.json").read_text(encoding="utf-8"))
SHORTEST = "Find three routes and recommend the shortest."
GAP_AND_CAP = "Use the narrow gap obstacles and limit altitude to 4 m."
MOST_CLEARANCE = "Now find the route with the greatest clearance among the feasible routes."


class ScriptedLLM(LLMClient):
    """Replays scripted turns: a list of tool calls, a text reply, an LLMResponse or an exception."""

    provider = "scripted"
    model = "script"

    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls = 0
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools) -> LLMResponse:
        self.calls += 1
        self.seen.append(list(messages))
        if not self.script:
            return LLMResponse(content="(script finished)")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            return LLMResponse(content=item)
        calls = [
            ToolCall(f"s{self.calls}_{i}", name, args if isinstance(args, str) else json.dumps(args))
            for i, (name, args) in enumerate(item)
        ]
        return LLMResponse(content=None, tool_calls=calls)


def assert_schema_valid(result: dict) -> None:
    import jsonschema

    jsonschema.Draft202012Validator(SCHEMA).validate(result)


def _point_box(p, lo, hi) -> float:
    return math.sqrt(sum(max(lo[k] - p[k], 0.0, p[k] - hi[k]) ** 2 for k in range(3)))


def independent_check(route: dict, applied: dict, step: float = 0.005) -> None:
    """Re-check a reported route by dense sampling, deliberately without navagent.geometry."""
    wps = route["waypoints"]
    assert 2 <= len(wps) <= 30
    assert wps[0] == applied["start"] and wps[-1] == applied["goal"]
    lo, hi = applied["bounds"]["min"], applied["bounds"]["max"]
    obstacles = applied["obstacles"]
    length = sum(math.dist(wps[i], wps[i + 1]) for i in range(len(wps) - 1))
    assert length <= applied["max_distance"] + 1e-6
    assert abs(length - route["length_m"]) <= 0.01
    min_d = math.inf
    for a, b in zip(wps[:-1], wps[1:]):
        n = max(1, math.ceil(math.dist(a, b) / step))
        for i in range(n + 1):
            p = [a[k] + (b[k] - a[k]) * i / n for k in range(3)]
            assert all(lo[k] - 1e-6 <= p[k] <= hi[k] + 1e-6 for k in range(3)), p
            assert p[2] <= applied["max_altitude"] + 1e-6, p
            for ob in obstacles:
                min_d = min(min_d, _point_box(p, ob["min"], ob["max"]))
    assert min_d >= applied["clearance"] - 1e-6
    assert abs(min_d - route["min_clearance_m"]) <= 0.01
    assert route["validation"] == {
        "status": "valid",
        "checks": {"obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True},
    }


def _samples(wps, step=0.02) -> np.ndarray:
    pts = [np.asarray(wps[0], float)]
    for a, b in zip(wps[:-1], wps[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, math.ceil(np.linalg.norm(b - a) / step))
        pts.extend(a + (b - a) * i / n for i in range(1, n + 1))
    return np.asarray(pts)


def literal_distinct(wa, wb, threshold: float = 1.5) -> bool:
    """Distinctness checked on plain 0.02 m samples, independently of navagent.distinct."""
    A, B = _samples(wa), _samples(wb)
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    return max(d.min(axis=1).max(), d.min(axis=0).max()) >= threshold


@pytest.fixture
def settings():
    from navagent.config import Settings

    return Settings(provider="builtin", retry_backoff_s=0.0)


@pytest.fixture
def run(tmp_path, settings):
    """Run one request in-process and return the result (also checks the file and the schema)."""
    from navagent.agent import run_request

    def _run(scene, request, *, session=None, llm=None, name="result.json"):
        out = tmp_path / name
        result = run_request(
            scene_path=str(scene) if scene else None,
            request=request,
            out_path=out,
            session_path=session,
            settings=settings,
            llm=llm,
            log_dir=tmp_path / "logs",
        )
        assert json.loads(out.read_text(encoding="utf-8")) == result
        assert_schema_valid(result)
        return result

    return _run


def log_events(tmp_path: Path) -> list[dict]:
    events = []
    for f in sorted((tmp_path / "logs").glob("*.jsonl")):
        events += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return events
