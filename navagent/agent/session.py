"""Sessions: constraints, validated routes and history kept between requests."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ..errors import MalformedInputError
from ..scene import Constraints, point
from ..validation import validate_route
from .state import AgentState, PoolRoute

SESSION_VERSION = 1


def load_session(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MalformedInputError(f"session file {path.name} cannot be read: {exc}") from None
    parse_session(data, f"session file {path.name}")
    return data


def parse_session(data: Any, where: str = "session") -> dict:
    """Check a session and return a copy with parsed constraints."""
    if not isinstance(data, dict) or data.get("session_version") != SESSION_VERSION:
        raise MalformedInputError(f"{where} is not a version-{SESSION_VERSION} navigation session")
    if not isinstance(data.get("scene_id"), str) or not data["scene_id"]:
        raise MalformedInputError(f"{where} has no scene_id")
    out = {"route_counter": 0, "history": [], "routes": [], **data}
    if type(out["route_counter"]) is not int or out["route_counter"] < 0:
        raise MalformedInputError(f"{where} needs a non-negative integer route_counter")
    for key in ("history", "routes"):
        if not isinstance(out[key], list) or not all(isinstance(item, dict) for item in out[key]):
            raise MalformedInputError(f"{where} needs a list of objects for {key}")
    out["constraints"] = Constraints.from_json(data.get("constraints"), where)
    return out


def restore_routes(data: dict, state: AgentState) -> list[str]:
    """Bring validated routes from earlier requests into the pool (re-validated now)."""
    for raw in data["routes"]:
        try:
            wps = [point(p, "session route waypoint") for p in raw["waypoints"]]
        except (KeyError, TypeError, MalformedInputError):
            continue
        rep = validate_route(wps, state.constraints)
        if not rep.valid:
            continue
        index = raw.get("request_index")
        state.pool.append(
            PoolRoute(
                id=str(raw.get("id") or state.next_id()),
                waypoints=rep.waypoints,
                length_m=rep.length_m,
                min_clearance_m=rep.min_clearance_m,
                strategy=str(raw.get("strategy", "unknown")),
                attempt=None,
                origin=f"found in request {index}, carried over by the session" if index else "carried over by the session",
                request_index=index if isinstance(index, int) else None,
            )
        )
    return [r.id for r in state.pool]


def session_payload(state: AgentState, result: dict) -> dict:
    """Everything the next request needs, as plain JSON."""
    best = result["routes"][0] if result["routes"] else None
    entry = {
        "request": state.request,
        "status": result["status"],
        "recommended": {k: best[k] for k in ("candidate_id", "length_m", "min_clearance_m")} if best else None,
        "attempts": result["attempts"],
    }
    return {
        "session_version": SESSION_VERSION,
        "scene_id": state.scene_id,
        "constraints": state.constraints.to_json(),
        "route_counter": state.route_counter,
        "routes": [{**r.to_json(), "request_index": r.request_index or state.request_index} for r in state.pool],
        "history": [*state.history, entry],
    }


def write_json(path: Path, data: dict) -> None:
    """Atomic write: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
