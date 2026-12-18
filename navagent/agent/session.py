"""Session file: constraints, validated routes and history kept between requests."""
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
    if not isinstance(data, dict) or data.get("session_version") != SESSION_VERSION:
        raise MalformedInputError(f"session file {path.name} is not a version-{SESSION_VERSION} navigation session")
    if not isinstance(data.get("scene_id"), str) or not data["scene_id"]:
        raise MalformedInputError(f"session file {path.name} has no scene_id")
    counter = data.get("route_counter", 0)
    if type(counter) is not int or counter < 0:
        raise MalformedInputError(f"session file {path.name} needs a non-negative integer route_counter")
    for key in ("history", "routes"):
        entries = data.get(key, [])
        if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
            raise MalformedInputError(f"session file {path.name} needs a list of objects for {key}")
    data["constraints"] = Constraints.from_json(data.get("constraints"), f"session {path.name}")
    return data


def restore_routes(data: dict, state: AgentState) -> list[str]:
    """Bring validated routes from earlier requests into the pool (re-validated now)."""
    notes = []
    for raw in data.get("routes") or []:
        try:
            wps = [point(p, "session route waypoint") for p in raw["waypoints"]]
        except (KeyError, TypeError, MalformedInputError):
            continue
        rep = validate_route(wps, state.constraints)
        if not rep.valid:
            continue
        state.pool.append(
            PoolRoute(
                id=str(raw.get("id") or state.next_id()),
                waypoints=rep.waypoints,
                length_m=rep.length_m,
                min_clearance_m=rep.min_clearance_m,
                strategy=str(raw.get("strategy", "unknown")),
                attempt=None,
                origin=f"found in request {raw.get('request_index', '?')}, carried over by the session",
            )
        )
        notes.append(state.pool[-1].id)
    return notes


def save_session(path: Path, state: AgentState, scene_file: str, result: dict, out_path: Path) -> None:
    recommended = None
    if result.get("routes"):
        r1 = result["routes"][0]
        recommended = {"id": r1["id"], "candidate_id": r1.get("candidate_id"), "length_m": r1["length_m"], "min_clearance_m": r1["min_clearance_m"]}
    history = list(state.history) + [
        {
            "request_index": state.request_index,
            "request": state.request,
            "status": result["status"],
            "recommended": recommended,
            "attempts": result["attempts"],
            "result_file": str(out_path),
        }
    ]
    routes = []
    for r in state.pool:
        data: dict[str, Any] = r.to_json()
        data["request_index"] = _request_index_of(r, state)
        routes.append(data)
    payload = {
        "session_version": SESSION_VERSION,
        "scene_id": state.scene_id,
        "scene_file": scene_file,
        "constraints": state.constraints.to_json(),
        "route_counter": state.route_counter,
        "routes": routes,
        "history": history,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".session-", suffix=".json", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)  # atomic: a crash never leaves half a session


def _request_index_of(route: PoolRoute, state: AgentState) -> int | str:
    if route.origin.startswith("found in request"):
        token = route.origin.split()[3].rstrip(",")
        return int(token) if token.isdigit() else token
    return state.request_index
