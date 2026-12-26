"""One request, end to end: the API behind the command line and the web app."""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import Settings, load_settings
from ..errors import Cancelled, LLMError, MalformedInputError
from ..llm import LLMClient, create_llm
from ..nl import unread_parts
from ..scene import Scene, guess_scene_id, load_scene, scene_names
from .eventlog import EventLog
from .loop import Agent
from .result import error_result
from .session import load_session, parse_session, restore_routes, session_payload, write_json
from .state import AgentState


@dataclass
class Outcome:
    result: dict
    session: dict | None = None  # pass it back with the next request to continue; None after an error


def plan(
    request: Any,
    scene: Scene | None = None,
    *,
    session: dict | None = None,
    scene_dir: str | Path = ".",
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    on_event: Callable[[dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    log: EventLog | None = None,
) -> Outcome:
    """Plan routes for ``request`` in ``scene``, or continue from ``session``.

    Problems with the input, the model or a tool come back as a result with status
    ``error``; only :class:`Cancelled` is raised, when ``should_stop`` says so.
    """
    settings = settings or load_settings()
    log = log or EventLog(listener=on_event)
    started = time.monotonic()
    state: AgentState | None = None
    scene_id = scene.id if scene else "unknown"
    try:
        state = _initial_state(request, scene, session, Path(scene_dir), settings, log)
        scene_id = state.scene_id
        client = llm or create_llm(settings)
        known = (state.constraints.obstacle_ids, scene_names(state.scene_dir), [s.id for s in state.constraints.stops])
        agent = Agent(state, client, settings, log, should_stop)
        agent.run()
        result = agent.finalize()
        if client.provider == "builtin":
            notes = unread_parts(request, *known)
            if notes:
                result["notes"] = notes
    except Cancelled:
        log("cancelled")
        raise
    except MalformedInputError as exc:
        log("input_error", error=str(exc))
        result = error_result(scene_id, request, "MALFORMED_INPUT", str(exc), state)
    except LLMError as exc:
        log("llm_failure", error=str(exc))
        result = error_result(scene_id, request, "LLM_FAILURE", str(exc), state)
    except Exception as exc:  # noqa: BLE001 - a bug must still produce a readable result
        log("internal_error", error=f"{type(exc).__name__}: {exc}")
        result = error_result(scene_id, request, "OTHER", f"internal error: {type(exc).__name__}: {exc}", state)

    result.setdefault("agent", {})["duration_s"] = round(time.monotonic() - started, 2)
    log("decision", status=result["status"], recommended_route_id=result["recommended_route_id"],
        summary=state.finish_summary if state else None, explanation=result["explanation"])
    saved = session_payload(state, result) if state is not None and result["status"] != "error" else None
    return Outcome(result, saved)


def _initial_state(request: Any, scene: Scene | None, session: dict | None, scene_dir: Path,
                   settings: Settings, log: EventLog) -> AgentState:
    if not isinstance(request, str) or not request.strip():
        raise MalformedInputError("the request is empty")
    if session is None:
        if scene is None:
            raise MalformedInputError("a scene is required")
        state = AgentState(request=request, scene_id=scene.id, scene_dir=scene_dir, constraints=scene.constraints,
                           max_attempts=settings.max_attempts)
        log("input_loaded", source="scene", scene_id=scene.id, constraints=scene.constraints.to_json())
        return state
    data = parse_session(session)
    state = AgentState(
        request=request,
        scene_id=data["scene_id"],
        scene_dir=scene_dir,
        constraints=data["constraints"],
        request_index=len(data["history"]) + 1,
        history=list(data["history"]),
        route_counter=data["route_counter"],
        max_attempts=settings.max_attempts,
    )
    carried = restore_routes(data, state)
    log("input_loaded", source="session", scene_id=state.scene_id, constraints=state.constraints.to_json(),
        carried_routes=carried, earlier_requests=len(state.history))
    return state


def _run_id(scene_path: str | Path | None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    stem = re.sub(r"[^A-Za-z0-9_-]", "", Path(scene_path).stem) if scene_path else ""
    return f"{stamp}-{stem or 'scene'}-{uuid.uuid4().hex[:6]}"


def run_request(
    *,
    scene_path: str | Path | None,
    request: Any,
    out_path: str | Path | None = None,
    session_path: str | Path | None = None,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    log_dir: str | Path | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """File-based wrapper around :func:`plan`. Raises OSError only if an output cannot be written."""
    session_file = Path(session_path) if session_path else None
    log = EventLog(Path(log_dir) if log_dir else None, _run_id(scene_path), listener=on_event)
    log("run_start", scene=str(scene_path), request=request, session=str(session_file) if session_file else None)
    scene = session = None
    try:
        if not scene_path:
            raise MalformedInputError("a scene is required")
        session = load_session(session_file) if session_file else None
        if session is None:
            scene = load_scene(scene_path)
    except MalformedInputError as exc:
        log("input_error", error=str(exc))
        outcome = Outcome(error_result(guess_scene_id(scene_path), request, "MALFORMED_INPUT", str(exc)))
        outcome.result["agent"] = {"duration_s": 0.0}
    else:
        outcome = plan(request, scene, session=session, scene_dir=Path(scene_path).resolve().parent,
                       settings=settings, llm=llm, log=log)
    result = outcome.result
    if log.path:
        result["agent"]["log_file"] = str(log.path)
    try:
        if out_path:
            write_json(Path(out_path), result)
        if session_file and outcome.session:
            write_json(session_file, outcome.session)
    finally:
        log("run_end", status=result["status"], attempts=result["attempts"], duration_s=result["agent"]["duration_s"])
        log.close()
    return result
