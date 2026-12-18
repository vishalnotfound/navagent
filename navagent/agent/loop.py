"""The agent loop and the one-request entry point used by run.py."""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Settings, load_settings
from ..errors import LLMError, MalformedInputError
from ..feasibility import analyze
from ..llm import LLMClient, LLMResponse, create_llm
from ..scene import guess_scene_id, load_scene
from .eventlog import EventLog, trim
from .prompts import NUDGE, SYSTEM_PROMPT, user_prompt
from .result import build_result, error_result
from .session import load_session, restore_routes, save_session
from .state import AgentState
from .tools import FaultInjector, ToolBox

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema" / "result.schema.json"


class Agent:
    """LLM-driven loop: the model picks tools until it calls finish (or a limit is hit)."""

    def __init__(self, state: AgentState, llm: LLMClient, settings: Settings, log: EventLog, faults: FaultInjector) -> None:
        self.state = state
        self.llm = llm
        self.settings = settings
        self.log = log
        self.tools = ToolBox(state, settings, log, faults)

    def run(self) -> None:
        st = self.state
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(st)},
        ]
        nudges = 0
        for step in range(1, self.settings.max_agent_steps + 1):
            st.steps = step
            resp = self._chat(messages, step)
            assistant: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
            if resp.output_items:
                assistant["output_items"] = resp.output_items
            if resp.tool_calls:
                assistant["tool_calls"] = [c.to_message() for c in resp.tool_calls]
            messages.append(assistant)
            if resp.content:
                st.llm_notes.append(resp.content[:500])
            if not resp.tool_calls:
                nudges += 1
                if nudges > 2:
                    st.stop_reason = "the model stopped calling tools"
                    break
                messages.append({"role": "user", "content": NUDGE})
                continue
            for call in resp.tool_calls:
                result = self.tools.execute(call)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
            if st.finished:
                st.stop_reason = "finish accepted"
                break
        else:
            st.stop_reason = f"step limit of {self.settings.max_agent_steps} reached"
        self.log("agent_stopped", reason=st.stop_reason, steps=st.steps, attempts=st.attempts)

    def _chat(self, messages: list[dict], step: int) -> LLMResponse:
        retries = self.settings.llm_max_retries
        for attempt in range(retries + 1):
            try:
                self.log("llm_request", step=step, messages=len(messages), try_number=attempt + 1)
                resp = self.llm.chat(messages, self.tools.specs)
                self.log(
                    "llm_response",
                    step=step,
                    thought=trim(resp.content or "", 400),
                    tool_calls=[{"tool": c.name, "arguments": trim(c.raw_arguments, 400)} for c in resp.tool_calls],
                )
                return resp
            except LLMError as exc:
                last = attempt >= retries
                self.log("llm_failure" if last else "llm_retry", step=step, failed_try=attempt + 1, max_retries=retries, error=str(exc))
                if last:
                    raise LLMError(f"{exc} (after {retries} retries)") from exc
                time.sleep(self.settings.retry_backoff_s * (2**attempt))
        raise AssertionError("unreachable")

    def finalize(self) -> dict:
        st = self.state
        # The model can also stop by silence or by reaching the step limit.
        conflicts = self.tools.request_conflicts()
        if conflicts:
            self.log("request_conflict", conflicts=conflicts)
            if self.tools.request_input_error:  # e.g. "case D" when there is no case_d.json
                return error_result(st.scene_id, st.request, "MALFORMED_INPUT", " ".join(conflicts), st)
            return error_result(st.scene_id, st.request, "LLM_FAILURE",
                                "Unresolved request constraints: " + " ".join(conflicts), st)
        if not st.selection()[0] and not st.feasibility_current():
            # an honest status needs to know whether "nothing found" is provable
            report = analyze(st.constraints)
            st.feasibility, st.feasibility_key = report, st.constraints.geometry_key()
            self.log("feasibility", source="final check by the agent harness", **report.to_json())
        info = {"llm_provider": self.llm.provider, "llm_model": self.llm.model}
        return build_result(st, info)


# ------------------------------------------------------------------ entry point


def _run_id(scene_path: str | None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    stem = re.sub(r"[^A-Za-z0-9_-]", "", Path(scene_path).stem) if scene_path else "noscene"
    return f"{stamp}-{stem or 'scene'}-{uuid.uuid4().hex[:6]}"


def _initial_state(scene_path: str | None, request: Any, session_path: Path | None, log: EventLog) -> tuple[AgentState, str]:
    if not scene_path:
        raise MalformedInputError("--scene is required")
    if not isinstance(request, str) or not request.strip():
        raise MalformedInputError("the request is empty")
    scene_dir = Path(scene_path).resolve().parent
    session = load_session(session_path) if session_path else None
    if session is None:
        scene = load_scene(scene_path)
        state = AgentState(request=request, scene_id=scene.id, scene_dir=scene_dir, constraints=scene.constraints)
        log("input_loaded", source="scene", scene_id=scene.id, constraints=scene.constraints.to_json())
        return state, str(scene_path)
    state = AgentState(
        request=request,
        scene_id=session["scene_id"],
        scene_dir=scene_dir,
        constraints=session["constraints"],
        request_index=len(session.get("history") or []) + 1,
        history=list(session.get("history") or []),
        route_counter=session.get("route_counter", 0),
    )
    carried = restore_routes(session, state)
    log(
        "input_loaded",
        source="session",
        session=str(session_path),
        scene_id=state.scene_id,
        constraints=state.constraints.to_json(),
        carried_routes=carried,
        earlier_requests=len(state.history),
    )
    return state, str(session.get("scene_file") or scene_path)


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def schema_problems(result: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:  # optional at runtime; the tests always check
        return []
    try:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    except OSError:
        return []
    validator = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in validator.iter_errors(result)][:5]


def run_request(
    *,
    scene_path: str | None,
    request: Any,
    out_path: str | Path,
    session_path: str | Path | None = None,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    log_dir: str | Path | None = "logs",
    faults: FaultInjector | None = None,
) -> dict:
    """Handle one request end to end and write ``out_path``. Never raises for bad input."""
    settings = settings or load_settings()
    out = Path(out_path)
    session_file = Path(session_path) if session_path else None
    started = time.monotonic()
    log = EventLog(Path(log_dir) if log_dir else None, _run_id(scene_path))
    log("run_start", scene=scene_path, request=request, session=str(session_file) if session_file else None,
        out=str(out), provider=settings.provider)

    state: AgentState | None = None
    scene_file = str(scene_path or "")
    result: dict | None = None
    client: LLMClient | None = None
    try:
        state, scene_file = _initial_state(scene_path, request, session_file, log)
    except MalformedInputError as exc:
        log("input_error", error=str(exc))
        result = error_result(guess_scene_id(scene_path), request, "MALFORMED_INPUT", str(exc))

    if result is None:
        try:
            client = llm or create_llm(settings)
        except LLMError as exc:
            log("llm_failure", error=str(exc))
            result = error_result(state.scene_id, request, "LLM_FAILURE", str(exc), state)

    if result is None:
        assert state is not None and client is not None
        agent = Agent(state, client, settings, log, faults or FaultInjector(settings.fault_injection))
        try:
            agent.run()
            result = agent.finalize()
        except LLMError as exc:
            result = error_result(state.scene_id, request, "LLM_FAILURE", str(exc), state)
        except Exception as exc:  # noqa: BLE001 - a bug must still produce a result file
            log("internal_error", error=f"{type(exc).__name__}: {exc}")
            result = error_result(state.scene_id, request, "OTHER", f"internal error: {type(exc).__name__}: {exc}", state)

    problems = schema_problems(result)
    if problems:
        log("schema_self_check_failed", problems=problems)
        sid = result.get("scene_id") or guess_scene_id(scene_path)
        result = error_result(str(sid), request, "OTHER", "internal error: result failed schema validation: " + "; ".join(problems))

    result.setdefault("agent", {})
    result["agent"]["log_file"] = _display_path(log.path) if log.path else None
    result["agent"]["duration_s"] = round(time.monotonic() - started, 2)

    if session_file and state is not None and result["status"] != "error":
        try:
            save_session(session_file, state, scene_file, result, out)
            log("session_saved", session=str(session_file))
        except OSError as exc:
            log("session_save_failed", error=str(exc))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log("decision", status=result["status"], recommended_route_id=result.get("recommended_route_id"),
        summary=(state.finish_summary if state else None), explanation=result.get("explanation"))
    log("run_end", status=result["status"], out=str(out), attempts=result.get("attempts"),
        duration_s=result["agent"]["duration_s"])
    log.close()
    return result
