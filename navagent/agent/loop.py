"""The agent loop: the model picks tools until the request is settled."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from ..config import Settings
from ..errors import Cancelled, LLMError
from ..feasibility import analyze
from ..llm import LLMClient, LLMResponse
from .eventlog import EventLog, trim
from .prompts import NUDGE, system_prompt, user_prompt
from .result import build_result, error_result
from .state import AgentState
from .tools import ToolBox


class Agent:
    """LLM-driven loop: the model picks tools until it calls finish (or a limit is hit)."""

    def __init__(self, state: AgentState, llm: LLMClient, settings: Settings, log: EventLog,
                 should_stop: Callable[[], bool] | None = None) -> None:
        self.state = state
        self.llm = llm
        self.settings = settings
        self.log = log
        self.should_stop = should_stop or (lambda: False)
        self.tools = ToolBox(state, settings, log)

    def _checkpoint(self) -> None:
        if self.should_stop():
            raise Cancelled("the request was cancelled")

    def run(self) -> None:
        st = self.state
        messages: list[dict] = [
            {"role": "system", "content": system_prompt(st)},
            {"role": "user", "content": user_prompt(st)},
        ]
        nudges = 0
        for step in range(1, self.settings.max_agent_steps + 1):
            st.steps = step
            self._checkpoint()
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
                self._checkpoint()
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
            if self.tools.request_input_error:  # e.g. a scene that does not exist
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
