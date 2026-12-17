"""Offline stand-ins for an LLM.

``StubLLM`` is a deterministic policy that talks to the agent exactly like a real
model does: it reads the user prompt and the tool results in the conversation and
answers with tool calls. It reads requests with :mod:`navagent.nl`, so it only
understands the phrasings that module covers. It exists so that the agent, its
tools and its failure handling can be tested offline and reproducibly.

``ScriptedLLM`` replays a fixed list of responses (or raises scripted errors);
the tests use it to drive specific situations.
"""
from __future__ import annotations

import json
import re
from typing import Any, Generator, Iterable

from ..nl import interpret
from .base import LLMClient, LLMResponse, ToolCall

Step = tuple[str, dict, str]

SHORTEST_PLAN: list[tuple[str, dict]] = [
    ("direct", {}),
    ("visibility_graph", {"num_routes": 3}),
    ("grid_astar", {"num_routes": 3}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 1.0}),
    ("max_clearance", {"num_routes": 3}),
    ("grid_astar", {"num_routes": 3, "extra_margin": 1.0}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 2.0}),
    ("grid_astar", {"num_routes": 3, "extra_margin": 0.3}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 0.5}),
    ("grid_astar", {"num_routes": 3, "extra_margin": 2.0}),
    ("max_clearance", {"num_routes": 3, "extra_margin": 0.5}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 3.0}),
]
CLEARANCE_PLAN: list[tuple[str, dict]] = [
    ("max_clearance", {"num_routes": 3}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 2.0}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 1.0}),
    ("grid_astar", {"num_routes": 3, "extra_margin": 1.0}),
    ("visibility_graph", {"num_routes": 3}),
    ("grid_astar", {"num_routes": 3}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 3.0}),
    ("grid_astar", {"num_routes": 3, "extra_margin": 2.0}),
    ("max_clearance", {"num_routes": 3, "extra_margin": 0.5}),
    ("visibility_graph", {"num_routes": 3, "extra_margin": 0.5}),
    ("grid_astar", {"num_routes": 3, "extra_margin": 0.3}),
    ("direct", {}),
]
MIN_GENERATIONS = 2  # always compare at least two strategies before ranking

_PROMPT = re.compile(r"REQUEST:\n(.*?)\n\nSTATE \(JSON\):\n(\{.*\})", re.DOTALL)


def parse_user_prompt(messages: list[dict]) -> tuple[str, dict]:
    for m in messages:
        if m.get("role") == "user":
            match = _PROMPT.search(m.get("content") or "")
            if match:
                try:
                    return match.group(1).strip(), json.loads(match.group(2))
                except json.JSONDecodeError:
                    return match.group(1).strip(), {}
    return "", {}


def latest_tool_results(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in reversed(messages):
        if m.get("role") == "tool":
            try:
                out.append(json.loads(m.get("content") or "{}"))
            except json.JSONDecodeError:
                out.append({"ok": False, "error": "unreadable tool result"})
        elif m.get("role") == "assistant":
            break
    return out[::-1]


class StubLLM(LLMClient):
    provider = "stub"
    model = "rule-based-policy"

    def __init__(self) -> None:
        self._gen: Generator[Step, dict, None] | None = None
        self._n = 0

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        try:
            if self._gen is None:
                request, state = parse_user_prompt(messages)
                self._gen = self._policy(request, state)
                step = next(self._gen)
            else:
                results = latest_tool_results(messages)
                step = self._gen.send(results[-1] if results else {})
        except StopIteration:
            return LLMResponse(content="The task is complete.")
        name, args, thought = step
        self._n += 1
        return LLMResponse(content=thought, tool_calls=[ToolCall(f"stub_{self._n}", name, json.dumps(args))])

    # ------------------------------------------------------------------ policy

    def _policy(self, request: str, state: dict) -> Generator[Step, dict, None]:
        current = state.get("constraints", {})
        ids = [o.get("id", "") for o in current.get("obstacles", [])]
        intents = interpret(request, ids)
        if intents.get("preference") == state.get("preference"):
            intents.pop("preference")  # already set: nothing to change
        for key in ("max_altitude", "max_distance", "clearance", "start", "goal"):
            if key in intents and intents[key] == current.get(key):
                intents.pop(key)
        pref = intents.get("preference") or state.get("preference") or "shortest"
        if intents:
            res = yield (
                "update_constraints",
                intents,
                f"The request sets {', '.join(sorted(intents))}; applying that and keeping every other constraint.",
            )
            if not res.get("ok") and "preference" in intents:
                yield ("update_constraints", {"preference": intents["preference"]}, "Retrying with the preference only.")

        res = yield ("check_feasibility", {}, "Checking whether any valid route can exist before searching.")
        if res.get("proven_infeasible"):
            yield (
                "finish",
                {"summary": f"Infeasibility is proven ({res.get('code')}); no search is needed."},
                "Infeasibility is proven, so I stop here.",
            )
            return

        plan = list(SHORTEST_PLAN if pref == "shortest" else CLEARANCE_PLAN)
        minimum = MIN_GENERATIONS
        if res.get("tight_passages") and pref == "shortest":
            # a passage exactly as wide as the clearance allows: only an exact-clearance plan can use it
            plan.insert(2, ("visibility_graph", {"num_routes": 3, "exact_clearance": True}))
            minimum += 1
        yield from self._search(plan, pref, minimum=minimum)
        rank = yield ("rank_routes", {}, f"Ranking the validated routes by {pref}.")
        res = yield ("finish", {"summary": self._summary(rank, pref)}, "Reporting the recommendation.")
        for _ in range(3):
            if res.get("accepted", True):
                return
            if res.get("can_continue_search") and plan:
                yield from self._search(plan, pref, minimum=0)
                rank = yield ("rank_routes", {}, "Re-ranking after the extra search.")
            res = yield ("finish", {"summary": self._summary(rank, pref)}, "Confirming the result after the warnings.")

    def _search(self, plan: list, pref: str, minimum: int) -> Generator[Step, dict, None]:
        done = 0
        while plan:
            strategy, params = plan.pop(0)
            res = yield (
                "generate_routes",
                {"strategy": strategy, **params},
                f"Trying the {strategy} strategy"
                + (f" with extra margin {params['extra_margin']} m" if params.get("extra_margin") else "")
                + (" at exactly the required clearance, for the tight passage" if params.get("exact_clearance") else "")
                + ".",
            )
            if res.get("tool_failure"):
                plan.clear()
                return
            done += 1
            if res.get("budget_exhausted") or res.get("attempts_remaining", 1) <= 0:
                return
            if res.get("ok") and res.get("distinct_routes", 0) >= 3 and done >= minimum:
                return

    @staticmethod
    def _summary(rank: dict, pref: str) -> str:
        routes = rank.get("routes") or []
        if not routes:
            return "No valid route was found within the attempt budget."
        best = routes[0]
        return (
            f"{best['id']} is recommended for '{pref}': {best['length_m']} m long, minimum clearance "
            f"{best['min_clearance_m']} m, chosen among {len(routes)} distinct validated route(s)."
        )


class ScriptedLLM(LLMClient):
    """Replays scripted turns: a list of tool calls, a text reply, an LLMResponse or an exception."""

    provider = "scripted"
    model = "script"

    def __init__(self, script: Iterable[Any]) -> None:
        self.script = list(script)
        self.calls = 0
        self.seen: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls += 1
        self.seen.append(list(messages))
        if not self.script:
            return LLMResponse(content="(script finished)")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            return LLMResponse(content=item)
        calls = [
            ToolCall(f"s{self.calls}_{i}", name, args if isinstance(args, str) else json.dumps(args))
            for i, (name, args) in enumerate(item)
        ]
        return LLMResponse(content=None, tool_calls=calls)
