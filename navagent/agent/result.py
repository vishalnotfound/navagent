"""Build the result.json object (schema/result.schema.json) from the agent state.

The status is decided here, by code, from validated routes and proofs:

    3 distinct valid routes                -> ok
    1-2 routes after 12 attempts           -> partial      (shortfall budget_exhausted)
    0 routes, infeasibility proven         -> infeasible   (shortfall proven)
    Incomplete search, generator failed       -> error        (TOOL_FAILURE)
    Incomplete search, model stopped early          -> error (LLM_FAILURE)
    0 routes after 12 attempts             -> not_found    (shortfall budget_exhausted)
"""
from __future__ import annotations

import math
from typing import Any

from .. import MAX_ATTEMPTS, SCHEMA_VERSION
from ..describe import describe_route
from ..distinct import DISTINCT_MIN_M, SELECTION_TIERS
from ..ranking import tie_note
from ..validation import CHECKS, NO_OBSTACLE_CLEARANCE, TOL, validate_route
from .state import AgentState, PoolRoute

MAX_REJECTED_REPORTED = 10


def _r3(v: float) -> float:
    return round(v, 3)


def _clr(v: float) -> str:
    if v >= NO_OBSTACLE_CLEARANCE:
        return f"no obstacle to keep clear of (reported as {NO_OBSTACLE_CLEARANCE:g} m)"
    return f"{v:.3f} m"


def error_result(
    scene_id: str, request: str, code: str, message: str, state: AgentState | None = None, extra: dict | None = None
) -> dict:
    cons = state.constraints if state is not None else None
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene_id or "unknown",
        "request": request if isinstance(request, str) else "",
        "status": "error",
        "preference": cons.preference if cons is not None else None,
        "constraints_applied": cons.applied() if cons is not None else None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": state.attempts if state is not None else 0,
        "max_attempts": MAX_ATTEMPTS,
        "error": {"code": code, "message": message},
        "explanation": f"The request could not be completed ({code}): {message}",
    }
    if extra:
        result.update(extra)
    return result


def _fmt_change(c: dict) -> str:
    f = c["field"]
    if f == "obstacles":
        return f"obstacles {', '.join(c['from']) or 'none'} -> {', '.join(c['to']) or 'none'} ({c.get('source', '')})"
    if f == "scene":
        return f"scene {c['from']} -> {c['to']} ({c.get('source', '')})"
    if isinstance(c.get("to"), float):
        return f"{f} {c['from']:g} -> {c['to']:g} m"
    return f"{f} {c['from']} -> {c['to']}"


def _route_json(rank: int, r: PoolRoute, state: AgentState) -> dict:
    return {
        "id": f"R{rank}",
        "rank": rank,
        "waypoints": [list(p) for p in r.waypoints],
        "length_m": _r3(r.length_m),
        "min_clearance_m": _r3(r.min_clearance_m),
        "validation": {"status": "valid", "checks": {c: True for c in CHECKS}},
        "candidate_id": r.id,
        "strategy": r.strategy,
        "origin": r.origin,
        "passes": describe_route(r.waypoints, state.constraints),
    }


def build_result(state: AgentState, agent_info: dict) -> dict:
    cons = state.constraints
    selection, tier = state.selection()
    # belt and braces: everything reported is re-validated right here
    selection = [r for r in selection if validate_route(r.waypoints, cons).valid]
    n = len(selection)
    feas = state.feasibility if state.feasibility_current() else None
    shortfall: dict | None = None
    error: dict | None = None

    if n == 3:
        status = "ok"
    elif n and state.attempts >= MAX_ATTEMPTS:
        status = "partial"
        shortfall = {
            "kind": "budget_exhausted",
            "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": f"Found {n} distinct valid route(s) after all {MAX_ATTEMPTS} attempts. More may exist.",
        }
    elif feas is not None and feas.proven_infeasible:
        status = "infeasible"
        shortfall = {"kind": "proven", "code": feas.code, "reason": feas.reason}
    elif state.generator_error:
        status = "error"
        error = {
            "code": "TOOL_FAILURE",
            "message": f"Route generation failed after bounded retries. Last error: {state.generator_error}",
        }
    elif state.attempts < MAX_ATTEMPTS:
        status = "error"
        error = {
            "code": "LLM_FAILURE",
            "message": f"The model stopped after {state.attempts} of {MAX_ATTEMPTS} attempts "
                       f"with {n} distinct valid route(s) and no proof of infeasibility ({state.stop_reason}).",
        }
    else:
        status = "not_found"
        why = feas.reason if feas is not None else "feasibility was not analysed"
        shortfall = {
            "kind": "budget_exhausted",
            "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": f"No valid route was found in {state.attempts} planning attempt(s) and infeasibility could not "
            f"be proven. {why}",
        }

    routes = [_route_json(i, r, state) for i, r in enumerate(selection, 1)] if status in ("ok", "partial") else []
    rejected = [
        {k: rj[k] for k in ("id", "waypoints", "failed_checks", "strategy", "attempt", "origin")}
        for rj in state.rejected
        if rj["failed_checks"]
    ][:MAX_REJECTED_REPORTED]

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scene_id": state.scene_id,
        "request": state.request,
        "status": status,
        "preference": cons.preference,
        "constraints_applied": cons.applied(),
        "routes": routes,
        "recommended_route_id": routes[0]["id"] if routes else None,
        "rejected_routes": rejected,
        "attempts": state.attempts,
        "max_attempts": MAX_ATTEMPTS,
    }
    if shortfall:
        result["shortfall"] = shortfall
    if error:
        result["error"] = error
    result["explanation"] = _explain(state, status, selection, routes, shortfall, error, feas)
    if state.changes:
        result["constraint_changes"] = state.changes
    if len(routes) > 1:
        pairs = []
        for i in range(len(selection)):
            for j in range(i + 1, len(selection)):
                dab, dba = state.sep_cache.get(selection[i], selection[j])
                pairs.append({"routes": [f"R{i + 1}", f"R{j + 1}"], "separation_m": [_r3(dab), _r3(dba)]})
        mode, threshold = SELECTION_TIERS[tier or 0]
        result["distinctness"] = {
            "rule": f"some point of one route is >= {DISTINCT_MIN_M} m from every point of the other (0.02 m sampling)",
            "selection_threshold": f"{threshold} m in {'both directions' if mode == 'both' else 'at least one direction'}",
            "pairs": pairs,
        }
    if feas is not None:
        result["feasibility"] = feas.to_json()
    result["agent"] = {
        **agent_info,
        "steps": state.steps,
        "stop_reason": state.stop_reason,
        "decision_summary": state.finish_summary,
        "tool_calls": [f"{t['tool']}:{'ok' if t['ok'] else 'failed'}" for t in state.tool_calls],
        "tool_failures": state.tool_failures,
        "rejected_candidates_total": state.rejected_total,
    }
    return result


def _explain(state, status, selection, routes, shortfall, error, feas) -> str:
    cons = state.constraints
    parts: list[str] = []
    if state.changes:
        parts.append("Applied: " + "; ".join(_fmt_change(c) for c in state.changes) + "; all other constraints kept.")
    if status in ("ok", "partial"):
        r1 = selection[0]
        label = "shortest" if cons.preference == "shortest" else "highest-clearance"
        parts.append(
            f"R1 is recommended as the {label} of {len(selection)} distinct valid route{'s' if len(selection) > 1 else ''}: "
            f"{r1.length_m:.3f} m long with a minimum clearance of {_clr(r1.min_clearance_m)} ({routes[0]['passes']})."
        )
        for i, r in enumerate(selection[1:], 2):
            parts.append(f"R{i}: {r.length_m:.3f} m, clearance {_clr(r.min_clearance_m)} ({routes[i - 1]['passes']}).")
        if len(routes) > 1:
            r2 = selection[1]
            note = tie_note(r1, r2, cons.preference)
            if note:
                parts.append(note.replace(r1.id, "R1").replace(r2.id, "R2") + ".")
            elif cons.preference == "shortest":
                parts.append(f"R1 is {r2.length_m - r1.length_m:.3f} m shorter than R2.")
            else:
                parts.append(f"R1 keeps {r1.min_clearance_m - r2.min_clearance_m:.3f} m more clearance than R2.")
        touching = [f"R{i}" for i, r in enumerate(selection, 1) if abs(r.min_clearance_m - cons.clearance) <= TOL]
        if touching:
            parts.append(
                f"{', '.join(touching)} {'keeps' if len(touching) == 1 else 'keep'} exactly the required "
                f"{cons.clearance:g} m clearance at the tightest point, which counts as valid (tolerance 1e-6 m)."
            )
        carried = [r for r in state.pool if "carried over" in r.origin and r not in selection]
        if carried and any(c["field"] == "preference" for c in state.changes):
            best = max(carried, key=lambda r: r.min_clearance_m if cons.preference == "clearance" else -r.length_m)
            metric = (
                f"the best of them keeps {best.min_clearance_m:.3f} m clearance"
                if cons.preference == "clearance"
                else f"the shortest of them is {best.length_m:.3f} m"
            )
            parts.append(
                f"The {len(carried)} valid route(s) kept from the previous request were re-ranked too; {metric}, "
                "so the routes above replace them."
            )
        if shortfall:
            parts.append(shortfall["reason"])
    elif status == "infeasible":
        parts.append(f"No valid route exists. {shortfall['reason']}")
    elif status == "not_found":
        parts.append(shortfall["reason"])
    elif status == "error" and error:
        parts.append(f"The request failed: {error['message']}.")
    reported = [rj for rj in state.rejected if rj["failed_checks"]]
    if reported:
        ex = reported[0]
        parts.append(
            f"{len(reported)} candidate route(s) failed validation and were rejected "
            f"(e.g. {ex['id']}: {', '.join(ex['failed_checks'])})."
        )
    parts.append(f"Planning attempts used: {state.attempts} of {MAX_ATTEMPTS}.")
    return " ".join(parts)
