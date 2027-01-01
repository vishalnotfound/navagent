"""Build the result of a request from the agent state.

The status is decided here, by code, from validated routes and proofs:

    3 distinct valid routes                        -> ok
    1-2 routes, search converged or budget spent   -> partial
    0 routes, infeasibility proven                 -> infeasible
    0 routes, budget spent or limit in the way     -> not_found
    search cut short by a failing tool or model    -> error

The format is described by ``schema/result.schema.json`` in the package.
"""
from __future__ import annotations

import math
from typing import Any

from .. import SCHEMA_VERSION
from ..describe import describe_alternative, describe_route, join_names, split_legs
from ..distinct import DISTINCT_MIN_M, SELECTION_TIERS
from ..flight import clock, mission_time, usable_seconds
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
    scene_id: str, request: Any, code: str, message: str, state: AgentState | None = None
) -> dict:
    cons = state.constraints if state is not None else None
    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene_id or "unknown",
        "request": request if isinstance(request, str) else "",
        "status": "error",
        "preference": cons.preference if cons is not None else None,
        "constraints_applied": cons.applied() if cons is not None else None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": state.attempts if state is not None else 0,
        "max_attempts": state.max_attempts if state is not None else 0,
        "error": {"code": code, "message": message},
        "explanation": f"The request could not be completed ({code}): {message}",
    }


_LABELS = {"max_altitude": "altitude limit", "max_distance": "distance limit", "clearance": "clearance",
           "start": "start", "goal": "goal", "preference": "preference", "speed": "speed",
           "battery_min": "battery life", "battery_reserve": "battery reserve"}
_UNITS = {"speed": "m/s", "battery_min": "min", "battery_reserve": "%"}


def _fmt_change(c: dict) -> str:
    f = c["field"]
    if f == "obstacles":
        return f"obstacles changed ({c['source']})"
    if f == "scene":
        return f"switched from {c['from']} to {c['to']}"
    label = _LABELS.get(f, f)
    if f == "stops":
        return f"stops: {c['source']}"
    if f == "stop_order":
        saved = c["saved_m"]
        return f"best order for the stops: {', '.join(c['to'])}" + (
            "" if saved is None else f" ({saved:g} m shorter)" if saved else " (as it was)")
    if f == "return_to_start":
        return "return to the start" if c["to"] else "end at the goal"
    if isinstance(c["to"], float):
        unit = _UNITS.get(f, "m")
        was = "not set" if c["from"] is None else f"{c['from']:g} {unit}"
        return f"{label} {c['to']:g} {unit} (was {was})"
    if isinstance(c["to"], list):
        return f"{label} moved to ({', '.join(f'{v:g}' for v in c['to'])})"
    return f"{label} {c['to']} (was {c['from']})"


def _route_json(rank: int, r: PoolRoute, state: AgentState, best: PoolRoute) -> dict:
    cons = state.constraints
    out = {
        "id": f"R{rank}",
        "rank": rank,
        "waypoints": [list(p) for p in r.waypoints],
        "length_m": _r3(r.length_m),
        "min_clearance_m": _r3(r.min_clearance_m),
        "duration_s": round(mission_time(r.waypoints, cons), 1),
        "over_battery": r.over_battery,
        "validation": {"status": "valid", "checks": {c: True for c in CHECKS}},
        "candidate_id": r.id,
        "strategy": r.strategy,
        "origin": r.origin,
        "passes": describe_alternative(r.waypoints, best.waypoints, cons) if cons.is_mission and r is not best
                  else describe_route(r.waypoints, cons),
    }
    if cons.is_mission:
        out["legs"] = []
        end = 0
        for name, leg, wps in split_legs(r.waypoints, cons):
            end += len(wps) - 1
            rep = validate_route(wps, leg)
            out["legs"].append({"to": name, "last_waypoint": end, "length_m": _r3(rep.length_m),
                                "min_clearance_m": _r3(rep.min_clearance_m)})
    return out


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
    elif n and state.attempts >= state.max_attempts:
        status = "partial"
        shortfall = {
            "kind": "budget_exhausted",
            "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": f"Found {n} distinct valid route(s) after all {state.max_attempts} attempts. More may exist.",
        }
    elif n and state.converged:
        status = "partial"
        shortfall = {
            "kind": "converged",
            "code": "DISTANCE_LIMIT" if state.too_long_m is not None else "NO_NEW_CORRIDORS",
            "reason": f"Found {n} distinct valid route(s); " + (
                f"the other routes found are longer than the {cons.max_distance:g} m distance limit."
                if state.too_long_m is not None else
                f"the last {state.stalled_attempts} attempts found no new corridor. More may exist."),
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
    elif not n and state.converged:  # only the distance limit is in the way
        status = "not_found"
        shortfall = {
            "kind": "converged",
            "code": "DISTANCE_LIMIT",
            "reason": f"The shortest route found is {state.too_long_m:.1f} m long, over the {cons.max_distance:g} m distance "
            f"limit. Raise the limit to {math.ceil(state.too_long_m)} m to allow it.",
        }
    elif state.attempts < state.max_attempts:
        status = "error"
        error = {
            "code": "LLM_FAILURE",
            "message": f"The model stopped after {state.attempts} of {state.max_attempts} attempts "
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

    routes = [_route_json(i, r, state, selection[0]) for i, r in enumerate(selection, 1)] if status in ("ok", "partial") else []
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
        "max_attempts": state.max_attempts,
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
            "rule": f"some point of one route is at least {DISTINCT_MIN_M * cons.scale:.1f} m from every point of the other",
            "selection_threshold": f"{threshold * cons.scale:.2f} m in {'both directions' if mode == 'both' else 'at least one direction'}",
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
        parts.append("Applied: " + "; ".join(_fmt_change(c) for c in state.changes) + ".")
    if status in ("ok", "partial"):
        r1 = selection[0]
        label = "shortest" if cons.preference == "shortest" else "highest-clearance"
        among = f"the {label} of {len(selection)} distinct routes" if len(selection) > 1 else "the only route found"
        parts.append(
            f"R1 is recommended as {among}: {r1.length_m:.3f} m long, minimum clearance {_clr(r1.min_clearance_m)}, "
            f"{routes[0]['passes']}."
        )
        if len(routes) > 1:
            r2 = selection[1]
            note = tie_note(r1, r2, cons.preference)
            if note:
                parts.append(note.replace(r1.id, "R1").replace(r2.id, "R2") + ".")
            elif cons.preference == "shortest":
                parts.append(f"It is {r2.length_m - r1.length_m:.2f} m shorter than R2.")
            else:
                parts.append(f"It keeps {r1.min_clearance_m - r2.min_clearance_m:.2f} m more clearance than R2.")
        parts.append(f"Flight time is about {clock(routes[0]['duration_s'])} at {cons.speed:g} m/s.")
        if r1.over_battery:  # routes that fit come first, so none does
            parts.append(f"This is more than the battery allows: {clock(usable_seconds(cons))} after the "
                         f"{cons.battery_reserve:g}% reserve.")
        touching = [f"R{i}" for i, r in enumerate(selection, 1) if abs(r.min_clearance_m - cons.clearance) <= TOL]
        if touching:
            parts.append(
                f"{join_names(touching)} {'keeps' if len(touching) == 1 else 'keep'} exactly the required "
                f"{cons.clearance:g} m clearance at the tightest point, with nothing to spare."
            )
    if shortfall:
        parts.append(shortfall["reason"])
    if error:
        parts.append(f"The request failed: {error['message']}")
    return " ".join(parts)
