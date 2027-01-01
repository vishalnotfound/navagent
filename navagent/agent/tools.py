"""The tools the model can call, their schemas, and bounded-retry execution."""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from typing import Any, Callable

from .. import MAX_TOOL_RETRIES
from ..config import Settings
from ..describe import describe_route
from ..errors import MalformedInputError, ToolInputError
from ..feasibility import analyze
from ..flight import mission_time
from ..llm.base import ToolCall
from ..nl import interpret
from ..planning import STRATEGIES, best_order, generate
from ..scene import (
    Constraints,
    PREFERENCES,
    load_scene,
    number,
    parse_battery,
    parse_obstacle,
    parse_preference,
    parse_reserve,
    parse_speed,
    parse_stops,
    point,
    resolve_scene_ref,
    scene_names,
)
from ..validation import validate_route
from .eventlog import EventLog, trim
from .state import AgentState

MAX_CONFLICT_REJECTIONS = 3  # finish refusals for an unapplied request before the agent gives up

_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "[x, y, z] in metres"}


_STOP = {
    "type": "object",
    "properties": {
        "over": {"type": "string", "description": "Obstacle id: visit the air just above it. Use this or 'at'."},
        "at": _POINT,
        "id": {"type": "string", "description": "Optional name."},
        "hover_s": {"type": "number", "description": "Seconds to hover there (default 0)."},
    },
}


def _fn(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required or []},
        },
    }


def tool_specs(max_attempts: int = 12) -> list[dict]:
    strategies = " ".join(f"[{k}] {v}" for k, v in STRATEGIES.items())
    return [
        _fn("get_state", "Current constraints, preference, validated routes and attempts used.", {}),
        _fn(
            "update_constraints",
            "Change constraints or the preference for this request. Pass ONLY what the user asked to change; "
            "everything else is kept. Routes found earlier are re-validated under the new constraints.",
            {
                "preference": {"type": "string", "enum": list(PREFERENCES), "description": "How to rank routes."},
                "max_altitude": {"type": "number", "description": "Altitude cap in metres (every point needs z <= cap)."},
                "max_distance": {"type": "number", "description": "Maximum route length in metres."},
                "clearance": {"type": "number", "description": "Minimum distance to every obstacle, in metres."},
                "start": _POINT,
                "goal": _POINT,
                "obstacles_from_scene": {
                    "type": "string",
                    "description": "Replace the obstacle set with the obstacles of another scene, by name. Other "
                    "constraints are kept.",
                },
                "load_scene": {
                    "type": "string",
                    "description": "Switch to another scene, by name, replacing ALL constraints. Only when the "
                    "user switches scenes entirely.",
                },
                "add_obstacles": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}, "min": _POINT, "max": _POINT},
                        "required": ["id", "min", "max"],
                    },
                },
                "remove_obstacle_ids": {"type": "array", "items": {"type": "string"}},
                "add_stops": {
                    "type": "array",
                    "items": _STOP,
                    "description": "Places to visit between start and goal, in order. They go after the stops already "
                    "planned; a stop that is already planned moves to its new place in the order.",
                },
                "stops_first": {"type": "boolean", "description": "Put add_stops before the stops already planned."},
                "stops": {"type": "array", "items": _STOP, "description": "Replace the whole list of stops; [] removes them all."},
                "remove_stop_ids": {"type": "array", "items": {"type": "string"}},
                "optimize_order": {"type": "boolean", "description": "Put all stops in the order that makes the flight "
                                   "shortest. Worked out exactly; never work out an order yourself."},
                "hover_s": {"type": "number", "description": "Seconds to hover at every stop."},
                "return_to_start": {"type": "boolean", "description": "Fly back to the start after the goal."},
                "speed": {"type": "number", "description": "Cruise speed in m/s."},
                "battery_min": {"type": "number", "description": "Minutes of flight on a full battery."},
                "battery_reserve": {"type": "number", "description": "Percent of the battery to keep in reserve."},
            },
        ),
        _fn(
            "check_feasibility",
            "Try to PROVE that no valid route exists (start/goal invalid, straight line longer than the distance "
            "limit, or obstacles closing every passage). Not a planning attempt.",
            {},
        ),
        _fn(
            "generate_routes",
            f"One planning attempt (max {max_attempts} per request): run a deterministic route generator, then validate every "
            "candidate against bounds, altitude, clearance and distance. Valid routes join the pool; rejected ones "
            f"come back with their failed checks. Strategies: {strategies}",
            {
                "strategy": {"type": "string", "enum": list(STRATEGIES)},
                "num_routes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "Routes in different corridors to try for (default 3).",
                },
                "extra_margin": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 5,
                    "description": "Extra clearance in metres kept while planning (default 0). Larger values "
                    "give higher-clearance routes.",
                },
                "exact_clearance": {
                    "type": "boolean",
                    "description": "Plan at exactly the required clearance, without the default 0.01 m safety "
                    "margin (default false). Use it when check_feasibility reports tight_passages: a gap exactly "
                    "2 x clearance wide is valid to fly through, but only at exactly the clearance.",
                },
            },
            ["strategy"],
        ),
        _fn(
            "rank_routes",
            "Rank the validated routes by the current preference and pick up to three mutually distinct ones "
            "(rank 1 is the recommendation).",
            {},
        ),
        _fn(
            "finish",
            "End the request. The result is built from the validated routes and computed metrics; your summary "
            "is logged as the decision summary.",
            {"summary": {"type": "string", "description": "One or two sentences: what you did and why."}},
            ["summary"],
        ),
    ]


def _r3(v: float) -> float | None:
    return round(v, 3) if math.isfinite(v) else None


def _with_obstacles(cons: Constraints, obstacles: tuple) -> Constraints:
    """Change the obstacles; stops over an obstacle that is gone go with it."""
    ids = {o.id for o in obstacles}
    return replace(cons, obstacles=obstacles, stops=tuple(s for s in cons.stops if s.over is None or s.over in ids))


def _change_stops(args: dict, cons: Constraints) -> Constraints:
    def read(key: str) -> list:
        items = args[key]
        if not isinstance(items, list) or not all(isinstance(s, dict) for s in items):
            raise ToolInputError(f"{key} must be a list of stops, each with 'over' or 'at'")
        taken = {s.id for s in cons.stops} if key == "add_stops" else set()
        named = []
        for s in items:
            sid, n = s.get("id") or s.get("over"), 1
            while not sid or (s.get("over") is None and not s.get("id") and sid in taken):
                sid, n = f"Stop {n}", n + 1
            taken.add(sid)
            named.append({**s, "id": sid})
        return list(parse_stops(named, cons.obstacle_ids, key))

    stops = list(cons.stops)
    if args.get("stops") is not None:
        stops = read("stops")
    if args.get("remove_stop_ids") is not None:
        ids = args["remove_stop_ids"]
        known = [s.id for s in stops]
        if not isinstance(ids, list) or not all(i in known for i in ids):
            raise ToolInputError(f"remove_stop_ids must name current stops ({', '.join(known) or 'there are none'})")
        stops = [s for s in stops if s.id not in ids]
    if args.get("add_stops") is not None:
        added = read("add_stops")
        old = [s for s in stops if s.id not in {a.id for a in added}]
        stops = added + old if args.get("stops_first") else old + added
    if args.get("hover_s") is not None:
        stops = [replace(s, hover_s=number(args["hover_s"], "hover_s")) for s in stops]
    return replace(cons, stops=parse_stops([s.to_json() for s in stops], cons.obstacle_ids))


class ToolBox:
    def __init__(self, state: AgentState, settings: Settings, log: EventLog) -> None:
        self.state = state
        self.initial_constraints = state.constraints
        self.settings = settings
        self.log = log
        self.specs = tool_specs(state.max_attempts)
        self.request_input_error: str | None = None  # the request names something that does not exist
        self._conflict_rejections = 0
        self._handlers: dict[str, Callable[[dict], dict]] = {
            "get_state": self._get_state,
            "update_constraints": self._update_constraints,
            "check_feasibility": self._check_feasibility,
            "generate_routes": self._generate_routes,
            "rank_routes": self._rank_routes,
            "finish": self._finish,
        }

    # ------------------------------------------------------------- execution

    def execute(self, call: ToolCall) -> dict:
        name = call.name
        handler = self._handlers.get(name)
        try:
            args = call.arguments()
        except (ValueError, TypeError) as exc:
            args, arg_error = None, f"arguments are not a valid JSON object: {exc}"
        else:
            arg_error = None
        self.log("tool_call", tool=name, call_id=call.id, arguments=trim(args if args is not None else call.raw_arguments))

        if handler is None:
            result = {"ok": False, "error": f"unknown tool '{name}'; available: {', '.join(self._handlers)}"}
        elif arg_error:
            result = {"ok": False, "error": arg_error}
        elif self.state.finished:
            result = {"ok": False, "error": "ignored: finish was already accepted for this request"}
        else:
            result = self._run_with_retries(name, handler, args or {})

        self.state.tool_calls.append({"tool": name, "ok": bool(result.get("ok"))})
        self.log("tool_result", tool=name, call_id=call.id, ok=bool(result.get("ok")), result=trim(result))
        return result

    def _run_with_retries(self, name: str, handler: Callable[[dict], dict], args: dict) -> dict:
        for attempt in range(1 + MAX_TOOL_RETRIES):
            try:
                return handler(args)
            except ToolInputError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:  # noqa: BLE001 - any tool crash is retried, then reported
                self.state.tool_failures.append({"tool": name, "try": attempt + 1, "error": f"{type(exc).__name__}: {exc}"})
                can_retry = attempt < MAX_TOOL_RETRIES and not (
                    name == "generate_routes" and self.state.attempts >= self.state.max_attempts
                )
                self.log(
                    "tool_retry" if can_retry else "tool_failure",
                    tool=name,
                    failed_try=attempt + 1,
                    max_retries=MAX_TOOL_RETRIES,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if not can_retry:
                    if name == "generate_routes":
                        self.state.generator_error = f"{type(exc).__name__}: {exc}"
                    return {
                        "ok": False,
                        "tool_failure": True,
                        "error": f"{name} failed after {attempt + 1} tries: {type(exc).__name__}: {exc}",
                        "attempts_remaining": self.state.max_attempts - self.state.attempts,
                    }
                time.sleep(min(self.settings.retry_backoff_s, 2.0) * 0.05 * (2**attempt))
        raise AssertionError("unreachable")

    # --------------------------------------------------------------- handlers

    def _get_state(self, args: dict) -> dict:
        return {"ok": True, **self.state.summary()}

    def _load(self, ref: Any):
        path = resolve_scene_ref(ref, self.state.scene_dir)
        try:
            return path, load_scene(path)
        except MalformedInputError as exc:
            raise ToolInputError(str(exc)) from None

    def _propose_constraints(self, args: dict, old: Constraints) -> tuple[Constraints, list[dict]]:
        """Resolve changes without mutating the session or route pool."""
        allowed = {
            "preference", "max_altitude", "max_distance", "clearance", "start", "goal",
            "obstacles_from_scene", "load_scene", "add_obstacles", "remove_obstacle_ids", "add_stops", "stops_first",
            "stops", "remove_stop_ids", "hover_s", "return_to_start", "speed", "battery_min", "battery_reserve",
            "optimize_order",
        }
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ToolInputError(f"unknown field(s): {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}")
        st = self.state
        new = old
        changes: list[dict] = []
        try:
            if args.get("load_scene") is not None:
                path, scene = self._load(args["load_scene"])
                new = scene.constraints
                changes.append({"field": "scene", "from": st.scene_id, "to": scene.id, "source": path.name})
            if args.get("obstacles_from_scene") is not None:
                path, scene = self._load(args["obstacles_from_scene"])
                new = _with_obstacles(new, scene.constraints.obstacles)
                changes.append({"field": "obstacles", "from": old.obstacle_ids, "to": scene.constraints.obstacle_ids, "source": f"from {scene.id}"})
            if args.get("remove_obstacle_ids") is not None:
                ids = args["remove_obstacle_ids"]
                if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                    raise ToolInputError("remove_obstacle_ids must be a list of obstacle ids")
                missing = [i for i in ids if i not in new.obstacle_ids]
                if missing:
                    raise ToolInputError(f"no obstacle with id {', '.join(missing)} (current: {', '.join(new.obstacle_ids)})")
                new = _with_obstacles(new, tuple(o for o in new.obstacles if o.id not in ids))
                changes.append({"field": "obstacles", "from": old.obstacle_ids, "to": new.obstacle_ids, "source": "removed " + ", ".join(ids)})
            if args.get("add_obstacles") is not None:
                items = args["add_obstacles"]
                if not isinstance(items, list):
                    raise ToolInputError("add_obstacles must be a list of {id, min, max}")
                added = [parse_obstacle(o, f"add_obstacles[{i}]") for i, o in enumerate(items)]
                clash = [o.id for o in added if o.id in new.obstacle_ids]
                if clash:
                    raise ToolInputError(f"obstacle id(s) already used: {', '.join(clash)}")
                before = new.obstacle_ids
                new = replace(new, obstacles=new.obstacles + tuple(added))
                changes.append({"field": "obstacles", "from": before, "to": new.obstacle_ids, "source": "added " + ", ".join(o.id for o in added)})
            for key in ("max_altitude", "max_distance", "clearance"):
                if args.get(key) is not None:
                    value = number(args[key], key)
                    if key == "max_distance" and value <= 0:
                        raise ToolInputError("max_distance must be greater than 0")
                    if key == "clearance" and value < 0:
                        raise ToolInputError("clearance must be 0 or more")
                    if value != getattr(new, key):
                        changes.append({"field": key, "from": getattr(new, key), "to": value})
                        new = replace(new, **{key: value})
            for key in ("start", "goal"):
                if args.get(key) is not None:
                    value = point(args[key], key)
                    if value != getattr(new, key):
                        changes.append({"field": key, "from": list(getattr(new, key)), "to": list(value)})
                        new = replace(new, **{key: value})
            new = _change_stops(args, new)
            # stops can also go because their obstacle did
            if new.stops != old.stops and not (changes and changes[0]["field"] == "scene"):
                changes.append({"field": "stops", "from": [s.id for s in old.stops], "to": [s.id for s in new.stops],
                                "source": ", ".join(s.id for s in new.stops) or "none"})
            if args.get("optimize_order") is not None:
                if not isinstance(args["optimize_order"], bool):
                    raise ToolInputError("optimize_order must be true or false")
                if args["optimize_order"] and len(new.stops) > 1:
                    found = best_order(new)
                    changes.append({"field": "stop_order", "from": [s.id for s in new.stops], "to": [s.id for s in found.stops],
                                    "saved_m": None if found.saved_m is None else round(found.saved_m, 1)})
                    new = replace(new, stops=found.stops)
            if args.get("return_to_start") is not None:
                back = args["return_to_start"]
                if not isinstance(back, bool):
                    raise ToolInputError("return_to_start must be true or false")
                changes.append({"field": "return_to_start", "from": new.return_to_start, "to": back})
                new = replace(new, return_to_start=back)
            for key, parse in (("speed", parse_speed), ("battery_min", parse_battery), ("battery_reserve", parse_reserve)):
                if args.get(key) is not None:
                    value = parse(args[key], key)
                    changes.append({"field": key, "from": getattr(new, key), "to": value})
                    new = replace(new, **{key: value})
            if args.get("preference") is not None:
                pref = parse_preference(args["preference"])
                if pref != new.preference:
                    changes.append({"field": "preference", "from": new.preference, "to": pref})
                    new = replace(new, preference=pref)
        except MalformedInputError as exc:
            raise ToolInputError(str(exc)) from None

        # Two scenes can use identical obstacle IDs for different boxes.
        changes = [c for c in changes if c["from"] != c["to"] or c["field"] in ("scene", "stop_order")
                   or (c["field"] == "obstacles" and old.obstacles != new.obstacles)
                   or (c["field"] == "stops" and old.stops != new.stops)]
        return new, changes

    def _update_constraints(self, args: dict) -> dict:
        st = self.state
        old = st.constraints
        new, changes = self._propose_constraints(args, old)
        if not changes:
            return {"ok": True, "changes": [], "note": "nothing changed; all constraints are as before"}

        geometry_changed = new.geometry_key() != old.geometry_key()
        if changes and changes[0]["field"] == "scene":
            st.scene_id = changes[0]["to"]
        st.constraints = new
        st.changes.extend(changes)
        for c in changes:
            self.log("constraint_change", **c)
        out: dict[str, Any] = {"ok": True, "changes": changes, "preference": new.preference}
        if geometry_changed:
            st.feasibility = None
            st.stalled_attempts, st.too_long_m = 0, None
            kept, dropped = st.revalidate_pool("is invalid under the new constraints")
            for d in dropped:
                self.log("validation", candidate=d["id"], valid=False, failed_checks=d["failed_checks"], source="re-validation after constraint change")
            out["earlier_routes_revalidated"] = {"still_valid": kept, "now_invalid": dropped}
        out["constraints"] = self.state.summary()["constraints"]
        return out

    def _check_feasibility(self, args: dict) -> dict:
        report = analyze(self.state.constraints)
        self.state.feasibility = report
        self.state.feasibility_key = self.state.constraints.geometry_key()
        self.log("feasibility", **report.to_json())
        return {"ok": True, **report.to_json()}

    def _generate_routes(self, args: dict) -> dict:
        st = self.state
        strategy = args.get("strategy")
        if strategy not in STRATEGIES:
            raise ToolInputError(f"strategy must be one of {', '.join(STRATEGIES)}")
        num_routes = args.get("num_routes", 3)
        if isinstance(num_routes, float) and num_routes.is_integer():
            num_routes = int(num_routes)
        if isinstance(num_routes, bool) or not isinstance(num_routes, int) or not 1 <= num_routes <= 5:
            raise ToolInputError("num_routes must be an integer from 1 to 5")
        try:
            extra = number(args.get("extra_margin", 0.0), "extra_margin")
        except MalformedInputError as exc:
            raise ToolInputError(str(exc)) from None
        if not 0 <= extra <= 5:
            raise ToolInputError("extra_margin must be between 0 and 5 metres")
        exact = args.get("exact_clearance", False)
        if not isinstance(exact, bool):
            raise ToolInputError("exact_clearance must be true or false")
        if exact and extra > 0:
            raise ToolInputError("exact_clearance and extra_margin exclude each other")
        if st.attempts >= st.max_attempts:
            return {
                "ok": False,
                "budget_exhausted": True,
                "error": f"the planning budget is exhausted ({st.attempts}/{st.max_attempts} attempts)",
                "attempts_remaining": 0,
            }

        # steer new alternatives away from corridors this request already covers; routes carried over
        # from an earlier request were planned for other constraints or another preference, so they
        # are ranked with the rest but do not push the search away from their corridors
        avoid = [r.waypoints for r in st.selection()[0] if r.attempt is not None]
        t0 = time.perf_counter()
        candidates = generate(
            strategy, st.constraints, num_routes=num_routes, extra_margin=extra, avoid=avoid,
            margin=self.settings.planning_margin_m, exact_clearance=exact,
        )
        elapsed = time.perf_counter() - t0
        # Commit a batch only after every candidate has been checked.
        reports = [validate_route(c.waypoints, st.constraints) for c in candidates]
        known = len(st.selection()[0])
        st.attempts += 1
        attempt = st.attempts
        self.log("attempt", attempt=attempt, strategy=strategy, num_routes=num_routes, extra_margin=extra, exact_clearance=exact)
        st.generator_error = None

        entries = []
        for rep in reports:
            if rep.valid:
                route, dup = st.add_route(rep, strategy + (" (exact clearance)" if exact else ""), attempt, f"generated in attempt {attempt}")
                entry: dict[str, Any] = {
                    "id": route.id,
                    "valid": True,
                    "length_m": _r3(rep.length_m),
                    "min_clearance_m": _r3(rep.min_clearance_m),
                    "waypoints": len(rep.waypoints),
                    "passes": describe_route(rep.waypoints, st.constraints),
                }
                if dup is not None:
                    entry["note"] = f"duplicate of a known route; kept the better copy {route.id}, dropped {dup}"
            else:
                xid = st.add_rejected(rep, strategy + (" (exact clearance)" if exact else ""), attempt, f"generated in attempt {attempt}")
                entry = {"id": xid, "valid": False, "failed_checks": rep.failed_checks or ["structure"], "length_m": _r3(rep.length_m)}
                if rep.structural_errors:
                    entry["structural_errors"] = rep.structural_errors
            self.log(
                "validation",
                attempt=attempt,
                strategy=strategy,
                candidate=entry["id"],
                valid=rep.valid,
                failed_checks=rep.failed_checks,
                length_m=_r3(rep.length_m),
                min_clearance_m=_r3(rep.min_clearance_m),
                waypoints=[list(p) for p in rep.waypoints],
            )
            entries.append(entry)

        selection, _ = st.selection()
        st.note_attempt(reports, new_route=len(selection) > known)
        result: dict[str, Any] = {
            "ok": True,
            "attempt": attempt,
            "attempts_remaining": st.max_attempts - st.attempts,
            "strategy": strategy,
            "candidates": entries,
            "valid_routes_in_pool": len(st.pool),
            "distinct_routes": len(selection),
            "search_converged": st.converged,
            "selected_route_ids": [r.id for r in selection],
            "generator_seconds": round(elapsed, 3),
        }
        if not candidates:
            result["note"] = "the generator found no path with these settings; try another strategy or parameters"
        return result

    def _rank_routes(self, args: dict) -> dict:
        st = self.state
        selection, tier = st.selection()
        routes = []
        for i, r in enumerate(selection, 1):
            routes.append(
                {
                    "rank": i,
                    "id": r.id,
                    "length_m": _r3(r.length_m),
                    "min_clearance_m": _r3(r.min_clearance_m),
                    "duration_s": round(mission_time(r.waypoints, st.constraints), 1),
                    "over_battery": r.over_battery,
                    "waypoints": len(r.waypoints),
                    "passes": describe_route(r.waypoints, st.constraints),
                }
            )
        pairs = []
        for i in range(len(selection)):
            for j in range(i + 1, len(selection)):
                dab, dba = st.sep_cache.get(selection[i], selection[j])
                pairs.append({"routes": [selection[i].id, selection[j].id], "separation_m": [round(dab, 3), round(dba, 3)]})
        return {
            "ok": True,
            "preference": st.constraints.preference,
            "routes": routes,
            "pairwise_separation": pairs,
            "valid_routes_in_pool": len(st.pool),
            "attempts_used": st.attempts,
        }

    def _finish(self, args: dict) -> dict:
        st = self.state
        summary = args.get("summary")
        summary = summary.strip()[:2000] if isinstance(summary, str) else ""
        conflicts = self.request_conflicts()
        if conflicts:
            self._conflict_rejections += 1
            if self.request_input_error or self._conflict_rejections >= MAX_CONFLICT_REJECTIONS:
                # nothing the model can do (or it keeps failing to): stop instead of looping to the step limit;
                # the result reports the error and never a route for a request that was not applied
                st.finished = True
                st.finish_summary = summary or None
                self.log("finish_accepted_with_error", warnings=conflicts)
                return {"ok": True, "accepted": True, "warnings": conflicts,
                        "note": "the request cannot be satisfied as asked; the result will report an error"}
            self.log("finish_rejected", warnings=conflicts)
            return {"ok": True, "accepted": False, "warnings": conflicts,
                    "hint": "Apply the missing changes with update_constraints, then recheck feasibility and routes."}
        selection, _ = st.selection()
        proven = st.feasibility_current() and st.feasibility.proven_infeasible
        can_continue = len(selection) < 3 and not proven and not st.converged and st.attempts < st.max_attempts
        warnings = [] if st.finish_warned else self._consistency_warnings()
        if can_continue:
            warnings.append(
                f"Only {len(selection)} distinct valid route(s) so far and {st.max_attempts - st.attempts} planning "
                "attempts remain. Try another strategy or parameters."
            )
        if not selection and not st.feasibility_current() and not st.finish_warned:
            warnings.append("No route was found and feasibility was not checked: call check_feasibility.")
        if warnings:
            st.finish_warned = True
            self.log("finish_rejected", warnings=warnings)
            return {
                "ok": True,
                "accepted": False,
                "warnings": warnings,
                "can_continue_search": can_continue,
                "hint": "Continue searching or prove infeasibility." if can_continue
                        else "Address the warnings or confirm with finish.",
            }
        st.finished = True
        st.finish_summary = summary or None
        return {"ok": True, "accepted": True}

    def _intents(self) -> dict[str, Any]:
        initial = self.initial_constraints
        return interpret(self.state.request, initial.obstacle_ids, scene_names(self.state.scene_dir),
                         [s.id for s in initial.stops])

    def request_conflicts(self) -> list[str]:
        """Check explicit requests against the final state, even on an implicit stop."""
        initial = self.initial_constraints
        intents = self._intents()
        try:
            expected, changes = self._propose_constraints(intents, initial)
        except ToolInputError as exc:
            self.request_input_error = str(exc)
            return [f"The request cannot be applied: {exc}."]
        actual = self.state.constraints
        fields = {"start", "goal", "max_altitude", "max_distance", "clearance", "preference", "return_to_start", "speed",
                  "battery_min", "battery_reserve"}
        if "load_scene" in intents:
            if self.state.scene_id != changes[0]["to"]:
                return [f"Load the requested scene {intents['load_scene']}."]
            fields.update(("bounds_lo", "bounds_hi"))
        else:
            fields.intersection_update(intents)
        conflicts = [
            f"The request requires {key} = {getattr(expected, key)}, currently {getattr(actual, key)}."
            for key in sorted(fields) if getattr(expected, key) != getattr(actual, key)
        ]
        if intents.keys() & {"load_scene", "obstacles_from_scene", "remove_obstacle_ids", "add_obstacles"}:
            if set(expected.obstacles) != set(actual.obstacles):
                conflicts.append("Apply the requested obstacle IDs and box coordinates.")
        if intents.keys() & {"add_stops", "stops", "remove_stop_ids", "hover_s", "optimize_order"}:
            places = [[(s.over or s.at, s.hover_s) for s in c.stops] for c in (expected, actual)]
            if places[0] != places[1]:
                wanted = json.dumps([s.to_json() for s in expected.stops])
                conflicts.append(f"The stops should be {wanted} (set them with 'stops').")
        return conflicts

    def _consistency_warnings(self) -> list[str]:
        """Unrecognized wording can still be understood by a live model."""
        st = self.state
        out: list[str] = []
        requested = set(self._intents())
        implied = {
            "obstacles": {"obstacles_from_scene", "remove_obstacle_ids", "add_obstacles", "load_scene"},
            "scene": {"load_scene"},
            "stop_order": {"optimize_order"},
            "stops": {"add_stops", "stops", "remove_stop_ids", "hover_s", "load_scene", "remove_obstacle_ids", "obstacles_from_scene"},
        }
        for ch in st.changes:
            f = ch["field"]
            sources = implied.get(f, {f, "load_scene"})
            if not (requested & sources):
                out.append(f"You changed {f} but the request does not seem to ask for that; revert it unless the user did.")
        return out
