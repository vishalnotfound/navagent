"""Task state kept across tool calls (and, through the session file, across requests)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..distinct import SeparationCache
from ..feasibility import FeasibilityReport
from ..flight import mission_time, usable_seconds
from ..geometry import Point
from ..ranking import compare_routes, rank_routes, select_distinct
from ..scene import Constraints, scene_names
from ..validation import ValidationReport, validate_route

DUPLICATE_M = 0.25  # routes closer than this in both directions are the same route (times the scene scale)
CONVERGED_AFTER = 4  # attempts in a row without a new distinct route: more searching is unlikely to help
LIMITED_AFTER = 2  # the same, when the distance limit is the only thing in the way
MAX_POOL = 40
MAX_REJECTED_KEPT = 50


@dataclass
class PoolRoute:
    """A route that passed validation under the current constraints."""

    id: str
    waypoints: list[Point]
    length_m: float
    min_clearance_m: float
    strategy: str
    attempt: int | None
    origin: str
    request_index: int | None = None  # the earlier request that found it
    over_battery: bool = False

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "waypoints": [list(p) for p in self.waypoints],
            "length_m": self.length_m,
            "min_clearance_m": self.min_clearance_m,
            "strategy": self.strategy,
            "attempt": self.attempt,
            "origin": self.origin,
        }


@dataclass
class AgentState:
    request: str
    scene_id: str
    scene_dir: Path
    constraints: Constraints
    request_index: int = 1
    pool: list[PoolRoute] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    rejected_total: int = 0
    attempts: int = 0
    max_attempts: int = 12
    stalled_attempts: int = 0
    too_long_m: float | None = None  # shortest route found that only breaks the distance limit
    feasibility: FeasibilityReport | None = None
    feasibility_key: str | None = None
    changes: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    route_counter: int = 0
    generator_error: str | None = None
    tool_failures: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    finished: bool = False
    finish_summary: str | None = None
    finish_warned: bool = False
    steps: int = 0
    stop_reason: str | None = None
    llm_notes: list[str] = field(default_factory=list)
    sep_cache: SeparationCache = field(default_factory=SeparationCache)

    # ----------------------------------------------------------------- routes

    def next_id(self) -> str:
        self.route_counter += 1
        return f"C{self.route_counter}"

    def selection(self) -> tuple[list[PoolRoute], int | None]:
        for r in self.pool:
            r.over_battery = self.over_battery(r.waypoints)
        return select_distinct(self.pool, self.constraints.preference, self.sep_cache, scale=self.constraints.scale)

    def over_battery(self, wps: list[Point]) -> bool:
        usable = usable_seconds(self.constraints)
        return usable is not None and mission_time(wps, self.constraints) > usable

    @property
    def converged(self) -> bool:
        """Several attempts in a row changed nothing, and it is known why: the corridors are used up,
        or every further route is longer than the distance limit."""
        if self.too_long_m is not None:
            return self.stalled_attempts >= LIMITED_AFTER
        return bool(self.pool) and self.stalled_attempts >= CONVERGED_AFTER

    def note_attempt(self, reports: list[ValidationReport], new_route: bool) -> None:
        """Keep track of whether further attempts can still help."""
        long = [r.length_m for r in reports if r.failed_checks == ["distance"] and not r.structural_errors]
        better = bool(long) and (self.too_long_m is None or min(long) < self.too_long_m * 0.995)
        if long:
            self.too_long_m = min(long + ([self.too_long_m] if self.too_long_m is not None else []))
        # with routes in hand, a longer rejected route is not progress
        self.stalled_attempts = 0 if new_route or (better and not self.pool) else self.stalled_attempts + 1

    def feasibility_current(self) -> bool:
        return self.feasibility is not None and self.feasibility_key == self.constraints.geometry_key()

    def add_route(
        self, report: ValidationReport, strategy: str, attempt: int | None, origin: str
    ) -> tuple[PoolRoute, str | None]:
        """Add a validated route; returns (route kept, id of the duplicate it replaced or matched)."""
        route = PoolRoute(
            id=self.next_id(),
            waypoints=list(report.waypoints),
            length_m=report.length_m,
            min_clearance_m=report.min_clearance_m,
            strategy=strategy,
            attempt=attempt,
            origin=origin,
            over_battery=self.over_battery(report.waypoints),
        )
        for i, other in enumerate(self.pool):
            dab, dba = self.sep_cache.get(route, other)
            if max(dab, dba) < DUPLICATE_M * self.constraints.scale:
                if compare_routes(route, other, self.constraints.preference) < 0:  # strictly better
                    self.pool[i] = route
                    self.sep_cache.forget(other.id)
                    return route, other.id
                self.sep_cache.forget(route.id)
                return other, route.id
        self.pool.append(route)
        if len(self.pool) > MAX_POOL:
            keep = rank_routes(self.pool, self.constraints.preference)[:MAX_POOL]
            for r in self.pool:
                if r not in keep:
                    self.sep_cache.forget(r.id)
            self.pool = keep
        return route, None

    def add_rejected(self, report: ValidationReport, strategy: str, attempt: int | None, origin: str) -> str:
        self.rejected_total += 1
        rid = f"X{self.rejected_total}"
        if len(self.rejected) < MAX_REJECTED_KEPT:
            self.rejected.append(
                {
                    "id": rid,
                    "waypoints": [list(p) for p in report.waypoints],
                    "failed_checks": list(report.failed_checks),
                    "structural_errors": list(report.structural_errors),
                    "strategy": strategy,
                    "attempt": attempt,
                    "origin": origin,
                    "length_m": report.length_m,
                    "min_clearance_m": report.min_clearance_m,
                }
            )
        return rid

    def revalidate_pool(self, origin_note: str) -> tuple[list[str], list[dict]]:
        """Re-check every pool route under the current constraints (no planning attempt)."""
        kept: list[PoolRoute] = []
        dropped: list[dict] = []
        for r in self.pool:
            rep = validate_route(r.waypoints, self.constraints)
            if rep.valid:
                r.length_m, r.min_clearance_m = rep.length_m, rep.min_clearance_m
                kept.append(r)
            else:
                xid = self.add_rejected(rep, r.strategy, None, f"{r.id} ({r.origin}) {origin_note}")
                dropped.append({"id": r.id, "rejected_as": xid, "failed_checks": rep.failed_checks})
                self.sep_cache.forget(r.id)
        self.pool = kept
        return [r.id for r in kept], dropped

    # ---------------------------------------------------------------- summary

    def summary(self) -> dict[str, Any]:
        c = self.constraints
        sel, _ = self.selection()
        return {
            "scene_id": self.scene_id,
            "scenes_available": scene_names(self.scene_dir),
            "preference": c.preference,
            "constraints": {
                "start": list(c.start),
                "goal": list(c.goal),
                "bounds": {"min": list(c.bounds_lo), "max": list(c.bounds_hi)},
                "max_altitude": c.max_altitude,
                "max_distance": c.max_distance,
                "clearance": c.clearance,
                "obstacles": [o.to_json() for o in c.obstacles],
                "stops": [s.to_json() for s in c.stops],
                "return_to_start": c.return_to_start,
                "speed": c.speed,
                "battery_min": c.battery_min,
                "battery_reserve": c.battery_reserve,
            },
            "validated_routes": [
                {"id": r.id, "length_m": round(r.length_m, 3), "min_clearance_m": round(r.min_clearance_m, 3), "origin": r.origin}
                for r in self.pool
            ],
            "distinct_routes": len(sel),
            "attempts": {"used": self.attempts, "max": self.max_attempts},
            "earlier_requests": [
                {"request": h.get("request"), "status": h.get("status")} for h in self.history
            ],
        }
