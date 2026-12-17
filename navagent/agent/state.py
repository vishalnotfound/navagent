"""Task state kept across tool calls (and, through the session file, across requests)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import MAX_ATTEMPTS
from ..distinct import SeparationCache
from ..feasibility import FeasibilityReport
from ..geometry import Point
from ..ranking import compare_routes, rank_routes, select_distinct
from ..scene import Constraints
from ..validation import ValidationReport, validate_route

DUPLICATE_M = 0.25  # routes closer than this in both directions are the same route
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
    max_attempts: int = MAX_ATTEMPTS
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
        return select_distinct(self.pool, self.constraints.preference, self.sep_cache)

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
        )
        for i, other in enumerate(self.pool):
            dab, dba = self.sep_cache.get(route, other)
            if max(dab, dba) < DUPLICATE_M:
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
            "scene_files_available": sorted(p.name for p in self.scene_dir.glob("*.json")),
            "preference": c.preference,
            "constraints": {
                "start": list(c.start),
                "goal": list(c.goal),
                "bounds": {"min": list(c.bounds_lo), "max": list(c.bounds_hi)},
                "max_altitude": c.max_altitude,
                "max_distance": c.max_distance,
                "clearance": c.clearance,
                "obstacles": [o.to_json() for o in c.obstacles],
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
