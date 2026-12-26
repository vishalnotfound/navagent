"""The route generator tool: one call = one planning attempt's candidates.

The generator never decides validity; the agent validates every candidate it
returns with :func:`navagent.validation.validate_route`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from ..errors import ToolInputError
from ..geometry import Point, path_length
from ..scene import Constraints
from ..validation import MAX_WAYPOINTS
from . import lattice, roadmap
from .problem import PlanningProblem
from .refine import drop_redundant

PLANNING_MARGIN_M = 0.01  # extra clearance kept while planning, so rounding never breaks validity
WAYPOINT_DECIMALS = 4

STRATEGIES: dict[str, str] = {
    "direct": "The straight segment from start to goal (one candidate). Cheap first check.",
    "visibility_graph": (
        "Shortest path over a visibility graph of the obstacle corners inflated by the clearance, tightened "
        "by local optimisation; extra routes come from penalising corridors already used. Best for 'shortest'."
    ),
    "grid_astar": (
        "A* on a 3D lattice of the free space, then shortcut and tightened. Robust fallback for cluttered "
        "scenes and narrow passages; extra routes from penalised re-runs."
    ),
    "max_clearance": (
        "Maximin path that maximises the smallest distance to any obstacle, then shortened without losing "
        "that clearance. Best for 'clearance'."
    ),
}


@dataclass
class Candidate:
    waypoints: list[Point]
    strategy: str


def generate(
    strategy: str,
    cons: Constraints,
    *,
    num_routes: int = 3,
    extra_margin: float = 0.0,
    avoid: Sequence[Sequence[Point]] = (),
    margin: float = PLANNING_MARGIN_M,
    exact_clearance: bool = False,
) -> list[Candidate]:
    """Run one generator. ``exact_clearance`` plans at exactly the required clearance
    (no safety margin), which is what a passage exactly 2 x clearance wide needs."""
    if strategy not in STRATEGIES:
        raise ToolInputError(f"unknown strategy '{strategy}'; choose one of {', '.join(STRATEGIES)}")
    if exact_clearance and extra_margin > 0:
        raise ToolInputError("exact_clearance and extra_margin exclude each other")
    if cons.is_mission:
        return _generate_mission(strategy, cons, num_routes=num_routes, extra_margin=extra_margin, margin=margin,
                                 exact_clearance=exact_clearance)
    prob = PlanningProblem.from_constraints(cons, 0.0 if exact_clearance else margin + extra_margin)
    if strategy == "direct":
        raw = [[cons.start, cons.goal]]
    elif strategy == "visibility_graph":
        layers = ((0.0,) + roadmap.LAYER_OFFSETS) if exact_clearance else roadmap.LAYER_OFFSETS
        raw = roadmap.plan(prob, num_routes, avoid, layers=layers)
    elif strategy == "grid_astar":
        raw = lattice.plan_grid(prob, num_routes, avoid)
    else:
        raw = lattice.plan_max_clearance(prob, num_routes, avoid)
    out: list[Candidate] = []
    for path in raw:
        wps = finalize(path, cons, prob)
        if all(wps != c.waypoints for c in out):
            out.append(Candidate(wps, strategy))
    return out


def _generate_mission(strategy: str, cons: Constraints, *, num_routes: int, **options) -> list[Candidate]:
    """Plan every leg on its own and join them. Alternatives change one leg at a time, cheapest
    change first, because a mission that detours on every leg is rarely what anyone wants."""
    legs = []
    for leg in cons.legs():
        found = generate(strategy, leg, num_routes=num_routes, **options)
        if not found:
            return []
        legs.append([c.waypoints for c in found])

    def join(parts: Sequence[list[Point]]) -> Candidate:
        return Candidate(parts[0][:1] + [p for part in parts for p in part[1:]], strategy)

    best = [alts[0] for alts in legs]
    changes = sorted(
        ((path_length(alt) - path_length(best[k]), k, j) for k, alts in enumerate(legs) for j, alt in enumerate(alts) if j),
    )
    out = [join(best)] if best else []
    for _, k, j in changes[: 2 * num_routes]:
        out.append(join([*best[:k], legs[k][j], *best[k + 1:]]))
    return out


def finalize(path: Sequence[Point], cons: Constraints, prob: PlanningProblem) -> list[Point]:
    """Round interior waypoints, keep them inside the allowed region, pin start and goal.

    Rounding to 4 decimals moves a point by at most 0.00005 m per axis, which the
    planning margin absorbs. A route planned at exactly the required clearance has
    no such slack, so if rounding would break it the full-precision waypoints are
    kept instead (JSON numbers round-trip exactly).
    """
    lo = cons.bounds_lo
    hi = (cons.bounds_hi[0], cons.bounds_hi[1], min(cons.bounds_hi[2], cons.max_altitude))

    def assemble(digits: int | None) -> list[Point]:
        pts: list[Point] = [cons.start]
        for p in path[1:-1]:
            q = tuple(
                min(max(round(float(p[k]), digits) if digits is not None else float(p[k]), lo[k]), max(lo[k], hi[k]))
                for k in range(3)
            )
            if math.dist(q, pts[-1]) > 1e-9:
                pts.append(q)  # type: ignore[arg-type]
        if len(pts) > 1 and math.dist(pts[-1], cons.goal) <= 1e-9:
            pts.pop()
        pts.append(cons.goal)
        if len(pts) > MAX_WAYPOINTS:
            pts = drop_redundant(pts, prob.segment_ok)
        return pts

    rounded = assemble(WAYPOINT_DECIMALS)
    if prob.clearance - prob.required_clearance >= 1e-4:
        return rounded  # the margin absorbs the rounding
    exact = PlanningProblem.from_constraints(cons, 0.0)
    if all(exact.segment_ok(a, b) for a, b in zip(rounded[:-1], rounded[1:])):
        return rounded
    return assemble(None)
