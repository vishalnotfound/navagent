"""The route validator: the single source of truth for "valid".

Every point of every segment is checked, not only the waypoints:

* bounds and altitude are convex constraints, so checking the segment end points
  is exact for the whole segment;
* obstacle clearance uses the exact segment-to-box distance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from .errors import MalformedInputError
from .geometry import Point, path_length, segment_box_distance
from .scene import Constraints, Obstacle, point

TOL = 1e-6
MAX_WAYPOINTS = 30  # per leg
CHECKS = ("obstacle_clearance", "bounds", "altitude", "distance")
NO_OBSTACLE_CLEARANCE = 1.0e6  # reported as min_clearance_m when a scene has no obstacles


@dataclass
class ValidationReport:
    valid: bool
    checks: dict[str, bool]
    failed_checks: list[str]
    length_m: float
    min_clearance_m: float
    nearest_obstacle: str | None = None
    structural_errors: list[str] = field(default_factory=list)
    waypoints: list[Point] = field(default_factory=list)

    def summary(self) -> dict:
        out: dict[str, Any] = {
            "valid": self.valid,
            "length_m": round(self.length_m, 3) if math.isfinite(self.length_m) else None,
            "min_clearance_m": round(self.min_clearance_m, 3) if math.isfinite(self.min_clearance_m) else None,
        }
        if self.failed_checks:
            out["failed_checks"] = self.failed_checks
        if self.structural_errors:
            out["structural_errors"] = self.structural_errors
        if self.nearest_obstacle:
            out["nearest_obstacle"] = self.nearest_obstacle
        return out


def route_clearance(waypoints: Sequence[Point], obstacles: Sequence[Obstacle]) -> tuple[float, str | None]:
    """Smallest distance from any point of the route to any obstacle box (exact)."""
    best, nearest = math.inf, None
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        for ob in obstacles:
            d = segment_box_distance(a, b, ob.lo, ob.hi)
            if d < best:
                best, nearest = d, ob.id
    return best, nearest


def _penetrates(a: Point, b: Point, ob: Obstacle, tol: float) -> bool:
    """True when the segment enters the open interior of the box (relevant for clearance 0)."""
    lo = tuple(v + tol for v in ob.lo)
    hi = tuple(v - tol for v in ob.hi)
    if any(l >= h for l, h in zip(lo, hi)):
        return False
    return segment_box_distance(a, b, lo, hi) == 0.0


def validate_route(waypoints: Any, cons: Constraints, tol: float = TOL) -> ValidationReport:
    errors: list[str] = []
    pts: list[Point] = []
    if not isinstance(waypoints, (list, tuple)):
        errors.append("waypoints must be a list of [x, y, z] points")
    else:
        for i, p in enumerate(waypoints):
            try:
                pts.append(point(p, f"waypoint {i}"))
            except MalformedInputError as exc:
                errors.append(str(exc))
    if errors or len(pts) < 2:
        if not errors:
            errors.append("a route needs at least 2 waypoints")
        return ValidationReport(False, {c: False for c in CHECKS}, [], math.nan, math.nan, None, errors, pts)

    places = cons.mission_points()
    limit = MAX_WAYPOINTS * max(1, len(places) - 1)
    if len(pts) > limit:
        errors.append(f"{len(pts)} waypoints exceed the limit of {limit}")
    if math.dist(pts[0], cons.start) > tol:
        errors.append("the first waypoint is not the start")
    if math.dist(pts[-1], cons.end) > tol:
        errors.append(f"the last waypoint is not the {'start' if cons.return_to_start else 'goal'}")
    elif len(places) > 2 and cons.visit_indices(pts) is None:
        errors.append(f"the route does not visit {', '.join(name for name, _, _ in places[1:-1])} in this order")

    lo, hi = cons.bounds_lo, cons.bounds_hi
    bounds_ok = all(lo[k] - tol <= p[k] <= hi[k] + tol for p in pts for k in range(3))
    altitude_ok = all(p[2] <= cons.max_altitude + tol for p in pts)
    length = path_length(pts)
    distance_ok = length <= cons.max_distance + tol
    clearance, nearest = route_clearance(pts, cons.obstacles)
    clearance_ok = clearance >= cons.clearance - tol
    if clearance_ok and cons.clearance <= tol:
        clearance_ok = not any(
            _penetrates(a, b, ob, tol) for a, b in zip(pts[:-1], pts[1:]) for ob in cons.obstacles
        )

    checks = {
        "obstacle_clearance": clearance_ok,
        "bounds": bounds_ok,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }
    failed = [c for c in CHECKS if not checks[c]]
    reported_clearance = clearance if math.isfinite(clearance) else NO_OBSTACLE_CLEARANCE
    return ValidationReport(
        valid=not failed and not errors,
        checks=checks,
        failed_checks=failed,
        length_m=length,
        min_clearance_m=reported_clearance,
        nearest_obstacle=nearest,
        structural_errors=errors,
        waypoints=pts,
    )
