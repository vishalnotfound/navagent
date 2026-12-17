"""The planner's view of a request: allowed region, obstacles, clearance to keep."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..geometry import Point, box_box_distance, point_box_distance, segment_box_distance
from ..scene import Constraints, Obstacle


@dataclass(frozen=True)
class PlanningProblem:
    start: Point
    goal: Point
    lo: Point  # allowed region = bounds clipped by the altitude cap
    hi: Point
    obstacles: tuple[Obstacle, ...]
    clearance: float  # clearance the planner keeps (required + safety margin)
    required_clearance: float

    @classmethod
    def from_constraints(cls, cons: Constraints, margin: float = 0.0) -> "PlanningProblem":
        hi = (cons.bounds_hi[0], cons.bounds_hi[1], min(cons.bounds_hi[2], cons.max_altitude))
        target = cons.clearance + max(margin, 0.0)
        # never ask for more clearance than the start and goal themselves have,
        # otherwise no segment touching them could pass
        cap = min(
            [point_box_distance(cons.start, o.lo, o.hi) for o in cons.obstacles]
            + [point_box_distance(cons.goal, o.lo, o.hi) for o in cons.obstacles]
            + [math.inf]
        )
        effective = max(cons.clearance, min(target, cap - 1e-9))
        return cls(cons.start, cons.goal, cons.bounds_lo, hi, cons.obstacles, effective, cons.clearance)

    @property
    def empty(self) -> bool:
        return any(self.hi[k] < self.lo[k] for k in range(3))

    def clearance_at(self, p: Point) -> float:
        return min((point_box_distance(p, o.lo, o.hi) for o in self.obstacles), default=math.inf)

    def contains(self, p: Point, tol: float = 1e-9) -> bool:
        return all(self.lo[k] - tol <= p[k] <= self.hi[k] + tol for k in range(3))

    def clamp(self, p) -> Point:
        return tuple(min(max(float(p[k]), self.lo[k]), self.hi[k]) for k in range(3))  # type: ignore[return-value]

    def point_ok(self, p: Point, clearance: float | None = None) -> bool:
        c = self.clearance if clearance is None else clearance
        return self.contains(p) and self.clearance_at(p) >= c - 1e-12

    def segment_ok(self, a: Point, b: Point, clearance: float | None = None) -> bool:
        c = self.clearance if clearance is None else clearance
        if not (self.contains(a) and self.contains(b)):
            return False
        blo = (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))
        bhi = (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))
        for ob in self.obstacles:
            if box_box_distance(blo, bhi, ob.lo, ob.hi) >= c:
                continue
            if segment_box_distance(a, b, ob.lo, ob.hi) < c - 1e-12:
                return False
        return True

    def route_clearance(self, wps) -> float:
        best = math.inf
        for a, b in zip(wps[:-1], wps[1:]):
            for ob in self.obstacles:
                best = min(best, segment_box_distance(a, b, ob.lo, ob.hi))
        return best

    def key(self) -> tuple:
        return (self.lo, self.hi, self.obstacles)
