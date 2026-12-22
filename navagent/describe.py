"""Plain-language description of where a route goes (used in explanations)."""
from __future__ import annotations

import math
from typing import Sequence

from .geometry import Point, segment_box_distance
from .scene import Constraints

_SAMPLES_PER_SEGMENT = 40
_SIDES = {(0, True): "east of", (0, False): "west of", (1, True): "north of", (1, False): "south of",
          (2, True): "over", (2, False): "under"}


def join_names(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _passing_point(wps: Sequence[Point], lo, hi, travel) -> Point:
    """The route's closest point to a box while it is alongside it, seen in the direction of travel."""
    near = sum(min(travel[k] * lo[k], travel[k] * hi[k]) for k in range(3))
    far = sum(max(travel[k] * lo[k], travel[k] * hi[k]) for k in range(3))
    best, best_p = (True, math.inf), wps[0]
    for a, b in zip(wps[:-1], wps[1:]):
        for i in range(_SAMPLES_PER_SEGMENT + 1):
            t = i / _SAMPLES_PER_SEGMENT
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
            alongside = near <= sum(travel[k] * p[k] for k in range(3)) <= far
            d = (not alongside, sum(max(lo[k] - p[k], 0.0, p[k] - hi[k]) ** 2 for k in range(3)))
            if d < best:
                best, best_p = d, p
    return best_p


def describe_route(wps: Sequence[Point], cons: Constraints) -> str:
    """E.g. "north of Tower and Flats at about 2.0 m altitude" (+y is north, +x is east)."""
    blocking = [
        ob for ob in cons.obstacles
        if segment_box_distance(cons.start, cons.goal, ob.lo, ob.hi) < cons.clearance - 1e-9
    ]
    if not blocking:
        return "straight line" if len(wps) == 2 else "detour" + _altitude_note(wps)
    travel = [cons.goal[k] - cons.start[k] for k in range(3)]
    n = math.sqrt(sum(v * v for v in travel)) or 1.0
    travel = [v / n for v in travel]
    sides: dict[str, list[str]] = {}
    for ob in blocking:
        p = _passing_point(wps, ob.lo, ob.hi, travel)
        best_axis, best_excess, positive = None, 0.0, True
        for k in range(3):
            if abs(travel[k]) > 0.9:  # the direction of travel does not name a side
                continue
            excess_hi, excess_lo = p[k] - ob.hi[k], ob.lo[k] - p[k]
            excess, pos = (excess_hi, True) if excess_hi >= excess_lo else (excess_lo, False)
            if excess > best_excess:
                best_axis, best_excess, positive = k, excess, pos
        sides.setdefault("past" if best_axis is None else _SIDES[best_axis, positive], []).append(ob.id)
    parts = [f"{side} {join_names(names)}" for side, names in sides.items()]
    gap = _squeeze(wps, cons)
    if gap:
        parts.append(f"through the gap between {gap[0]} and {gap[1]}")
    return ", ".join(parts) + _altitude_note(wps)


def _squeeze(wps: Sequence[Point], cons: Constraints, slack: float = 0.05) -> tuple[str, str] | None:
    """Two obstacles both within clearance + slack of the same point of the route."""
    if len(cons.obstacles) < 2:
        return None
    limit = cons.clearance + slack
    for a, b in zip(wps[:-1], wps[1:]):
        for i in range(_SAMPLES_PER_SEGMENT + 1):
            t = i / _SAMPLES_PER_SEGMENT
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
            close = [
                ob.id for ob in cons.obstacles
                if math.sqrt(sum(max(ob.lo[k] - p[k], 0.0, p[k] - ob.hi[k]) ** 2 for k in range(3))) <= limit
            ]
            if len(close) >= 2:
                return close[0], close[1]
    return None


def _altitude_note(wps: Sequence[Point]) -> str:
    base = max(wps[0][2], wps[-1][2])
    low = min(wps[0][2], wps[-1][2])
    zmax = max(p[2] for p in wps)
    zmin = min(p[2] for p in wps)
    notes = []
    if zmax > base + 0.25:
        notes.append(f"climbing to {zmax:.1f} m")
    if zmin < low - 0.25:
        notes.append(f"descending to {zmin:.1f} m")
    if not notes:
        return f" at about {base:.1f} m altitude"
    return ", " + " and ".join(notes)
