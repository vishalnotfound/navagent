"""Plain-language description of where a route goes (used in explanations)."""
from __future__ import annotations

import math
from typing import Sequence

from .geometry import Point, segment_box_distance
from .scene import Constraints

_SAMPLES_PER_SEGMENT = 40


def _closest_point(wps: Sequence[Point], lo, hi) -> Point:
    best, best_p = math.inf, wps[0]
    for a, b in zip(wps[:-1], wps[1:]):
        for i in range(_SAMPLES_PER_SEGMENT + 1):
            t = i / _SAMPLES_PER_SEGMENT
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
            d = sum(max(lo[k] - p[k], 0.0, p[k] - hi[k]) ** 2 for k in range(3))
            if d < best:
                best, best_p = d, p
    return best_p


def describe_route(wps: Sequence[Point], cons: Constraints) -> str:
    """E.g. "passes the +y side of O1" or "passes over O1"."""
    blocking = [
        ob for ob in cons.obstacles
        if segment_box_distance(cons.start, cons.goal, ob.lo, ob.hi) < cons.clearance - 1e-9
    ]
    if not blocking:
        return "straight line" if len(wps) == 2 else "no obstacle blocks the straight line"
    travel = [cons.goal[k] - cons.start[k] for k in range(3)]
    n = math.sqrt(sum(v * v for v in travel)) or 1.0
    travel = [v / n for v in travel]
    parts = []
    for ob in blocking:
        p = _closest_point(wps, ob.lo, ob.hi)
        best_axis, best_excess, positive = None, -math.inf, True
        for k in range(3):
            if abs(travel[k]) > 0.9:  # the direction of travel does not name a side
                continue
            excess_hi, excess_lo = p[k] - ob.hi[k], ob.lo[k] - p[k]
            excess, pos = (excess_hi, True) if excess_hi >= excess_lo else (excess_lo, False)
            if excess > best_excess:
                best_axis, best_excess, positive = k, excess, pos
        if best_axis is None:
            parts.append(f"passes {ob.id}")
        elif best_axis == 2:
            parts.append(f"passes {'over' if positive else 'under'} {ob.id}")
        else:
            parts.append(f"passes the {'+' if positive else '-'}{'xyz'[best_axis]} side of {ob.id}")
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
