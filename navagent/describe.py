"""Plain-language description of where a route goes (used in explanations)."""
from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Sequence

from .distinct import DISTINCT_MIN_M, separation
from .geometry import Point, segment_box_distance
from .scene import Constraints, Obstacle

_SAMPLES_PER_SEGMENT = 40
_TREES = ("tree", "pine")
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
    if cons.is_mission:
        return _describe_mission(wps, cons)
    # water is below every route, and a list of single trees would tell nobody anything
    named = replace(cons, obstacles=tuple(ob for ob in cons.obstacles if ob.kind not in (*_TREES, "water")))
    trees = [ob for ob in cons.obstacles if ob.kind in _TREES]
    blocking = [
        ob for ob in cons.obstacles if ob.kind != "water"
        if segment_box_distance(cons.start, cons.goal, ob.lo, ob.hi) < cons.clearance - 1e-9
    ]
    if not blocking:
        return "straight line" if len(wps) == 2 else "detour" + _altitude_note(wps)
    travel = [cons.goal[k] - cons.start[k] for k in range(3)]
    n = math.sqrt(sum(v * v for v in travel)) or 1.0
    travel = [v / n for v in travel]
    sides: dict[str, list[str]] = {}
    for ob in blocking:
        if ob.kind in _TREES:
            continue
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
    if any(ob.kind in _TREES for ob in blocking):
        parts.append("between the trees" if any(_beside(wps, ob) for ob in trees) else "over or around the trees")
    gap = _squeeze(wps, named)
    if gap:
        parts.append(f"through the gap between {gap[0]} and {gap[1]}")
    return ", ".join(parts) + _altitude_note(wps)


def _beside(wps: Sequence[Point], ob: Obstacle, reach: float = 6.0) -> bool:
    """Does the route pass close to a tree, lower than its top?"""
    lo, hi = tuple(v - reach for v in ob.lo[:2]), tuple(v + reach for v in ob.hi[:2])
    return any(segment_box_distance(a, b, (*lo, ob.lo[2]), (*hi, ob.hi[2])) <= 0 for a, b in zip(wps[:-1], wps[1:]))


def split_legs(wps: Sequence[Point], cons: Constraints) -> list[tuple[str, Constraints, list[Point]]]:
    """(name of the destination, the leg as a problem of its own, its waypoints) for every leg."""
    marks = cons.visit_indices(wps) or [0, len(wps) - 1]
    names = [name for name, _, _ in cons.mission_points()]
    return [(name, leg, list(wps[i:j + 1])) for name, leg, i, j in zip(names[1:], cons.legs(), marks[:-1], marks[1:])]


def _over_end(ob: Obstacle, leg: Constraints) -> bool:
    return any(all(ob.lo[k] <= p[k] <= ob.hi[k] for k in (0, 1)) and p[2] >= ob.hi[2] for p in (leg.start, leg.goal))


def _describe_legs(wps: Sequence[Point], cons: Constraints) -> list[tuple[str, str]]:
    """(destination, what is worth saying about the way there, possibly nothing) for every leg."""
    visited = {s.over for s in cons.stops}
    out = []
    for name, leg, leg_wps in split_legs(wps, cons):
        # flying over an obstacle to visit it is the point of the stop, not a detour
        leg = replace(leg, obstacles=tuple(o for o in leg.obstacles if o.id not in visited or not _over_end(o, leg)))
        text = describe_route(leg_wps, leg).split(" at about")[0]
        out.append((name, re.sub(r"^(straight line|detour)(, )?", "", text)))
    return out


def _describe_mission(wps: Sequence[Point], cons: Constraints) -> str:
    told = [f"to {name}: {text}" for name, text in _describe_legs(wps, cons) if text]
    more = len(told) - 3
    if not told:
        return "nearly straight on every leg"
    return "; ".join(told[:3]) + (f"; and {more} more leg{'s' if more > 1 else ''} around obstacles" if more > 0 else "")


def describe_alternative(wps: Sequence[Point], best: Sequence[Point], cons: Constraints) -> str:
    """How a mission differs from the recommended one."""
    pairs = zip(_describe_legs(wps, cons), split_legs(wps, cons), split_legs(best, cons))
    changed = [told for told, (_, _, a), (_, _, b) in pairs if max(separation(a, b)) >= 0.5 * DISTINCT_MIN_M * cons.scale]
    if not changed:
        return _describe_mission(wps, cons)
    if len(changed) == 1:
        name, text = changed[0]
        return f"another way to {name}" + (f": {text}" if text else "")
    return f"another way to {join_names([name for name, _ in changed])}"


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
