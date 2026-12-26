"""Flight time and battery.

A simple model: the drone speeds up and brakes at 2 m/s2, cruises at the set speed
when a segment is long enough, climbs or descends at 3 m/s at most, slows down for
corners (to a halt for turning back) and stops where it hovers. Wind and payload are not modelled;
the battery reserve is there for those. ``web/app.js`` uses the same formulas to
play a route back.
"""
from __future__ import annotations

import math
from typing import Sequence

from .geometry import Point
from .scene import Constraints

ACCELERATION = 2.0  # m/s2
VERTICAL_SPEED = 3.0  # m/s


def _corner(a: Point, p: Point, b: Point) -> float:
    """Share of the speed that is kept through a corner: 1 straight on, 0 for turning back."""
    u, v = [p[k] - a[k] for k in range(3)], [b[k] - p[k] for k in range(3)]
    lu, lv = math.hypot(*u), math.hypot(*v)
    if lu < 1e-9 or lv < 1e-9:
        return 1.0
    cos = sum(x * y for x, y in zip(u, v)) / (lu * lv)
    return 1 - math.sqrt(min(1.0, max(0.0, (1 - cos) / 2)))


def flight_time(wps: Sequence[Point], speed: float, hovers: dict[int, float] | None = None) -> float:
    """Seconds from take-off to the last waypoint. ``hovers``: waypoint index -> seconds."""
    hovers = hovers or {}
    lengths = [math.dist(a, b) for a, b in zip(wps[:-1], wps[1:])]
    top = [min(speed, VERTICAL_SPEED * l / dz) if (dz := abs(b[2] - a[2])) > 1e-9 else speed
           for l, a, b in zip(lengths, wps[:-1], wps[1:])]
    # the speed at every waypoint: first what the corner allows, then what can be reached and braked from
    at = [0.0] * len(wps)
    for i in range(1, len(wps) - 1):
        at[i] = 0.0 if hovers.get(i) else min(top[i - 1], top[i]) * _corner(wps[i - 1], wps[i], wps[i + 1])
    for i, l in enumerate(lengths):
        at[i + 1] = min(at[i + 1], math.sqrt(at[i] ** 2 + 2 * ACCELERATION * l))
    for i in range(len(lengths) - 1, -1, -1):
        at[i] = min(at[i], math.sqrt(at[i + 1] ** 2 + 2 * ACCELERATION * lengths[i]))
    total = sum(hovers.values())
    for l, limit, u, v in zip(lengths, top, at[:-1], at[1:]):
        if l < 1e-9:
            continue
        peak = min(limit, math.sqrt((u * u + v * v) / 2 + ACCELERATION * l))
        ramps = (2 * peak * peak - u * u - v * v) / (2 * ACCELERATION)
        total += (2 * peak - u - v) / ACCELERATION + max(0.0, l - ramps) / peak
    return total


def mission_time(wps: Sequence[Point], cons: Constraints) -> float:
    hovers = {}
    marks = cons.visit_indices(wps) or []
    for (_, _, hover), index in zip(cons.mission_points(), marks):
        if hover:
            hovers[index] = hovers.get(index, 0.0) + hover
    return flight_time(wps, cons.speed, hovers)


def usable_seconds(cons: Constraints) -> float | None:
    """Flying time the battery allows after the reserve, or None when no battery is set."""
    return None if cons.battery_min is None else cons.battery_min * 60 * (1 - cons.battery_reserve / 100)


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s} s" if s < 60 else f"{s // 60} min" + (f" {s % 60} s" if s % 60 else "")
