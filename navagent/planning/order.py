"""The best order for the stops of a mission.

This is the travelling salesman problem with a fixed start and goal, small enough
(at most 12 stops) to solve exactly. Distances are flown distances around the
obstacles, and those are slow to work out, so they are measured only when needed:
the solver first assumes straight lines, which are never too long, then measures
the legs of the order it picked and solves again. Once every leg of the winner has
been measured, no other order can be shorter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from ..geometry import Point, path_length
from ..scene import DEFAULT_PREFERENCE, DEFAULT_RESERVE, DEFAULT_SPEED, Constraints, Stop
from . import roadmap
from .problem import PlanningProblem
from .refine import refine

MARGIN_M = 0.01  # the planning margin routes normally keep
BLOCKED_M = 1e6  # added to legs without a known way, so they are used only when nothing else is left
WORTH_M = 0.1  # a smaller gain is no reason to change the order


@dataclass(frozen=True)
class BestOrder:
    stops: tuple[Stop, ...]
    saved_m: float | None  # shorter than the given order by this much; None when that is not known


def best_order(cons: Constraints) -> BestOrder:
    """The order of ``cons.stops`` that makes the flight from start to goal shortest."""
    if len(cons.stops) < 2:
        return BestOrder(cons.stops, 0.0)
    return _best_order(replace(cons, preference=DEFAULT_PREFERENCE, speed=DEFAULT_SPEED, battery_min=None,
                               battery_reserve=DEFAULT_RESERVE, return_to_start=False))


@lru_cache(maxsize=32)  # one request asks several times: to apply the order and to check that it was applied
def _best_order(cons: Constraints) -> BestOrder:
    n = len(cons.stops)
    places = [*(cons.stop_point(s) for s in cons.stops), cons.start, cons.goal]
    order, best, given = solve(places, _flown(cons, places))
    if given - best < WORTH_M:
        return BestOrder(cons.stops, 0.0)
    known = given < BLOCKED_M
    return BestOrder(tuple(cons.stops[i] for i in order[:n]), given - best if known else None)


def solve(places: Sequence[Point], flown: Callable[[int, int], float]) -> tuple[list[int], float, float]:
    """(best order, its length, length of the given order). The last two places are the start and the goal.

    ``flown(i, j)`` measures a leg and is never less than the straight line.
    """
    n = len(places) - 2
    P = np.asarray(places, dtype=float)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    measured: set[tuple[int, int]] = set()

    def measure(order: Sequence[int]) -> bool:
        """Replace the straight lines of this order by flown distances; False if all were already."""
        trip = [n, *order, n + 1]
        new = {(min(a, b), max(a, b)) for a, b in zip(trip[:-1], trip[1:])} - measured
        for i, j in new:
            D[i, j] = D[j, i] = max(D[i, j], flown(i, j))
        measured.update(new)
        return bool(new)

    def length(order: Sequence[int]) -> float:
        trip = [n, *order, n + 1]
        return float(sum(D[a, b] for a, b in zip(trip[:-1], trip[1:])))

    measure(range(n))
    while True:
        order = _shortest(D, n)
        if not measure(order):
            return order, length(order), length(range(n))


def _shortest(D: np.ndarray, n: int) -> list[int]:
    """Held-Karp: the shortest trip from place n through places 0..n-1 to place n+1."""
    bits = 1 << np.arange(n)
    best = np.full((1 << n, n), math.inf)  # best[visited, last]
    best[bits, np.arange(n)] = D[n, :n]
    came = np.zeros((1 << n, n), dtype=np.int8)
    step = D[:n, :n]
    for visited in range(1, (1 << n) - 1):
        ways = best[visited][:, None] + step
        last, free = ways.argmin(axis=0), np.nonzero(~visited & bits)[0]
        best[visited | bits[free], free] = ways[last[free], free]
        came[visited | bits[free], free] = last[free]
    visited, at = (1 << n) - 1, int((best[-1] + D[:n, n + 1]).argmin())
    order = [at]
    while len(order) < n:
        visited, at = visited ^ (1 << at), int(came[visited, at])
        order.append(at)
    return order[::-1]


def _flown(cons: Constraints, places: Sequence[Point]) -> Callable[[int, int], float]:
    """Measures legs on one visibility graph that holds every place."""
    prob = PlanningProblem.from_constraints(cons, MARGIN_M)
    room = min((prob.clearance_at(p) for p in places), default=math.inf)
    prob = replace(prob, clearance=max(cons.clearance, min(prob.clearance, room - 1e-9)))
    graph: list = []

    def flown(i: int, j: int) -> float:
        straight = math.dist(places[i], places[j])
        if straight == 0 or prob.segment_ok(places[i], places[j]):
            return straight
        if not graph:
            nodes = np.vstack([np.asarray(places, dtype=float), roadmap.build_nodes(prob)])
            graph.extend([nodes, *roadmap.valid_edges(nodes, prob)])
        nodes, *edges = graph
        path = roadmap.shortest_path(len(nodes), *edges, i, j)
        if path is None:
            return straight + BLOCKED_M
        return path_length(refine([tuple(float(v) for v in nodes[k]) for k in path], prob.segment_ok, prob.clamp))

    return flown
