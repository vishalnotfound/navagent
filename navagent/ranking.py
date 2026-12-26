"""Ranking and selection of the reported routes.

shortest:  ascending length; clearance: descending minimum clearance.
Primary values within 0.001 m tie; then the other metric (more clearance for
shortest, shorter length for clearance), then fewer waypoints, then
lexicographic waypoint order. Routes that need more flying time than the battery
allows (``over_battery``) come after all routes that fit. Only the primary metric has a tie tolerance.
Rounding is reserved for output.
"""
from __future__ import annotations

import math
from functools import cmp_to_key
from typing import Protocol, Sequence

from .distinct import SELECTION_TIERS, SeparationCache

TIE_M = 0.001
FLOAT_NOISE = 1e-9  # mirror-image routes differ only by rounding noise; that must not decide the order


class RankableRoute(Protocol):
    id: str
    waypoints: list
    length_m: float
    min_clearance_m: float


def _metric_order(a: RankableRoute, b: RankableRoute, preference: str) -> tuple[int, int]:
    # Express both preferences as minimization, keeping the original precision.
    def metrics(r: RankableRoute) -> tuple[float, float]:
        if preference == "clearance":
            return -r.min_clearance_m, r.length_m
        return r.length_m, -r.min_clearance_m

    x, u = metrics(a)
    y, v = metrics(b)
    tied = math.isclose(x, y, rel_tol=0, abs_tol=TIE_M + 1e-12)
    same = math.isclose(u, v, rel_tol=0, abs_tol=FLOAT_NOISE)
    return (0 if tied else (x > y) - (x < y)), (0 if same else (u > v) - (u < v))


def _over(r: RankableRoute) -> bool:
    return getattr(r, "over_battery", False)


def compare_routes(a: RankableRoute, b: RankableRoute, preference: str) -> int:
    if _over(a) != _over(b):
        return 1 if _over(a) else -1
    primary, secondary = _metric_order(a, b, preference)
    if primary or secondary:
        return primary or secondary
    if len(a.waypoints) != len(b.waypoints):
        return -1 if len(a.waypoints) < len(b.waypoints) else 1
    return (a.waypoints > b.waypoints) - (a.waypoints < b.waypoints)


def rank_routes(routes: Sequence[RankableRoute], preference: str) -> list:
    return sorted(routes, key=cmp_to_key(lambda a, b: compare_routes(a, b, preference)))


def tie_note(a: RankableRoute, b: RankableRoute, preference: str) -> str | None:
    """Explains a tie-break between consecutive ranks, if one decided the order."""
    if _over(a) != _over(b):
        return f"{a.id} fits the battery and {b.id} does not"
    primary, secondary = _metric_order(a, b, preference)
    if primary:
        return None
    other = "clearance" if preference == "shortest" else "length"
    if secondary:
        return f"{a.id} and {b.id} tie on the primary metric; {other} decides"
    if len(a.waypoints) != len(b.waypoints):
        return f"{a.id} and {b.id} tie on both metrics; fewer waypoints decides"
    return f"{a.id} and {b.id} tie on both metrics and waypoint count; waypoint order decides"


def _pick(ranked: list, k: int, ok) -> list:
    """Lexicographically best (by rank) set of up to k mutually distinct routes that
    always includes the overall best route (rank 1 is the recommendation)."""
    best = [ranked[0]]

    def dfs(chosen: list, start: int) -> bool:
        nonlocal best
        if len(chosen) > len(best):
            best = list(chosen)
        if len(chosen) == k:
            return True
        for idx in range(start, len(ranked)):
            cand = ranked[idx]
            if all(ok(c, cand) for c in chosen):
                chosen.append(cand)
                if dfs(chosen, idx + 1):
                    return True
                chosen.pop()
        return False

    dfs([ranked[0]], 1)
    return best


def select_distinct(
    routes: Sequence[RankableRoute], preference: str, cache: SeparationCache, k: int = 3, scale: float = 1.0
) -> tuple[list, int | None]:
    """Return (selected routes in rank order, index of the distinctness tier used)."""
    ranked = rank_routes(routes, preference)
    if not ranked:
        return [], None
    chosen, tier_used = [ranked[0]], None
    for tier, (mode, threshold) in enumerate(SELECTION_TIERS):
        picked = _pick(ranked, k, lambda a, b: cache.distinct(a, b, mode, threshold * scale))
        if len(picked) > len(chosen) or tier_used is None:
            chosen, tier_used = picked, tier
        if len(picked) == k:
            break
    return chosen, tier_used
