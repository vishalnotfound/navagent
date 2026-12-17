"""Route distinctness (brief, section 4).

"Two routes are distinct if some point of one is at least 1.5 m away from every
point of the other (checked in both directions, on points sampled every 0.02 m)."

``directed_separation(a, b)`` samples ``a`` every 0.02 m and measures the exact
distance of each sample to the continuous polyline ``b`` (stricter than measuring
against samples of ``b``). The literal rule holds when either direction reaches
1.5 m. The agent prefers routes that clear the bar in *both* directions and with
margin ("aim clearly above 1.5 m"), and only falls back to the literal rule.
"""
from __future__ import annotations

from typing import Sequence

from .geometry import Point, points_to_polyline_distance_np, sample_polyline

SAMPLE_STEP_M = 0.02
DISTINCT_MIN_M = 1.5
DISTINCT_MARGIN_M = 0.05
DISTINCT_TARGET_M = 2.0  # what the planners aim for at least
# alternatives first look for a clearly different corridor, then accept a closer one
GENERATION_RADII_M: tuple[float, ...] = (3.0, DISTINCT_TARGET_M)

# (mode, threshold) tiers tried in order when picking the three routes to report
SELECTION_TIERS: tuple[tuple[str, float], ...] = (
    ("both", DISTINCT_TARGET_M),
    ("both", DISTINCT_MIN_M + DISTINCT_MARGIN_M),
    ("either", DISTINCT_MIN_M + DISTINCT_MARGIN_M),
)


def directed_separation(a: Sequence[Point], b: Sequence[Point], step: float = SAMPLE_STEP_M) -> float:
    """Largest distance from a point of route ``a`` to route ``b``."""
    samples = sample_polyline(a, step)
    return float(points_to_polyline_distance_np(samples, b).max())


def separation(a: Sequence[Point], b: Sequence[Point]) -> tuple[float, float]:
    return directed_separation(a, b), directed_separation(b, a)


def is_distinct(a: Sequence[Point], b: Sequence[Point], threshold: float = DISTINCT_MIN_M) -> bool:
    """The brief's literal rule."""
    return max(separation(a, b)) >= threshold - 1e-9


def strongly_distinct(a: Sequence[Point], b: Sequence[Point], threshold: float = DISTINCT_TARGET_M) -> bool:
    """Distinct in both directions."""
    return min(separation(a, b)) >= threshold - 1e-9


class SeparationCache:
    """Memoises pairwise separations of pool routes (keyed by route id)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], tuple[float, float]] = {}

    def get(self, ra, rb) -> tuple[float, float]:
        key = (ra.id, rb.id)
        if key not in self._cache:
            dab, dba = separation(ra.waypoints, rb.waypoints)
            self._cache[key] = (dab, dba)
            self._cache[(rb.id, ra.id)] = (dba, dab)
        return self._cache[key]

    def distinct(self, ra, rb, mode: str, threshold: float) -> bool:
        dab, dba = self.get(ra, rb)
        value = min(dab, dba) if mode == "both" else max(dab, dba)
        return value >= threshold - 1e-9

    def forget(self, route_id: str) -> None:
        for key in [k for k in self._cache if route_id in k]:
            del self._cache[key]
