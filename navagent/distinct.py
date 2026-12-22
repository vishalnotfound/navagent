"""Route distinctness: are two routes really different ways to get there?

Two routes are distinct if some point of one is far enough from every point of
the other. ``directed_separation(a, b)`` samples ``a`` finely and measures the exact
distance of each sample to the continuous polyline ``b``. Sampling can only
underestimate the separation, so a route is never called distinct by mistake.

Selection prefers routes that are separated in *both* directions and with margin,
and only then falls back to one direction. All distances are for a scene of up to
10 m and grow with :attr:`navagent.scene.Constraints.scale`.
"""
from __future__ import annotations

from typing import Sequence

from .geometry import Point, path_length, points_to_polyline_distance_np, sample_polyline

SAMPLE_STEP_M = 0.02
MAX_SAMPLES = 2000  # long routes are sampled more coarsely instead of getting slower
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
    samples = sample_polyline(a, max(step, path_length(a) / MAX_SAMPLES))
    return float(points_to_polyline_distance_np(samples, b).max())


def separation(a: Sequence[Point], b: Sequence[Point], step: float = SAMPLE_STEP_M) -> tuple[float, float]:
    return directed_separation(a, b, step), directed_separation(b, a, step)


def is_distinct(a: Sequence[Point], b: Sequence[Point], threshold: float = DISTINCT_MIN_M) -> bool:
    """Separated by ``threshold`` in at least one direction."""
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
