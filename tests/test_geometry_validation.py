"""Exact geometry and the route validator."""
from __future__ import annotations

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from conftest import ONE_BLOCK
from navagent.geometry import (
    point_box_distance,
    points_to_polyline_distance_np,
    segment_box_distance,
    segments_box_distance_np,
)
from navagent.scene import Obstacle, load_scene
from navagent.validation import validate_route

CONS_A = load_scene(ONE_BLOCK).constraints


def _sampled_segment_box(a, b, lo, hi, n=4000):
    return min(point_box_distance([a[k] + (b[k] - a[k]) * i / n for k in range(3)], lo, hi) for i in range(n + 1))


def test_point_box_distance():
    assert point_box_distance((5, 5, 2), (4, 3, 0), (6, 7, 5)) == 0.0
    assert point_box_distance((1, 5, 2), (4, 3, 0), (6, 7, 5)) == pytest.approx(3.0)
    assert point_box_distance((3, 2, 6), (4, 3, 0), (6, 7, 5)) == pytest.approx(math.sqrt(3))


def test_segment_box_distance_is_exact_against_dense_sampling():
    rng = random.Random(7)
    for _ in range(250):
        lo = [rng.uniform(-2, 2) for _ in range(3)]
        hi = [v + rng.uniform(0, 3) for v in lo]
        a = [rng.uniform(-6, 6) for _ in range(3)]
        b = [rng.uniform(-6, 6) for _ in range(3)]
        exact = segment_box_distance(a, b, lo, hi)
        sampled = _sampled_segment_box(a, b, lo, hi)
        step = math.dist(a, b) / 4000
        assert exact <= sampled + 1e-9
        assert exact >= sampled - step  # sampling can only overestimate, by at most one step


def test_vectorised_segment_distance_matches_scalar():
    rng = np.random.default_rng(3)
    A = rng.uniform(-6, 6, (500, 3))
    B = rng.uniform(-6, 6, (500, 3))
    B[:20] = A[:20]  # degenerate segments
    lo, hi = (-1.0, -0.5, 0.0), (1.5, 2.0, 1.0)
    vec = segments_box_distance_np(A, B, lo, hi)
    ref = [segment_box_distance(a, b, lo, hi) for a, b in zip(A, B)]
    assert np.allclose(vec, ref, atol=1e-9)


def test_point_to_polyline_distance():
    d = points_to_polyline_distance_np(np.array([[0.5, 1.0, 0.0], [3.0, 0.0, 0.0]]), [(0, 0, 0), (1, 0, 0)])
    assert d.tolist() == pytest.approx([1.0, 2.0])


@pytest.mark.parametrize(
    "wps, length, clearance",
    [
        ([(1, 5, 2), (3.4, 7.6, 2), (6.6, 7.6, 2), (9, 5, 2)], 10.277, 0.6),
        ([(1, 5, 2), (3.4, 2.2, 2), (6.6, 2.2, 2), (9, 5, 2)], 10.576, 0.8),
        ([(1, 5, 2), (3.2, 5, 5.8), (6.8, 5, 5.8), (9, 5, 2)], 12.382, 0.8),
    ],
)
def test_metrics_of_known_routes(wps, length, clearance):
    rep = validate_route(wps, CONS_A)
    assert rep.valid
    assert round(rep.length_m, 3) == length and round(rep.min_clearance_m, 3) == clearance


def test_straight_line_through_the_block_is_rejected():
    assert validate_route([(1, 5, 2), (9, 5, 2)], CONS_A).failed_checks == ["obstacle_clearance"]


def test_whole_segments_are_checked_not_only_waypoints():
    # both waypoints are far from O1, but the segment between them cuts its corner
    wps = [(1, 5, 2), (3.0, 8.5, 2), (7.0, 6.0, 2), (9, 5, 2)]
    for p in wps:
        assert point_box_distance(p, (4, 3, 0), (6, 7, 5)) >= 0.5
    rep = validate_route(wps, CONS_A)
    assert not rep.valid and rep.failed_checks == ["obstacle_clearance"]


@pytest.mark.parametrize(
    "wps, failed",
    [
        ([(1, 5, 2), (5, 5, 9.5), (9, 5, 2)], ["altitude"]),
        ([(1, 5, 2), (1, 11, 2), (9, 11, 2), (9, 5, 2)], ["bounds"]),
        ([(1, 5, 2), (1, 9.9, 9), (1, 0.1, 9), (1, 9.9, 9), (9, 9.9, 9), (9, 5, 2)], ["distance"]),
    ],
)
def test_each_check_can_fail(wps, failed):
    rep = validate_route(wps, CONS_A)
    assert not rep.valid and rep.failed_checks == failed


def test_touching_the_clearance_exactly_is_valid():
    cons = replace(CONS_A, obstacles=(Obstacle("O", (4, 0, 0), (6, 4.5, 10)),))
    rep = validate_route([(1, 5, 2), (9, 5, 2)], cons)  # exactly 0.5 m above the box face y = 4.5
    assert rep.valid and rep.min_clearance_m == pytest.approx(0.5)


def test_structural_errors_make_a_route_invalid():
    assert not validate_route([(1, 5, 2)], CONS_A).valid
    assert not validate_route([(2, 5, 2), (9, 5, 2)], CONS_A).valid
    assert not validate_route([(1, 5, 2), ("x", 1, 2), (9, 5, 2)], CONS_A).valid
    long_route = [(1, 5, 2)] + [(1 + i * 0.25, 9, 2) for i in range(30)] + [(9, 5, 2)]
    assert "exceed" in " ".join(validate_route(long_route, CONS_A).structural_errors)


def test_zero_clearance_still_forbids_flying_through_an_obstacle():
    cons = replace(CONS_A, clearance=0.0)
    assert not validate_route([(1, 5, 2), (9, 5, 2)], cons).valid
    assert validate_route([(1, 5, 2), (4, 7, 2), (6, 7, 2), (9, 5, 2)], cons).valid  # sliding along a face
