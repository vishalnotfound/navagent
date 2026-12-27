"""Route generators, distinctness, ranking and infeasibility proofs."""
from __future__ import annotations

from dataclasses import dataclass, replace

import pytest

from conftest import ONE_BLOCK, NARROW_GAP, SEALED_WALL, literal_distinct
from navagent.distinct import SeparationCache, is_distinct, separation
from navagent.feasibility import analyze
from navagent.planning import STRATEGIES, generate
from navagent.ranking import rank_routes, select_distinct
from navagent.scene import Obstacle, load_scene
from navagent.validation import validate_route

A = load_scene(ONE_BLOCK).constraints
B = load_scene(NARROW_GAP).constraints
C = load_scene(SEALED_WALL).constraints


@pytest.mark.parametrize("strategy", [s for s in STRATEGIES if s != "direct"])
@pytest.mark.parametrize("cons", [A, B], ids=["one-block", "narrow-gap"])
def test_every_strategy_returns_valid_distinct_routes(strategy, cons):
    cands = generate(strategy, cons, num_routes=3)
    assert len(cands) >= 2
    for c in cands:
        assert validate_route(c.waypoints, cons).valid
    assert literal_distinct(cands[0].waypoints, cands[1].waypoints)


def test_direct_strategy_is_a_single_straight_line():
    (cand,) = generate("direct", A)
    assert cand.waypoints == [A.start, A.goal]


def test_visibility_graph_is_near_optimal_and_finds_the_three_sides():
    cands = generate("visibility_graph", A, num_routes=3)
    lengths = sorted(validate_route(c.waypoints, A).length_m for c in cands)
    assert lengths[0] < 9.95  # the polyline optimum with a 0.51 m clearance is about 9.92 m
    zs = [max(p[2] for p in c.waypoints) for c in cands]
    assert any(z > 5.0 for z in zs)  # one route passes over O1


def test_max_clearance_reaches_the_theoretical_bound():
    # start and goal are 3 m from O1, so no route can keep more than 3 m
    for cons in (A, B):
        best = max(validate_route(c.waypoints, cons).min_clearance_m for c in generate("max_clearance", cons))
        assert best == pytest.approx(3.0, abs=0.01)


def test_altitude_cap_is_respected_by_the_planner():
    for c in generate("visibility_graph", B, num_routes=3):
        assert max(p[2] for p in c.waypoints) <= 4.0


def test_generator_rejects_unknown_strategy():
    from navagent.errors import ToolInputError

    with pytest.raises(ToolInputError):
        generate("teleport", A)


# ------------------------------------------------------------- distinctness


def test_distinctness_rule():
    r1 = [(1, 5, 2), (3.4, 7.6, 2), (6.6, 7.6, 2), (9, 5, 2)]
    r2 = [(1, 5, 2), (3.4, 2.2, 2), (6.6, 2.2, 2), (9, 5, 2)]
    wiggle = [(1, 5, 2), (3.4, 8.1, 2), (6.6, 8.1, 2), (9, 5, 2)]
    assert is_distinct(r1, r2)
    assert not is_distinct(r1, wiggle)
    assert not is_distinct(r1, r1)
    dab, dba = separation(r1, r2)
    assert dab > 4 and dba > 4  # directed separations differ in general, both are well above 1.5 m


@dataclass
class _R:
    id: str
    waypoints: list
    length_m: float
    min_clearance_m: float


def test_ranking_tie_breaks():
    far = [(1, 5, 2), (5, 9, 2), (9, 5, 2)]
    a = _R("a", [(1, 5, 2), (5, 1, 2), (9, 5, 2)], 10.0004, 0.6)
    b = _R("b", far, 10.0, 0.5)  # within 0.001 m of a: clearance decides
    c = _R("c", [(1, 5, 2), (3, 9, 2), (7, 9, 2), (9, 5, 2)], 10.0, 0.6)  # ties a, more waypoints
    assert [r.id for r in rank_routes([b, c, a], "shortest")] == ["a", "c", "b"]
    assert [r.id for r in rank_routes([a, b], "clearance")][0] == "a"
    d = _R("d", [(1, 5, 2), (5, 1, 2), (9, 5, 2)], 12.0, 0.6)
    assert [r.id for r in rank_routes([d, a], "clearance")] == ["a", "d"]  # same clearance: shorter wins


def test_selection_always_keeps_the_best_route_and_only_distinct_ones():
    best = _R("best", [(1, 5, 2), (3.8, 7.5, 2), (6.2, 7.5, 2), (9, 5, 2)], 9.9, 0.5)
    twin = _R("twin", [(1, 5, 2), (3.8, 7.7, 2), (6.2, 7.7, 2), (9, 5, 2)], 9.95, 0.7)
    other = _R("other", [(1, 5, 2), (3.8, 2.5, 2), (6.2, 2.5, 2), (9, 5, 2)], 9.96, 0.5)
    chosen, _ = select_distinct([twin, other, best], "shortest", SeparationCache())
    assert [r.id for r in chosen] == ["best", "other"]


# --------------------------------------------------------------- feasibility


def test_sealed_wall_is_proven():
    rep = analyze(C)
    assert rep.proven_infeasible and rep.code == "WALL_SEPARATES_START_GOAL"


def test_open_scenes_are_not_declared_infeasible():
    assert not analyze(A).proven_infeasible
    assert not analyze(B).proven_infeasible


def test_wall_made_of_two_boxes_is_proven_by_the_grid():
    cons = replace(A, obstacles=(Obstacle("W1", (4, 0, 0), (6, 5, 10)), Obstacle("W2", (4, 5, 0), (6, 10, 10))))
    rep = analyze(cons)
    assert rep.proven_infeasible and rep.code == "WALL_SEPARATES_START_GOAL"
    assert "W1" in rep.reason and "W2" in rep.reason


def test_gap_narrower_than_the_clearance_is_proven():
    # a 0.4 m gap next to the bounds is closed by the 0.5 m clearance; a 1.1 m gap is not
    closed = replace(A, obstacles=(Obstacle("W", (4, 0, 0), (6, 9.6, 10)),))
    open_ = replace(A, obstacles=(Obstacle("W", (4, 0, 0), (6, 8.9, 10)),))
    assert analyze(closed).proven_infeasible
    assert not analyze(open_).proven_infeasible


def test_distance_limit_proof():
    rep = analyze(replace(A, max_distance=7.5))
    assert rep.proven_infeasible and rep.code == "DISTANCE_LIMIT"


def test_start_or_goal_violations_are_proven():
    assert analyze(replace(A, goal=(9, 5, 9.5))).code == "START_OR_GOAL_INVALID"  # above the altitude cap
    assert analyze(replace(A, start=(3.7, 5, 2))).code == "START_OR_GOAL_INVALID"  # within 0.5 m of O1
    assert analyze(replace(A, start=(-1, 5, 2))).code == "START_OR_GOAL_INVALID"  # outside the bounds


def test_zero_clearance_wall_is_not_proven():
    # touching is allowed with clearance 0, so a box spanning the bounds exactly does not block
    assert not analyze(replace(C, clearance=0.0)).proven_infeasible


# ------------------------------------------------------- knife-edge passages


def test_tight_passage_between_o1_and_o2_is_reported():
    (passage,) = analyze(B).tight_passages
    assert passage["between"] == ["O1", "O2"]
    assert passage["gap_m"] == pytest.approx(1.0) and passage["spare_m"] == pytest.approx(0.0)
    assert analyze(A).tight_passages == []


def test_exact_clearance_threads_the_gap_that_is_exactly_twice_the_clearance():
    cands = generate("visibility_graph", B, num_routes=3, exact_clearance=True)
    reports = [validate_route(c.waypoints, B) for c in cands]
    assert all(r.valid for r in reports)
    # the only way between O1 (y >= 3) and O2 (y <= 2) is the plane y = 2.5, exactly 0.5 m from both
    gap = [r for r in reports if any(abs(p[1] - 2.5) < 1e-9 for p in r.waypoints)]
    assert gap, "no route through the 1 m gap between O1 and O2"
    assert min(r.length_m for r in gap) < 9.91
    assert all(r.min_clearance_m == pytest.approx(0.5, abs=1e-9) for r in gap)


def test_default_planners_keep_the_safety_margin_and_cannot_use_the_gap():
    # 0.01 m margin, minus at most a few micrometres lost to rounding waypoints to 4 decimals
    for strategy in ("visibility_graph", "grid_astar"):
        for c in generate(strategy, B, num_routes=3):
            rep = validate_route(c.waypoints, B)
            assert rep.valid and rep.min_clearance_m >= 0.505


def test_ranking_uses_unrounded_primary_and_exact_secondary():
    a = _R("a", [(0, 0, 0)], 10.0001, 0.5001)
    b = _R("b", [(1, 0, 0)], 10.0014, 0.5014)
    assert rank_routes([b, a], "shortest")[0] == a
    assert rank_routes([a, b], "clearance")[0] == b
    c = _R("c", [(2, 0, 0)], 10.0002, 0.5002)
    assert rank_routes([a, c], "shortest")[0] == c
    assert rank_routes([c, a], "clearance")[0] == a


def test_float_noise_in_the_secondary_metric_does_not_decide_the_order():
    low = _R("low", [(1, 5, 2), (3.8, 2.5, 2), (9, 5, 2)], 9.922, 0.511)
    high = _R("high", [(1, 5, 2), (3.8, 7.5, 2), (9, 5, 2)], 9.922, 0.511 + 1e-13)  # noise favours "high"
    # equal up to rounding noise: same waypoint count, so lexicographic order decides
    assert [r.id for r in rank_routes([high, low], "shortest")] == ["low", "high"]
    assert [r.id for r in rank_routes([low, high], "shortest")] == ["low", "high"]
