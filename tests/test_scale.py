"""Scenes larger and busier than a room."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from conftest import ONE_BLOCK, SHORTEST, assert_schema_valid, independent_check
from navagent.agent import plan
from navagent.config import Settings
from navagent.describe import describe_route
from navagent.distinct import DISTINCT_MIN_M, separation
from navagent.geometry import segment_box_distance
from navagent.planning import generate
from navagent.planning.problem import PlanningProblem
from navagent.planning.roadmap import build_nodes, valid_edges
from navagent.scene import Obstacle, load_scene
from navagent.server import SAMPLE_SCENES
from navagent.validation import validate_route

SAMPLES = sorted(SAMPLE_SCENES.glob("*.json"))


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
@pytest.mark.parametrize("request_text", [SHORTEST, "Find the safest route."], ids=["shortest", "safest"])
def test_sample_scenes_have_three_distinct_routes(path, request_text):
    scene = load_scene(path)
    result = plan(request_text, scene, scene_dir=SAMPLE_SCENES, settings=Settings()).result
    assert_schema_valid(result)
    assert result["status"] == "ok"
    routes = [r["waypoints"] for r in result["routes"]]
    for route in result["routes"]:
        independent_check(route, result["constraints_applied"], step=0.05)
    for i, a in enumerate(routes):
        for b in routes[i + 1:]:
            assert max(separation(a, b)) >= DISTINCT_MIN_M * scene.constraints.scale


def _crowded(n: int, seed: int = 4):
    rng = random.Random(seed)
    boxes = []
    while len(boxes) < n:
        x, y, w, d = rng.uniform(15, 170), rng.uniform(0, 185), rng.uniform(4, 12), rng.uniform(4, 12)
        boxes.append(Obstacle(f"B{len(boxes)}", (x, y, 0), (x + w, y + d, rng.uniform(8, 45))))
    base = load_scene(ONE_BLOCK).constraints
    return replace(base, bounds_hi=(200, 200, 60), start=(3, 100, 5), goal=(197, 100, 5), max_altitude=55,
                   max_distance=600, clearance=2, obstacles=tuple(boxes))


def test_every_obstacle_reaches_the_roadmap_of_a_crowded_scene():
    cons = _crowded(60)
    routes = [validate_route(c.waypoints, cons) for c in generate("visibility_graph", cons)]
    assert routes and all(r.valid for r in routes)
    assert min(r.length_m for r in routes) < 1.15 * 194  # a bounded detour, although 60 boxes are in the way


def test_culled_edges_match_the_exact_distances():
    cons = replace(_crowded(12), clearance=3)
    prob = PlanningProblem.from_constraints(cons, 0.01)
    nodes = build_nodes(prob, max_nodes=90)
    nodes = np.concatenate([nodes, nodes[2:6] + [0, 0, 7]])  # vertical, axis-parallel edges too
    I, J, _ = valid_edges(nodes, prob)
    kept = set(zip(I.tolist(), J.tolist()))
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            near = min(segment_box_distance(nodes[i], nodes[j], o.lo, o.hi) for o in cons.obstacles)
            assert ((i, j) in kept) == (near >= prob.clearance - 1e-9)


def test_flat_scene():
    cons = load_scene(ONE_BLOCK).constraints
    flat = replace(cons, bounds_lo=(0, 0, 2), bounds_hi=(10, 10, 2), max_altitude=2)
    for strategy in ("visibility_graph", "grid_astar", "max_clearance"):
        routes = generate(strategy, flat)
        assert routes and all(validate_route(c.waypoints, flat).valid for c in routes)


def test_a_side_is_named_where_the_route_passes_the_obstacle():
    # The goal is the closest point to Flats, but the route passes north of it.
    cons = load_scene(SAMPLE_SCENES / "city-block.json").constraints
    path = [cons.start, (6, 87, 26), (110, 87, 26), (119, 60, 10), cons.goal]
    assert describe_route(path, cons) == "north of Tower and Flats, climbing to 26.0 m"
