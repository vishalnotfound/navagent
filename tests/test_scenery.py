"""Obstacles that look like something (house, tree, pine, water) and the samples that use them."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from navagent.config import Settings
from navagent.describe import describe_route
from navagent.errors import MalformedInputError
from navagent.geometry import segment_box_distance
from navagent.agent import plan
from navagent.scene import Obstacle, load_scene, parse_constraints
from navagent.server import SAMPLE_SCENES, SceneLibrary

FLOOD = load_scene(SAMPLE_SCENES / "flooded-town.json")
FOREST = load_scene(SAMPLE_SCENES / "forest.json")


def test_the_look_of_an_obstacle_survives_saving():
    for scene in (FLOOD, FOREST):
        assert parse_constraints(json.loads(json.dumps(scene.constraints.to_json()))) == scene.constraints
    assert "kind" not in Obstacle("A", (0, 0, 0), (1, 1, 1)).to_json()


def test_an_unknown_look_is_refused():
    data = FOREST.constraints.to_json()
    data["obstacles"][0]["kind"] = "volcano"
    with pytest.raises(MalformedInputError, match="kind must be one of"):
        parse_constraints(data)


def test_the_flood_mission_visits_every_checkpoint_and_stays_off_the_water():
    result = plan("Find three routes", FLOOD, scene_dir=SAMPLE_SCENES, settings=Settings()).result
    cons, water = FLOOD.constraints, next(o for o in FLOOD.constraints.obstacles if o.kind == "water")
    assert len(cons.stops) >= 4 and result["status"] == "ok"
    for route in result["routes"]:
        wps = [tuple(p) for p in route["waypoints"]]
        assert cons.visit_indices(wps) is not None and not route["over_battery"]
        assert min(segment_box_distance(a, b, water.lo, water.hi) for a, b in zip(wps, wps[1:])) >= cons.clearance - 1e-6


def test_descriptions_do_not_list_single_trees_or_water():
    c = FOREST.constraints
    text = describe_route([c.start, (85, 60, 3), c.goal], c)
    assert "the trees" in text and not any(w in text for w in ("Pine", "Oak", "Stream"))
    above = replace(c, max_altitude=45)
    assert "over or around the trees" in describe_route([c.start, (6, 60, 44), (164, 60, 44), c.goal], replace(
        above, obstacles=tuple(o for o in c.obstacles if o.kind != "pine" or (o.lo[0] > 20 and o.hi[0] < 150))))


def test_an_older_library_gets_new_samples_once(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVAGENT_HOME", str(tmp_path))
    folder = tmp_path / "scenes"
    folder.mkdir()
    mine = '{"id": "Mine"}'
    (folder / "mine.json").write_text(mine)
    keys = {s["key"] for s in SceneLibrary().list()}
    assert {"flooded-town", "forest"} <= keys
    assert "warehouse" not in keys  # it was in the first samples, so the user must have deleted it
    SceneLibrary().delete("forest")
    assert "forest" not in {s["key"] for s in SceneLibrary().list()}
    assert (folder / "mine.json").read_text() == mine


def test_a_new_sample_never_replaces_a_scene_of_the_same_name(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVAGENT_HOME", str(tmp_path))
    folder = tmp_path / "scenes"
    folder.mkdir()
    own = json.dumps({"id": "Forest", **{**FOREST.constraints.to_json(), "obstacles": []}})
    (folder / "my-woods.json").write_text(own)
    entry = next(s for s in SceneLibrary().list() if s["key"] == "forest")
    assert entry["scene"]["obstacles"] == [] and not (folder / "forest.json").exists()
