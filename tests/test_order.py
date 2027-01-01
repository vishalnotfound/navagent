"""The best order for the stops of a mission."""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import replace

import numpy as np
import pytest

from conftest import ScriptedLLM, assert_schema_valid
from navagent.agent import plan
from navagent.config import Settings
from navagent.nl import interpret, unread_parts
from navagent.planning import best_order
from navagent.planning.order import _flown, solve
from navagent.scene import Stop, load_scene
from navagent.server import SAMPLE_SCENES

CITY = load_scene(SAMPLE_SCENES / "city-block.json")
FLOOD = load_scene(SAMPLE_SCENES / "flooded-town.json")
MIXED = ("School", "Clinic", "Bus", "Church", "Rescue roof")
NAMES = CITY.constraints.obstacle_ids


def over(cons, *ids):
    return replace(cons, stops=tuple(Stop(i, None, i) for i in ids))


def ids(stops):
    return [s.id for s in stops]


def ask(request, scene, session=None, llm=None):
    out = plan(request, scene, session=session, scene_dir=SAMPLE_SCENES, settings=Settings(retry_backoff_s=0.0), llm=llm)
    assert_schema_valid(out.result)
    return out


@pytest.mark.parametrize("cons", [
    over(FLOOD.constraints, *MIXED),
    over(CITY.constraints, "Tower", "Hotel", "Library", "Flats", "Offices"),
], ids=["flooded town", "city"])
def test_no_other_order_is_shorter(cons):
    found = best_order(cons)
    n = len(cons.stops)
    places = [*(cons.stop_point(s) for s in cons.stops), cons.start, cons.goal]
    flown = _flown(cons, places)
    leg = {(a, b): flown(a, b) for a in range(n + 2) for b in range(a + 1, n + 2)}

    def length(order):
        return sum(leg[min(a, b), max(a, b)] for a, b in zip([n, *order], [*order, n + 1]))

    got = length([cons.stops.index(s) for s in found.stops])
    assert got == pytest.approx(min(map(length, itertools.permutations(range(n)))))
    assert found.saved_m == pytest.approx(length(range(n)) - got) and found.saved_m > 50


def test_detours_count_and_few_legs_are_measured():
    """The straight-line favourite loses when its legs turn out to be long."""
    rng = random.Random(4)
    for _ in range(20):
        n = 6
        places = [(rng.random() * 100, rng.random() * 100, 0.0) for _ in range(n + 2)]
        detour = {(a, b): rng.choice([1, 1, 1.5, 4]) for a in range(n + 2) for b in range(a + 1, n + 2)}
        asked = []

        def flown(a, b):
            asked.append((a, b))
            return float(np.linalg.norm(np.subtract(places[a], places[b]))) * detour[a, b]

        order, best, given = solve(places, flown)
        assert len(asked) == len(set(asked))  # a leg is measured once

        def length(o):
            return sum(float(np.linalg.norm(np.subtract(places[a], places[b]))) * detour[min(a, b), max(a, b)]
                       for a, b in zip([n, *o], [*o, n + 1]))

        assert length(order) == pytest.approx(best) == pytest.approx(min(map(length, itertools.permutations(range(n)))))
        assert given == pytest.approx(length(range(n)))


def test_a_good_order_is_left_alone():
    cons = over(FLOOD.constraints, *ids(best_order(over(FLOOD.constraints, *MIXED)).stops))
    assert best_order(cons).stops == cons.stops and best_order(cons).saved_m == 0
    one = over(CITY.constraints, "Hotel")
    assert best_order(one).stops == one.stops


def test_a_request_sorts_the_stops_and_says_so():
    scene = replace(FLOOD, constraints=over(FLOOD.constraints, *MIXED))
    r = ask("Visit the stops in any order", scene).result
    assert r["status"] == "ok" and "notes" not in r
    assert ids_of(r) == ids(best_order(scene.constraints).stops) != list(MIXED)
    change = next(c for c in r["constraint_changes"] if c["field"] == "stop_order")
    assert change["saved_m"] > 50 and "m shorter" in r["explanation"]
    before = ask("Find three routes", scene).result
    assert before["routes"][0]["length_m"] - r["routes"][0]["length_m"] == pytest.approx(change["saved_m"], abs=1.0)


def ids_of(result):
    return [s["id"] for s in result["constraints_applied"]["stops"]]


def test_new_stops_are_sorted_together_with_old_ones():
    first = ask("Visit the Flats and the Hotel", CITY)
    assert ids_of(first.result) == ["Flats", "Hotel"]
    r = ask("Also visit the Library and use the best order", CITY, session=first.session).result
    assert sorted(ids_of(r)) == ["Flats", "Hotel", "Library"]
    assert ids_of(r) == ids(best_order(over(CITY.constraints, "Flats", "Hotel", "Library")).stops)


def test_a_model_may_not_skip_or_invent_the_order():
    """A model that answers "any order" with an order of its own is told the right one."""
    scene = replace(FLOOD, constraints=over(FLOOD.constraints, *MIXED))
    llm = ScriptedLLM([[("generate_routes", {"strategy": "visibility_graph"})], [("finish", {"summary": "done"})],
                       [("update_constraints", {"optimize_order": True})]] + [[("generate_routes", {"strategy": "visibility_graph"})],
                       [("generate_routes", {"strategy": "grid_astar"})], [("finish", {"summary": "done"})], [("finish", {"summary": "done"})]])
    r = ask("Visit the stops in any order", scene, llm=llm).result
    refused = json.loads(llm.seen[2][-1]["content"])
    assert not refused["accepted"] and "The stops should be" in refused["warnings"][0]
    assert r["status"] in ("ok", "partial") and ids_of(r) == ids(best_order(scene.constraints).stops)


@pytest.mark.parametrize("request_text", [
    "Visit all five stops in any order", "Put the stops in the best order", "Find the shortest order for the stops",
    "Reorder the stops", "The order of the stops doesn't matter", "What is the best order to visit them?",
    "Visit all the check points in the most efficient order",
])
def test_ways_to_ask(request_text):
    assert interpret(request_text, NAMES, [], ["A", "B"]) == {"optimize_order": True}
    assert unread_parts(request_text, NAMES, [], ["A", "B"]) == []


def test_wording_around_the_order():
    read = interpret("Visit in any order the Hotel and the Library, then return to start", NAMES)
    assert read == {"optimize_order": True, "return_to_start": True, "add_stops": [{"over": "Hotel"}, {"over": "Library"}]}
    assert interpret("Use the shortest order and the safest route", NAMES, [], ["A"])["preference"] == "clearance"
    for text in ("Don't change the order of the stops", "Keep this order"):
        assert interpret(text, NAMES, [], ["A", "B"]) == {}
    assert unread_parts("Use the best order", NAMES) == ["There are no stops to put in order."]


def test_hosted_server_sorts_stops_too(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from navagent.asgi import app

    monkeypatch.setenv("NAVAGENT_HOME", str(tmp_path))
    scene = {"id": "T", **over(FLOOD.constraints, *MIXED).to_json()}
    with TestClient(app) as client:
        body = client.post("/api/order", json={"scene": scene}).json()
    assert sorted(body["order"]) == sorted(MIXED) and body["saved_m"] > 50
