"""Missions: stops, return to start, flight time, battery and the distance limit."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from conftest import ONE_BLOCK, SEALED_WALL, ScriptedLLM, assert_schema_valid, independent_check
from navagent.agent import plan
from navagent.config import Settings
from navagent.errors import MalformedInputError
from navagent.feasibility import analyze
from navagent.flight import clock, flight_time, mission_time, usable_seconds
from navagent.nl import interpret, unread_parts
from navagent.scene import Stop, load_scene, parse_constraints
from navagent.server import SAMPLE_SCENES
from navagent.validation import validate_route

CITY = load_scene(SAMPLE_SCENES / "city-block.json")
BLOCK = load_scene(ONE_BLOCK).constraints
NAMES = [*CITY.constraints.obstacle_ids, "Rack A"]


def ask(request, scene=CITY, session=None, llm=None):
    out = plan(request, scene, session=session, scene_dir=SAMPLE_SCENES, settings=Settings(retry_backoff_s=0.0), llm=llm)
    assert_schema_valid(out.result)
    return out


def with_stops(cons, *stops, **changes):
    return replace(cons, stops=tuple(stops), **changes)


# ------------------------------------------------------------------ planning


def test_mission_visits_every_stop_in_order_and_returns():
    r = ask("Visit the Library and the Hotel, then return to start").result
    assert r["status"] == "ok"
    applied = r["constraints_applied"]
    assert [s["id"] for s in applied["stops"]] == ["Library", "Hotel"] and applied["return_to_start"]
    order = [applied["start"], *(s["at"] for s in applied["stops"]), applied["goal"], applied["start"]]
    for route in r["routes"]:
        ends = [0, *(leg["last_waypoint"] for leg in route["legs"])]
        assert [route["waypoints"][i] for i in ends] == order
        assert [leg["to"] for leg in route["legs"]] == ["Library", "Hotel", "Goal", "Start"]
        assert sum(leg["length_m"] for leg in route["legs"]) == pytest.approx(route["length_m"], abs=0.01)
        # each leg on its own, checked by code that shares nothing with the planner
        for a, b, start, goal in zip(ends, ends[1:], order, order[1:]):
            points = route["waypoints"][a:b + 1]
            length = sum(math.dist(p, q) for p, q in zip(points, points[1:]))
            leg = {**route, "waypoints": points, "length_m": length}
            leg["min_clearance_m"] = validate_route(points, replace(CITY.constraints, start=tuple(start), goal=tuple(goal))).min_clearance_m
            independent_check(leg, {**applied, "start": start, "goal": goal}, step=0.05)


def test_requests_build_the_mission_step_by_step():
    first = ask("Visit the Library")
    second = ask("Also visit the Mall and hover 10 s at each stop", session=first.session)
    stops = second.result["constraints_applied"]["stops"]
    assert [(s["id"], s["hover_s"]) for s in stops] == [("Library", 10.0), ("Mall", 10.0)]
    third = ask("Skip the Library", session=second.session)
    assert [s["id"] for s in third.result["constraints_applied"]["stops"]] == ["Mall"]
    fourth = ask("Ignore the Mall", session=third.session)  # the obstacle goes, and the stop above it too
    assert fourth.result["constraints_applied"]["stops"] == []


def test_a_stop_over_an_obstacle_follows_it():
    cons = with_stops(CITY.constraints, Stop("Hotel", over="Hotel"))
    hotel = next(o for o in cons.obstacles if o.id == "Hotel")
    assert cons.stop_point(cons.stops[0])[2] == hotel.hi[2] + cons.clearance + 0.5
    assert replace(cons, clearance=5).stop_point(cons.stops[0])[2] == hotel.hi[2] + 5.5
    assert parse_constraints(cons.to_json()) == cons


def test_a_model_that_misses_a_stop_is_corrected():
    script = [[("finish", {"summary": "done"})]] * 3
    r = ask("Visit the Library", llm=ScriptedLLM(script)).result
    assert r["status"] == "error" and "stops should be" in r["error"]["message"]


def test_a_model_can_use_its_own_name_for_a_stop():
    script = [
        [("update_constraints", {"add_stops": [{"over": "Library", "id": "Books"}]})],
        [("generate_routes", {"strategy": "visibility_graph"})],
        [("generate_routes", {"strategy": "grid_astar"})],
        [("finish", {"summary": "done"})], [("finish", {"summary": "done"})],
    ]
    r = ask("Visit the Library", llm=ScriptedLLM(script)).result
    assert r["status"] == "ok" and r["constraints_applied"]["stops"][0]["id"] == "Books"


# ---------------------------------------------------------------- validation


def test_a_route_that_skips_or_swaps_a_stop_is_invalid():
    a, b = (2.0, 1.0, 2.0), (8.0, 1.0, 2.0)
    cons = with_stops(BLOCK, Stop("A", a), Stop("B", b))
    assert validate_route([BLOCK.start, a, b, BLOCK.goal], cons).valid
    for wps in ([BLOCK.start, a, BLOCK.goal], [BLOCK.start, b, a, BLOCK.goal]):
        rep = validate_route(wps, cons)
        assert not rep.valid and "does not visit A, B" in rep.structural_errors[0]
    assert not validate_route([BLOCK.start, a, b, BLOCK.goal], replace(cons, return_to_start=True)).valid
    assert validate_route([BLOCK.start, a, b, BLOCK.goal, b, a, BLOCK.start], replace(cons, return_to_start=True)).valid


@pytest.mark.parametrize(
    "stop, reason",
    [
        (Stop("Roof", (5.0, 5.0, 5.2)), "the stop Roof is 0.200 m from obstacle O1"),
        (Stop("Far", (50.0, 5.0, 2.0)), "the stop Far (50, 5, 2) is outside the bounds"),
    ],
)
def test_impossible_stops_are_proven(stop, reason):
    rep = analyze(with_stops(BLOCK, stop))
    assert rep.proven_infeasible and reason in rep.reason


def test_proofs_cover_every_leg():
    wall = load_scene(SEALED_WALL).constraints
    beyond = wall.goal
    same_side = replace(wall, goal=(wall.start[0], wall.start[1] + 1, wall.start[2]))
    assert not analyze(same_side).proven_infeasible
    rep = analyze(with_stops(same_side, Stop("Beyond", beyond)))
    assert rep.proven_infeasible and rep.code == "WALL_SEPARATES_START_GOAL"
    out_and_back = replace(BLOCK, max_distance=15, return_to_start=True)  # 8 m there and 8 m back
    assert analyze(out_and_back).code == "DISTANCE_LIMIT" and "at least 16 m" in analyze(out_and_back).reason


def test_start_equal_to_goal_needs_a_stop():
    here = replace(BLOCK, goal=BLOCK.start)
    assert "same point" in analyze(here).reason
    assert not analyze(with_stops(here, Stop("A", (2.0, 1.0, 2.0)))).proven_infeasible


@pytest.mark.parametrize(
    "change, message",
    [
        ({"stops": [{"over": "Nowhere"}]}, "no obstacle called"),
        ({"stops": [{"id": "A", "at": [1, 2]}]}, "three numbers"),
        ({"stops": [{"id": "A", "at": [1, 2, 3]}] * 2}, "two stops are called"),
        ({"stops": [{"id": str(i), "at": [1, 1, 1]} for i in range(13)]}, "at most 12"),
        ({"stops": [{"id": "A", "at": [1, 2, 3], "hover_s": -1}]}, "hover_s"),
        ({"speed": 0}, "speed"), ({"battery_min": 0}, "battery_min"), ({"battery_reserve": 100}, "battery_reserve"),
        ({"return_to_start": "yes"}, "true or false"),
    ],
)
def test_malformed_missions(change, message):
    with pytest.raises(MalformedInputError, match=message):
        parse_constraints({**BLOCK.to_json(), **change})


# ----------------------------------------------------------- time and battery


@pytest.mark.parametrize(
    "wps, hovers, seconds",
    [
        ([(0, 0, 0), (100, 0, 0)], {}, 22.5),  # 20 s of cruise + 2.5 s to speed up and brake
        ([(0, 0, 0), (1, 0, 0)], {}, math.sqrt(2)),  # too short to reach the cruise speed
        ([(0, 0, 0), (50, 0, 0), (100, 0, 0)], {}, 22.5),  # a waypoint on a straight line costs nothing
        ([(0, 0, 0), (100, 0, 0), (0, 0, 0)], {}, 45.0),  # turning back is a full stop
        ([(0, 0, 0), (50, 0, 0), (100, 0, 0)], {1: 10}, 35.0),
        ([(0, 0, 0), (0, 0, 30)], {}, 11.5),  # climbing at 3 m/s
    ],
)
def test_flight_time(wps, hovers, seconds):
    assert flight_time(wps, 5.0, hovers) == pytest.approx(seconds)


def test_flying_faster_never_takes_longer():
    route = ask("Find the shortest route").result["routes"][0]["waypoints"]
    times = [flight_time(route, v) for v in (1, 2, 5, 10, 20)]
    assert times == sorted(times, reverse=True)


def test_clock():
    assert [clock(s) for s in (9.6, 59.6, 60, 125)] == ["10 s", "1 min", "1 min", "2 min 5 s"]


def test_routes_that_fit_the_battery_come_first():
    free = ask("Find the safest route", load_scene(SAMPLE_SCENES / "warehouse.json"))
    times = sorted(r["duration_s"] for r in free.result["routes"])
    assert free.result["routes"][0]["duration_s"] > times[0]  # the safest is not the quickest
    minutes = (times[0] + 1) / 60
    r = ask(f"My battery lasts {minutes:.3f} minutes, keep 0% reserve", session=free.session).result
    over = [route["over_battery"] for route in r["routes"]]
    assert over == sorted(over) and over[0] is False
    r = ask("My battery lasts 0.1 minutes", session=free.session).result
    assert r["routes"][0]["over_battery"] and "more than the battery allows: 5 s after the 20% reserve" in r["explanation"]


def test_hovering_counts():
    cons = with_stops(BLOCK, Stop("A", (2.0, 1.0, 2.0), hover_s=30), battery_min=1.0)
    wps = [BLOCK.start, (2.0, 1.0, 2.0), (8.0, 1.0, 2.0), BLOCK.goal]
    assert mission_time(wps, cons) > 30 + mission_time(wps, with_stops(BLOCK, Stop("A", (2.0, 1.0, 2.0)))) - 1e-9
    assert usable_seconds(cons) == 48


# ------------------------------------------------------------ distance limit


def test_a_limit_just_too_low_is_explained_quickly():
    scene = replace(CITY, constraints=replace(CITY.constraints, max_distance=112))
    r = ask("Find the shortest route", scene).result
    assert r["status"] == "not_found" and r["shortfall"]["code"] == "DISTANCE_LIMIT"
    assert "Raise the limit to 119 m" in r["explanation"] and r["attempts"] <= 5


def test_one_route_within_the_limit():
    scene = replace(CITY, constraints=replace(CITY.constraints, max_distance=119))
    r = ask("Find the shortest route", scene).result
    assert r["status"] == "partial" and "longer than the 119 m distance limit" in r["explanation"] and r["attempts"] <= 6


# ------------------------------------------------------------------ requests


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Visit the Hotel, the Library and then the Clinic", {"add_stops": [{"over": "Hotel"}, {"over": "Library"}, {"over": "Clinic"}]}),
        ("Fly to the Library via the Hotel", {"add_stops": [{"over": "Hotel"}, {"over": "Library"}]}),
        ("Visit the Library and Rack A for 15 s", {"add_stops": [{"over": "Library", "hover_s": 15.0}, {"over": "Rack A", "hover_s": 15.0}]}),
        ("Visit (50, 20, 10) then go to (100,20,5)", {"add_stops": [{"at": [50.0, 20.0, 10.0]}], "goal": [100.0, 20.0, 5.0]}),
        ("Visit the Mall first", {"add_stops": [{"over": "Mall"}], "stops_first": True}),
        ("Only visit the Mall", {"stops": [{"over": "Mall"}]}),
        ("Don't visit the Crane", {"remove_stop_ids": ["Crane"]}),
        ("Remove the stop at Crane", {"remove_stop_ids": ["Crane"]}),
        ("Remove the Crane", {"remove_obstacle_ids": ["Crane"]}),
        ("Remove all stops", {"stops": []}),
        ("Find the shortest round trip at 8 m/s", {"return_to_start": True, "speed": 8.0, "preference": "shortest"}),
        ("Inspect the Tower and come back", {"add_stops": [{"over": "Tower"}], "return_to_start": True}),
        ("One way", {"return_to_start": False}),
        ("The battery lasts 90 seconds", {"battery_min": 1.5}),
        ("Fly at 36 km/h with a 20 minute battery and 25% reserve", {"speed": 10.0, "battery_min": 20.0, "battery_reserve": 25.0}),
        ("Limit altitude to 100 ft", {"max_altitude": 30.48}),
        ("Set the distance limit to 1.2 km", {"max_distance": 1200.0}),
    ],
)
def test_mission_requests(text, expected):
    assert interpret(text, NAMES, [], ["Crane"]) == expected
    assert unread_parts(text, NAMES, [], ["Crane"]) == []


@pytest.mark.parametrize(
    "text, part",
    [
        ("Don't fly over the Hotel", "don't fly over the hotel"),
        ("Go around the Tower on the left", "around the tower on the left"),
        ("Stay north of the Tower", "north of the tower"),
        ("Visit the Museum", "visit the museum"),
        ("Fly between 10 and 30 m", "10 and 30 m"),
        ("Smoother route please", "smoother"),
        ("Visit the Library but not during lunch", "not during lunch"),
        ("Find 5 routes", "at most three routes"),
        ("Find five routes", "at most three routes"),
    ],
)
def test_nothing_is_ignored_silently(text, part):
    assert part in " ".join(unread_parts(text, NAMES, [], []))


def test_the_result_carries_the_note():
    r = ask("Go around the Tower on the left").result
    assert "around the tower on the left" in r["notes"][0]
    assert json.dumps(r)
