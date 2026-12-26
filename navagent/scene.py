"""Scene and constraint model, strict input parsing and scene-file resolution."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from .errors import MalformedInputError, ToolInputError
from .geometry import Point

PREFERENCES = ("shortest", "clearance")
DEFAULT_PREFERENCE = "shortest"
DEFAULT_SPEED = 5.0  # m/s
DEFAULT_RESERVE = 20.0  # percent of the battery
OVER_GAP_M = 0.5  # a stop over an obstacle keeps this much more than the clearance
MAX_STOPS = 12
POINT_TOL = 1e-6
KINDS = ("house", "tree", "pine", "water")  # how an obstacle is drawn; anything else is a plain block
REQUIRED_SCENE_FIELDS = ("id", "bounds", "start", "goal", "max_altitude", "max_distance", "clearance", "obstacles")


@dataclass(frozen=True)
class Obstacle:
    id: str
    lo: Point
    hi: Point
    kind: str = ""  # one of KINDS; routes keep clear of the whole box whatever it looks like

    def to_json(self) -> dict:
        return {"id": self.id, "min": list(self.lo), "max": list(self.hi), **({"kind": self.kind} if self.kind else {})}


@dataclass(frozen=True)
class Stop:
    """A place to visit on the way: a fixed point, or the air just above an obstacle."""

    id: str
    at: Point | None = None
    over: str | None = None  # obstacle id; the stop follows the obstacle and the clearance
    hover_s: float = 0.0

    def to_json(self) -> dict:
        place = {"over": self.over} if self.over is not None else {"at": list(self.at or ())}
        return {"id": self.id, **place, "hover_s": self.hover_s}


@dataclass(frozen=True)
class Constraints:
    """Everything that decides whether a route is valid, plus the ranking preference."""

    bounds_lo: Point
    bounds_hi: Point
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Obstacle, ...]
    preference: str = DEFAULT_PREFERENCE
    stops: tuple[Stop, ...] = ()  # visited in this order between start and goal
    return_to_start: bool = False
    speed: float = DEFAULT_SPEED
    battery_min: float | None = None  # minutes of flight on a full battery
    battery_reserve: float = DEFAULT_RESERVE  # percent that must be left on arrival

    @property
    def obstacle_ids(self) -> list[str]:
        return [o.id for o in self.obstacles]

    def stop_point(self, stop: Stop) -> Point:
        if stop.over is None:
            return stop.at  # type: ignore[return-value]
        ob = next(o for o in self.obstacles if o.id == stop.over)
        return ((ob.lo[0] + ob.hi[0]) / 2, (ob.lo[1] + ob.hi[1]) / 2, ob.hi[2] + self.clearance + OVER_GAP_M)

    def mission_points(self) -> list[tuple[str, Point, float]]:
        """Every place to visit in order, as (name, point, seconds to hover)."""
        places = [("Start", self.start, 0.0), *((s.id, self.stop_point(s), s.hover_s) for s in self.stops),
                  ("Goal", self.goal, 0.0)]
        if self.return_to_start:
            places.append(("Start", self.start, 0.0))
        out = places[:1]
        for name, p, hover in places[1:]:
            if math.dist(p, out[-1][1]) > POINT_TOL:
                out.append((name, p, hover))
            elif hover:  # the same place twice in a row: stay there longer
                out[-1] = (out[-1][0], out[-1][1], out[-1][2] + hover)
        return out

    @property
    def is_mission(self) -> bool:
        return bool(self.stops) or self.return_to_start

    @property
    def end(self) -> Point:
        return self.start if self.return_to_start else self.goal

    def legs(self) -> list["Constraints"]:
        """One plain start-to-goal problem per leg."""
        points = [p for _, p, _ in self.mission_points()]
        return [replace(self, start=a, goal=b, stops=(), return_to_start=False) for a, b in zip(points[:-1], points[1:])]

    def visit_indices(self, wps: Sequence[Point]) -> list[int] | None:
        """The waypoint index of every mission point, or None if one is not visited in order."""
        out, i = [], 0
        for _, p, _ in self.mission_points():
            while i < len(wps) and math.dist(wps[i], p) > POINT_TOL:
                i += 1
            if i == len(wps):
                return None
            out.append(i)
            i += 1
        return out

    @property
    def scale(self) -> float:
        """How much larger than a 10 m room this scene is, on a square-root curve.

        "A clearly different route" means a couple of metres indoors and several
        metres across a city block; every spacing the planners use is multiplied
        by this factor (1 up to 10 m, about 3.2 at 100 m, 7 at 500 m).
        """
        extent = max(self.bounds_hi[k] - self.bounds_lo[k] for k in range(3))
        return max(1.0, math.sqrt(extent / 10.0))

    def applied(self) -> dict:
        """The ``constraints_applied`` object of a result (schema fields first, then extras)."""
        return {
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacle_ids": self.obstacle_ids,
            "bounds": {"min": list(self.bounds_lo), "max": list(self.bounds_hi)},
            "obstacles": [o.to_json() for o in self.obstacles],
            "stops": [{**s.to_json(), "at": list(self.stop_point(s))} for s in self.stops],
            **self._flight_json(),
        }

    def _flight_json(self) -> dict:
        return {
            "return_to_start": self.return_to_start,
            "speed": self.speed,
            "battery_min": self.battery_min,
            "battery_reserve": self.battery_reserve,
        }

    def to_json(self) -> dict:
        return {
            "bounds": {"min": list(self.bounds_lo), "max": list(self.bounds_hi)},
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacles": [o.to_json() for o in self.obstacles],
            "preference": self.preference,
            "stops": [s.to_json() for s in self.stops],
            **self._flight_json(),
        }

    @classmethod
    def from_json(cls, data: Any, where: str = "constraints") -> "Constraints":
        return parse_constraints(data, where)

    def geometry_key(self) -> str:
        """Hash of everything that affects route validity (not the preference, the time or the battery)."""
        data = self.to_json()
        for key in ("preference", "speed", "battery_min", "battery_reserve"):
            data.pop(key)
        data["stops"] = [list(self.stop_point(s)) for s in self.stops]
        return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Scene:
    id: str
    path: Path
    constraints: Constraints


# ----------------------------------------------------------------------- parsing


def number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedInputError(f"{where} must be a number, got {json.dumps(value)[:40]}")
    v = float(value)
    if not math.isfinite(v):
        raise MalformedInputError(f"{where} must be a finite number")
    return v


def point(value: Any, where: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise MalformedInputError(f"{where} must be a list of three numbers [x, y, z]")
    return (number(value[0], f"{where}[0]"), number(value[1], f"{where}[1]"), number(value[2], f"{where}[2]"))


def _check_box(lo: Point, hi: Point, where: str) -> None:
    for k, axis in enumerate("xyz"):
        if lo[k] > hi[k]:
            raise MalformedInputError(f"{where}: min {axis} ({lo[k]:g}) is greater than max {axis} ({hi[k]:g})")


def parse_obstacle(value: Any, where: str) -> Obstacle:
    if not isinstance(value, dict):
        raise MalformedInputError(f"{where} must be an object with id, min and max")
    oid = value.get("id")
    if isinstance(oid, bool) or not isinstance(oid, (str, int)) or not str(oid).strip():
        raise MalformedInputError(f"{where}.id must be a non-empty string")
    lo = point(value.get("min"), f"{where}.min")
    hi = point(value.get("max"), f"{where}.max")
    _check_box(lo, hi, where)
    kind = value.get("kind") or ""
    if kind and kind not in KINDS:
        raise MalformedInputError(f"{where}.kind must be one of {', '.join(KINDS)}")
    return Obstacle(str(oid).strip(), lo, hi, kind)


def parse_obstacles(value: Any, where: str = "obstacles") -> tuple[Obstacle, ...]:
    if not isinstance(value, list):
        raise MalformedInputError(f"{where} must be a list")
    out: list[Obstacle] = []
    seen: set[str] = set()
    for i, raw in enumerate(value):
        ob = parse_obstacle(raw, f"{where}[{i}]")
        if ob.id in seen:
            raise MalformedInputError(f"{where}: duplicate obstacle id '{ob.id}'")
        seen.add(ob.id)
        out.append(ob)
    return tuple(out)


def parse_stop(value: Any, where: str, obstacle_ids: Sequence[str]) -> Stop:
    if not isinstance(value, dict):
        raise MalformedInputError(f"{where} must be an object with id and either at or over")
    hover = number(value.get("hover_s", 0), f"{where}.hover_s")
    if not 0 <= hover <= 3600:
        raise MalformedInputError(f"{where}.hover_s must be between 0 and 3600 seconds")
    over = value.get("over")
    if over is not None:
        if over not in obstacle_ids:
            raise MalformedInputError(f"{where}: there is no obstacle called '{over}'")
        at = None
    else:
        at = point(value.get("at"), f"{where}.at")
    sid = value.get("id", over)
    if isinstance(sid, bool) or not isinstance(sid, (str, int)) or not str(sid).strip():
        raise MalformedInputError(f"{where}.id must be a non-empty string")
    return Stop(str(sid).strip(), at, over, hover)


def parse_stops(value: Any, obstacle_ids: Sequence[str], where: str = "stops") -> tuple[Stop, ...]:
    if not isinstance(value, list):
        raise MalformedInputError(f"{where} must be a list")
    if len(value) > MAX_STOPS:
        raise MalformedInputError(f"{where}: a mission can have at most {MAX_STOPS} stops")
    out = tuple(parse_stop(v, f"{where}[{i}]", obstacle_ids) for i, v in enumerate(value))
    ids = [s.id for s in out]
    twice = next((i for i in ids if ids.count(i) > 1), None)
    if twice is not None:
        raise MalformedInputError(f"{where}: two stops are called '{twice}'")
    return out


def parse_speed(value: Any, where: str = "speed") -> float:
    v = number(value, where)
    if not 0 < v <= 100:
        raise MalformedInputError(f"{where} must be above 0 and at most 100 m/s")
    return v


def parse_battery(value: Any, where: str = "battery_min") -> float | None:
    if value is None:
        return None
    v = number(value, where)
    if v <= 0:
        raise MalformedInputError(f"{where} must be greater than 0 minutes")
    return v


def parse_reserve(value: Any, where: str = "battery_reserve") -> float:
    v = number(value, where)
    if not 0 <= v < 100:
        raise MalformedInputError(f"{where} must be from 0 to below 100 percent")
    return v


def parse_preference(value: Any, where: str = "preference") -> str:
    if value is None:
        return DEFAULT_PREFERENCE
    if not isinstance(value, str) or value.strip().lower() not in PREFERENCES:
        raise MalformedInputError(f"{where} must be one of {', '.join(PREFERENCES)}")
    return value.strip().lower()


def parse_constraints(data: Any, where: str = "scene") -> Constraints:
    if not isinstance(data, dict):
        raise MalformedInputError(f"{where} must be a JSON object")
    missing = [f for f in REQUIRED_SCENE_FIELDS if f != "id" and f not in data]
    if missing:
        raise MalformedInputError(f"{where} is missing required field(s): {', '.join(missing)}")
    bounds = data["bounds"]
    if not isinstance(bounds, dict) or "min" not in bounds or "max" not in bounds:
        raise MalformedInputError(f"{where}.bounds must be an object with min and max")
    lo = point(bounds["min"], f"{where}.bounds.min")
    hi = point(bounds["max"], f"{where}.bounds.max")
    _check_box(lo, hi, f"{where}.bounds")
    max_distance = number(data["max_distance"], f"{where}.max_distance")
    if max_distance <= 0:
        raise MalformedInputError(f"{where}.max_distance must be greater than 0")
    clearance = number(data["clearance"], f"{where}.clearance")
    if clearance < 0:
        raise MalformedInputError(f"{where}.clearance must be 0 or more")
    obstacles = parse_obstacles(data["obstacles"], f"{where}.obstacles")
    back = data.get("return_to_start", False)
    if not isinstance(back, bool):
        raise MalformedInputError(f"{where}.return_to_start must be true or false")
    return Constraints(
        bounds_lo=lo,
        bounds_hi=hi,
        start=point(data["start"], f"{where}.start"),
        goal=point(data["goal"], f"{where}.goal"),
        max_altitude=number(data["max_altitude"], f"{where}.max_altitude"),
        max_distance=max_distance,
        clearance=clearance,
        obstacles=obstacles,
        preference=parse_preference(data.get("preference"), f"{where}.preference"),
        stops=parse_stops(data.get("stops") or [], [o.id for o in obstacles], f"{where}.stops"),
        return_to_start=back,
        speed=parse_speed(data.get("speed", DEFAULT_SPEED), f"{where}.speed"),
        battery_min=parse_battery(data.get("battery_min"), f"{where}.battery_min"),
        battery_reserve=parse_reserve(data.get("battery_reserve", DEFAULT_RESERVE), f"{where}.battery_reserve"),
    )


def parse_scene(data: Any, path: Path) -> Scene:
    where = path.name
    if not isinstance(data, dict):
        raise MalformedInputError(f"{where} must contain a JSON object")
    sid = data.get("id")
    if isinstance(sid, bool) or not isinstance(sid, (str, int)) or not str(sid).strip():
        raise MalformedInputError(f"{where}: field 'id' must be a non-empty string")
    return Scene(id=str(sid).strip(), path=path, constraints=parse_constraints(data, where))


def load_scene(path: str | Path) -> Scene:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise MalformedInputError(f"scene file not found: {p}") from None
    except OSError as exc:
        raise MalformedInputError(f"cannot read scene file {p}: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedInputError(
            f"scene file {p.name} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from None
    return parse_scene(data, p)


def guess_scene_id(path: str | Path | None) -> str:
    """Best-effort scene id for error results (the file may be unreadable)."""
    if not path:
        return "unknown"
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("id"), (str, int)) and str(data["id"]).strip():
            return str(data["id"]).strip()
    except Exception:  # noqa: BLE001 - any failure falls back to the file name
        pass
    return p.stem or "unknown"


# ------------------------------------------------------------- scene references


def slug(name: str) -> str:
    """File-system and reference form of a scene name: "City block" -> "city-block"."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def scene_index(scene_dir: Path) -> dict[str, Path]:
    """Scene name -> file, for every scene directly inside ``scene_dir``."""
    out: dict[str, Path] = {}
    try:
        files = sorted(p for p in Path(scene_dir).glob("*.json") if p.is_file())
    except OSError:
        return out
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "obstacles" in data and isinstance(data.get("id"), (str, int)):
            out.setdefault(str(data["id"]).strip(), p)
    return out


def scene_names(scene_dir: Path) -> list[str]:
    return list(scene_index(scene_dir))


def resolve_scene_ref(ref: Any, scene_dir: Path) -> Path:
    """Map a scene name or file name ("City block", "city-block.json", "scene B") to its file.

    Only scenes directly inside the scene folder can be reached.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise ToolInputError("a scene reference must be a non-empty string")
    index = scene_index(scene_dir)
    wanted = slug(re.sub(r"\.json$", "", ref.strip(), flags=re.IGNORECASE))
    for tag in (wanted, wanted.removeprefix("scene-")):
        for name, path in index.items():
            if tag and tag in (slug(name), slug(path.stem)):
                return path
    raise ToolInputError(f"there is no scene called '{ref}' (available: {', '.join(index) or 'none'})")
