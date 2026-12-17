"""Scene and constraint model, strict input parsing and scene-file resolution."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import MalformedInputError, ToolInputError
from .geometry import Point

PREFERENCES = ("shortest", "clearance")
DEFAULT_PREFERENCE = "shortest"
REQUIRED_SCENE_FIELDS = ("id", "bounds", "start", "goal", "max_altitude", "max_distance", "clearance", "obstacles")


@dataclass(frozen=True)
class Obstacle:
    id: str
    lo: Point
    hi: Point

    def to_json(self) -> dict:
        return {"id": self.id, "min": list(self.lo), "max": list(self.hi)}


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

    @property
    def obstacle_ids(self) -> list[str]:
        return [o.id for o in self.obstacles]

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
        }

    @classmethod
    def from_json(cls, data: Any, where: str = "constraints") -> "Constraints":
        return parse_constraints(data, where)

    def geometry_key(self) -> str:
        """Hash of everything that affects route validity (not the preference)."""
        data = self.to_json()
        data.pop("preference")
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
    return Obstacle(str(oid).strip(), lo, hi)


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
    return Constraints(
        bounds_lo=lo,
        bounds_hi=hi,
        start=point(data["start"], f"{where}.start"),
        goal=point(data["goal"], f"{where}.goal"),
        max_altitude=number(data["max_altitude"], f"{where}.max_altitude"),
        max_distance=max_distance,
        clearance=clearance,
        obstacles=parse_obstacles(data["obstacles"], f"{where}.obstacles"),
        preference=parse_preference(data.get("preference"), f"{where}.preference"),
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

_REF = re.compile(r"^(?:(?:case|scene)[\s_-]*)?([a-z0-9][a-z0-9_-]*?)(?:\.json)?$")


def available_scenes(scene_dir: Path) -> list[str]:
    try:
        return sorted(p.name for p in scene_dir.glob("*.json") if p.is_file())
    except OSError:
        return []


def resolve_scene_ref(ref: Any, scene_dir: Path) -> Path:
    """Map "case B", "B", "case_b" or "case_b.json" to a file in ``scene_dir``.

    Only files directly inside the scene folder can be reached.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise ToolInputError("a scene reference must be a non-empty string such as 'case B'")
    name = Path(ref.strip()).name.lower()
    candidates: list[str] = []
    if name.endswith(".json"):
        candidates.append(name)
    m = _REF.match(name)
    if m:
        tag = m.group(1)
        candidates += [f"case_{tag}.json", f"{tag}.json"]
    for cand in candidates:
        p = scene_dir / cand
        if p.is_file():
            return p
    avail = ", ".join(available_scenes(scene_dir)) or "none"
    raise ToolInputError(f"no scene file matches '{ref}' in {scene_dir} (available: {avail})")
