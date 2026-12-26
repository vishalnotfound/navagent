"""Infeasibility proofs.

``infeasible`` may only be reported when it can be justified, so every check here is a sound proof, never a heuristic:

1. start/goal outside the bounds, above the altitude cap or inside the clearance;
2. straight-line distance above the distance limit (no route is shorter);
3. a single obstacle that, inflated by the clearance, covers the whole allowed
   cross-section between start and goal;
4. a grid over-approximation of the free space in which start and goal are not
   connected. A cell is removed only if *every* point in it is invalid, so a
   disconnection in the grid implies a disconnection in reality.

If none applies the report says so, and the agent may only report not_found.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import box_box_distance, path_length, point_box_distance, points_box_distance_np
from .scene import Constraints

TOL = 1e-6
GRID_CELLS = 48  # cells along the longest axis of the allowed space
AXES = "xyz"


@dataclass
class FeasibilityReport:
    proven_infeasible: bool
    code: str | None
    reason: str
    evidence: list[str] = field(default_factory=list)
    tight_passages: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        out = {
            "proven_infeasible": self.proven_infeasible,
            "code": self.code,
            "reason": self.reason,
            "evidence": self.evidence,
        }
        if self.tight_passages:
            out["tight_passages"] = self.tight_passages
        return out


TIGHT_BAND_M = 0.05  # passages with less spare width than this are flagged as tight


def _g(v: float) -> str:
    return f"{v:g}"


def _fmt_point(p) -> str:
    return "(" + ", ".join(_g(v) for v in p) + ")"


def analyze(cons: Constraints, tol: float = TOL, grid_cells: int = GRID_CELLS) -> FeasibilityReport:
    evidence: list[str] = []
    c = cons.clearance

    # 1. start and goal themselves
    problems: list[str] = []
    places = cons.mission_points()
    names = {"Start": "start", "Goal": "goal"}
    checked: set[tuple] = set()
    for title, p, _ in [*places, ("Goal", cons.goal, 0.0)]:
        if p in checked:
            continue
        checked.add(p)
        name = names.get(title, f"stop {title}")
        outside = [AXES[k] for k in range(3) if p[k] < cons.bounds_lo[k] - tol or p[k] > cons.bounds_hi[k] + tol]
        if outside:
            problems.append(f"the {name} {_fmt_point(p)} is outside the bounds on {'/'.join(outside)}")
        if p[2] > cons.max_altitude + tol:
            problems.append(f"the {name} altitude {_g(p[2])} m is above the {_g(cons.max_altitude)} m altitude cap")
        for ob in cons.obstacles:
            d = point_box_distance(p, ob.lo, ob.hi)
            inside = all(ob.lo[k] + tol < p[k] < ob.hi[k] - tol for k in range(3))
            if d < c - tol or inside:
                problems.append(
                    f"the {name} is {d:.3f} m from obstacle {ob.id}, less than the {_g(c)} m clearance"
                    if not inside
                    else f"the {name} is inside obstacle {ob.id}"
                )
    if problems:
        return FeasibilityReport(
            True,
            "START_OR_GOAL_INVALID",
            "No valid route can exist because " + "; ".join(problems) + ".",
            evidence,
        )
    if len(places) < 2:
        return FeasibilityReport(True, "START_OR_GOAL_INVALID",
                                 "The start and the goal are the same point, so there is nothing to plan. Move one of them or add a stop.",
                                 evidence)
    evidence.append(f"{'start, stops' if cons.stops else 'start'} and goal satisfy the bounds, the altitude cap and the clearance")

    # 2. distance lower bound
    straight = path_length([p for _, p, _ in places])
    ends = " to ".join(names.get(n, n) for n, _, _ in places)
    if straight > cons.max_distance + tol:
        return FeasibilityReport(
            True,
            "DISTANCE_LIMIT",
            f"The straight-line distance from {ends} is {straight:.3f} m, above the "
            f"{_g(cons.max_distance)} m distance limit, and no route can be shorter than a straight line. "
            f"Raise the limit to at least {math.ceil(straight)} m to allow it.",
            evidence,
        )
    evidence.append(f"straight-line distance {straight:.3f} m is within the {_g(cons.max_distance)} m limit")

    lo = cons.bounds_lo
    hi = (cons.bounds_hi[0], cons.bounds_hi[1], min(cons.bounds_hi[2], cons.max_altitude))

    # 3. one obstacle closing the whole cross-section
    for (a, _, _), (b, _, _), leg in zip(places[:-1], places[1:], cons.legs()):
        wall = _separating_obstacle(leg, lo, hi, tol, names.get(a, a), names.get(b, b))
        if wall:
            return FeasibilityReport(True, "WALL_SEPARATES_START_GOAL", wall, evidence)
    evidence.append("no single obstacle (inflated by the clearance) closes the whole cross-section")

    # 4. conservative grid connectivity
    grid = _grid_separation(cons, lo, hi, tol, grid_cells)
    if grid:
        return FeasibilityReport(True, "WALL_SEPARATES_START_GOAL", grid, evidence)
    evidence.append("start and goal are connected in a conservative grid over-approximation of the free space")
    return FeasibilityReport(
        False,
        None,
        "No proof of infeasibility: start and goal are connected in a conservative over-approximation "
        "of the free space, so a valid route may exist.",
        evidence,
        tight_passages(cons, lo, hi, tol),
    )


def tight_passages(cons: Constraints, lo, hi, tol: float = TOL, band: float = TIGHT_BAND_M) -> list[dict]:
    """Passages that are open, but only by less than ``band`` beyond the clearance.

    A gap between two obstacles needs 2 x clearance, a gap between an obstacle and
    the edge of the allowed space needs 1 x clearance (the bounds need none). When
    a gap is exactly that wide, a route can pass only at exactly the required
    clearance, which counts as valid; planners that keep a safety margin
    cannot see such a passage, so the agent is told about it.
    """
    c = cons.clearance
    if c <= tol:
        return []
    out: list[dict] = []
    obs = cons.obstacles
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            a, b = obs[i], obs[j]
            gap = box_box_distance(a.lo, a.hi, b.lo, b.hi)
            if 2 * c - tol <= gap < 2 * c + band and _faces_overlap(a, b, lo, hi):
                out.append(_passage([a.id, b.id], gap, gap - 2 * c, c, f"between {a.id} and {b.id}"))
    for ob in obs:
        for k in range(3):
            for side, gap in (("min", ob.lo[k] - lo[k]), ("max", hi[k] - ob.hi[k])):
                if c - tol <= gap < c + band and _inside_cross_section(ob, k, lo, hi):
                    where = "the altitude cap" if (k == 2 and side == "max" and hi[2] < cons.bounds_hi[2]) else f"the {AXES[k]}-{side} bound"
                    out.append(_passage([ob.id, f"{AXES[k]}-{side}"], gap, gap - c, c, f"between {ob.id} and {where}"))
    return out


def _passage(between: list[str], gap: float, spare: float, c: float, where: str) -> dict:
    return {
        "between": between,
        "gap_m": round(gap, 6),
        "spare_m": round(max(spare, 0.0), 6),
        "note": (
            f"the passage {where} is {gap:.3f} m wide, which leaves {max(spare, 0.0):.3f} m beyond the {c:g} m "
            "clearance: a route can use it only at (almost) exactly the required clearance. Touching the "
            "clearance is valid, but the standard planners keep a safety margin and cannot see it; use "
            "generate_routes with exact_clearance=true to search it."
        ),
    }


def _faces_overlap(a, b, lo, hi) -> bool:
    """The boxes are separated along exactly one axis and face each other inside the allowed space."""
    sep = [k for k in range(3) if a.hi[k] < b.lo[k] or b.hi[k] < a.lo[k]]
    if len(sep) != 1:
        return False
    return all(max(a.lo[m], b.lo[m], lo[m]) < min(a.hi[m], b.hi[m], hi[m]) for m in range(3) if m != sep[0])


def _inside_cross_section(ob, k: int, lo, hi) -> bool:
    return all(ob.hi[m] > lo[m] and ob.lo[m] < hi[m] for m in range(3) if m != k)


def _separating_obstacle(cons: Constraints, lo, hi, tol: float, a_name: str = "start", b_name: str = "goal") -> str | None:
    c = cons.clearance
    if c <= tol:
        return None  # with zero clearance a route may slide along a surface
    for ob in cons.obstacles:
        for a in range(3):
            b, d = [k for k in range(3) if k != a]
            # distance to a convex set is convex, so the farthest point of the allowed
            # cross-section rectangle from the obstacle is one of its corners
            worst = 0.0
            for yb in (lo[b], hi[b]):
                for yd in (lo[d], hi[d]):
                    gb = max(ob.lo[b] - yb, yb - ob.hi[b], 0.0)
                    gd = max(ob.lo[d] - yd, yd - ob.hi[d], 0.0)
                    worst = max(worst, math.hypot(gb, gd))
            if worst >= c - tol:
                continue
            s, g = cons.start[a], cons.goal[a]
            if (s < ob.lo[a] and g > ob.hi[a]) or (g < ob.lo[a] and s > ob.hi[a]):
                alt = ""
                if hi[2] < cons.bounds_hi[2]:
                    alt = f" after the {_g(cons.max_altitude)} m altitude cap"
                return (
                    f"Obstacle '{ob.id}' closes the whole passage: for {AXES[a]} between {_g(ob.lo[a])} and "
                    f"{_g(ob.hi[a])} every point of the allowed space ({AXES[b]} {_g(lo[b])}-{_g(hi[b])}, "
                    f"{AXES[d]} {_g(lo[d])}-{_g(hi[d])}{alt}) is at most {worst:.3f} m from it, less than the "
                    f"{_g(c)} m clearance. The {a_name} ({AXES[a]} = {_g(s)}) and the {b_name} ({AXES[a]} = {_g(g)}) "
                    f"lie on opposite sides, so every route would have to cross it."
                )
    return None


def _cells_containing(p, lo, h, n) -> list[list[int]]:
    out = []
    for k in range(3):
        if h[k] == 0:
            out.append([0])
            continue
        f = (p[k] - lo[k]) / h[k]
        i = int(math.floor(f))
        cand = {min(max(i, 0), n[k] - 1)}
        if abs(f - round(f)) < 1e-9:  # on a cell boundary: both neighbours contain it
            cand.add(min(max(int(round(f)) - 1, 0), n[k] - 1))
            cand.add(min(max(int(round(f)), 0), n[k] - 1))
        out.append(sorted(cand))
    return out


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for ax in range(3):
        if out.shape[ax] < 2:
            continue
        nxt = out.copy()
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        nxt[tuple(a)] |= out[tuple(b)]
        nxt[tuple(b)] |= out[tuple(a)]
        out = nxt
    return out


def _grid_separation(cons: Constraints, lo, hi, tol: float, max_cells: int) -> str | None:
    if not cons.obstacles:
        return None
    ext = [hi[k] - lo[k] for k in range(3)]
    if max(ext) <= 0 or min(ext) < 0:
        return None
    h0 = max(ext) / max_cells
    n = [max(1, int(math.ceil(e / h0 - 1e-9))) if e > 0 else 1 for e in ext]
    h = [ext[k] / n[k] if ext[k] > 0 else 0.0 for k in range(3)]
    axes = [np.linspace(lo[k], hi[k], n[k] + 1) if ext[k] > 0 else np.array([lo[k], lo[k]]) for k in range(3)]
    corners = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    flat = corners.reshape(-1, 3)
    shape = corners.shape[:3]
    blocked = np.zeros(tuple(n), dtype=bool)
    blockers: set[str] = set()

    def all8(m: np.ndarray) -> np.ndarray:
        return (
            m[:-1, :-1, :-1] & m[1:, :-1, :-1] & m[:-1, 1:, :-1] & m[:-1, :-1, 1:]
            & m[1:, 1:, :-1] & m[1:, :-1, 1:] & m[:-1, 1:, 1:] & m[1:, 1:, 1:]
        )

    for ob in cons.obstacles:
        dist = points_box_distance_np(flat, ob.lo, ob.hi).reshape(shape)
        near = dist < cons.clearance - tol  # convex set: all 8 corners inside => whole cell inside
        inside = np.ones(shape, dtype=bool)
        for k in range(3):
            ck = corners[..., k]
            inside &= (ck > ob.lo[k] + tol) & (ck < ob.hi[k] - tol)
        cell = all8(near) | all8(inside)
        if cell.any():
            blockers.add(ob.id)
        blocked |= cell

    free = ~blocked
    masks = []
    places = cons.mission_points()
    for _, p, _ in places:
        mask = np.zeros_like(free)
        mask[np.ix_(*_cells_containing(p, lo, h, n))] = True
        masks.append(mask & free)
    reach = masks[0].copy()
    waiting = list(range(1, len(places)))
    if not reach.any():
        return None  # cannot happen for a valid start; be conservative
    count = int(reach.sum())
    while True:
        for i in [i for i in waiting if (reach & masks[i]).any()]:
            reach |= masks[i]  # the route may pass from one cell to the next through the point itself
            waiting.remove(i)
        if not waiting:
            return None
        reach = _dilate(reach) & free
        new_count = int(reach.sum())
        if new_count == count:
            break
        count = new_count
    ids = ", ".join(sorted(blockers)) or "the obstacles"
    lost = places[waiting[0]][0]
    lost = "goal" if lost == "Goal" else lost
    return (
        f"Start and {lost} lie in different connected regions of a conservative over-approximation of the "
        f"free space ({n[0]}x{n[1]}x{n[2]} cells; a cell is removed only when every point in it is within "
        f"the {_g(cons.clearance)} m clearance of an obstacle or inside one). Obstacles {ids} together "
        f"with the clearance therefore separate start from {lost}."
    )
