"""3D lattice planners: any-angle grid A* and maximum-clearance (maximin) search.

The lattice spans the allowed region with ~20k nodes and a 26-neighbourhood. A
node is usable only if its clearance exceeds the planning clearance by half the
longest lattice edge, which guarantees (distance is 1-Lipschitz) that every
lattice edge between usable nodes keeps the clearance. Paths are then
shortcut and refined with exact segment checks.
"""
from __future__ import annotations

import heapq
import math
import threading
from collections import OrderedDict
from typing import Sequence

import numpy as np

from ..distinct import GENERATION_RADII_M
from ..geometry import Point, points_box_distance_np
from .problem import PlanningProblem
from .refine import refine
from .roadmap import _near, make_guard

TARGET_NODES = 20000
PENALTY = 8.0
_OFFSETS = [(di, dj, dk) for di in (-1, 0, 1) for dj in (-1, 0, 1) for dk in (-1, 0, 1) if (di, dj, dk) != (0, 0, 0)]


class Lattice:
    """Regular grid with one layer of unusable padding nodes around it, so that
    neighbour lookups are plain index offsets without any bounds checks."""

    def __init__(self, prob: PlanningProblem, target_nodes: int = TARGET_NODES):
        lo = np.asarray(prob.lo, dtype=float)
        hi = np.asarray(prob.hi, dtype=float)
        ext = np.maximum(hi - lo, 0.0)
        active = ext > 1e-9
        if active.any():
            vol = float(np.prod(ext[active]))
            h = (vol / target_nodes) ** (1.0 / int(active.sum()))
        else:
            h = 1.0
        counts = [int(max(1, round(ext[k] / h))) + 1 if active[k] else 1 for k in range(3)]
        self.spacing = [float(ext[k]) / (counts[k] - 1) if counts[k] > 1 else 0.0 for k in range(3)]
        self.edge_max = math.sqrt(sum(s * s for s in self.spacing))
        axes, inner = [], []
        for k in range(3):
            core = np.linspace(lo[k], hi[k], counts[k]) if counts[k] > 1 else np.array([lo[k]])
            axes.append(np.concatenate([[lo[k]], core, [hi[k]]]))
            inner.append(np.concatenate([[False], np.ones(counts[k], dtype=bool), [False]]))
        self.shape = tuple(n + 2 for n in counts)
        self.coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        self.coords_list = [tuple(p) for p in self.coords.tolist()]
        inside = np.logical_and.reduce(np.meshgrid(*inner, indexing="ij")).reshape(-1)
        D = np.full(len(self.coords), np.inf)
        for ob in prob.obstacles:
            D = np.minimum(D, points_box_distance_np(self.coords, ob.lo, ob.hi))
        D[~inside] = -np.inf  # never usable
        self.D = D
        _, ny, nz = self.shape
        self.steps = []  # (index offset, length) of the 26 neighbours
        for di, dj, dk in _OFFSETS:
            length = math.sqrt((di * self.spacing[0]) ** 2 + (dj * self.spacing[1]) ** 2 + (dk * self.spacing[2]) ** 2)
            if length > 0:
                self.steps.append((di * ny * nz + dj * nz + dk, length))

    def connect(self, p: Point, allowed: np.ndarray, prob: PlanningProblem, prefer_clearance: bool = False) -> int | None:
        d = np.linalg.norm(self.coords - np.asarray(p), axis=1)
        for radius in (2.5 * self.edge_max, 5.0 * self.edge_max):
            cand = np.nonzero(allowed & (d <= radius))[0]
            if prefer_clearance:
                cand = cand[np.lexsort((d[cand], -self.D[cand]))]
            else:
                cand = cand[np.argsort(d[cand])]
            for u in cand[:60].tolist():
                if prob.segment_ok(p, self.coords_list[u]):
                    return u
        return None


_CACHE: "OrderedDict[tuple, Lattice]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def get_lattice(prob: PlanningProblem) -> Lattice:
    key = prob.key()
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    lat = Lattice(prob)
    with _CACHE_LOCK:
        _CACHE[key] = lat
        while len(_CACHE) > 4:
            _CACHE.popitem(last=False)
    return lat


def astar(lat: Lattice, s: int, g: int, allowed: list, penalty: list | None = None) -> list[int] | None:
    to_goal = np.linalg.norm(lat.coords - lat.coords[g], axis=1).tolist()
    steps = lat.steps
    best = {s: 0.0}
    prev = {s: -1}
    heap = [(to_goal[s], 0.0, s)]
    closed = bytearray(len(to_goal))
    push, pop, inf = heapq.heappush, heapq.heappop, math.inf
    while heap:
        _, gc, u = pop(heap)
        if closed[u]:
            continue
        if u == g:
            path = [g]
            while prev[path[-1]] != -1:
                path.append(prev[path[-1]])
            return path[::-1]
        closed[u] = 1
        pu = penalty[u] if penalty is not None else 0.0
        for off, ln in steps:
            v = u + off
            if not allowed[v] or closed[v]:
                continue
            ng = gc + (ln if penalty is None else ln * (1.0 + 0.5 * (pu + penalty[v])))
            if ng < best.get(v, inf):
                best[v] = ng
                prev[v] = u
                push(heap, (ng + to_goal[v], ng, v))
    return None


def bottleneck(lat: Lattice, s: int, g: int, allowed: np.ndarray) -> float | None:
    """Largest clearance B such that s and g connect through nodes with D >= B.

    Nodes leave the heap in order of decreasing bottleneck, so the first time a node
    is reached is already the best way to reach it.
    """
    D = lat.D.tolist()
    open_ = bytearray(allowed.astype(np.uint8).tobytes())
    heap = [(-D[s], s)]
    open_[s] = 0
    while heap:
        nb, u = heapq.heappop(heap)
        if u == g:
            return -nb
        for off, _ in lat.steps:
            v = u + off
            if open_[v]:
                open_[v] = 0
                heapq.heappush(heap, (max(nb, -D[v]), v))
    return None


def _usable(lat: Lattice, prob: PlanningProblem) -> np.ndarray:
    return lat.D >= prob.clearance + 0.5 * lat.edge_max


def _with_ends(prob: PlanningProblem, lat: Lattice, idx: list[int]) -> list[Point]:
    pts = [prob.start] + [lat.coords_list[i] for i in idx] + [prob.goal]
    out = [pts[0]]
    for p in pts[1:]:
        if math.dist(p, out[-1]) > 1e-9:
            out.append(p)
    return out


def plan_grid(
    prob: PlanningProblem,
    num_routes: int = 3,
    avoid: Sequence[Sequence[Point]] = (),
    radii: Sequence[float] = GENERATION_RADII_M,
) -> list[list[Point]]:
    """Grid A* (shortest), then penalised re-runs for alternatives."""
    if prob.empty:
        return []
    lat = get_lattice(prob)
    usable = _usable(lat, prob)
    s = lat.connect(prob.start, usable, prob)
    g = lat.connect(prob.goal, usable, prob)
    if s is None or g is None:
        return []
    allowed = usable.tolist()
    found: list[list[Point]] = []
    for k in range(num_routes):
        refs = list(avoid) + found if k > 0 else []
        if not refs:
            idx = astar(lat, s, g, allowed)
            if idx is None:
                break
            found.append(refine(_with_ends(prob, lat, idx), prob.segment_ok, prob.clamp))
            continue
        chosen = None
        for radius in (r * prob.scale for r in radii):
            penalty = (PENALTY * _near(lat.coords, refs, radius, (prob.start, prob.goal))).tolist()
            idx = astar(lat, s, g, allowed, penalty)
            if idx is None:
                continue
            raw = _with_ends(prob, lat, idx)
            guard = make_guard(refs, radius)
            if guard(raw):
                chosen = (raw, guard)
                break
        if chosen is None:
            break
        found.append(refine(chosen[0], prob.segment_ok, prob.clamp, chosen[1]))
    return found


def _maximin_route(lat: Lattice, prob: PlanningProblem, allowed: np.ndarray) -> list[Point] | None:
    s = lat.connect(prob.start, allowed, prob, prefer_clearance=True)
    g = lat.connect(prob.goal, allowed, prob, prefer_clearance=True)
    if s is None or g is None:
        return None
    b = bottleneck(lat, s, g, allowed)
    if b is None:
        return None
    idx = astar(lat, s, g, (allowed & (lat.D >= b - 1e-9)).tolist())
    return None if idx is None else _with_ends(prob, lat, idx)


def plan_max_clearance(
    prob: PlanningProblem,
    num_routes: int = 3,
    avoid: Sequence[Sequence[Point]] = (),
    radii: Sequence[float] = GENERATION_RADII_M,
) -> list[list[Point]]:
    """Maximise the minimum clearance (maximin path), then shorten it without losing clearance."""
    if prob.empty:
        return []
    lat = get_lattice(prob)
    usable = _usable(lat, prob)
    found: list[list[Point]] = []
    for k in range(num_routes):
        refs = list(avoid) + found if k > 0 else []
        chosen = None
        for radius in [r * prob.scale for r in radii] if refs else (None,):
            allowed = usable.copy()
            if radius is not None:
                allowed &= ~_near(lat.coords, refs, radius, (prob.start, prob.goal))
            raw = _maximin_route(lat, prob, allowed)
            if raw is None:
                continue
            guard = make_guard(refs, radius) if radius is not None else None
            if guard is None or guard(raw):
                chosen = (raw, guard)
                break
        if chosen is None:
            break
        raw, guard = chosen
        keep = max(prob.clearance, prob.route_clearance(raw) - 1e-9)

        def ok(a, c, _keep=keep):
            return prob.segment_ok(a, c, clearance=_keep)

        found.append(refine(raw, ok, prob.clamp, guard))
    return found
