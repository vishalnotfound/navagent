"""Visibility-graph planner.

Nodes are the start, the goal and points on the edges of every obstacle box
inflated by the planning clearance (plus wider "layers" for detours). Edges are
straight segments that keep the clearance, checked exactly and vectorised.
Dijkstra gives the shortest corridor; refinement then tightens it around the
rounded clearance zone. Alternatives come from re-running the search with a
penalty on edges near routes already found, and are refined under a guard that
keeps them distinct.
"""
from __future__ import annotations

import heapq
import math
from typing import Sequence

import numpy as np

from ..distinct import GENERATION_RADII_M, separation
from ..geometry import Point, points_to_polyline_distance_np, segments_box_distance_np
from .problem import PlanningProblem
from .refine import refine

LAYER_OFFSETS = (0.02, 1.0, 2.2)
EDGE_SPACING_M = 1.5
MAX_NODES = 650
PENALTY = 8.0
EDGE_CHUNK = 20000


def _ticks(a: float, b: float, spacing: float) -> list[float]:
    n = max(1, int(math.ceil((b - a) / spacing - 1e-9)))
    return [a + (b - a) * i / n for i in range(n + 1)]


def _box_edge_points(lo, hi, spacing: float) -> list[Point]:
    xs, ys, zs = (_ticks(lo[k], hi[k], spacing) for k in range(3))
    pts = []
    for x in xs:
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                pts.append((x, y, z))
    for y in ys:
        for x in (lo[0], hi[0]):
            for z in (lo[2], hi[2]):
                pts.append((x, y, z))
    for z in zs:
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                pts.append((x, y, z))
    return pts


def build_nodes(prob: PlanningProblem, layers=LAYER_OFFSETS, spacing=EDGE_SPACING_M, max_nodes=MAX_NODES) -> np.ndarray:
    nodes: list[Point] = [prob.start, prob.goal]
    seen = {tuple(round(v, 6) for v in p) for p in nodes}
    for layer in layers:
        if len(nodes) >= max_nodes:
            break
        for ob in prob.obstacles:
            r = prob.clearance + layer
            lo = tuple(v - r for v in ob.lo)
            hi = tuple(v + r for v in ob.hi)
            for p in _box_edge_points(lo, hi, spacing):
                q = prob.clamp(p)
                key = tuple(round(v, 6) for v in q)
                if key in seen:
                    continue
                seen.add(key)
                if prob.point_ok(q):
                    nodes.append(q)
    return np.asarray(nodes[: max(max_nodes, 2)], dtype=float)


def valid_edges(nodes: np.ndarray, prob: PlanningProblem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    I, J = np.triu_indices(len(nodes), 1)
    keep = np.ones(len(I), dtype=bool)
    for s in range(0, len(I), EDGE_CHUNK):
        sl = slice(s, s + EDGE_CHUNK)
        A, B = nodes[I[sl]], nodes[J[sl]]
        ok = np.ones(len(A), dtype=bool)
        for ob in prob.obstacles:
            ok &= segments_box_distance_np(A, B, ob.lo, ob.hi) >= prob.clearance - 1e-9
        keep[sl] = ok
    I, J = I[keep], J[keep]
    return I, J, np.linalg.norm(nodes[J] - nodes[I], axis=1)


def _dijkstra(n: int, I, J, W, s: int, g: int) -> list[int] | None:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, w in zip(I.tolist(), J.tolist(), W.tolist()):
        adj[i].append((j, w))
        adj[j].append((i, w))
    dist = [math.inf] * n
    prev = [-1] * n
    dist[s] = 0.0
    heap = [(0.0, s)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == g:
            break
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    if not math.isfinite(dist[g]):
        return None
    path = [g]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return path[::-1]


def _near(
    points: np.ndarray, refs: Sequence[Sequence[Point]], radius: float, ends: Sequence[Point] = ()
) -> np.ndarray:
    """Points within ``radius`` of a known route, ignoring the area around ``ends``
    (every route shares the start and goal, so being near them says nothing)."""
    near = np.zeros(len(points), dtype=bool)
    for r in refs:
        near |= points_to_polyline_distance_np(points, r) < radius
    for e in ends:
        near &= np.linalg.norm(points - np.asarray(e, dtype=float), axis=1) >= radius
    return near


def make_guard(refs: Sequence[Sequence[Point]], target: float):
    refs = [list(r) for r in refs]

    def guard(path) -> bool:
        return all(min(separation(path, r)) >= target for r in refs)

    return guard


def plan(
    prob: PlanningProblem,
    num_routes: int = 3,
    avoid: Sequence[Sequence[Point]] = (),
    radii: Sequence[float] = GENERATION_RADII_M,
    layers: Sequence[float] = LAYER_OFFSETS,
) -> list[list[Point]]:
    """Shortest route first, then up to ``num_routes - 1`` alternatives in new corridors."""
    if prob.empty:
        return []
    nodes = build_nodes(prob, layers)
    I, J, L = valid_edges(nodes, prob)
    if len(I) == 0:
        return []
    mids = 0.5 * (nodes[I] + nodes[J])
    found: list[list[Point]] = []
    for k in range(num_routes):
        refs = list(avoid) + found if k > 0 else []
        if not refs:
            idx = _dijkstra(len(nodes), I, J, L, 0, 1)
            if idx is None:
                break
            found.append(refine([tuple(float(v) for v in nodes[i]) for i in idx], prob.segment_ok, prob.clamp))
            continue
        chosen = None
        for radius in radii:  # prefer a clearly different corridor, then accept a closer one
            ends = (prob.start, prob.goal)
            near_nodes = _near(nodes, refs, radius, ends).astype(float)
            near_mid = _near(mids, refs, radius, ends).astype(float)
            W = L * (1.0 + PENALTY * (near_nodes[I] + near_nodes[J] + near_mid) / 3.0)
            idx = _dijkstra(len(nodes), I, J, W, 0, 1)
            if idx is None:
                continue
            raw = [tuple(float(v) for v in nodes[i]) for i in idx]
            guard = make_guard(refs, radius)
            if guard(raw):
                chosen = (raw, guard)
                break
        if chosen is None:
            break  # the search can no longer leave the known corridors
        found.append(refine(chosen[0], prob.segment_ok, prob.clamp, chosen[1]))
    return found
