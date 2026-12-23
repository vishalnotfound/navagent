"""Path post-processing: shortcutting and local length optimisation.

Every function takes ``ok(a, b)`` (is the straight segment a->b acceptable?) and
keeps every segment acceptable, so a valid input path stays valid. An optional
``guard(path)`` (used for alternative routes) must also stay true, which stops a
detour from being pulled back onto a route that was already found.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

from ..geometry import Point, path_length

OkFn = Callable[[Point, Point], bool]
ClampFn = Callable[[Point], Point]
GuardFn = Optional[Callable[[list], bool]]

_AXES = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))


def shortcut(path: Sequence[Point], ok: OkFn) -> list[Point]:
    """Greedy string pulling: from each waypoint jump to the farthest visible one."""
    pts = [tuple(p) for p in path]
    out = [pts[0]]
    i, n = 0, len(pts)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not ok(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def drop_redundant(path: Sequence[Point], ok: OkFn, guard: GuardFn = None) -> list[Point]:
    """Remove waypoints whose neighbours see each other (never lengthens the path)."""
    pts = [tuple(p) for p in path]
    changed = True
    while changed and len(pts) > 2:
        changed = False
        for i in range(1, len(pts) - 1):
            if ok(pts[i - 1], pts[i + 1]):
                trial = pts[:i] + pts[i + 1 :]
                if guard is None or guard(trial):
                    pts = trial
                    changed = True
                    break
    return pts


_PARAMS = (0.0, 0.5, 1.0)
WAYPOINT_COST = 0.0002  # a waypoint must save at least this share of the route length to be kept


def _at(a: Point, b: Point, t: float) -> Point:
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))


def partial_shortcut(
    path: Sequence[Point], ok: OkFn, guard: GuardFn = None, max_points: int = 24, max_passes: int = 30
) -> list[Point]:
    """Join points in the middle of two segments when the straight link is valid.

    Unlike waypoint-to-waypoint shortcutting this escapes kinks where two
    neighbouring waypoints block each other. Sub-segments of valid segments are
    valid, so only the new link needs checking.
    """
    pts = [tuple(p) for p in path]
    for _ in range(max_passes):
        best = None
        n = len(pts)
        along = [0.0]  # distance travelled at each waypoint
        for p, q in zip(pts, pts[1:]):
            along.append(along[-1] + math.dist(p, q))
        for i in range(n - 1):
            for j in range(i + 1, n - 1):
                for ti in _PARAMS[:-1]:
                    a = _at(pts[i], pts[i + 1], ti)
                    for tj in _PARAMS[1:]:
                        b = _at(pts[j], pts[j + 1], tj)
                        size = i + 1 + (ti > 0) + (tj < 1) + n - j - 1
                        if size > max_points:
                            continue
                        gain = along[j] + tj * (along[j + 1] - along[j]) - along[i] - ti * (along[i + 1] - along[i]) - math.dist(a, b)
                        if gain > 1e-6 and (best is None or gain > best[0]) and ok(a, b):
                            best = (gain, pts[: i + 1] + ([a] if ti > 0 else []) + ([b] if tj < 1 else []) + pts[j + 1 :])
        if best is None:
            break
        if guard is not None and not guard(best[1]):
            break
        pts = best[1]
    return pts


def densify(path: Sequence[Point], max_points: int) -> list[Point]:
    """Split the longest segments at their midpoints, up to ``max_points`` waypoints."""
    pts = [tuple(p) for p in path]
    budget = max_points - len(pts)
    if budget <= 0:
        return pts
    order = sorted(range(len(pts) - 1), key=lambda i: -math.dist(pts[i], pts[i + 1]))[:budget]
    split = set(order)
    out = [pts[0]]
    for i in range(len(pts) - 1):
        if i in split:
            a, b = pts[i], pts[i + 1]
            out.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2))
        out.append(pts[i + 1])
    return out


def _directions(a: Point, p: Point, b: Point, step: float):
    out = []
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    l2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2
    t = 0.0
    if l2 > 0:
        t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2
        t = min(max(t, 0.0), 1.0)
    q = (a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2])
    v = (q[0] - p[0], q[1] - p[1], q[2] - p[2])
    nv = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if nv > 1e-12:  # straighten towards the chord a-b
        out.append(((v[0] / nv, v[1] / nv, v[2] / nv), min(step, nv)))
    g = [0.0, 0.0, 0.0]
    for o in (a, b):
        d = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
        nd = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        if nd > 1e-12:
            for k in range(3):
                g[k] += d[k] / nd
    ng = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
    if ng > 1e-12:  # steepest descent of the local length
        out.append(((-g[0] / ng, -g[1] / ng, -g[2] / ng), step))
    out.extend((ax, step) for ax in _AXES)  # pattern moves let points slide along surfaces
    return out


def local_optimize(
    path: Sequence[Point],
    ok: OkFn,
    clamp: ClampFn,
    guard: GuardFn = None,
    min_step: float = 1e-3,
    max_evals: int = 40000,
) -> list[Point]:
    """Pattern search on the interior waypoints that only accepts shorter, valid moves."""
    pts = [tuple(p) for p in path]
    n = len(pts)
    if n <= 2:
        return pts
    longest = max(math.dist(pts[i], pts[i + 1]) for i in range(n - 1))
    total = path_length(pts)
    step = min(max(1.0, 0.05 * total), 0.25 * longest) if longest > 0 else min_step
    min_step = max(min_step, 5e-5 * total)
    evals = 0
    guard_failures = 0
    while step >= min_step and evals < max_evals:
        snapshot = list(pts)
        improved = False
        for i in range(1, n - 1):
            a, p, b = pts[i - 1], pts[i], pts[i + 1]
            cost = math.dist(a, p) + math.dist(p, b)
            for d, s in _directions(a, p, b, step):
                q = clamp((p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]))
                evals += 1
                if math.dist(a, q) + math.dist(q, b) < cost - 1e-10 and ok(a, q) and ok(q, b):
                    pts[i] = q
                    improved = True
                    break
        if improved and guard is not None and not guard(pts):
            pts = snapshot
            guard_failures += 1
            if guard_failures > 12:
                return pts
            step *= 0.5
            continue
        if not improved:
            step *= 0.5
    return pts


def _score(path: Sequence[Point], max_points: int = 20) -> float:
    bloat = 1.0 if len(path) > max_points else 0.0
    length = path_length(path)
    return length * (1.0 + bloat) + WAYPOINT_COST * max(10.0, math.dist(path[0], path[-1])) * len(path)


def refine(
    path: Sequence[Point],
    ok: OkFn,
    clamp: ClampFn,
    guard: GuardFn = None,
    max_points: int = 20,
) -> list[Point]:
    """Tighten a valid path: multi-start local optimisation, kink repair, one densify round.

    Two starts (the shortcut path and the raw path) avoid the local minima either
    one alone falls into; the best result by length plus a small per-waypoint
    cost wins, so routes stay short *and* compact.
    """
    raw = [tuple(p) for p in path]
    short = shortcut(raw, ok)
    starts = [short if guard is None or guard(short) else raw]
    if raw != starts[0]:
        starts.append(raw)
    best: list[Point] | None = None
    for start in starts:
        cand = _polish(start, ok, clamp, guard, max_points)
        if best is None or _score(cand, max_points) < _score(best, max_points) - 1e-9:
            best = cand
    assert best is not None
    return best


def _polish(start: list[Point], ok: OkFn, clamp: ClampFn, guard: GuardFn, max_points: int) -> list[Point]:
    cur = drop_redundant(local_optimize(start, ok, clamp, guard), ok, guard)
    repaired = partial_shortcut(cur, ok, guard, max_points)
    if repaired != cur:
        repaired = drop_redundant(local_optimize(repaired, ok, clamp, guard), ok, guard)
        if _score(repaired, max_points) < _score(cur, max_points) - 1e-9:
            cur = repaired
    for _ in range(2):  # densify rounds: extra waypoints let the path hug curved clearance zones
        if len(cur) >= max_points:
            break
        dense = densify(cur, min(max_points, 2 * len(cur) - 1))
        nxt = drop_redundant(local_optimize(dense, ok, clamp, guard), ok, guard)
        if _score(nxt, max_points) < _score(cur, max_points) - 1e-9:
            cur = nxt
        else:
            break
    return cur
