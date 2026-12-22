"""Exact geometry for points, segments, polylines and axis-aligned boxes.

The scalar helpers work on plain tuples and are exact up to floating point; the
``*_np`` helpers are vectorised NumPy versions for bulk work (roadmap edges,
clearance fields, route separation).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Point = tuple[float, float, float]
Vec = Sequence[float]


def as_point(v: Vec) -> Point:
    return (float(v[0]), float(v[1]), float(v[2]))


def path_length(waypoints: Sequence[Vec]) -> float:
    return sum(math.dist(waypoints[i], waypoints[i + 1]) for i in range(len(waypoints) - 1))


def point_box_distance(p: Vec, lo: Vec, hi: Vec) -> float:
    """Euclidean distance from point ``p`` to the closed box [lo, hi] (0 inside)."""
    s = 0.0
    for k in range(3):
        v = p[k]
        if v < lo[k]:
            e = lo[k] - v
        elif v > hi[k]:
            e = v - hi[k]
        else:
            continue
        s += e * e
    return math.sqrt(s)


def _sq_at(a: Vec, d: Vec, t: float, lo: Vec, hi: Vec) -> float:
    s = 0.0
    for k in range(3):
        v = a[k] + t * d[k]
        if v < lo[k]:
            e = lo[k] - v
        elif v > hi[k]:
            e = v - hi[k]
        else:
            continue
        s += e * e
    return s


def segment_box_distance(a: Vec, b: Vec, lo: Vec, hi: Vec) -> float:
    """Exact minimum distance between the segment [a, b] and the box [lo, hi].

    Along the segment the squared distance to the box is a convex, piecewise
    quadratic function of the segment parameter t. Its pieces only change where a
    coordinate crosses a box face, so evaluating those breakpoints plus the
    stationary point of every piece yields the exact minimum (no sampling).
    """
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ts = [0.0, 1.0]
    for k in range(3):
        dk = d[k]
        if dk != 0.0:
            for bound in (lo[k], hi[k]):
                t = (bound - a[k]) / dk
                if 0.0 < t < 1.0:
                    ts.append(t)
    ts.sort()
    best = min(_sq_at(a, d, t, lo, hi) for t in ts)
    if best == 0.0:
        return 0.0
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        if t1 - t0 <= 1e-15:
            continue
        tm = 0.5 * (t0 + t1)
        num = den = 0.0
        for k in range(3):
            v = a[k] + tm * d[k]
            if v < lo[k]:
                bound = lo[k]
            elif v > hi[k]:
                bound = hi[k]
            else:
                continue
            num += d[k] * (a[k] - bound)
            den += d[k] * d[k]
        if den > 0.0:
            t = min(max(-num / den, t0), t1)
            s = _sq_at(a, d, t, lo, hi)
            if s < best:
                best = s
    return math.sqrt(best)


def box_box_distance(lo1: Vec, hi1: Vec, lo2: Vec, hi2: Vec) -> float:
    """Distance between two closed boxes (a cheap lower bound for segment checks)."""
    s = 0.0
    for k in range(3):
        gap = max(lo2[k] - hi1[k], lo1[k] - hi2[k], 0.0)
        s += gap * gap
    return math.sqrt(s)


# --------------------------------------------------------------------------- numpy


def points_box_distance_np(points: np.ndarray, lo: Vec, hi: Vec) -> np.ndarray:
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    ex = np.maximum(lo_a - points, 0.0) + np.maximum(points - hi_a, 0.0)
    return np.sqrt((ex * ex).sum(axis=-1))


def segments_box_distance_np(A: np.ndarray, B: np.ndarray, lo: Vec, hi: Vec) -> np.ndarray:
    """Vectorised, exact version of :func:`segment_box_distance` for N segments."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n = len(A)
    if n == 0:
        return np.zeros(0)
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    D = B - A
    with np.errstate(divide="ignore", invalid="ignore"):
        t_lo = (lo_a - A) / D
        t_hi = (hi_a - A) / D
    bps = np.concatenate([np.zeros((n, 1)), np.ones((n, 1)), t_lo, t_hi], axis=1)
    bps = np.where(np.isfinite(bps), np.clip(bps, 0.0, 1.0), 0.0)
    bps.sort(axis=1)
    t0, t1 = bps[:, :-1], bps[:, 1:]
    tm = 0.5 * (t0 + t1)
    P = A[:, None, :] + tm[..., None] * D[:, None, :]
    below = P < lo_a
    above = P > hi_a
    active = below | above
    bound = np.where(below, lo_a, hi_a)
    Dk = np.broadcast_to(D[:, None, :], P.shape)
    with np.errstate(invalid="ignore"):
        num = np.where(active, Dk * (A[:, None, :] - bound), 0.0).sum(axis=-1)
        den = np.where(active, Dk * Dk, 0.0).sum(axis=-1)
        ts = np.where(den > 0.0, -num / np.where(den > 0.0, den, 1.0), tm)
    ts = np.clip(ts, t0, t1)
    T = np.concatenate([bps, ts], axis=1)
    Q = A[:, None, :] + T[..., None] * D[:, None, :]
    ex = np.maximum(lo_a - Q, 0.0) + np.maximum(Q - hi_a, 0.0)
    return np.sqrt((ex * ex).sum(axis=-1).min(axis=1))


def sample_polyline(waypoints: Sequence[Vec], step: float = 0.02) -> np.ndarray:
    """Points along a polyline, at most ``step`` apart, including every waypoint."""
    W = np.asarray(waypoints, dtype=float)
    parts = [W[:1]]
    for a, b in zip(W[:-1], W[1:]):
        length = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(length / step - 1e-12)))
        t = np.arange(1, n + 1, dtype=float)[:, None] / n
        parts.append(a + t * (b - a))
    return np.concatenate(parts, axis=0)


def points_to_polyline_distance_np(points: np.ndarray, waypoints: Sequence[Vec], chunk: int = 4096) -> np.ndarray:
    """Exact distance from each point to the (continuous) polyline."""
    P = np.asarray(points, dtype=float)
    W = np.asarray(waypoints, dtype=float)
    A = W[:-1]
    AB = W[1:] - A
    L2 = (AB * AB).sum(axis=1)
    L2s = np.where(L2 > 0.0, L2, 1.0)
    AAB = (A * AB).sum(axis=1)
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        Q = P[s : s + chunk]
        t = (Q @ AB.T - AAB) / L2s  # projection of every point on every segment
        np.clip(t, 0.0, 1.0, out=t)
        best = None
        for k in range(3):
            e = Q[:, k, None] - A[None, :, k] - t * AB[None, :, k]
            e *= e
            best = e if best is None else best + e
        out[s : s + chunk] = np.sqrt(best.min(axis=1))
    return out
