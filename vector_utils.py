"""Helper utilities for vector plotting and simple linear-algebra helpers.

Place this file in the same folder as the notebook and then import from it:

    from vector_utils import (
        draw_arrow, setup_ax, set_equal_aspect_2d, rank_dim,
        angle_deg, draw_angle_arc, proj, normalize, set_axes_equal, draw_vec
    )

Docstring style: each function documents what it does, then an "Args:" section with
entries like "name - type : description" and a "Returns:" section only when a
value is returned.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

__all__ = [
    "draw_arrow",
    "setup_ax",
    "set_equal_aspect_2d",
    "rank_dim",
    "angle_deg",
    "draw_angle_arc",
    "proj",
    "normalize",
    "set_axes_equal",
    "draw_vec",
    "setup_3d_unit_box",
]


def draw_arrow(ax, v: np.ndarray, origin: Tuple[float, float] = (0.0, 0.0), label: Optional[str] = None, **quiver_kwargs):
    """Draw a 2D arrow on the axes from origin to origin + v.

    Args:
        ax - matplotlib.axes.Axes : 2D axes to draw on.
        v - array-like : 2-element vector to draw.
        origin - tuple[float, float] : (x, y) coordinates of the origin.
        label - str or None : Optional text label placed near the arrow tip.
        **quiver_kwargs - dict : Additional kwargs forwarded to ax.quiver.
    """
    v = np.asarray(v, dtype=float)
    ox, oy = origin
    ax.quiver(ox, oy, v[0], v[1], angles="xy", scale_units="xy", scale=1, **quiver_kwargs)
    if label is not None:
        ax.text(ox + v[0] * 0.9, oy + v[1] * 0.9, f" {label}", fontsize=9)


def setup_ax(ax, title: str, vectors: Iterable[np.ndarray]):
    """Configure a 2D axes for vector plotting (limits, grid, axes lines, title).

    Args:
        ax - matplotlib.axes.Axes : 2D axes to configure.
        title - str : Title string for the axes.
        vectors - Iterable[array-like] : Iterable of 2D vectors used to compute limits.
    """
    pts = [np.asarray([0.0, 0.0], dtype=float)]
    for vec in vectors:
        try:
            pts.append(np.asarray(vec, dtype=float))
        except Exception:
            continue

    if len(pts) == 0:
        pts = [np.array([0.0, 0.0])]

    M = np.max(np.vstack(pts), axis=0)
    m = np.min(np.vstack(pts), axis=0)
    pad = 0.5 + 0.15 * np.linalg.norm(M - m)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(min(-3, m[0] - pad), max(3, M[0] + pad))
    ax.set_ylim(min(-3, m[1] - pad), max(3, M[1] + pad))
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.axhline(0, linewidth=0.6)
    ax.axvline(0, linewidth=0.6)
    ax.set_title(title, fontsize=10)


def set_equal_aspect_2d(ax, pts: Iterable[np.ndarray]):
    """Set equal aspect ratio and symmetric limits for a 2D axes.

    Args:
        ax - matplotlib.axes.Axes : 2D axes to adjust.
        pts - Iterable[array-like] : Points or vectors used to determine plot limits.
    """
    pts = np.asarray(list(pts), dtype=float)
    if pts.size == 0:
        pts = np.array([[0.0, 0.0]])
    M = np.max(pts, axis=0)
    m = np.min(pts, axis=0)
    pad = 0.5 + 0.15 * np.linalg.norm(M - m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(min(-3, m[0] - pad), max(3, M[0] + pad))
    ax.set_ylim(min(-3, m[1] - pad), max(3, M[1] + pad))
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.axhline(0, linewidth=0.6)
    ax.axvline(0, linewidth=0.6)


def rank_dim(generators: Iterable[np.ndarray]) -> int:
    """Compute the rank (dimension) of the span of the provided vectors.

    Args:
        generators - Iterable[array-like] : Iterable of 1D arrays (generators) whose span is examined.

    Returns:
        int : The numeric rank (matrix rank) of the stacked generators.
    """
    gens = [np.asarray(g, dtype=float).ravel() for g in generators]
    if len(gens) == 0:
        return 0
    M = np.column_stack(gens)
    return int(np.linalg.matrix_rank(M))


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Return the (nonnegative) angle in degrees between vectors a and b.

    Args:
        a - array-like : First vector (may be complex).
        b - array-like : Second vector (may be complex).

    Returns:
        float : Angle in degrees in the interval [0, 180].
    """
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    denom = np.vdot(a, a) * np.vdot(b, b)
    if denom == 0:
        return 0.0
    num = np.vdot(a, b) * np.vdot(b, a)
    ratio = np.real(num / denom)
    ratio = max(0.0, min(1.0, ratio))
    cos_theta = np.sqrt(ratio)
    theta = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
    return float(theta)


def draw_angle_arc(ax, a: np.ndarray, b: np.ndarray, frac: float = 0.18, radius: Optional[float] = None, **patch_kwargs):
    """Draw a small arc (angle marker) between vectors a and b on a 2D axes.

    Args:
        ax - matplotlib.axes.Axes : 2D axes to draw on.
        a - array-like : First vector (real part used if complex).
        b - array-like : Second vector (real part used if complex).
        frac - float : Fraction of the smaller vector length to use as radius when radius is None.
        radius - float or None : Explicit radius in data units; if None computed from frac.
        **patch_kwargs - dict : Keyword args forwarded to matplotlib.patches.Arc (edgecolor, linewidth, alpha, ...).
    """
    va = np.asarray(a).astype(float)
    vb = np.asarray(b).astype(float)
    if np.iscomplexobj(va):
        va = va.real
    if np.iscomplexobj(vb):
        vb = vb.real

    ra = np.linalg.norm(va)
    rb = np.linalg.norm(vb)
    if ra == 0 or rb == 0:
        return
    if radius is None:
        radius = frac * min(ra, rb)

    angle1 = np.degrees(np.arctan2(va[1], va[0]))
    angle2 = np.degrees(np.arctan2(vb[1], vb[0]))

    a1 = angle1 % 360
    a2 = angle2 % 360
    diff = (a2 - a1) % 360
    if diff > 180:
        start = a2
        theta = (a1 - a2) % 360
    else:
        start = a1
        theta = diff

    arc = Arc((0.0, 0.0), width=2 * radius, height=2 * radius, angle=0.0, theta1=start, theta2=start + theta, **patch_kwargs)
    ax.add_patch(arc)

    mid_angle_rad = np.radians((start + theta / 2.0))
    tx = (radius * 1.1) * np.cos(mid_angle_rad)
    ty = (radius * 1.1) * np.sin(mid_angle_rad)
    try:
        theta_deg = angle_deg(a, b)
        ax.text(tx, ty, f"{theta_deg:.1f}°", fontsize=8, ha="center", va="center")
    except Exception:
        pass


def proj(u, v):
    """Projection of v onto u.

    Args:
        u - array-like : Vector to project onto.
        v - array-like : Vector being projected.

    Returns:
        ndarray : The projection of v onto u (same shape as u).
    """
    u, v = np.asarray(u, float), np.asarray(v, float)
    denom = np.dot(u, u)
    return np.zeros_like(u) if denom == 0 else (np.dot(v, u) / denom) * u


def normalize(v):
    """Normalize a vector (return a copy with unit norm).

    Args:
        v - array-like : Input vector.

    Returns:
        ndarray : Unit vector in the direction of v, or v unchanged if it is the zero vector.
    """
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n != 0 else v


def set_axes_equal(ax):
    """Make the 3D axes have equal scale so geometric shapes appear undistorted.

    Args:
        ax - mpl_toolkits.mplot3d.Axes3D : 3D axes to adjust in-place.
    """
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    centers = np.mean(limits, axis=1)
    max_range = np.max(np.ptp(limits, axis=1)) / 2
    for center, axis in zip(centers, [ax.set_xlim3d, ax.set_ylim3d, ax.set_zlim3d]):
        axis([center - max_range, center + max_range])


def draw_vec(ax, v, label=None, color=None, origin=(0, 0, 0), scale=0.7):
    """Draw a 3D arrow on the axes and label its tip optionally.

    Args:
        ax - mpl_toolkits.mplot3d.Axes3D : 3D axes to draw on.
        v - array-like : Vector to draw (length 3 expected).
        label - str or None : Optional label text placed near the arrow tip.
        color - color-like : Color for the arrow and label.
        origin - tuple[float, float, float] : Arrow origin point.
        scale - float : Scale factor applied to the drawn arrow for visibility.
    """
    o = np.asarray(origin, float)
    vv = np.asarray(v, float) * scale
    ax.quiver(o[0], o[1], o[2], vv[0], vv[1], vv[2], arrow_length_ratio=0.1, color=color or None)
    if label:
        tip = o + vv
        ax.text(tip[0], tip[1], tip[2], f" {label}", fontsize=9, color=color or "k")

def draw_axes_3d(ax, length=1.2, color="black"):
    """Draw 3D XYZ axes arrows on a 3D matplotlib axes.

    Args:
        ax - mpl_toolkits.mplot3d.Axes3D : axes to draw on.
        length - float : length of each axis arrow.
        color - str : color for the axis arrows and labels.
    """
    ax.quiver(0, 0, 0, length, 0, 0, color=color, linewidth=2)
    ax.text(length, 0, 0, "X", color=color, fontsize=10)

    ax.quiver(0, 0, 0, 0, length, 0, color=color, linewidth=2)
    ax.text(0, length, 0, "Y", color=color, fontsize=10)

    ax.quiver(0, 0, 0, 0, 0, length, color=color, linewidth=2)
    ax.text(0, 0, length, "Z", color=color, fontsize=10)


def setup_3d_unit_box(ax, title, show_axes=True):
    """Configure a simple 3D axes with unit box limits and ticks.

    Args:
        ax - mpl_toolkits.mplot3d.Axes3D : 3D axes to configure.
        title - str : Title for the axes.
        show_axes - bool : If True, draw visible XYZ axes arrows.
    """
    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)

    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_zticks(ticks)

    ax.grid(True, alpha=0.4)

    # Optional axis arrows
    if show_axes:
        draw_axes_3d(ax)