"""Shared numerical conversion and styling helpers for Diffractix plotting."""

from __future__ import annotations

from typing import Any

import numpy as np


# Clean scientific light-theme palette
PALETTE = {
    "bg": "#ffffff",
    "grid": "#cbd5e1",
    "spine": "#94a3b8",
    "text": "#0f172a",
    "muted": "#475569",
    "axis": "#94a3b8",
    "beam_fill": "#ef4444",
    "beam_edge": "#dc2626",
    "ray": "#2563eb",
    "wave": "#0d9488",
    "lens_fill": "#3b82f6",
    "lens_edge": "#1d4ed8",
    "mirror": "#0f766e",
    "mirror_back": "#64748b",
    "bs_fill": "#0ea5e9",
    "bs_edge": "#0369a1",
    "glass_fill": "#38bdf8",
    "glass_edge": "#0284c7",
    "aperture": "#1e293b",
    "detector": "#d97706",
    "plate": "#64748b",
    "source": "#dc2626",
    "rms": "#dc2626",
}


def to_numpy(value: Any, *, dtype: Any = float) -> np.ndarray:
    """Convert a concrete NumPy/JAX/Autograd array or scalar to a host ndarray."""
    while hasattr(value, "_value") or hasattr(value, "primal"):
        value = value._value if hasattr(value, "_value") else value.primal
    arr = np.asarray(value)
    if dtype is float and arr.dtype.kind == "c":
        if np.all(np.abs(arr.imag) < 1e-12):
            arr = arr.real
    return np.asarray(arr, dtype=dtype)


def to_float(value: Any) -> float:
    """Convert a concrete scalar to a Python float."""
    return float(to_numpy(value, dtype=float).reshape(()))


def try_float(value: Any) -> float | None:
    """Attempt to convert a value or Node to a finite Python float, returning None on failure."""
    if value is None:
        return None
    try:
        if hasattr(value, "evaluate"):
            value = value.evaluate()
        if value is None:
            return None
        val = to_float(value)
        return val if np.isfinite(val) else None
    except Exception:
        return None


def style_axes(ax: Any) -> None:
    """Apply crisp, publication-grade styling to a Matplotlib Axes."""
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(True, color=PALETTE["grid"], alpha=0.45, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(PALETTE["spine"])
        ax.spines[side].set_linewidth(0.85)
    ax.tick_params(colors=PALETTE["muted"], labelsize=9, length=3.5, width=0.8)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])


def frame_pos_mm(frame: Any) -> np.ndarray:
    """Return a Frame's 3D world position in millimetres as shape ``(3,)``."""
    return to_numpy(frame.position(), dtype=float) * 1e3


def frame_rot(frame: Any) -> np.ndarray:
    """Return a Frame's 3x3 world rotation matrix as a float ndarray."""
    return to_numpy(frame.rotation_matrix(), dtype=float)


def project_2d(vec3: np.ndarray, plane: str) -> np.ndarray:
    """Project 3D point(s) ``[..., 3]`` onto 2D ``(z, x)`` or ``(z, y)``."""
    t_idx = 0 if plane == "xz" else 1
    return np.stack([vec3[..., 2], vec3[..., t_idx]], axis=-1)
