"""2D wave-optics Field visualization (irradiance, amplitude, phase)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _pyplot
from ._utils import PALETTE, style_axes, to_numpy


def _prepare_cartesian_space_field(field: Any) -> Any:
    """Ensure a Field is numeric, Cartesian, and in the spatial domain."""
    state = field.numeric() if hasattr(field, "numeric") else field
    if getattr(state, "layout", "cartesian") == "radial":
        state = state.to_cartesian()
    if getattr(state, "domain", "space") != "space":
        state = state.to_domain("space")
    return state


def plot_field(
    field: Any,
    *,
    ax: Any = None,
    mode: str = "irradiance",
    title: str | None = None,
):
    """Plot a 2D wave-optics ``Field`` on physical ``(x [mm], y [mm])`` axes.

    Handles both Cartesian and radial (promoted via ``to_cartesian()``) fields
    as well as multi-mode incoherent ``Field`` states.

    Parameters
    ----------
    field : Field
        Concrete wave-optics field state.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If ``None``, a new figure and axes are created.
    mode : {"irradiance", "amplitude", "phase"}, optional
        Quantity to display. Defaults to ``"irradiance"``.
    title : str, optional
        Custom axes title.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    if mode not in ("irradiance", "amplitude", "phase"):
        raise ValueError(
            f"mode must be 'irradiance', 'amplitude', or 'phase'; got {mode!r}."
        )

    plt = _pyplot()
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(5.6, 4.8), layout="constrained")
    else:
        fig = ax.figure

    state = _prepare_cartesian_space_field(field)
    x_mm = to_numpy(state.x, dtype=float) * 1e3
    y_mm = to_numpy(state.y, dtype=float) * 1e3
    psi = to_numpy(state.psi, dtype=complex)

    # Normalize psi shape to (K, P, Ny, Nx)
    if psi.ndim == 2:
        psi = psi[None, None, :, :]
    elif psi.ndim == 3:
        psi = psi[:, None, :, :]

    extent = [float(x_mm[0]), float(x_mm[-1]), float(y_mm[0]), float(y_mm[-1])]

    if mode == "irradiance":
        try:
            data = to_numpy(state.irradiance, dtype=float)
            cbar_label = "Irradiance [W/m²]"
        except Exception:
            data = np.sum(np.abs(psi) ** 2, axis=(0, 1))
            cbar_label = "Intensity [a.u.]"
        cmap = "inferno"
        vmin, vmax = 0.0, None
        default_title = "Field Irradiance"
    elif mode == "amplitude":
        try:
            irr = to_numpy(state.irradiance, dtype=float)
            data = np.sqrt(np.maximum(irr, 0.0))
        except Exception:
            data = np.sqrt(np.sum(np.abs(psi) ** 2, axis=(0, 1)))
        cmap = "viridis"
        cbar_label = "Field Amplitude [a.u.]"
        vmin, vmax = 0.0, None
        default_title = "Field Amplitude"
    else:
        # Pick dominant (mode, polarization) component for phase display
        energies = np.sum(np.abs(psi) ** 2, axis=(-2, -1))
        k_idx, p_idx = np.unravel_index(int(np.argmax(energies)), energies.shape)
        comp = psi[k_idx, p_idx]
        data = np.angle(comp)
        cmap = "twilight"
        cbar_label = "Phase [rad]"
        vmin, vmax = -np.pi, np.pi
        default_title = "Field Phase"

    im = ax.imshow(
        data,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=9, color=PALETTE["text"])
    cbar.formatter.set_powerlimits((-2, 3))
    cbar.ax.yaxis.offsetText.set_fontsize(8)
    cbar.ax.tick_params(labelsize=8.5, colors=PALETTE["muted"])
    cbar.outline.set_edgecolor(PALETTE["spine"])
    cbar.outline.set_linewidth(0.75)

    style_axes(ax)
    ax.grid(False)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(PALETTE["spine"])
        ax.spines[side].set_linewidth(0.85)

    ax.set_xlabel("x [mm]", fontsize=10)
    ax.set_ylabel("y [mm]", fontsize=10)
    ax.set_title(title or default_title, loc="left", fontsize=11, fontweight="bold", pad=8)

    return fig, ax
