"""Transverse focal spot diagram for RayBundle, GaussianBeam, Field, and MomentBeam."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _pyplot
from ._utils import PALETTE, style_axes, to_float, to_numpy
from .field import _prepare_cartesian_space_field, plot_field


def _plot_ray_spot(ax: Any, state: Any, title: str | None) -> None:
    rs = state.ray_state()
    X = to_numpy(rs.X, dtype=float)
    power = to_numpy(rs.power, dtype=float).reshape(-1)
    valid = getattr(state, "valid", None)
    if valid is not None:
        mask = to_numpy(valid, dtype=bool).reshape(-1)
        X = X[mask]
        power = power[mask]

    if X.shape[0] == 0:
        ax.text(
            0.5, 0.5, "No valid rays",
            transform=ax.transAxes, ha="center", va="center",
            color=PALETTE["muted"], fontsize=10,
        )
        style_axes(ax)
        ax.set_xlabel("x [µm]", fontsize=10)
        ax.set_ylabel("y [µm]", fontsize=10)
        ax.set_title(title or "Spot Diagram", loc="left", fontsize=11, fontweight="bold", pad=8)
        return

    x_um = X[:, 0] * 1e6
    y_um = X[:, 1] * 1e6
    w = np.maximum(power, 0.0)
    w_sum = float(np.sum(w))
    if w_sum > 0.0:
        cx = float(np.sum(w * x_um) / w_sum)
        cy = float(np.sum(w * y_um) / w_sum)
        rms = float(np.sqrt(np.sum(w * ((x_um - cx) ** 2 + (y_um - cy) ** 2)) / w_sum))
    else:
        cx = float(np.mean(x_um))
        cy = float(np.mean(y_um))
        rms = float(np.sqrt(np.mean((x_um - cx) ** 2 + (y_um - cy) ** 2)))

    r_um = np.hypot(x_um - cx, y_um - cy)
    # Color by power if non-uniform, otherwise by radial distance from centroid
    if power.size > 1 and float(np.ptp(power)) > 1e-6 * max(float(np.max(np.abs(power))), 1e-12):
        c_vals = power
        c_label = "Ray Power [a.u.]"
        cmap = "viridis"
    else:
        c_vals = r_um
        c_label = "Radius [µm]"
        cmap = "plasma"

    sc = ax.scatter(
        x_um,
        y_um,
        c=c_vals,
        cmap=cmap,
        s=26 if x_um.size <= 100 else 12,
        alpha=0.88,
        edgecolors="none",
        zorder=4,
    )
    cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(c_label, fontsize=9, color=PALETTE["text"])
    cbar.ax.tick_params(labelsize=8.5, colors=PALETTE["muted"])
    cbar.outline.set_edgecolor(PALETTE["spine"])
    cbar.outline.set_linewidth(0.75)

    # RMS spot circle
    if rms > 0.0:
        theta = np.linspace(0.0, 2.0 * np.pi, 160)
        ax.plot(
            cx + rms * np.cos(theta),
            cy + rms * np.sin(theta),
            color=PALETTE["rms"],
            linestyle="--",
            linewidth=1.4,
            label=f"RMS = {rms:.2f} µm",
            zorder=5,
        )

    # Centroid crosshair
    ax.scatter(
        [cx],
        [cy],
        marker="+",
        s=70,
        linewidths=1.4,
        color=PALETTE["text"],
        zorder=6,
        label=f"Centroid ({cx:.1f}, {cy:.1f}) µm",
    )

    style_axes(ax)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.18)
    ax.set_xlabel("x [µm]", fontsize=10)
    ax.set_ylabel("y [µm]", fontsize=10)
    ax.set_title(title or f"Spot Diagram ({x_um.size} rays)", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8, loc="best")


def _plot_ellipse_spot(
    ax: Any,
    cx_um: float,
    cy_um: float,
    cov_um2: np.ndarray,
    *,
    contour_label: str,
    title: str,
) -> None:
    """Plot a rotated 2D beam ellipse given center [µm] and 2x2 covariance/semi-axis matrix [µm²]."""
    cov_sym = 0.5 * (cov_um2 + cov_um2.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eigvals = np.maximum(eigvals, 0.0)
    semi = np.sqrt(eigvals)
    # Sort major axis first
    order = np.argsort(semi)[::-1]
    semi = semi[order]
    eigvecs = eigvecs[:, order]

    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    unit_circle = np.vstack([semi[0] * np.cos(theta), semi[1] * np.sin(theta)])
    pts = eigvecs @ unit_circle
    ex = cx_um + pts[0]
    ey = cy_um + pts[1]

    ax.fill(ex, ey, facecolor=PALETTE["beam_fill"], alpha=0.18, edgecolor="none", zorder=2)
    ax.plot(ex, ey, color=PALETTE["beam_edge"], linewidth=1.8, label=contour_label, zorder=4)

    # Principal axes
    for k in range(2):
        v = semi[k] * eigvecs[:, k]
        ax.plot(
            [cx_um - v[0], cx_um + v[0]],
            [cy_um - v[1], cy_um + v[1]],
            color=PALETTE["muted"],
            linestyle=":",
            linewidth=1.0,
            alpha=0.8,
            zorder=3,
        )

    ax.scatter([cx_um], [cy_um], marker="+", s=65, linewidths=1.3, color=PALETTE["text"], zorder=5)

    angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    if abs(semi[0] - semi[1]) <= 1e-3 * max(semi[0], 1e-9):
        info = f"w = {semi[0]:.2f} µm"
    else:
        info = f"w₁ = {semi[0]:.2f} µm\nw₂ = {semi[1]:.2f} µm\nθ = {angle_deg:.1f}°"
    ax.text(
        0.04,
        0.95,
        info,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        color=PALETTE["text"],
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#ffffff",
            "edgecolor": PALETTE["grid"],
            "alpha": 0.9,
        },
        zorder=6,
    )

    pad = max(1.45 * semi[0], 1.0)
    ax.set_xlim(cx_um - pad, cx_um + pad)
    ax.set_ylim(cy_um - pad, cy_um + pad)
    style_axes(ax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [µm]", fontsize=10)
    ax.set_ylabel("y [µm]", fontsize=10)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)


def _plot_gaussian_spot(ax: Any, state: Any, title: str | None) -> None:
    st = state.numeric() if hasattr(state, "numeric") else state
    Q_inv = to_numpy(st.Q_inv, dtype=complex)
    wl = to_float(st.wavelength)
    n = to_float(st.n)
    M_I = -(np.pi * n / wl) * np.imag(Q_inv)
    M_I_inv = np.linalg.inv(M_I)
    centroid = (
        to_numpy(st.centroid, dtype=float)
        if getattr(st, "centroid", None) is not None
        else np.zeros(4, dtype=float)
    )
    cx_um = float(centroid[0]) * 1e6
    cy_um = float(centroid[1]) * 1e6
    cov_um2 = M_I_inv * 1e12  # m² -> µm²
    _plot_ellipse_spot(
        ax,
        cx_um,
        cy_um,
        cov_um2,
        contour_label="1/e² beam contour",
        title=title or "Gaussian Beam Spot (1/e²)",
    )


def _plot_moment_spot(ax: Any, state: Any, title: str | None) -> None:
    st = state.numeric() if hasattr(state, "numeric") else state
    V = to_numpy(st.V, dtype=float)
    centroid = (
        to_numpy(st.centroid, dtype=float)
        if getattr(st, "centroid", None) is not None
        else np.zeros(4, dtype=float)
    )
    cx_um = float(centroid[0]) * 1e6
    cy_um = float(centroid[1]) * 1e6
    # ISO 11146 2-sigma beam matrix: 4 * V_spatial
    cov_um2 = 4.0 * V[:2, :2] * 1e12
    _plot_ellipse_spot(
        ax,
        cx_um,
        cy_um,
        cov_um2,
        contour_label="2σ second-moment contour",
        title=title or "Moment Beam Spot (2σ)",
    )


def _plot_field_spot(ax: Any, state: Any, title: str | None) -> None:
    cart = _prepare_cartesian_space_field(state)
    plot_field(cart, ax=ax, mode="irradiance", title=title or "Focal Spot Irradiance")

    # Zoom to the beam region if beam_width and centroid are well-defined
    try:
        c = to_numpy(cart.centroid, dtype=float) * 1e3
        bw = to_numpy(cart.beam_width, dtype=float) * 1e3
        x_mm = to_numpy(cart.x, dtype=float) * 1e3
        y_mm = to_numpy(cart.y, dtype=float) * 1e3
        r_zoom = 3.5 * float(max(bw[0], bw[1]))
        if np.isfinite(r_zoom) and r_zoom > 0:
            x_lo = max(float(x_mm[0]), float(c[0]) - r_zoom)
            x_hi = min(float(x_mm[-1]), float(c[0]) + r_zoom)
            y_lo = max(float(y_mm[0]), float(c[1]) - r_zoom)
            y_hi = min(float(y_mm[-1]), float(c[1]) + r_zoom)
            if x_hi > x_lo and y_hi > y_lo:
                ax.set_xlim(x_lo, x_hi)
                ax.set_ylim(y_lo, y_hi)
    except Exception:
        pass


def _plot_sampled_field_spot(ax: Any, state: Any, title: str | None) -> None:
    hint = state.grid_hint()
    xs = np.linspace(hint.x_bounds[0], hint.x_bounds[1], 96)
    ys = np.linspace(hint.y_bounds[0], hint.y_bounds[1], 96)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    raw = to_numpy(state.sample_field(X, Y), dtype=complex)
    if raw.ndim > 2:
        irr = np.sum(np.abs(raw) ** 2, axis=tuple(range(raw.ndim - 2)))
    else:
        irr = np.abs(raw) ** 2 if np.iscomplexobj(raw) else np.real(raw)
    extent = [xs[0] * 1e3, xs[-1] * 1e3, ys[0] * 1e3, ys[-1] * 1e3]
    im = ax.imshow(irr, origin="lower", extent=extent, aspect="equal", cmap="inferno")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Irradiance [a.u.]", fontsize=9, color=PALETTE["text"])
    cbar.formatter.set_powerlimits((-2, 3))
    cbar.ax.yaxis.offsetText.set_fontsize(8)
    style_axes(ax)
    ax.grid(False)
    ax.set_xlabel("x [mm]", fontsize=10)
    ax.set_ylabel("y [mm]", fontsize=10)
    ax.set_title(title or f"{type(state).__name__} Spot", loc="left", fontsize=11, fontweight="bold", pad=8)


def plot_spot(
    state: Any,
    *,
    ax: Any = None,
    title: str | None = None,
):
    """Plot a transverse focal spot diagram for any concrete optical state.

    - ``RayBundle`` / ``Ray``: scatter of valid ray hits in ``(x [µm], y [µm])``
      colored by power or radius, with RMS spot circle and centroid crosshair.
    - ``GaussianBeam``: exact rotated astigmatic ``1/e²`` ellipse in ``(x [µm], y [µm])``.
    - ``MomentBeam``: rotated ``2σ`` second-moment ellipse in ``(x [µm], y [µm])``.
    - ``Field``: 2D irradiance map zoomed to the beam region.

    Parameters
    ----------
    state : OpticalState
        Concrete optical state at the plane of interest (e.g. ``result.final``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If ``None``, a new figure and axes are created.
    title : str, optional
        Custom axes title.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    plt = _pyplot()
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(5.4, 4.8), layout="constrained")
    else:
        fig = ax.figure

    if hasattr(state, "ray_state"):
        _plot_ray_spot(ax, state, title)
    elif hasattr(state, "Q_inv") and np.ndim(getattr(state, "Q_inv", None)) == 2:
        _plot_gaussian_spot(ax, state, title)
    elif hasattr(state, "psi") and hasattr(state, "x") and hasattr(state, "y"):
        _plot_field_spot(ax, state, title)
    elif hasattr(state, "V"):
        _plot_moment_spot(ax, state, title)
    elif hasattr(state, "sample_field") and hasattr(state, "grid_hint"):
        _plot_sampled_field_spot(ax, state, title)
    else:
        raise TypeError(
            f"plot_spot() does not support state of type {type(state).__name__}."
        )

    return fig, ax
