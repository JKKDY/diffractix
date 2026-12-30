"""High-level 2-panel optical system dashboard (bench layout + output spot/field)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import _pyplot
from .field import plot_field
from .layout import plot_layout
from .spot import plot_spot


def plot_system(
    result: Any,
    *,
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
):
    """Render a 2-panel optical system summary figure.

    - Left panel: 2D optical bench schematic via :func:`plot_layout`.
    - Right panel: final transverse beam visualization via :func:`plot_field`
      (for ``Field`` states) or :func:`plot_spot` (for ``GaussianBeam``,
      ``RayBundle``, ``MomentBeam``, etc.).

    Parameters
    ----------
    result : SimulationResult
        Concrete numerical simulation result.
    figsize : tuple of (float, float), optional
        Figure size ``(width, height)`` in inches. Defaults to ``(13.0, 4.8)``.
    save_path : str or pathlib.Path, optional
        If provided, saves a high-DPI PNG to this path.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, tuple of (Axes, Axes))
    """
    plt = _pyplot()
    if figsize is None:
        figsize = (13.0, 4.8)

    fig, (ax_layout, ax_final) = plt.subplots(
        1,
        2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [1.75, 1.0]},
        layout="constrained",
    )

    plot_layout(result, ax=ax_layout)

    final = result.final
    if hasattr(final, "psi") and hasattr(final, "x") and hasattr(final, "y"):
        plot_field(final, ax=ax_final, mode="irradiance")
    else:
        plot_spot(final, ax=ax_final)

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig, (ax_layout, ax_final)
