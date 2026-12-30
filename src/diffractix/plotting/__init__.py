"""Optical plotting utilities; Matplotlib loads lazily on first render call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["plot", "plot_layout", "plot_field", "plot_spot", "plot_system"]


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        if error.name and error.name.split(".")[0] == "matplotlib":
            raise ImportError(
                'Plotting requires Matplotlib. Install it with python -m pip install matplotlib '
                'or python -m pip install "diffractix[plot]".'
            ) from error
        raise
    return plt


def plot(result: Any, ax: Any = None, *, show_elements: bool = True):
    """Plot a 2D optical bench layout of a simulation result.

    Parameters
    ----------
    result : SimulationResult
        The simulation result to plot.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Defaults to ``None``: a new figure and axes are created.
    show_elements : bool, optional
        Whether to draw and label optical elements. Defaults to ``True``.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    from .layout import plot_layout
    return plot_layout(result, ax=ax, show_labels=show_elements)


def plot_layout(
    result: Any,
    *,
    ax: Any = None,
    plane: str = "xz",
    show_labels: bool = True,
    show_beam: bool = True,
    title: str | None = None,
):
    """Plot a 2D optical bench schematic in world ``xz`` or ``yz`` coordinates [mm]."""
    from .layout import plot_layout as render
    return render(
        result,
        ax=ax,
        plane=plane,
        show_labels=show_labels,
        show_beam=show_beam,
        title=title,
    )


def plot_field(
    field: Any,
    *,
    ax: Any = None,
    mode: str = "irradiance",
    title: str | None = None,
):
    """Plot a 2D wave-optics ``Field`` (``irradiance``, ``amplitude``, or ``phase``)."""
    from .field import plot_field as render
    return render(field, ax=ax, mode=mode, title=title)


def plot_spot(
    state: Any,
    *,
    ax: Any = None,
    title: str | None = None,
):
    """Plot a transverse focal spot diagram for ``RayBundle``, ``GaussianBeam``, ``Field``, or ``MomentBeam``."""
    from .spot import plot_spot as render
    return render(state, ax=ax, title=title)


def plot_system(
    result: Any,
    *,
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
):
    """Render a 2-panel optical system dashboard (layout + final spot/field)."""
    from .dashboard import plot_system as render
    return render(result, figsize=figsize, save_path=save_path)
