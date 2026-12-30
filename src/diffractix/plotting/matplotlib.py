"""Compatibility wrapper delegating ``plot()`` to ``plot_layout()``."""

from __future__ import annotations

from typing import Any

from .layout import plot_layout


def plot(result: Any, ax: Any = None, *, show_elements: bool = True):
    """Plot a 2D optical bench schematic of ``result``."""
    return plot_layout(result, ax=ax, show_labels=show_elements)
