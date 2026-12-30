"""Thin periodic diffraction grating element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement


@dataclass(eq=False, kw_only=True)
class Grating(OpticalElement):
    """Thin 1D periodic grating along ``x`` with lattice ``period`` [m] and Fourier ``orders``."""

    period: Node
    orders: tuple[tuple[int, complex], ...] = ((-1, 0.5), (1, 0.5))

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.period > 0, label=f"{self.label}: period > 0")

    @property
    def band_limited(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.TRANSLATIONAL_Y

    def lattice_period(self) -> tuple[Any, Any]:
        return (self.period, np.inf)

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        g_base = (2.0 * np.pi) / self.period
        total = xp.zeros_like(x, dtype=np.complex128)
        for m_ord, coeff in self.orders:
            total = total + coeff * xp.exp(1j * (m_ord * g_base) * x)
        return total
