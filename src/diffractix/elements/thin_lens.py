"""Ideal thin spherical lens element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import abcd_4x4_from_2x2


@dataclass(eq=False, kw_only=True)
class ThinLens(OpticalElement):
    """An ideal thin spherical lens with focal length ``f`` [m]."""

    f: Node

    @property
    def band_limited(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL | Symmetry.SEPARABLE

    def validate(self):
        super().validate()
        try:
            focal_length = self.f.value
        except (AttributeError, RuntimeError):
            return
        if focal_length == 0:
            raise ValueError("ThinLens focal length f must not be zero.")

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (1.0, 0.0, -1.0 / self.f, 1.0)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_4x4_from_2x2(1.0, 0.0, -1.0 / self.f, 1.0)

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        k = (2.0 * np.pi) / wavelength
        return xp.exp(-1j * k * (x * x + y * y) / (2.0 * self.f))

    def phase_gradient(self, x: Any, y: Any, wavelength: Any) -> tuple[Any, Any]:
        k = (2.0 * np.pi) / wavelength
        factor = -k / self.f
        return (factor * x, factor * y)
