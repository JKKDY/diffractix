"""Hard-edge and soft Gaussian aperture elements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import _is_unset, abcd_4x4_from_2x2


@dataclass(eq=False, kw_only=True)
class Aperture(OpticalElement):
    """Hard circular (``radius``) or rectangular (``width``, ``height``) clear aperture."""

    radius: Node | None = None
    width: Node | None = None
    height: Node | None = None

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        has_r = not _is_unset(self.radius)
        has_wh = not _is_unset(self.width) or not _is_unset(self.height)
        if has_r and has_wh:
            raise ValueError("Aperture accepts either radius or (width, height), not both.")
        if not has_r and not has_wh:
            raise ValueError("Aperture requires either radius or width/height.")
        if has_r:
            self.require(self.radius > 0, label=f"{self.label}: radius > 0")
        if not _is_unset(self.width):
            self.require(self.width > 0, label=f"{self.label}: width > 0")
        if not _is_unset(self.height):
            self.require(self.height > 0, label=f"{self.label}: height > 0")

    @property
    def band_limited(self) -> bool:
        return False

    @property
    def symmetries(self) -> Symmetry:
        if not _is_unset(self.radius):
            return Symmetry.ROTATIONAL
        return Symmetry.MIRROR_X | Symmetry.MIRROR_Y | Symmetry.SEPARABLE

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        if not _is_unset(self.radius):
            inside = (x * x + y * y) <= (self.radius * self.radius)
        else:
            inside = xp.ones_like(x, dtype=bool)
            if not _is_unset(self.width):
                inside = inside & (xp.abs(x) <= 0.5 * self.width)
            if not _is_unset(self.height):
                inside = inside & (xp.abs(y) <= 0.5 * self.height)
        return xp.where(inside, 1.0, 0.0)


@dataclass(eq=False, kw_only=True)
class GaussianAperture(OpticalElement):
    """Soft Gaussian amplitude aperture ``T(r) = exp(-r^2 / a^2)``."""

    a: Node

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.a > 0, label=f"{self.label}: a > 0")

    @property
    def band_limited(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL | Symmetry.SEPARABLE

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        # Under e^{-i omega t} with q = z + i z_R (Im(q) > 0, Im(1/q) < 0):
        # C = -i * wavelength / (pi * n * a^2)
        c = -1j * wavelength / (np.pi * n * self.a * self.a)
        return (1.0, 0.0, c, 1.0)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_4x4_from_2x2(*self.paraxial_2x2(n, wavelength))

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        return xp.exp(-(x * x + y * y) / (self.a * self.a))
