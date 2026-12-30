"""Parabolic gradient-index (GRIN) medium element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import abcd_4x4_from_2x2


@dataclass(eq=False, kw_only=True)
class GRIN(OpticalElement):
    """Parabolic gradient-index medium ``n(r) = n * (1 - 0.5 * g^2 * r^2)`` of length ``d``."""

    d: Node
    g: Node
    n: Node

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.d >= 0, label=f"{self.label}: d >= 0")
        self.require(self.g >= 0, label=f"{self.label}: g >= 0")
        self.require(self.n > 0, label=f"{self.label}: n > 0")

    @property
    def element_length(self) -> Node:
        return self.d

    @property
    def medium_in(self) -> Node:
        return self.n

    @property
    def medium_out(self) -> Node:
        return self.n

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.ROTATIONAL | Symmetry.SEPARABLE

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        gd = self.g * self.d
        cos_gd = xp.cos(gd)
        sin_gd = xp.sin(gd)
        small = xp.abs(self.g) < 1e-12
        g_safe = xp.where(small, 1.0, self.g)
        B = xp.where(small, self.d * (1.0 - (gd * gd) / 6.0), sin_gd / g_safe)
        C = -self.g * sin_gd
        return (cos_gd, B, C, cos_gd)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        return abcd_4x4_from_2x2(*self.paraxial_2x2(n, wavelength))
