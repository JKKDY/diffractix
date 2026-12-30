"""Dielectric refractive interface element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..backend import xp
from ..geometry import PlaneSurface, Sphere, Surface
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement
from .protocols import zero_offset_4


@dataclass(eq=False, kw_only=True)
class Interface(OpticalElement):
    """A flat or curved boundary between media ``n1`` and ``n2``."""

    n1: Node
    n2: Node
    R: Node | None = None
    surface: Surface | None = None

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        r_given = self.R.node is not None
        if r_given and self.surface is not None:
            raise ValueError("Interface accepts either R or surface, not both.")
        if r_given:
            self.surface = Sphere(R=self.R)
        elif self.surface is None:
            self.surface = PlaneSurface()
        self.require(self.n1 > 0, label=f"{self.label}: n1 > 0")
        self.require(self.n2 > 0, label=f"{self.label}: n2 > 0")

    @property
    def medium_in(self) -> Node:
        return self.n1

    @property
    def medium_out(self) -> Node:
        return self.n2

    @property
    def interface_branch(self) -> Literal["t", "r"]:
        return "t"

    @property
    def symmetries(self) -> Symmetry:
        return self.surface.symmetries if self.surface is not None else Symmetry.UNIFORM

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        c_mat = self.surface.curvature()
        c = c_mat[0, 0]
        return (1.0, 0.0, (self.n1 - self.n2) * c / self.n2, self.n1 / self.n2)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        c_mat = self.surface.curvature()
        scale = (self.n1 - self.n2) / self.n2
        d_val = self.n1 / self.n2
        z = 0.0 * (d_val + c_mat[0, 0])
        o = 1.0 + z
        row0 = xp.stack([o, z, z, z])
        row1 = xp.stack([z, o, z, z])
        row2 = xp.stack([scale * c_mat[0, 0], scale * c_mat[0, 1], d_val, z])
        row3 = xp.stack([scale * c_mat[1, 0], scale * c_mat[1, 1], z, d_val])
        return xp.stack([row0, row1, row2, row3]), zero_offset_4()
