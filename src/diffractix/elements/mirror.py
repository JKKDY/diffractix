"""Reflective mirror element."""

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
class Mirror(OpticalElement):
    """A flat or curved mirror surface.

    ``R`` is the concave focusing radius (positive for a concave mirror facing
    the incoming beam, i.e., sag curvature ``c = -1 / R``).
    """

    R: Node | None = None
    surface: Surface | None = None
    reflectivity: Node = 1.0

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        r_given = self.R.node is not None
        if r_given and self.surface is not None:
            raise ValueError("Mirror accepts either R or surface, not both.")
        if r_given:
            self.surface = Sphere(R=-self.R)
        elif self.surface is None:
            self.surface = PlaneSurface()
        self.require(self.reflectivity >= 0, label=f"{self.label}: reflectivity >= 0")
        self.require(self.reflectivity <= 1, label=f"{self.label}: reflectivity <= 1")

    @property
    def interface_branch(self) -> Literal["t", "r"]:
        return "r"

    @property
    def reflects_axis(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        return self.surface.symmetries if self.surface is not None else Symmetry.UNIFORM

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        c_mat = self.surface.curvature()
        return (1.0, 0.0, 2.0 * c_mat[0, 0], 1.0)

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        c_mat = self.surface.curvature()
        z = 0.0 * c_mat[0, 0]
        o = 1.0 + z
        row0 = xp.stack([o, z, z, z])
        row1 = xp.stack([z, o, z, z])
        row2 = xp.stack([2.0 * c_mat[0, 0], 2.0 * c_mat[0, 1], o, z])
        row3 = xp.stack([2.0 * c_mat[1, 0], 2.0 * c_mat[1, 1], z, o])
        return xp.stack([row0, row1, row2, row3]), zero_offset_4()
