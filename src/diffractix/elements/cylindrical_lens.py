"""Ideal thin cylindrical or astigmatic lens element."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node, Parameter, walk_ast
from .element import OpticalElement
from .protocols import zero_offset_4


@dataclass(eq=False, kw_only=True)
class CylindricalLens(OpticalElement):
    """Thin astigmatic lens with principal focal lengths ``fx, fy`` rotated by ``angle`` [rad]."""

    fx: Node = np.inf
    fy: Node = np.inf
    angle: Node = 0.0

    @property
    def band_limited(self) -> bool:
        return True

    @property
    def symmetries(self) -> Symmetry:
        if isinstance(self.angle, Node):
            if any(isinstance(n, Parameter) and n.is_variable for n in walk_ast([self.angle])):
                return Symmetry.NONE
        try:
            ang = float(self.angle.value) if hasattr(self.angle, "value") else float(self.angle)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return Symmetry.NONE
        if abs(ang) < 1e-15:
            return Symmetry.MIRROR_X | Symmetry.MIRROR_Y | Symmetry.SEPARABLE
        return Symmetry.NONE

    def _power_matrix(self) -> tuple[Any, Any, Any]:
        px = xp.where(xp.isinf(self.fx), 0.0, 1.0 / xp.where(xp.isinf(self.fx), 1.0, self.fx))
        py = xp.where(xp.isinf(self.fy), 0.0, 1.0 / xp.where(xp.isinf(self.fy), 1.0, self.fy))
        c = xp.cos(self.angle)
        s = xp.sin(self.angle)
        cxx = c * c * px + s * s * py
        cyy = s * s * px + c * c * py
        cxy = c * s * (px - py)
        return cxx, cxy, cyy

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        cxx, cxy, cyy = self._power_matrix()
        z = 0.0 * (cxx + cxy + cyy)
        o = 1.0 + z
        row0 = xp.stack([o, z, z, z])
        row1 = xp.stack([z, o, z, z])
        row2 = xp.stack([-cxx, -cxy, o, z])
        row3 = xp.stack([-cxy, -cyy, z, o])
        return xp.stack([row0, row1, row2, row3]), zero_offset_4()

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        cxx, cxy, cyy = self._power_matrix()
        k = (2.0 * np.pi) / wavelength
        quad = cxx * x * x + 2.0 * cxy * x * y + cyy * y * y
        return xp.exp(-0.5j * k * quad)

    def phase_gradient(self, x: Any, y: Any, wavelength: Any) -> tuple[Any, Any]:
        cxx, cxy, cyy = self._power_matrix()
        k = (2.0 * np.pi) / wavelength
        return (-k * (cxx * x + cxy * y), -k * (cxy * x + cyy * y))
