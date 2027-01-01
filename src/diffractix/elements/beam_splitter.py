"""Four-port unitary beam splitter / beam combiner element."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..backend import xp
from ..geometry.symmetry import Symmetry
from ..graph import Node
from .element import OpticalElement


@dataclass(frozen=True)
class Port:
    """Named connection port on a multi-port element or source."""

    node: Any
    name: str


@dataclass(eq=False, kw_only=True)
class BeamSplitter(OpticalElement):
    """Unitary 4-port beam splitter / beam combiner.

    Scattering matrix mapping ``(in_a, in_b) -> (transmitted, reflected)``::

        S = [[ t,                r_ab ],
             [ r_ba,             t    ]]

    where ``t = sqrt(1 - R)``, ``r_ab = exp(i * phase) * sqrt(R)``, and
    ``r_ba = -exp(-i * phase) * sqrt(R)``. For the default ``phase = pi / 2``,
    ``r_ab = r_ba = i * sqrt(R)`` (symmetric 50/50 beam splitter). For any
    ``R in [0, 1]`` and real ``phase``, ``S^H @ S = I`` (exact energy conservation).

    Gaussian beams, moment beams and rays leave a reflecting port as from a flat mirror in the
    splitter plane: the transverse x axis, and the y component of the Jones vector,
    change sign. ``PlaneWave`` and ``Field`` states are only given the frame of
    the port.
    """

    R: Node = 0.5
    phase: Node = np.pi / 2
    angle: Node = np.pi / 4
    _paired_with: BeamSplitter | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        self.require(self.R >= 0, label=f"{self.label}: R >= 0")
        self.require(self.R <= 1, label=f"{self.label}: R <= 1")

    def reverse(self, *, label: str | None = None) -> BeamSplitter:
        """Create a return-pass handle sharing this physical beam splitter's parameters and 3D pose.

        Use this for retro-reflected layouts (e.g. a Michelson interferometer) where
        light passes through the same physical beam splitter twice.
        """
        rev = BeamSplitter(
            R=self.R,
            phase=self.phase,
            angle=self.angle,
            label=label or (f"{self.label}_return" if self.label else None),
        )
        object.__setattr__(rev, "_paired_with", self)
        return rev

    @property
    def symmetries(self) -> Symmetry:
        return Symmetry.UNIFORM

    # ------------------------------------------------------------------
    # Named ports for optical-graph wiring
    # ------------------------------------------------------------------

    @property
    def in_a(self) -> Port:
        """Primary input port (transmits to :attr:`transmitted`, reflects to :attr:`reflected`)."""
        return Port(self, "in_a")

    @property
    def in_b(self) -> Port:
        """Secondary input port (reflects to :attr:`transmitted`, transmits to :attr:`reflected`)."""
        return Port(self, "in_b")

    @property
    def transmitted(self) -> Port:
        """Primary output port: ``t * in_a + r_ab * in_b``."""
        return Port(self, "transmitted")

    @property
    def reflected(self) -> Port:
        """Secondary output port: ``r_ba * in_a + t * in_b``."""
        return Port(self, "reflected")

    # ------------------------------------------------------------------
    # Scattering coefficients (AD-safe at R = 0 and R = 1)
    # ------------------------------------------------------------------

    def scattering_coefficients(self) -> tuple[Any, Any, Any, Any]:
        """Return ``(t, r_ab, r_ba, t)`` for the unitary 2x2 scattering matrix."""
        one_minus_r = 1.0 - self.R
        pos_t = one_minus_r > 0.0
        t = xp.where(pos_t, xp.sqrt(xp.where(pos_t, one_minus_r, 1.0)), 0.0)

        pos_r = self.R > 0.0
        r0 = xp.where(pos_r, xp.sqrt(xp.where(pos_r, self.R, 1.0)), 0.0)

        e_pos = xp.cos(self.phase) + 1j * xp.sin(self.phase)
        e_neg = xp.cos(self.phase) - 1j * xp.sin(self.phase)
        r_ab = e_pos * r0
        r_ba = -e_neg * r0
        return (t, r_ab, r_ba, t)
