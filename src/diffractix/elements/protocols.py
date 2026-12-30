"""Public mathematical representation protocols for optical elements.

An :class:`OpticalElement` advertises whichever physical representations it
supports by implementing any subset of these protocols directly:

- :class:`Paraxial2x2` — 1D first-order ``(A, B, C, D)`` transfer matrix
- :class:`Paraxial4x4` — 2D/3D first-order ``(M_4x4, s_4)`` in physical ``[x, y, theta_x, theta_y]``
- :class:`FieldMask` — local scalar ``T(x, y, wavelength)`` or ``2x2`` matrix ``M(x, y, wavelength)``
- :class:`JonesMask` — local ``2x2`` polarization matrix ``J(x, y, wavelength)``
- :class:`PhaseGradient` — analytic local phase gradient ``(dphi/dx, dphi/dy)`` for geometric rays
- :class:`Periodic` — periodic lattice spacing ``(px, py)`` for Bloch reductions
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..backend import xp
from ..graph import InputNode


def _is_unset(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, InputNode):
        return value.node is None
    return False


def zero_offset_4() -> Any:
    """Zero 4-vector affine misalignment offset ``[dx, dy, dtheta_x, dtheta_y]``."""
    return xp.array([0.0, 0.0, 0.0, 0.0])


def abcd_identity_4x4() -> tuple[Any, Any]:
    """4x4 identity matrix and zero affine offset."""
    M = xp.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return M, zero_offset_4()


def abcd_4x4_from_2x2(A: Any, B: Any, C: Any, D: Any) -> tuple[Any, Any]:
    """Promote an isotropic 2x2 ``(A, B, C, D)`` matrix to 4x4 physical-angle form."""
    z = 0.0 * (A + B + C + D)
    row0 = xp.stack([A, z, B, z])
    row1 = xp.stack([z, A, z, B])
    row2 = xp.stack([C, z, D, z])
    row3 = xp.stack([z, C, z, D])
    return xp.stack([row0, row1, row2, row3]), zero_offset_4()


@runtime_checkable
class Paraxial2x2(Protocol):
    """1D first-order ray-transfer matrix ``(A, B, C, D)`` in physical ``[x, theta]``."""

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        """Return ``(A, B, C, D)`` for medium index ``n`` and vacuum ``wavelength``."""
        ...


@runtime_checkable
class Paraxial4x4(Protocol):
    """2D/3D first-order ray-transfer matrix in physical ``[x, y, theta_x, theta_y]``.

    Returns ``(M_4x4, s_4)`` where ``s_4`` is the constant affine misalignment
    offset ``[dx, dy, dtheta_x, dtheta_y]``.
    """

    def paraxial_4x4(self, n: Any, wavelength: Any) -> tuple[Any, Any]:
        """Return ``(M_4x4, s_4)`` for medium index ``n`` and vacuum ``wavelength``."""
        ...


@runtime_checkable
class JonesMask(Protocol):
    """Local ``2x2`` polarization matrix (uniform if ``Symmetry.UNIFORM in el.symmetries``)."""

    def jones(self, x: Any, y: Any, wavelength: Any) -> Any:
        """Evaluate ``2x2`` Jones matrix at ``(x, y)`` for vacuum ``wavelength``."""
        ...


@runtime_checkable
class FieldMask(Protocol):
    """Local scalar ``T(x, y)`` or ``2x2`` matrix ``M(x, y)`` mask on a surface."""

    @property
    def band_limited(self) -> bool:
        """``False`` signals the compiler to insert spectral projection ``Q_Omega``."""
        ...

    def mask(self, x: Any, y: Any, wavelength: Any) -> Any:
        """Evaluate local transmission mask at ``(x, y)`` for vacuum ``wavelength``."""
        ...


@runtime_checkable
class PhaseGradient(Protocol):
    """Optional analytic phase gradient ``(dphi/dx, dphi/dy)`` for geometric rays."""

    def phase_gradient(self, x: Any, y: Any, wavelength: Any) -> tuple[Any, Any]:
        """Return ``(dphi/dx, dphi/dy)`` [rad/m] at ``(x, y)``."""
        ...


@runtime_checkable
class Periodic(Protocol):
    """Periodic lattice spacing for Bloch reductions."""

    def lattice_period(self) -> tuple[Any, Any]:
        """Return ``(px, py)`` [m] lattice periods."""
        ...


def is_identity_element(element: Any) -> bool:
    """Return True if ``element`` is a pure zero-effect observation probe (e.g. ``Plane``)."""
    return (
        element.is_probe
        and not element.is_propagation
        and element.interface_branch is None
        and not isinstance(element, (FieldMask, JonesMask, PhaseGradient))
    )


__all__ = [
    "Paraxial2x2",
    "Paraxial4x4",
    "JonesMask",
    "FieldMask",
    "PhaseGradient",
    "Periodic",
    "zero_offset_4",
    "abcd_identity_4x4",
    "abcd_4x4_from_2x2",
    "is_identity_element",
]
