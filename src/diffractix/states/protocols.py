"""Open State Protocols and frozen carrier structs for propagation families."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable


@dataclass(frozen=True)
class GaussianState:
    """Numeric Gaussian beam state in physical [x, y, theta_x, theta_y] coordinates."""

    Q_inv: Any
    centroid: Any
    amplitude: Any
    jones: Any | None = None


@dataclass(frozen=True)
class PlaneWaveState:
    """Numeric plane-wave state."""

    kx: Any
    ky: Any
    amplitude: Any
    jones: Any | None = None


@dataclass(frozen=True)
class MomentState:
    """Numeric second-moment (M^2) covariance state in physical [x, y, theta_x, theta_y]."""

    V: Any
    centroid: Any
    power: Any


@dataclass(frozen=True)
class ModalState:
    """Numeric Hermite-Gaussian or Laguerre-Gaussian modal state."""

    coeffs: Any
    basis: Literal["hg", "lg"]
    qx: Any
    qy: Any
    jones: Any | None = None


@dataclass(frozen=True)
class BeamletState:
    """Numeric coherent Gaussian beamlet decomposition state."""

    origins: Any
    directions: Any
    Q_inv: Any
    amplitudes: Any
    opl: Any
    jones: Any | None = None


@dataclass(frozen=True)
class RayState:
    """Numeric geometric ray-bundle state."""

    X: Any
    d: Any
    opl: Any
    power: Any
    jones: Any | None = None


@dataclass(frozen=True)
class FieldGridHint:
    """Spatial and spectral bounds used to sample an arbitrary FieldLike state."""

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    max_freq: float


@dataclass(frozen=True)
class Diagnostics:
    """Diagnostic metadata and validity flags emitted by a compiled stage."""

    method: str = ""
    approximations: tuple[str, ...] = ()
    valid: bool = True
    grad_valid: bool = True
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@runtime_checkable
class FieldLike(Protocol):
    """Protocol for any state that can be sampled onto a transverse field grid."""

    def sample_field(self, x: Any, y: Any) -> Any:
        """Evaluate complex field amplitude(s) at transverse coordinates `(x, y)`."""
        ...

    def grid_hint(self) -> FieldGridHint:
        """Return spatial bounds and maximum transverse spatial frequency."""
        ...


@runtime_checkable
class GaussianLike(Protocol):
    """Protocol for states convertible to `GaussianState`."""

    def gaussian_state(self) -> GaussianState:
        ...


@runtime_checkable
class PlaneWaveLike(Protocol):
    """Protocol for states convertible to `PlaneWaveState`."""

    def plane_wave_state(self) -> PlaneWaveState:
        ...


@runtime_checkable
class MomentLike(Protocol):
    """Protocol for states convertible to `MomentState`."""

    def moment_state(self) -> MomentState:
        ...


@runtime_checkable
class ModalLike(Protocol):
    """Protocol for states convertible to `ModalState`."""

    def modal_state(self) -> ModalState:
        ...


@runtime_checkable
class BeamletLike(Protocol):
    """Protocol for states convertible to `BeamletState`."""

    def beamlet_state(self) -> BeamletState:
        ...


@runtime_checkable
class RayLike(Protocol):
    """Protocol for states convertible to `RayState`."""

    def ray_state(self) -> RayState:
        ...
