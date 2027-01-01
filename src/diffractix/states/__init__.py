"""Optical states, protocols, built-in beam representations, and families."""

from . import families
from .beamlets import BeamletFamily, Beamlets, beamlet_family
from .family import Family
from .field import Field, FieldFamily, field_family
from .gaussian import GaussianBeam, GaussianFamily, gaussian_family
from .modal import ModalBeam, ModalFamily, modal_family
from .moment import MomentBeam, MomentFamily, moment_family
from .plane_wave import PlaneWave, PlaneWaveFamily, plane_wave_family
from .polychromatic import Polychromatic
from .protocols import (
    BeamletLike,
    BeamletState,
    Diagnostics,
    FieldGridHint,
    FieldLike,
    GaussianLike,
    GaussianState,
    ModalLike,
    ModalState,
    MomentLike,
    MomentState,
    PlaneWaveLike,
    PlaneWaveState,
    RayLike,
    RayState,
)
from .ray import Ray
from .ray_bundle import RayBundle, RayFamily, ray_family
from .state import Beam, OpticalState

__all__ = [
    # Base & contract
    "OpticalState",
    "Beam",
    "Family",
    "families",
    # Concrete states
    "PlaneWave",
    "GaussianBeam",
    "MomentBeam",
    "ModalBeam",
    "Beamlets",
    "Ray",
    "RayBundle",
    "Field",
    "Polychromatic",
    # Family classes & singletons
    "PlaneWaveFamily",
    "GaussianFamily",
    "MomentFamily",
    "ModalFamily",
    "BeamletFamily",
    "RayFamily",
    "FieldFamily",
    "plane_wave_family",
    "gaussian_family",
    "moment_family",
    "modal_family",
    "beamlet_family",
    "ray_family",
    "field_family",
    # State structs & protocols
    "GaussianState",
    "PlaneWaveState",
    "MomentState",
    "ModalState",
    "BeamletState",
    "RayState",
    "FieldGridHint",
    "Diagnostics",
    "FieldLike",
    "GaussianLike",
    "PlaneWaveLike",
    "MomentLike",
    "ModalLike",
    "BeamletLike",
    "RayLike",
]
