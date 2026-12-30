"""Grouped namespace of built-in propagation families (``diffractix.families``)."""

from .beamlets import beamlet_family as beamlet
from .field import field_family as field
from .gaussian import gaussian_family as gaussian
from .modal import modal_family as modal
from .moment import moment_family as moment
from .plane_wave import plane_wave_family as plane_wave
from .ray_bundle import ray_family as ray

__all__ = [
    "plane_wave",
    "gaussian",
    "moment",
    "modal",
    "beamlet",
    "field",
    "ray",
]
