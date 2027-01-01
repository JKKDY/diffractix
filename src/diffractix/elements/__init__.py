"""Optical elements and public mathematical representation protocols."""

from ..core.base import parameter
from .abcd import ABCD
from .aperture import Aperture, GaussianAperture
from .beam_splitter import BeamSplitter, Port
from .cylindrical_lens import CylindricalLens
from .element import OpticalElement
from .filter import Filter
from .grating import DiffractionOrder, Grating
from .grin import GRIN
from .interface import Interface
from .jones import Jones, Polarizer, Retarder
from .mirror import Mirror
from .plane import Plane
from .protocols import (
    FieldMask,
    JonesMask,
    Paraxial2x2,
    Paraxial4x4,
    Periodic,
    PhaseGradient,
    abcd_4x4_from_2x2,
    abcd_identity_4x4,
    zero_offset_4,
)
from .space import Space
from .thin_lens import ThinLens

__all__ = [
    "OpticalElement",
    "parameter",
    # Public representation protocols
    "Paraxial2x2",
    "Paraxial4x4",
    "FieldMask",
    "JonesMask",
    "PhaseGradient",
    "Periodic",
    "abcd_4x4_from_2x2",
    "abcd_identity_4x4",
    "zero_offset_4",
    # Built-in elements
    "Space",
    "Plane",
    "BeamSplitter",
    "Port",
    "Interface",
    "Mirror",
    "ThinLens",
    "CylindricalLens",
    "Aperture",
    "GaussianAperture",
    "Filter",
    "Grating",
    "DiffractionOrder",
    "Polarizer",
    "Retarder",
    "Jones",
    "GRIN",
    "ABCD",
]
