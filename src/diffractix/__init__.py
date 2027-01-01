"""Diffractix: differentiable multi-fidelity optics and inverse design."""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("diffractix")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

# Core & units
from . import units
from .core import OpticalBase, cauchy, sellmeier

# Geometry
from .geometry import (
    Asphere,
    Conic,
    Cylinder,
    Frame,
    PlaneSurface,
    RelativePose,
    Sphere,
    Surface,
    SurfaceHit,
    Symmetry,
    ZernikeSurface,
)

# States & open family contract
from .states import (
    Beam,
    Beamlets,
    Diagnostics,
    Family,
    Field,
    GaussianBeam,
    ModalBeam,
    MomentBeam,
    OpticalState,
    PlaneWave,
    Polychromatic,
    Ray,
    RayBundle,
    families,
)

# Elements & public representation protocols
from .elements import (
    ABCD,
    GRIN,
    Aperture,
    BeamSplitter,
    CylindricalLens,
    DiffractionOrder,
    FieldMask,
    Filter,
    GaussianAperture,
    Grating,
    Interface,
    Jones,
    JonesMask,
    Mirror,
    OpticalElement,
    Paraxial2x2,
    Paraxial4x4,
    Periodic,
    PhaseGradient,
    Plane,
    Polarizer,
    Retarder,
    Space,
    ThinLens,
    parameter,
)

# Composites
from .composites import (
    Coating,
    CompositeElement,
    FourF,
    Slab,
    Telescope,
    ThickLens,
)

# Symbolic graph
from .graph import (
    ComplexParameter,
    Node,
    Parameter,
    Symbol,
    SymbolicControlFlowError,
)

# Systems and simulation
from .simulation import (
    Simulation,
    SimulationResult,
)
from .system import (
    AMBIENT_N,
    WAVELENGTH,
    Segment,
    SourceNode,
    System,
    SystemValidationError,
)

# Inverse design
from .solver import (
    Constraint,
    Objective,
    Optimizer,
    Solution,
    Solver,
)

__all__ = [
    # Core & units
    "OpticalBase",
    "units",
    "sellmeier",
    "cauchy",
    # Geometry
    "Frame",
    "RelativePose",
    "Surface",
    "SurfaceHit",
    "Symmetry",
    "PlaneSurface",
    "Sphere",
    "Cylinder",
    "Conic",
    "Asphere",
    "ZernikeSurface",
    # States & families
    "OpticalState",
    "Beam",
    "Family",
    "families",
    "Diagnostics",
    "PlaneWave",
    "GaussianBeam",
    "MomentBeam",
    "ModalBeam",
    "Beamlets",
    "Ray",
    "RayBundle",
    "Field",
    "Polychromatic",
    # Elements & public representation protocols
    "OpticalElement",
    "Paraxial2x2",
    "Paraxial4x4",
    "FieldMask",
    "JonesMask",
    "PhaseGradient",
    "Periodic",
    "parameter",
    "Space",
    "Plane",
    "BeamSplitter",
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
    # Composites
    "CompositeElement",
    "Coating",
    "FourF",
    "Slab",
    "ThickLens",
    "Telescope",
    # Graph
    "Node",
    "Parameter",
    "ComplexParameter",
    "Symbol",
    "SymbolicControlFlowError",
    # Systems & simulation
    "System",
    "Segment",
    "SourceNode",
    "SystemValidationError",
    "AMBIENT_N",
    "WAVELENGTH",
    "Simulation",
    "SimulationResult",
    # Inverse design
    "Solver",
    "Optimizer",
    "Objective",
    "Constraint",
    "Solution",
]
