"""Diffractix: differentiable multi-fidelity optics and inverse design."""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("diffractix")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

# Core & units
from . import units
from .core import OpticalBase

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
    Port,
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

# Systems, compiler, and simulation
from .compiler import CompileContext, compile_system
from .simulation import (
    CompiledStage,
    Simulation,
    SimulationResult,
    SimulationResultView,
)
from .system import (
    AMBIENT_N,
    WAVELENGTH,
    Connection,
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
    "Port",
    "Interface",
    "Mirror",
    "ThinLens",
    "CylindricalLens",
    "Aperture",
    "GaussianAperture",
    "Filter",
    "Grating",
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
    # Systems, compiler & simulation
    "CompileContext",
    "compile_system",
    "System",
    "Segment",
    "SourceNode",
    "Connection",
    "SystemValidationError",
    "AMBIENT_N",
    "WAVELENGTH",
    "CompiledStage",
    "Simulation",
    "SimulationResult",
    "SimulationResultView",
    # Inverse design
    "Solver",
    "Optimizer",
    "Objective",
    "Constraint",
    "Solution",
]
