"""Family-agnostic multi-fidelity compiler spine."""

from .compile import (
    build_atomic_ir,
    compile_system,
    lower_to_simulation,
    partition_by_family,
    register_all_roots,
)
from .context import CompileContext
from .flatten import ResolvedLeaf, ResolvedSystem, flatten_and_resolve
from .fuse import collapse_flat_stacks, fuse_masks, fuse_spaces_and_identities
from .ir import (
    AtomicNode,
    CompositeMaskNode,
    EnterNode,
    FlatStackNode,
    IRNode,
    IRSegment,
)

__all__ = [
    "AtomicNode",
    "CompileContext",
    "CompositeMaskNode",
    "EnterNode",
    "FlatStackNode",
    "IRNode",
    "IRSegment",
    "ResolvedLeaf",
    "ResolvedSystem",
    "build_atomic_ir",
    "collapse_flat_stacks",
    "compile_system",
    "flatten_and_resolve",
    "fuse_masks",
    "fuse_spaces_and_identities",
    "lower_to_simulation",
    "partition_by_family",
    "register_all_roots",
]
