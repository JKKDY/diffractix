from dataclasses import dataclass
from typing import Any

import pytest

from diffractix import Symmetry, parameter
from diffractix.compiler import CompileContext
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import (
    FieldMask,
    JonesMask,
    Paraxial2x2,
    Paraxial4x4,
    Periodic,
    PhaseGradient,
)
from diffractix.geometry import Sphere
from diffractix.graph import (
    ASTCycleError,
    InputNode,
    Node,
    Parameter,
    Symbol,
    UnresolvedInputError,
    UnsupportedNodeError,
    compile_graph,
)


@dataclass(eq=False, kw_only=True)
class DummyElement(OpticalElement):

    x: Node
    metadata: str = "test"

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (1.0, self.x, 0.0, 1.0)

    @property
    def element_length(self):
        return self.x


@dataclass(eq=False, kw_only=True)
class ExplicitParameterElement(OpticalElement):

    gain: float = parameter(2.0)
    metadata: str = "test"

    def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
        return (self.gain, 0.0, 0.0, 1.0)


@dataclass(eq=False, kw_only=True)
class ValidationElement(OpticalElement):
    length_value: object = 0.0
    medium_in_value: object | None = None
    medium_out_value: object | None = None
    extra: Node | None = None

    @property
    def element_length(self):
        return self.length_value

    @property
    def medium_in(self):
        return self.medium_in_value

    @property
    def medium_out(self):
        return self.medium_out_value


class UnsupportedTestNode(Node):
    pass


# ---------------------
# PARAMETER DECLARATION
# ---------------------

def test_node_annotation_declares_parameter():
    element = DummyElement(x=2.0)

    assert element.parameter_names == ("x",)
    assert isinstance(element.x, InputNode)
    assert isinstance(element.x.node, Parameter)
    assert element.x.value == 2.0


def test_parameter_helper_declares_parameter():
    element = ExplicitParameterElement()

    assert element.parameter_names == ("gain",)
    assert isinstance(element.gain, InputNode)
    assert isinstance(element.gain.node, Parameter)
    assert element.gain.value == 2.0


def test_ordinary_fields_remain_ordinary_python_values():
    element = DummyElement(x=1.0, metadata="hello")

    assert element.metadata == "hello"
    assert not isinstance(element.metadata, InputNode)


def test_node_union_annotation_declares_parameter():

    @dataclass(eq=False, kw_only=True)
    class OptionalParameterElement(OpticalElement):

        x: Node | None = None

        def paraxial_2x2(self, n: Any, wavelength: Any) -> tuple[Any, Any, Any, Any]:
            return (1.0, 0.0, 0.0, 1.0)

    element = OptionalParameterElement()

    assert element.parameter_names == ("x",)
    assert isinstance(element.x, InputNode)
    assert element.x.node is None


# ------
# LABELS
# ------

def test_automatic_labels_are_unique():
    first = DummyElement(x=1.0)
    second = DummyElement(x=1.0)

    assert first.label.startswith("DummyElement")
    assert second.label.startswith("DummyElement")
    assert first.label != second.label


def test_explicit_label_is_preserved():
    element = DummyElement(x=1.0, label="Test Element")

    assert element.label == "Test Element"


# ------------------
# ELEMENT PROPERTIES
# ------------------

def test_refractive_index_defaults_to_none():
    element = DummyElement(x=1.0)

    assert element.refractive_index is None


def test_element_structural_defaults_and_protocol_membership():
    @dataclass(eq=False, kw_only=True)
    class BareElement(OpticalElement):
        pass

    bare = BareElement()
    assert bare.element_length == 0.0
    assert bare.medium_in is None
    assert bare.medium_out is None
    assert bare.refractive_index is None
    assert bare.symmetries is Symmetry.NONE
    assert bare.is_probe is False
    assert bare.is_propagation is False
    assert bare.reflects_axis is False
    assert bare.interface_branch is None
    for proto in (Paraxial2x2, Paraxial4x4, FieldMask, JonesMask, PhaseGradient, Periodic):
        assert not isinstance(bare, proto)

    dummy = DummyElement(x=1.0)
    assert isinstance(dummy, Paraxial2x2)
    assert not isinstance(dummy, Paraxial4x4)


# ----------------------
# VALIDATION & HOOKS
# ----------------------

@pytest.mark.parametrize("length", (True, 1j, "0.1"))
def test_build_validation_rejects_invalid_element_length(length):
    element = ValidationElement(length_value=length)

    with pytest.raises(TypeError, match=f"element_length.*got {type(length).__name__}"):
        element.validate()


@pytest.mark.parametrize("field_name", ("medium_in", "medium_out"))
@pytest.mark.parametrize("index", (True, 1j, "1.5"))
def test_build_validation_rejects_invalid_medium_index(field_name, index):
    kwargs = {f"{field_name}_value": index}
    element = ValidationElement(**kwargs)

    with pytest.raises(TypeError, match=field_name):
        element.validate()


def test_build_validation_accepts_numeric_scalars_nodes_and_optional_medium():
    element = ValidationElement(
        length_value=Parameter(0.0),
        medium_in_value=None,
        medium_out_value=None,
        extra=Parameter(0.1),
    )

    element.validate()


def test_build_validation_allows_empty_optional_medium_handle():
    element = ValidationElement(
        medium_in_value=InputNode(None),
        medium_out_value=InputNode(None),
    )

    element.validate()


def test_build_validation_rejects_empty_input_nodes_in_expressions():
    element = ValidationElement(extra=InputNode(None) + 1)

    with pytest.raises(UnresolvedInputError, match="empty InputNode"):
        element.validate()


def test_build_validation_rejects_graph_cycles():
    cyclic = InputNode(None)
    cyclic.node = cyclic
    element = ValidationElement(extra=cyclic)

    with pytest.raises(ASTCycleError, match="Cycle detected"):
        element.validate()


def test_build_validation_rejects_unsupported_node_types():
    element = ValidationElement(extra=UnsupportedTestNode())

    with pytest.raises(UnsupportedNodeError, match="Unsupported AST node type"):
        element.validate()


@pytest.mark.parametrize("dependency", ["length", "medium_in", "medium_out"])
def test_build_validation_walks_dependencies_outside_parameters(dependency):
    empty = InputNode(None)
    kwargs = {f"{dependency}_value": empty + 1}
    element = ValidationElement(**kwargs)

    with pytest.raises(UnresolvedInputError, match="empty InputNode"):
        element.validate()


def test_optional_medium_does_not_hide_unresolved_dependency_elsewhere():
    empty = InputNode(None)
    element = ValidationElement(
        medium_out_value=empty,
        extra=empty + 1,
    )

    with pytest.raises(UnresolvedInputError, match="empty InputNode"):
        element.validate()


def test_build_validation_accepts_shared_graph_dependencies():
    parameter = Parameter(0.1)
    shared = parameter + 1
    element = ValidationElement(
        length_value=shared,
        medium_in_value=shared,
        medium_out_value=shared,
        extra=1j * shared,
    )

    element.validate()

    assert shared.left is parameter
    assert parameter.value == 0.1


def test_automatic_register_roots_with_values_numeric_and_require():
    @dataclass(eq=False, kw_only=True)
    class CompositeFieldElement(OpticalElement):
        gain: Node
        coeffs: tuple[Node, ...] = ()
        optional: Node | None = None
        surface: Sphere | None = None

        def __post_init__(self):
            super().__post_init__()
            if getattr(type(self), "_is_numerical", False):
                return
            self.require(self.gain > 0, label=f"{self.label}: gain > 0")

    g = Parameter(2.0).variable()
    r = Parameter(0.5).variable()
    el = CompositeFieldElement(
        gain=g,
        coeffs=(1.0, 2.0 * g),
        surface=Sphere(R=r),
        label="Custom",
    )
    assert len(el.constraints) == 1
    assert el.constraints[0].quantity is el.gain

    num_direct = el.numeric()
    assert getattr(type(num_direct), "_is_numerical", False)
    assert num_direct.gain == 2.0
    assert num_direct.coeffs == (1.0, 4.0)
    assert num_direct.optional is None
    assert num_direct.surface.R == 0.5
    assert num_direct.numeric() is num_direct

    ctx = CompileContext()
    slots = el.register_roots(ctx)
    program = compile_graph(ctx.roots)
    values = program.evaluate([3.0, 0.25])
    num_compiled = el.with_values(slots, values)
    assert getattr(type(num_compiled), "_is_numerical", False)
    assert num_compiled.gain == 3.0
    assert num_compiled.coeffs == (1.0, 6.0)
    assert num_compiled.optional is None
    assert num_compiled.surface.R == 0.25


# -------
# DISPLAY
# -------

@pytest.mark.parametrize("kind, value, marker", [
    ("fixed", 2.0, "[FIX]"),
    ("variable", 2.0, "[VAR]"),
    ("expression", 4.0, "[EXPR]"),
])
def test_string_representation_describes_element_and_parameter(kind, value, marker):
    parameter = 2 * Parameter(2.0) if kind == "expression" else 2.0
    element = DummyElement(x=parameter, label="Example")
    if kind == "variable":
        element.variable("x")

    text = str(element)

    assert "DummyElement" in text
    assert "Example" in text
    assert f"L={value:g}" in text
    assert f"x={value:g}" in text
    assert marker in text


def test_string_representation_marks_values_without_a_standalone_value():
    text = str(DummyElement(x=Symbol("unbound"), label="Example"))
    assert "L=?" in text and "x=? [EXPR]" in text

