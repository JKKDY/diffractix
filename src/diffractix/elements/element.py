"""Base class for optical elements with direct mathematical representations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from numbers import Real
from typing import Any, Literal, Self

from ..core.base import OpticalBase
from ..geometry.symmetry import Symmetry
from ..graph import InputNode, Node, Parameter, walk_ast
from .protocols import _is_unset


@cache
def _numerical_element_type(element_type: type) -> type:
    """Create lightweight numerical subclass without InputNode wrapping."""
    if element_type.__dict__.get("_is_numerical", False):
        return element_type
    return type(
        f"Numerical{element_type.__name__}",
        (element_type,),
        {
            "__module__": element_type.__module__,
            "_is_numerical": True,
            "__setattr__": object.__setattr__,
            "parameter_names": property(lambda self: ()),
        },
    )


@dataclass(eq=False, kw_only=True)
class OpticalElement(OpticalBase):
    """Base class for optical elements.

    Elements declare physical ``Node`` parameters and directly implement
    whichever representation protocols they support (:class:`Paraxial2x2`,
    :class:`Paraxial4x4`, :class:`FieldMask`, :class:`JonesMask`,
    :class:`PhaseGradient`, :class:`Periodic`).

    Compilation plumbing (:meth:`register_roots` and :meth:`with_values`) is
    handled automatically for all ``Node``, ``tuple[Node, ...]``, and nested
    ``OpticalBase`` (e.g. ``Surface``) fields.
    """

    label: str | None = None

    def __post_init__(self):
        if getattr(type(self), "_is_numerical", False):
            return
        self._init_label(self.label)

    # ------------------------------------------------------------------
    # Structural physical metadata (overridden by Space, Plane, Interface, Mirror, GRIN)
    # ------------------------------------------------------------------

    @property
    def element_length(self) -> Node | float:
        """Element length [m] along the optical axis (``0.0`` for thin elements)."""
        return 0.0

    @property
    def medium_in(self) -> Node | None:
        """Required incoming refractive index, or ``None`` if continuing current medium."""
        return None

    @property
    def medium_out(self) -> Node | None:
        """Outgoing refractive index after this element, or ``None`` if unchanged."""
        return None

    @property
    def refractive_index(self) -> Node | None:
        """Alias for :attr:`medium_out`."""
        return self.medium_out

    @property
    def symmetries(self) -> Symmetry:
        """Spatial symmetries preserved by this element."""
        return Symmetry.NONE

    @property
    def is_probe(self) -> bool:
        """Whether this element acts as a named observation probe under ``record='probes'``."""
        return False

    @property
    def is_propagation(self) -> bool:
        """Whether this element represents homogeneous free-space propagation."""
        return False

    @property
    def reflects_axis(self) -> bool:
        """Whether this element reflects the optical axis for downstream placements."""
        return False

    @property
    def interface_branch(self) -> Literal["t", "r"] | None:
        """``'t'`` for refractive interface, ``'r'`` for reflective surface, else ``None``."""
        return None

    @property
    def diffraction_order_params(self) -> tuple[Any, int, bool] | None:
        """``(period, order, reflective)`` for single-order grating elements, else ``None``."""
        return None

    # ------------------------------------------------------------------
    # Automatic Node -> optics_program compilation hooks
    # ------------------------------------------------------------------

    @classmethod
    def numerical_type(cls) -> type[Self]:
        """Return the lightweight numerical subclass for this element."""
        return _numerical_element_type(cls)

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register all ``Node``, ``tuple[Node, ...]``, and nested ``OpticalBase`` roots on ``ctx``."""
        slots: dict[str, Any] = {}
        param_set = set(self.parameter_names)
        for key, val in self.__dict__.items():
            if key in ("_constraints", "label"):
                continue
            if key in param_set:
                if val is None:
                    slots[key] = None
                elif isinstance(val, tuple):
                    slots[key] = tuple(
                        None if _is_unset(h) else ctx.add_root(h) for h in val
                    )
                else:
                    slots[key] = None if _is_unset(val) else ctx.add_root(val)
            elif hasattr(val, "register_roots") and callable(val.register_roots):
                slots[key] = ("nested", val, val.register_roots(ctx))
        return slots

    def with_values(self, slots: dict[str, Any], values: tuple[Any, ...]) -> Self:
        """Construct a lightweight numeric copy bound to evaluated ``values`` without re-running ``__post_init__``."""
        num_cls = self.numerical_type()
        inst = object.__new__(num_cls)
        object.__setattr__(inst, "_constraints", ())
        object.__setattr__(inst, "label", self.label)
        for key, val in self.__dict__.items():
            if key in ("_constraints", "label") or key in slots:
                continue
            object.__setattr__(inst, key, val)
        for key, slot in slots.items():
            if slot is None:
                object.__setattr__(inst, key, None)
            elif isinstance(slot, tuple) and len(slot) == 3 and slot[0] == "nested":
                _, obj, sub_slots = slot
                object.__setattr__(inst, key, obj.with_values(sub_slots, values))
            elif isinstance(slot, tuple):
                object.__setattr__(
                    inst, key, tuple(None if s is None else values[s] for s in slot)
                )
            else:
                object.__setattr__(inst, key, values[slot])
        return inst

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        """Return a numerical copy evaluated at current parameter values without re-running ``__post_init__``."""
        if getattr(type(self), "_is_numerical", False):
            return self
        b = bindings or {}
        num_cls = self.numerical_type()
        inst = object.__new__(num_cls)
        object.__setattr__(inst, "_constraints", ())
        object.__setattr__(inst, "label", self.label)
        param_set = set(self.parameter_names)
        for key, val in self.__dict__.items():
            if key in ("_constraints", "label"):
                continue
            if key in param_set:
                if val is None:
                    object.__setattr__(inst, key, None)
                elif isinstance(val, tuple):
                    object.__setattr__(
                        inst,
                        key,
                        tuple(None if _is_unset(h) else h.evaluate(bindings=b) for h in val),
                    )
                else:
                    object.__setattr__(
                        inst,
                        key,
                        None if _is_unset(val) else val.evaluate(bindings=b),
                    )
            elif hasattr(val, "numeric") and callable(val.numeric):
                object.__setattr__(inst, key, val.numeric(bindings=b))
            else:
                object.__setattr__(inst, key, val)
        return inst

    # ------------------------------------------------------------------
    # Validation & Display
    # ------------------------------------------------------------------

    def validate(self):
        """Validate element parameters and reachable symbolic dependencies."""
        length = self.element_length
        for name, value in (
            ("element_length", length),
            ("medium_in", self.medium_in),
            ("medium_out", self.medium_out),
        ):
            if _is_unset(value):
                continue
            if not isinstance(value, Node) and (
                isinstance(value, bool) or not isinstance(value, Real)
            ):
                raise TypeError(
                    f"{name} must be a Node, real numeric scalar, or None; "
                    f"got {type(value).__name__}."
                )

        roots = [
            v for v in (length, self.medium_in, self.medium_out)
            if isinstance(v, Node) and not (isinstance(v, InputNode) and v.node is None)
        ]
        for handle in self.parameters:
            if isinstance(handle, Node) and not (isinstance(handle, InputNode) and handle.node is None):
                roots.append(handle)
        tuple(walk_ast(roots))

    def __str__(self):
        """Return a readable summary: type, label, length and parameters."""
        def current_value(value):
            if isinstance(value, Node):
                try:
                    return value.value
                except (AttributeError, RuntimeError):
                    return None
            if isinstance(value, Real):
                return value
            return None

        def format_handle(handle):
            value = current_value(handle)
            value_string = "?" if value is None else f"{value:.4g}"
            node = handle.node
            if isinstance(node, Parameter):
                status = "VAR" if node.is_variable else "FIX"
            else:
                status = "EXPR"
            return f"{value_string} [{status}]"

        length = current_value(self.element_length)
        length_string = "?" if length is None else f"{length:.4g}"
        parameter_details = []

        for name in self.parameter_names:
            attr = getattr(self, name)
            if attr is None:
                parameter_details.append(f"{name}=None")
            elif isinstance(attr, tuple):
                items = ", ".join(format_handle(h) for h in attr)
                parameter_details.append(f"{name}=({items})")
            else:
                parameter_details.append(f"{name}={format_handle(attr)}")

        details = " | ".join(parameter_details)
        return (
            f"{type(self).__name__} '{self.label}' "
            f"L={length_string}"
            + (f" | {details}" if details else "")
        )
