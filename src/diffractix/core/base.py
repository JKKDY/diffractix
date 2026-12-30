from __future__ import annotations

import copy
import types
import weakref

from dataclasses import field, fields, is_dataclass
from numbers import Complex, Real
from typing import ClassVar, Union, get_args, get_origin, get_type_hints
import numpy as np

from diffractix.graph import ComplexParameter, InputNode, Node, Parameter


_GRAPH_PARAMETER = object()


def parameter(default=None):
    """Declare a dataclass field as a parameter.

    Fields annotated with ``Node`` are parameters automatically. Use this for a
    parameter whose annotation is something else.

    Parameters
    ----------
    default : float, complex or Node, optional
        Default value. Defaults to ``None``, meaning no value.

    Returns
    -------
    dataclasses.Field
        The field, marked as a parameter.

    Examples
    --------
    >>> from dataclasses import dataclass
    >>> from diffractix import OpticalElement, parameter
    >>> @dataclass(eq=False, kw_only=True)
    ... class Lens(OpticalElement):
    ...     f: float = parameter(0.1)
    ...
    ...     @property
    ...     def matrix(self):
    ...         return ((1, 0), (-1 / self.f, 1))
    ...
    ...     @property
    ...     def element_length(self):
    ...         return 0.0
    >>> Lens().f.value
    0.1
    """
    return field(default=default, metadata={_GRAPH_PARAMETER: True})


class OpticalBase:
    """Base class for elements, composites and light states, providing their parameters, labels and constraints.

    A field annotated with ``Node`` (or declared with :func:`parameter`) is a
    parameter. Parameters can be made variable and optimized in inverse
    design. By default they are fixed and act as constants. Assigning a number
    creates a `Parameter` or `ComplexParameter` named after the field.
    Assigning a graph expression uses it as is. The attribute is a handle to that
    value, so ``lens.f.variable()`` and ``lens.f.value`` work, and assigning
    ``lens.f = 0.2`` later replaces what the handle points to.

    Parameters
    ----------
    label : str, optional
        Name used in results and messages. Defaults to an automatic name such as
        ``"Slab1"``.
    """

    _parameter_names: ClassVar[tuple[str, ...] | None] = None
    _tuple_parameter_names: ClassVar[frozenset[str] | None] = None
    _optional_tuple_parameter_names: ClassVar[frozenset[str] | None] = None
    _instance_counts: ClassVar[dict[type, int]] = {}
    _auto_label: ClassVar[bool] = True
    
    def __new__(cls, *args, **kwargs):
        # use __new__ instead of __init__ so subclasses to have to call super().__init__ explicitely 
        instance = super().__new__(cls)
        object.__setattr__(instance, "_constraints", [])
        object.__setattr__(instance, "label", None)
        return instance

    def __init__(self, label: str | None = None):
        self._init_label(label)

    def _init_label(self, label: str | None = None):
        """Set the label, auto-numbering per class ('Slab1', 'Slab2', ...) when none is given.

        A label already assigned to the instance is kept. Numerical copies
        (internal states) are never numbered.
        """
        if label is None:
            label = getattr(self, "label", None)
        if label is None and getattr(type(self), "_auto_label", True) and not getattr(type(self), "_is_numerical", False):
            count = OpticalBase._instance_counts.get(type(self), 0) + 1
            OpticalBase._instance_counts[type(self)] = count
            label = f"{type(self).__name__}{count}"
        self.label = label

    # -------------------
    # PARAMETER DISCOVERY
    # -------------------
    @property
    def bindings(self):
        """Bindings: values this provides for Symbols, by key. Empty by default."""
        return {}

    @staticmethod
    def _annotation_contains_node(annotation) -> bool:
        """Return whether an annotation contains `Node` or a `Node` subclass."""
        if isinstance(annotation, type):
            try:
                return issubclass(annotation, Node)
            except TypeError:
                return False
        return any(OpticalBase._annotation_contains_node(arg) for arg in get_args(annotation))

    @staticmethod
    def _is_tuple_annotation(annotation) -> bool:
        """Return whether an annotation represents a tuple (or optional tuple) of Nodes."""
        origin = get_origin(annotation)
        if origin is tuple or annotation is tuple:
            return True
        if origin in (Union, types.UnionType):
            return any(
                OpticalBase._is_tuple_annotation(arg)
                for arg in get_args(annotation)
                if arg is not type(None)
            )
        return False

    @staticmethod
    def _is_optional_annotation(annotation) -> bool:
        """Return whether an annotation explicitly allows ``None``."""
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            return type(None) in get_args(annotation)
        return False


    @property
    def refractive_index(self):
        """Refractive index: the medium the light is in after this element or state, or ``None`` if the medium does not change.

        For an element with a length, such as a `Space`, this is also the medium inside it.
        """
        return None

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """`Parameter` names: the parameter fields of this class, in declaration order."""
        cls = type(self)
        cached = cls.__dict__.get("_parameter_names")

        if cached is not None:
            return cached

        # find all fields explicitely marked with parameter() (e.g.  f: float = parameter(0.2))
        explicitly_marked_parameters = set()
        if is_dataclass(cls):
            for item in fields(cls):
                if item.metadata.get(_GRAPH_PARAMETER, False):
                    explicitly_marked_parameters.add(item.name)

        # get parameter names in base classes 
        # traverse in method resolution order (e.g. object -> OpticalBase -> OpticalElement -> ThinLens)
        # we dont use fields() because base classes needn't be dataclasses
        names = []
        tuple_names = []
        optional_tuple_names = []
        type_hints = get_type_hints(cls)

        for base in reversed(cls.mro()):
            for name in getattr(base, "__annotations__", {}):
                annotation = type_hints.get(name)
                if name in names or get_origin(annotation) is ClassVar:
                    continue

                if name in explicitly_marked_parameters or cls._annotation_contains_node(annotation):
                    names.append(name)
                    if cls._is_tuple_annotation(annotation):
                        tuple_names.append(name)
                        if cls._is_optional_annotation(annotation):
                            optional_tuple_names.append(name)

        cls._parameter_names = tuple(names)
        cls._tuple_parameter_names = frozenset(tuple_names)
        cls._optional_tuple_parameter_names = frozenset(optional_tuple_names)
        return cls._parameter_names

    @property
    def parameters(self) -> tuple[InputNode, ...]:
        """Parameters: the handle of each parameter, in the order of `parameter_names`."""
        handles = []
        for name in self.parameter_names:
            attr = getattr(self, name)
            if isinstance(attr, tuple):
                handles.extend(attr)
            elif attr is not None:
                handles.append(attr)
        return tuple(handles)

    def iter_optical_children(self, _seen: set[int] | None = None):
        """Yield nested `OpticalBase` objects recursively (cycle-safe)."""
        if _seen is None:
            _seen = {id(self)}
        for value in self.__dict__.values():
            items = value if isinstance(value, tuple) else (value,)
            for item in items:
                if isinstance(item, OpticalBase) and id(item) not in _seen:
                    _seen.add(id(item))
                    yield item
                    yield from item.iter_optical_children(_seen)

    @property
    def values(self) -> tuple[float | complex | None, ...]:
        """Values: the current value of each parameter, or ``None`` where it has none (for example an unbound `Symbol`)."""
        values = []
        for handle in self.parameters:
            try:
                values.append(handle.value)
            except (AttributeError, RuntimeError):
                values.append(None)
        return tuple(values)


    # ------------
    # CONSTRAINTS
    # ------------
    @property
    def constraints(self) -> tuple:
        """Constraints: those attached with :meth:`require`."""
        return tuple(self._constraints)

    def require(self, *constraints, label: str | None = None):
        """Attach constraints that must hold in any optimization of a system containing this object.

        Parameters
        ----------
        *constraints : Comparison, Constraint or callable
            Comparisons such as ``lens.f > 0``, `Constraint` objects, or callables
            without arguments that return a comparison.
        label : str, optional
            Name for a single comparison, used in reports.

        Returns
        -------
        OpticalBase
            ``self``, so calls can be chained.

        Raises
        ------
        ValueError
            If `label` is given with several constraints or with a `Constraint`.

        Notes
        -----
        Callables must be differentiable by the numerical backend; diffractix does
        not check this.
        """
        from diffractix.solver.constraint import label_constraints
        self._constraints.extend(label_constraints(constraints, label))
        return self


    # --------------------
    # PARAMETER ASSIGNMENT
    # --------------------
    def __setattr__(self, name, value):
        def convert_value_to_node(name: str, value) -> Node | None:
            if isinstance(value, Node):
                return value
            if getattr(value, "shape", None) == () and hasattr(value, "dtype"):
                value = np.asarray(value).item()
            if isinstance(value, Real) and not isinstance(value, bool):
                return Parameter(value=value, name=name, owner=self)
            if isinstance(value, Complex) and not isinstance(value, Real):
                return ComplexParameter(value=value, name=name, owner=self)
            if value is None:
                return None
            raise TypeError(
                f"Parameter {self._get_parameter_label(name)!r} must be a Node, numeric scalar, or None; "
                f"got {type(value).__name__}."
            )

        if name in self.parameter_names:
            tuple_names = type(self).__dict__.get("_tuple_parameter_names") or frozenset()
            if name in tuple_names:
                optional_tuple_names = type(self).__dict__.get("_optional_tuple_parameter_names") or frozenset()
                if value is None and name in optional_tuple_names:
                    object.__setattr__(self, name, None)
                    return
                if not isinstance(value, (tuple, list)):
                    raise TypeError(
                        f"Parameter {self._get_parameter_label(name)!r} must be a tuple or list of "
                        f"Nodes or numeric scalars; got {type(value).__name__}."
                    )
                existing = self.__dict__.get(name)
                if (
                    isinstance(existing, tuple)
                    and len(existing) == len(value)
                    and all(isinstance(handle, InputNode) for handle in existing)
                ):
                    converted = [
                        convert_value_to_node(f"{name}[{i}]", item)
                        for i, item in enumerate(value)
                    ]
                    for handle, node in zip(existing, converted):
                        handle.node = node
                    return
                value = tuple(
                    InputNode(convert_value_to_node(f"{name}[{i}]", item))
                    for i, item in enumerate(value)
                )
            else:
                handle = self.__dict__.get(name)
                if isinstance(handle, InputNode):
                    handle.node = convert_value_to_node(name, value)
                    return
                value = InputNode(convert_value_to_node(name, value))
        object.__setattr__(self, name, value)

    def __deepcopy__(self, memo):
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        for name, value in self.__dict__.items():
            object.__setattr__(clone, name, copy.deepcopy(value, memo))
        # Copied Parameters still point at this object as their owner; point them at the copy.
        for name in clone.parameter_names:
            attr = clone.__dict__.get(name)
            handles = attr if isinstance(attr, tuple) else (attr,)
            for handle in handles:
                node = getattr(handle, "node", None)
                if isinstance(node, Parameter) and node.owner is self:
                    node._owner = weakref.ref(clone)
                if isinstance(node, ComplexParameter) and node.real.owner is self:
                    node.real._owner = node.imag._owner = weakref.ref(clone)
        return clone

    def _get_parameter_label(self, name: str) -> str:
        label = getattr(self, "label", None)
        if label is not None:
            return f"{label}.{name}"
        return f"{type(self).__name__}.{name}"

    def _get_parameter_node(self, name: str) -> Parameter | ComplexParameter | None:
        handle = getattr(self, name)
        if not isinstance(handle, InputNode):
            raise TypeError(f"Parameter {self._get_parameter_label(name)!r} is not an InputNode.")
        if isinstance(handle.node, (Parameter, ComplexParameter)):
            return handle.node
        return None

    def _get_parameter_nodes(self, name: str) -> list[Parameter | ComplexParameter | None]:
        attr = getattr(self, name)
        tuple_names = type(self).__dict__.get("_tuple_parameter_names") or frozenset()
        if attr is None and name in tuple_names:
            return []
        if isinstance(attr, tuple):
            nodes = []
            for i, handle in enumerate(attr):
                if not isinstance(handle, InputNode):
                    raise TypeError(f"Parameter {self._get_parameter_label(f'{name}[{i}]')!r} is not an InputNode.")
                nodes.append(handle.node if isinstance(handle.node, (Parameter, ComplexParameter)) else None)
            return nodes
        return [self._get_parameter_node(name)]


    # -----------
    # VARIABILITY
    # -----------
    def _validate_parameter_names(self, names: tuple[str, ...]) -> tuple[str, ...]:
        if not names:
            return self.parameter_names

        unknown = [name for name in names if name not in self.parameter_names]
        if unknown:
            raise ValueError(
                f"Unknown parameter(s) {unknown} for {type(self).__name__}. "
                f"Available: {self.parameter_names}"
            )

        return names

    def variable(self, *parameter_names: str, **bounds):
        """Mark parameters as optimization variables, optionally with new bounds.

        Parameters are fixed until marked variable. Call with no arguments to mark
        every parameter of this object as variable.

        Parameters
        ----------
        *parameter_names : str
            Names of parameters to mark variable. Their bounds stay as they are (default: (-inf, +inf)).
        **bounds : tuple
            Parameters to mark variable with new bounds, as ``name=(lower, upper)``.
            A ``None`` endpoint keeps the current one.
            For a `ComplexParameter`, supply a pair of intervals in real, imaginary order.

        Returns
        -------
        OpticalBase
            ``self``, so calls can be chained.

        Raises
        ------
        ValueError
            If a name is unknown, given both plainly and with bounds, or a bounds pair
            is invalid or excludes the current value.
        TypeError
            If a named parameter holds an expression rather than a `Parameter`.

        Notes
        -----
        The call is atomic: if anything is invalid, no parameter changes.

        Examples
        --------
        >>> from diffractix import ThickLens
        >>> from diffractix.units import mm
        >>> lens = ThickLens(d=6 * mm, n=1.5, R1=100 * mm, R2=-100 * mm)
        >>> lens = lens.variable(R1=(50 * mm, 200 * mm), d=(3 * mm, 10 * mm))
        >>> lens.R1.node.is_variable, lens.R2.node.is_variable
        (True, False)

        >>> from diffractix import GaussianBeam
        >>> beam = GaussianBeam(q=0.02 + 0.04j, wavelength=1e-6)
        >>> _ = beam.variable(q=((-0.1, 0.1), (0.01, 0.2)))
        >>> beam.q.bounds
        ((-0.1, 0.1), (0.01, 0.2))
        """
        duplicated = set(parameter_names) & set(bounds)
        if duplicated:
            raise ValueError(f"Parameter(s) {sorted(duplicated)} given both by name and with bounds.")
        requested = (*parameter_names, *bounds)
        strict = bool(requested)
        names = self._validate_parameter_names(requested)

        parameters = []
        for name in names:
            for parameter in self._get_parameter_nodes(name):
                if parameter is not None:
                    parameters.append((parameter, bounds.get(name)))
                elif strict:
                    raise TypeError(
                        f"Parameter {self._get_parameter_label(name)!r} does not directly contain "
                        "a Parameter and cannot itself be marked variable."
                    )

        components = [
            component for parameter, _ in parameters
            for component in ((parameter.real, parameter.imag)
                              if isinstance(parameter, ComplexParameter) else (parameter,))
        ]
        previous = [(parameter, parameter.bounds, parameter.is_variable) for parameter in components]
        try:
            for parameter, pair in parameters:
                parameter.variable(bounds=pair)
        except Exception:
            for parameter, old_bounds, was_variable in previous:
                parameter.lower_bound, parameter.upper_bound = old_bounds
                if not was_variable:
                    parameter.fixed()
            raise

        return self

    def fixed(self, *parameter_names: str):
        """Mark parameters as fixed, so the optimizer does not change them.

        Parameters are fixed by default; use this to undo :meth:`variable`. Call with
        no arguments to fix every parameter of this object that holds a `Parameter`.

        Parameters
        ----------
        *parameter_names : str
            Names of parameters to fix.

        Returns
        -------
        OpticalBase
            ``self``, so calls can be chained.

        Raises
        ------
        ValueError
            If a name is unknown.
        TypeError
            If a named parameter holds an expression rather than a `Parameter`.
        """
        strict = bool(parameter_names)
        names = self._validate_parameter_names(parameter_names)

        parameters = []
        for name in names:   # validate every name before changing anything
            for parameter in self._get_parameter_nodes(name):
                if parameter is not None:
                    parameters.append(parameter)
                elif strict:
                    raise TypeError(
                        f"Parameter {self._get_parameter_label(name)!r} does not directly contain "
                        "a Parameter and cannot itself be marked fixed."
                    )
                
        for parameter in parameters:
            parameter.fixed()

        return self
