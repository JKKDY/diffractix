"""Polychromatic optical source and incoherent multi-wavelength state container."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from numbers import Real
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.backend import xp
from diffractix.geometry import Frame
from diffractix.graph import ASTCycleError, BinaryOp, ComplexParameter, InputNode, Literal, Node, Parameter, Symbol, UnaryOp, UnresolvedInputError
from diffractix.kernels.zernike import compute_mtf, mtf_slices as _mtf_slices_kernel
from diffractix.states.state import OpticalState
from diffractix.system.symbols import WAVELENGTH


def _safe_sqrt(value: Any) -> Any:
    positive = value > 0.0
    return xp.where(positive, xp.sqrt(xp.where(positive, value, 1.0)), 0.0)


def _validate_wavelength(value: Any, name: str = "wavelength") -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive finite real scalar, got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}.")
    return val


def _normalize_weights(weights: Sequence[float] | None, count: int) -> tuple[float, ...]:
    if weights is None:
        return tuple(1.0 / count for _ in range(count))
    raw = tuple(weights)
    if len(raw) != count:
        raise ValueError(f"weights length ({len(raw)}) must match number of channels ({count}).")
    vals: list[float] = []
    for i, w in enumerate(raw):
        if isinstance(w, bool) or not isinstance(w, Real):
            raise TypeError(f"weights[{i}] must be a positive finite real scalar, got {type(w).__name__}.")
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0.0:
            raise ValueError(f"weights[{i}] must be finite and positive, got {w!r}.")
        vals.append(wf)
    total = sum(vals)
    return tuple(w / total for w in vals)


def _substitute_wavelength(node: Node, wl_lit: Literal, memo: dict[int, Node]) -> Node:
    nid = id(node)
    if nid in memo:
        return memo[nid]
    if isinstance(node, Symbol):
        out: Node = wl_lit if node.key == WAVELENGTH.key else node
    elif isinstance(node, (Literal, Parameter, ComplexParameter)):
        out = node
    elif isinstance(node, InputNode):
        if node.node is None:
            return node
        out = _substitute_wavelength(node.node, wl_lit, memo)
    elif isinstance(node, BinaryOp):
        left = _substitute_wavelength(node.left, wl_lit, memo)
        right = _substitute_wavelength(node.right, wl_lit, memo)
        out = node if (left is node.left and right is node.right) else BinaryOp(node.op, left, right)
    elif isinstance(node, UnaryOp):
        operand = _substitute_wavelength(node.operand, wl_lit, memo)
        out = node if operand is node.operand else UnaryOp(node.op, operand)
    else:
        out = node
    memo[nid] = out
    return out


def _map_field_value(value: Any, wl_lit: Literal, memo: dict[int, Node]) -> Any:
    if isinstance(value, InputNode):
        if value.node is None:
            return None
        return _substitute_wavelength(value.node, wl_lit, memo)
    if isinstance(value, Node):
        return _substitute_wavelength(value, wl_lit, memo)
    if isinstance(value, np.ndarray) and value.dtype == object:
        mapped = [
            _map_field_value(item, wl_lit, memo)
            for item in value.flat
        ]
        return np.array(mapped, dtype=object).reshape(value.shape)
    if isinstance(value, tuple):
        return tuple(_map_field_value(item, wl_lit, memo) for item in value)
    return value


def _clone_state_for_wavelength(template: OpticalState, wl: float) -> OpticalState:
    wl_lit = Literal(wl)
    memo: dict[int, Node] = {}
    kwargs: dict[str, Any] = {}
    for item in fields(template):
        if not item.init:
            continue
        if item.name == "wavelength":
            kwargs["wavelength"] = wl
        else:
            kwargs[item.name] = _map_field_value(getattr(template, item.name), wl_lit, memo)
    return type(template)(**kwargs)


def _extract_state_wavelength(state: OpticalState, index: int) -> float:
    wl_attr = getattr(state, "wavelength", None)
    if isinstance(wl_attr, InputNode):
        wl_attr = wl_attr.node
    if wl_attr is None:
        raise ValueError(
            f"states[{index}] ({type(state).__name__}) must have a defined wavelength."
        )
    if isinstance(wl_attr, Node):
        if isinstance(wl_attr, Symbol) and wl_attr.key == WAVELENGTH.key:
            raise ValueError(
                f"states[{index}] ({type(state).__name__}) must have a concrete wavelength, not symbolic WAVELENGTH."
            )
        try:
            wl_val = wl_attr.evaluate(bindings=state.bindings)
        except (KeyError, ASTCycleError, UnresolvedInputError) as exc:
            raise ValueError(
                f"states[{index}].wavelength must be concrete when constructing Polychromatic(states=...): {exc}"
            ) from exc
    else:
        wl_val = wl_attr
    return _validate_wavelength(wl_val, f"states[{index}].wavelength")


def _channel_radius(state: OpticalState) -> tuple[Any, float]:
    """Return ``(radius, parallel_axis_factor)`` for a channel state."""
    if hasattr(state, "spot_radius"):
        return state.spot_radius, 1.0
    if hasattr(state, "w"):
        return state.w, 2.0
    if hasattr(state, "beam_width"):
        bw = state.beam_width
        if xp.ndim(bw) == 1:
            return _safe_sqrt(0.5 * xp.sum(bw * bw)), 2.0
        return bw, 2.0
    raise AttributeError(
        f"Channel state {type(state).__name__} has no spot_radius, w, or beam_width observable."
    )


@dataclass(eq=False, kw_only=True, init=False)
class Polychromatic(OpticalState):
    """Multi-wavelength incoherent optical source and result container.

    Construct either from a template state and ``wavelengths``::

        Polychromatic(RayBundle.parallel(5 * mm, 11), wavelengths=(486 * nm, 587 * nm, 656 * nm))

    or from explicit per-wavelength channel ``states``::

        Polychromatic(states=(blue_beam, green_beam, red_beam), weights=(0.25, 0.5, 0.25))
    """

    states: tuple[OpticalState, ...] = ()
    wavelengths: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()

    _parameter_names: ClassVar[tuple[str, ...]] = ()
    _tuple_parameter_names: ClassVar[frozenset[str]] = frozenset()
    _optional_tuple_parameter_names: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        source: OpticalState | None = None,
        wavelengths: Sequence[float] | None = None,
        *,
        states: Sequence[OpticalState] | None = None,
        weights: Sequence[float] | None = None,
        label: str | None = None,
        coherence_id: Any = 0,
    ):
        is_num = bool(getattr(type(self), "_is_numerical", False))

        if source is not None and states is not None:
            raise ValueError("Pass either a template state with wavelengths= or explicit states=, not both.")

        if source is not None:
            if isinstance(source, Polychromatic):
                raise TypeError("Nested Polychromatic states are not supported.")
            if not isinstance(source, OpticalState):
                raise TypeError(f"Expected an OpticalState template, got {type(source).__name__}.")
            if wavelengths is None:
                raise ValueError("wavelengths= is required when constructing Polychromatic from a template state.")
            if isinstance(wavelengths, (str, bytes)):
                raise TypeError("wavelengths must be a non-empty sequence of positive finite floats.")
            wl_tuple = tuple(_validate_wavelength(w, f"wavelengths[{i}]") for i, w in enumerate(wavelengths))
            if not wl_tuple:
                raise ValueError("Polychromatic requires at least one wavelength.")
            channel_states = tuple(_clone_state_for_wavelength(source, wl) for wl in wl_tuple)
        elif states is not None:
            if wavelengths is not None:
                raise ValueError("Do not pass wavelengths= together with states=; each state carries its own wavelength.")
            channel_states = tuple(states)
            if not channel_states:
                raise ValueError("Polychromatic requires at least one state.")
            for i, st in enumerate(channel_states):
                if isinstance(st, Polychromatic):
                    raise TypeError("Nested Polychromatic states are not supported.")
                if not isinstance(st, OpticalState):
                    raise TypeError(f"states[{i}] must be an OpticalState, got {type(st).__name__}.")
            wl_tuple = tuple(_extract_state_wavelength(st, i) for i, st in enumerate(channel_states))
        else:
            raise ValueError("Polychromatic requires either (template_state, wavelengths=...) or states=....")

        norm_weights = _normalize_weights(weights, len(channel_states))

        object.__setattr__(self, "states", channel_states)
        object.__setattr__(self, "wavelengths", wl_tuple)
        object.__setattr__(self, "weights", norm_weights)
        object.__setattr__(self, "n", channel_states[0].n)
        object.__setattr__(self, "frame", channel_states[0].frame)
        object.__setattr__(self, "coherence_id", coherence_id)
        object.__setattr__(self, "label", label)
        if not is_num:
            self._init_label(label)

    @classmethod
    def _from_numerical_states(
        cls,
        states: Sequence[OpticalState],
        *,
        wavelengths: Sequence[float],
        weights: Sequence[float],
        label: str | None = None,
        coherence_id: Any = 0,
    ) -> Polychromatic:
        """Fast internal constructor for numerical ``Polychromatic`` results."""
        num_cls = cls.numerical_type()
        inst = object.__new__(num_cls)
        st_tuple = tuple(states)
        object.__setattr__(inst, "_constraints", ())
        object.__setattr__(inst, "states", st_tuple)
        object.__setattr__(inst, "wavelengths", tuple(float(w) for w in wavelengths))
        object.__setattr__(inst, "weights", tuple(float(w) for w in weights))
        object.__setattr__(inst, "n", st_tuple[0].n)
        object.__setattr__(inst, "frame", st_tuple[0].frame)
        object.__setattr__(inst, "coherence_id", coherence_id)
        object.__setattr__(inst, "label", label)
        return inst

    @property
    def bindings(self) -> dict[Any, Any]:
        """Empty on ``Polychromatic``; each channel provides its own wavelength binding."""
        return {}

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        return {"states": tuple(st.register_roots(ctx) for st in self.states)}

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        num_states = tuple(
            st.with_values(slot, values)
            for st, slot in zip(self.states, slots["states"], strict=True)
        )
        return self._from_numerical_states(
            num_states,
            wavelengths=self.wavelengths,
            weights=self.weights,
            label=self.label,
            coherence_id=self.coherence_id,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        """Evaluate every wavelength channel into a numerical ``Polychromatic`` state."""
        if getattr(type(self), "_is_numerical", False):
            return self
        base_bindings = {} if bindings is None else dict(bindings)
        num_states = tuple(
            st.numeric({**base_bindings, WAVELENGTH.key: wl})
            for st, wl in zip(self.states, self.wavelengths, strict=True)
        )
        return self._from_numerical_states(
            num_states,
            wavelengths=self.wavelengths,
            weights=self.weights,
            label=self.label,
            coherence_id=self.coherence_id,
        )

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> Polychromatic:
        """Scale every channel state by ``coeff`` and optionally update ``frame``."""
        scaled = tuple(st.scale(coeff, frame_out=frame_out) for st in self.states)
        if getattr(type(self), "_is_numerical", False):
            return self._from_numerical_states(
                scaled,
                wavelengths=self.wavelengths,
                weights=self.weights,
                label=self.label,
                coherence_id=self.coherence_id,
            )
        return Polychromatic(
            states=scaled,
            weights=self.weights,
            label=self.label,
            coherence_id=self.coherence_id,
        )

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int | slice) -> Any:
        return self.states[idx]

    @property
    def power(self) -> Any:
        """Weighted total power across all wavelength channels."""
        def _ch_power(st: OpticalState) -> Any:
            if hasattr(st, "total_power"):
                return st.total_power
            if hasattr(st, "power"):
                return st.power
            if hasattr(st, "amplitudes"):
                return xp.sum(xp.real(st.amplitudes * xp.conj(st.amplitudes)))
            raise AttributeError(f"Channel state {type(st).__name__} has no power observable.")

        acc = self.weights[0] * _ch_power(self.states[0])
        for w_i, st in zip(self.weights[1:], self.states[1:], strict=True):
            acc = acc + w_i * _ch_power(st)
        return acc

    @property
    def total_power(self) -> Any:
        """Alias for weighted total power across all wavelength channels."""
        return self.power

    @property
    def centroid(self) -> Any:
        """Weighted centroid across all wavelength channels."""
        if not all(getattr(st, "centroid", None) is not None for st in self.states):
            raise AttributeError(
                f"Channel state {type(self.states[0]).__name__} has no centroid observable."
            )
        acc = self.weights[0] * self.states[0].centroid
        for w_i, st in zip(self.weights[1:], self.states[1:], strict=True):
            acc = acc + w_i * st.centroid
        return acc

    @property
    def spot_radius(self) -> Any:
        """Polychromatic RMS spot radius including transverse chromatic shift around :attr:`centroid` [m]."""
        has_centroids = all(getattr(st, "centroid", None) is not None for st in self.states)
        c_poly = self.centroid if has_centroids else None
        mean_sq: Any = 0.0
        for w_i, st in zip(self.weights, self.states, strict=True):
            r_i, shift_factor = _channel_radius(st)
            term = r_i * r_i
            if c_poly is not None:
                c_i = st.centroid
                dx = c_i[0] - c_poly[0]
                dy = c_i[1] - c_poly[1]
                term = term + shift_factor * (dx * dx + dy * dy)
            mean_sq = mean_sq + w_i * term
        return _safe_sqrt(mean_sq)

    @property
    def w(self) -> Any:
        """Polychromatic RMS beam / spot radius [m]."""
        if all(hasattr(st, "beam_width") for st in self.states):
            bw = self.beam_width
            if xp.ndim(bw) == 1:
                return _safe_sqrt(0.5 * xp.sum(bw * bw))
            return bw
        return self.spot_radius

    @property
    def beam_width(self) -> Any:
        """Polychromatic second-moment beam radius including lateral chromatic shift [m]."""
        if all(hasattr(st, "beam_width") for st in self.states):
            has_centroids = all(getattr(st, "centroid", None) is not None for st in self.states)
            c_poly = self.centroid if has_centroids else None
            b0 = self.states[0].beam_width
            is_vec = xp.ndim(b0) == 1
            mean_sq: Any = 0.0
            for w_i, st in zip(self.weights, self.states, strict=True):
                b_i = st.beam_width
                term = b_i * b_i
                if c_poly is not None:
                    c_i = st.centroid
                    dx = c_i[0] - c_poly[0]
                    dy = c_i[1] - c_poly[1]
                    if is_vec:
                        term = term + 4.0 * xp.stack([dx * dx, dy * dy])
                    else:
                        term = term + 2.0 * (dx * dx + dy * dy)
                mean_sq = mean_sq + w_i * term
            return _safe_sqrt(mean_sq)
        return self.spot_radius

    @property
    def irradiance(self) -> Any:
        """Weighted incoherent irradiance ``sum(w_i * st_i.irradiance)`` [W/m^2]."""
        if not all(hasattr(st, "irradiance") for st in self.states):
            raise AttributeError(
                "Polychromatic.irradiance requires all channel states to provide .irradiance."
            )
        acc = self.weights[0] * self.states[0].irradiance
        for w_i, st in zip(self.weights[1:], self.states[1:], strict=True):
            acc = acc + w_i * st.irradiance
        return acc

    @property
    def psf(self) -> Any:
        """Normalized polychromatic point-spread function ``irradiance / sum(irradiance)``."""
        irr = self.irradiance
        total = xp.sum(irr)
        safe_total = xp.where(total > 0.0, total, 1.0)
        return xp.where(total > 0.0, irr / safe_total, 0.0)

    def _mtf_inputs(self) -> tuple[Any, float, float]:
        if not all(
            hasattr(st, "dx") and hasattr(st, "dy") and hasattr(st, "irradiance")
            for st in self.states
        ):
            raise TypeError(
                "Polychromatic MTF requires sampled 2D field channels with .dx, .dy, and .irradiance."
            )
        st0 = self.states[0]
        dx0 = float(st0.dx)
        dy0 = float(st0.dy)
        shape0 = xp.shape(st0.x) if hasattr(st0, "x") else None
        yshape0 = xp.shape(st0.y) if hasattr(st0, "y") else None
        for idx, st in enumerate(self.states[1:], start=1):
            if not (
                np.isclose(float(st.dx), dx0, rtol=1e-9, atol=1e-18)
                and np.isclose(float(st.dy), dy0, rtol=1e-9, atol=1e-18)
            ):
                raise ValueError(
                    f"Polychromatic channel {idx} grid spacing ({st.dx}, {st.dy}) "
                    f"does not match channel 0 ({dx0}, {dy0})."
                )
            if shape0 is not None and (
                not hasattr(st, "x")
                or not hasattr(st, "y")
                or xp.shape(st.x) != shape0
                or xp.shape(st.y) != yshape0
            ):
                raise ValueError(
                    f"Polychromatic channel {idx} grid shape does not match channel 0."
                )
        irr = self.irradiance
        if xp.ndim(irr) != 2:
            raise ValueError(f"MTF requires a 2D irradiance array, got ndim={xp.ndim(irr)}.")
        return irr, dx0, dy0

    def mtf(self) -> tuple[Any, Any, Any]:
        """Return centered polychromatic 2D MTF ``(mtf_2d, fx, fy)`` with ``fx, fy`` in cycles/m."""
        irr, dx, dy = self._mtf_inputs()
        return compute_mtf(irr, dx, dy)

    def mtf_slices(self) -> tuple[Any, Any, Any, Any]:
        """Return positive-frequency 1D MTF slices ``(fx_pos, mtf_x, fy_pos, mtf_y)``."""
        irr, dx, dy = self._mtf_inputs()
        return _mtf_slices_kernel(irr, dx, dy)

    def __repr__(self) -> str:
        wl_nm = ", ".join(f"{w * 1e9:.4g} nm" for w in self.wavelengths)
        ch_type = type(self.states[0]).__name__ if self.states else "empty"
        return f"Polychromatic({ch_type}, wavelengths=[{wl_nm}])"
