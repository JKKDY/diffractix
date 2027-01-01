"""Paraxial Gaussian beam state (4x4 general astigmatic) and ``GaussianFamily``."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any, ClassVar, NamedTuple, Self

import numpy as np

from diffractix.backend import require, tracing_errors, xp
from diffractix.compiler.ir import AtomicNode, EnterNode, IRNode, IRSegment
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import FieldMask, JonesMask, Paraxial4x4, is_identity_element
from diffractix.geometry import Frame, Symmetry
from diffractix.geometry.frame import _extract_euler_xp, _make_numeric_frame, _make_turned_frame
from diffractix.graph import Node
from diffractix.kernels.abcd import (
    abcd_curved_mirror,
    abcd_free_space,
    abcd_oblique_interface,
    abcd_step,
    diffraction_order_step,
    gaussian_field_2d,
    incidence_geometry as _incidence_geometry,
    inv_2x2,
    rotate_2x2 as _rotate_2x2,
    rotate_4x4 as _rotate_4x4,
)
from diffractix.kernels.observables import Z_VAC
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.protocols import (
    Diagnostics,
    FieldGridHint,
    GaussianLike,
    GaussianState,
)
from diffractix.states.state import Beam, OpticalState
from diffractix.system.symbols import WAVELENGTH


# ---------------------------------------------------------------------------
# Validation & conversion helpers
# ---------------------------------------------------------------------------


def _is_node(value: Any) -> bool:
    return isinstance(value, Node)


def _require_positive_concrete(value: Any, name: str) -> None:
    if _is_node(value):
        return
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        is_real = isinstance(value, Real) and not isinstance(value, bool)
    else:
        is_real = xp.issubdtype(dtype, xp.integer) or xp.issubdtype(dtype, xp.floating)
    if not is_real:
        raise TypeError(f"{name} must be real-valued numerical input.")
    require(xp.all(xp.isfinite(value) & (value > 0)), f"{name} must be finite and positive.")


def _require_finite_real_concrete(value: Any, name: str) -> None:
    if _is_node(value):
        return
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        is_real = isinstance(value, Real) and not isinstance(value, bool)
    else:
        is_real = xp.issubdtype(dtype, xp.integer) or xp.issubdtype(dtype, xp.floating)
    if not is_real:
        raise TypeError(f"{name} must be real-valued numerical input.")
    require(xp.all(xp.isfinite(value)), f"{name} must be finite.")


def _require_q_concrete(q: Any) -> None:
    if _is_node(q):
        return
    require(
        xp.all(xp.isfinite(q) & (xp.imag(q) > 0)),
        "Invalid q-parameter: q must be finite with a positive imaginary part.",
    )


def _unpack_pair(value: Any) -> tuple[Any, Any]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected a scalar or 2-tuple, got length {len(value)}.")
        return value[0], value[1]
    return value, value


def _curvature(inv_q_real: Any) -> Any:
    plane = xp.abs(inv_q_real) < 1e-16
    return xp.where(plane, np.inf, 1.0 / xp.where(plane, 1.0, inv_q_real))


def _eval_entry(entry: Any, bindings: dict[Any, Any]) -> Any:
    if isinstance(entry, Node):
        return entry.evaluate(bindings=bindings)
    return entry


def _stack_backend_array(value: Any, dims: int, dtype: Any) -> Any:
    offset = 0.0j if dtype is complex else 0.0
    if dims == 1:
        return xp.stack([1.0 * v + offset for v in value])
    return xp.stack([xp.stack([1.0 * v + offset for v in row]) for row in value])


def _normalize_array_field(value: Any, shape: tuple[int, ...], name: str, dtype: Any) -> Any:
    if hasattr(value, "shape") and not isinstance(value, np.ndarray):
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {value.shape}.")
        return value
    try:
        arr = np.asarray(value, dtype=object)
    except (TypeError, ValueError, *tracing_errors()):
        out = _stack_backend_array(value, len(shape), dtype)
        if out.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {out.shape}.")
        return out
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}.")
    if any(isinstance(v, Node) for v in arr.flat):
        return arr
    try:
        return np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, *tracing_errors()):
        return _stack_backend_array(value, len(shape), dtype)


def _build_diag_q_inv(inv_qx: Any, inv_qy: Any) -> Any:
    if _is_node(inv_qx) or _is_node(inv_qy):
        return np.array([[inv_qx, 0.0], [0.0, inv_qy]], dtype=object)
    try:
        return np.array([[inv_qx, 0.0], [0.0, inv_qy]], dtype=complex)
    except (TypeError, ValueError, *tracing_errors()):
        return xp.stack([
            xp.stack([1.0 * inv_qx + 0.0j, 0.0 + 0.0j]),
            xp.stack([0.0 + 0.0j, 1.0 * inv_qy + 0.0j]),
        ])


def _to_host_float(val: Any) -> float:
    while hasattr(val, "_value") or hasattr(val, "primal"):
        val = val._value if hasattr(val, "_value") else val.primal
    return float(val)


def _initial_gouy_log_a(qx: Any, qy: Any) -> complex:
    if _is_node(qx) or _is_node(qy):
        return 0.0j
    try:
        gx = math.atan2(float(xp.real(qx)), float(xp.imag(qx)))
        gy = math.atan2(float(xp.real(qy)), float(xp.imag(qy)))
    except (TypeError, ValueError, *tracing_errors()):
        return 0.0j
    return complex(0.0, -0.5 * (gx + gy))


def _make_numeric_gaussian(
    *,
    Q_inv: Any,
    centroid: Any,
    amplitude: Any,
    log_a: Any,
    opl: Any,
    jones: Any | None,
    wavelength: Any,
    n: Any,
    frame: Frame,
    label: str | None = None,
) -> GaussianBeam:
    num_cls = GaussianBeam.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "Q_inv", Q_inv)
    object.__setattr__(inst, "centroid", centroid)
    object.__setattr__(inst, "amplitude", amplitude)
    object.__setattr__(inst, "log_a", log_a)
    object.__setattr__(inst, "opl", opl)
    object.__setattr__(inst, "jones", jones)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


# ---------------------------------------------------------------------------
# GaussianBeam state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class GaussianBeam(Beam):
    """Paraxial fundamental (TEM00) Gaussian beam with general 2x2 astigmatic ``Q_inv``.

    Canonically parameterized by the 2x2 complex symmetric inverse beam parameter
    matrix ``Q_inv`` (with ``Im(Q_inv) < 0``), central ray ``centroid`` in physical
    coordinates ``[x, y, theta_x, theta_y]``, complex on-axis ``amplitude``,
    branch-cut-free accumulated propagation ``log_a``, optical path length ``opl``,
    and optional 2-vector ``jones`` polarization.

    ``centroid``, ``Q_inv`` and ``jones`` are given in the axes of ``frame``. After
    propagation, ``frame`` is the frame of the beam: its z axis follows the reference
    axis of the beam, which refraction and reflection turn, and its position and
    transverse axes are those of the last element.
    """

    Q_inv: Any
    centroid: Any = None
    amplitude: Node = 1.0
    log_a: Any = 0.0j
    opl: Node = 0.0
    jones: Any | None = None

    result_columns: ClassVar[tuple[str, ...]] = ("w", "R", "gouy_phase")

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            if self.centroid is None:
                object.__setattr__(self, "centroid", xp.zeros(4))
            return

        # Normalize Q_inv, centroid, and jones (preserving Node object arrays and traced arrays).
        object.__setattr__(self, "Q_inv", _normalize_array_field(self.Q_inv, (2, 2), "Q_inv", complex))

        if self.centroid is not None:
            object.__setattr__(self, "centroid", _normalize_array_field(self.centroid, (4,), "centroid", float))

        if self.jones is not None:
            object.__setattr__(self, "jones", _normalize_array_field(self.jones, (2,), "jones", complex))

    # -----------
    # Compilation & numeric conversion
    # -----------

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register ``frame``, scalar parameters, ``Q_inv``, ``centroid``, ``log_a``, and ``jones``."""
        base_slots = super().register_roots(ctx)
        q_slots = (
            (ctx.add_root(self.Q_inv[0, 0]), ctx.add_root(self.Q_inv[0, 1])),
            (ctx.add_root(self.Q_inv[1, 0]), ctx.add_root(self.Q_inv[1, 1])),
        )
        centroid_slots = (
            None
            if self.centroid is None
            else tuple(ctx.add_root(self.centroid[i]) for i in range(4))
        )
        jones_slots = (
            None
            if self.jones is None
            else (ctx.add_root(self.jones[0]), ctx.add_root(self.jones[1]))
        )
        log_a_slot = ctx.add_root(self.log_a)
        return {
            **base_slots,
            "Q_inv": q_slots,
            "centroid": centroid_slots,
            "jones": jones_slots,
            "log_a": log_a_slot,
        }

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a lightweight numeric ``GaussianBeam`` from compiled ``values``."""
        frame = self.frame.with_values(slots["frame"], values)
        param_slots = slots["params"]
        (q00, q01), (q10, q11) = slots["Q_inv"]
        Q_inv = xp.stack([
            xp.stack([1.0 * values[q00] + 0.0j, 1.0 * values[q01] + 0.0j]),
            xp.stack([1.0 * values[q10] + 0.0j, 1.0 * values[q11] + 0.0j]),
        ])
        if slots["centroid"] is None:
            centroid = xp.zeros(4)
        else:
            c0, c1, c2, c3 = slots["centroid"]
            centroid = xp.stack([1.0 * values[c0], 1.0 * values[c1], 1.0 * values[c2], 1.0 * values[c3]])
        if slots["jones"] is None:
            jones = None
        else:
            j0, j1 = slots["jones"]
            jones = xp.stack([1.0 * values[j0] + 0.0j, 1.0 * values[j1] + 0.0j])

        return _make_numeric_gaussian(
            Q_inv=Q_inv,
            centroid=centroid,
            amplitude=values[param_slots["amplitude"]],
            log_a=1.0 * values[slots["log_a"]] + 0.0j,
            opl=values[param_slots["opl"]],
            jones=jones,
            wavelength=values[param_slots["wavelength"]],
            n=values[param_slots["n"]],
            frame=frame,
            label=self.label,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        """Return a numerical copy of this beam with all expressions evaluated."""
        if getattr(type(self), "_is_numerical", False):
            return self
        bindings = {} if bindings is None else bindings
        if isinstance(self.Q_inv, np.ndarray) and self.Q_inv.dtype == object:
            q_vals = [[_eval_entry(self.Q_inv[i, j], bindings) for j in range(2)] for i in range(2)]
            Q_inv = _stack_backend_array(q_vals, 2, complex)
        elif hasattr(self.Q_inv, "shape") and not isinstance(self.Q_inv, np.ndarray):
            Q_inv = self.Q_inv
        else:
            Q_inv = xp.asarray(self.Q_inv, dtype=complex)

        if self.centroid is None:
            centroid = xp.zeros(4)
        elif isinstance(self.centroid, np.ndarray) and self.centroid.dtype == object:
            centroid = _stack_backend_array([_eval_entry(self.centroid[i], bindings) for i in range(4)], 1, float)
        elif hasattr(self.centroid, "shape") and not isinstance(self.centroid, np.ndarray):
            centroid = self.centroid
        else:
            centroid = xp.asarray(self.centroid, dtype=float)

        if self.jones is None:
            jones = None
        elif isinstance(self.jones, np.ndarray) and self.jones.dtype == object:
            jones = _stack_backend_array([_eval_entry(self.jones[i], bindings) for i in range(2)], 1, complex)
        elif hasattr(self.jones, "shape") and not isinstance(self.jones, np.ndarray):
            jones = self.jones
        else:
            jones = xp.asarray(self.jones, dtype=complex)

        log_a = _eval_entry(self.log_a, bindings)
        if not hasattr(log_a, "shape") and not isinstance(log_a, complex):
            try:
                log_a = complex(log_a)
            except (TypeError, ValueError, *tracing_errors()):
                log_a = 1.0 * log_a + 0.0j
        n_val = self.n.evaluate(bindings=bindings)
        wl_val = self.wavelength.evaluate(bindings=bindings)
        amp_val = self.amplitude.evaluate(bindings=bindings)
        opl_val = self.opl.evaluate(bindings=bindings)
        return _make_numeric_gaussian(
            Q_inv=Q_inv,
            centroid=centroid,
            amplitude=amp_val,
            log_a=log_a,
            opl=opl_val,
            jones=jones,
            wavelength=wl_val,
            n=n_val,
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    # -----------
    # State Protocols (GaussianLike, FieldLike)
    # -----------

    def gaussian_state(self) -> GaussianState:
        """Return the frozen numeric ``GaussianState`` carrier struct."""
        centroid = xp.zeros(4) if self.centroid is None else self.centroid
        return GaussianState(
            Q_inv=self.Q_inv,
            centroid=centroid,
            amplitude=self.amplitude,
            jones=self.jones,
        )

    def sample_field(self, x: Any, y: Any) -> Any:
        """Evaluate the 2D paraxial Gaussian field at ``(x, y)`` under ``exp(-i * omega * t)``."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        k = 2.0 * xp.pi * state.n / state.wavelength
        scale = xp.sqrt(2.0 * Z_VAC / state.n)
        return gaussian_field_2d(
            x,
            y,
            state.Q_inv,
            state.centroid,
            state.amplitude * scale,
            k,
            jones=state.jones,
        )

    def grid_hint(self) -> FieldGridHint:
        """Return spatial bounds (``+/- 4 w``) and transverse spatial-frequency bandwidth."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        wx = _to_host_float(state.wx)
        wy = _to_host_float(state.wy)
        xc = _to_host_float(state.centroid[0])
        yc = _to_host_float(state.centroid[1])
        tx = _to_host_float(state.centroid[2])
        ty = _to_host_float(state.centroid[3])
        k = _to_host_float(2.0 * xp.pi * state.n / state.wavelength)
        inv_Rx = _to_host_float(xp.abs(xp.real(state.Q_inv[0, 0])))
        inv_Ry = _to_host_float(xp.abs(xp.real(state.Q_inv[1, 1])))
        nu_x = 4.0 / wx + k * (abs(tx) + 4.0 * wx * inv_Rx)
        nu_y = 4.0 / wy + k * (abs(ty) + 4.0 * wy * inv_Ry)
        max_freq = float(min(0.99 * k, max(nu_x, nu_y)))
        return FieldGridHint(
            x_bounds=(xc - 4.0 * wx, xc + 4.0 * wx),
            y_bounds=(yc - 4.0 * wy, yc + 4.0 * wy),
            max_freq=max_freq,
        )

    # -----------
    # Bindings & symmetries
    # -----------

    @property
    def refractive_index(self) -> Any:
        """Refractive index of the current medium (alias for ``n``)."""
        return self.n

    @property
    def bindings(self) -> dict[Any, Any]:
        """Bindings provided to the system (``WAVELENGTH``)."""
        return {WAVELENGTH.key: self.wavelength}

    @property
    def symmetries(self) -> Symmetry:
        """Spatial symmetry flags inferred from ``Q_inv`` and ``centroid``."""
        try:
            q00 = complex(self.Q_inv[0, 0])
            q01 = complex(self.Q_inv[0, 1])
            q10 = complex(self.Q_inv[1, 0])
            q11 = complex(self.Q_inv[1, 1])
        except (TypeError, ValueError, *tracing_errors()):
            return Symmetry.NONE

        if self.centroid is not None:
            try:
                if any(abs(float(self.centroid[i])) > 1e-15 for i in range(4)):
                    return Symmetry.NONE
            except (TypeError, ValueError, *tracing_errors()):
                return Symmetry.NONE

        scale = max(abs(q00), abs(q11), 1.0)
        if abs(q01) > 1e-12 * scale or abs(q10) > 1e-12 * scale:
            return Symmetry.NONE
        if abs(q00 - q11) <= 1e-12 * scale:
            return Symmetry.ROTATIONAL | Symmetry.SEPARABLE
        return Symmetry.MIRROR_X | Symmetry.MIRROR_Y | Symmetry.SEPARABLE

    # -----------
    # Optical observables / properties
    # -----------

    def _intensity_matrix(self) -> Any:
        """Return the real 2x2 SPD matrix ``M_I = -(pi * n / lambda) * Im(Q_inv)``."""
        return -(np.pi * self.n / self.wavelength) * xp.imag(self.Q_inv)

    @property
    def wx(self) -> Any:
        """ISO 11146 second-moment beam radius along ``x`` [m]."""
        M_I_inv = inv_2x2(self._intensity_matrix())
        return xp.sqrt(M_I_inv[0, 0])

    @property
    def wy(self) -> Any:
        """ISO 11146 second-moment beam radius along ``y`` [m]."""
        M_I_inv = inv_2x2(self._intensity_matrix())
        return xp.sqrt(M_I_inv[1, 1])

    @property
    def w(self) -> Any:
        """Generalized RMS beam radius ``sqrt((wx^2 + wy^2) / 2)`` [m] (equals ``wx`` for round beams)."""
        M_I_inv = inv_2x2(self._intensity_matrix())
        return xp.sqrt(0.5 * (M_I_inv[0, 0] + M_I_inv[1, 1]))

    @property
    def beam_width(self) -> Any:
        """ISO 11146 generalized beam radius [m] (alias for ``w``)."""
        return self.w

    @property
    def Rx(self) -> Any:
        """Wavefront radius of curvature along ``x`` [m]."""
        return _curvature(xp.real(self.Q_inv[0, 0]))

    @property
    def Ry(self) -> Any:
        """Wavefront radius of curvature along ``y`` [m]."""
        return _curvature(xp.real(self.Q_inv[1, 1]))

    @property
    def R(self) -> Any:
        """Mean wavefront radius of curvature [m]."""
        return _curvature(0.5 * (xp.real(self.Q_inv[0, 0]) + xp.real(self.Q_inv[1, 1])))

    @property
    def Q(self) -> Any:
        """2x2 complex beam parameter matrix ``Q = (Q_inv)^{-1}``."""
        return inv_2x2(self.Q_inv)

    @property
    def qx(self) -> Any:
        """Complex beam parameter ``Q[0, 0]`` along ``x`` [m]."""
        return self.Q[0, 0]

    @property
    def qy(self) -> Any:
        """Complex beam parameter ``Q[1, 1]`` along ``y`` [m]."""
        return self.Q[1, 1]

    @property
    def q(self) -> Any:
        """Mean complex beam parameter ``(qx + qy) / 2`` [m] (exact ``q`` for round beams)."""
        Q_mat = self.Q
        return 0.5 * (Q_mat[0, 0] + Q_mat[1, 1])

    @property
    def z_r(self) -> Any:
        """Rayleigh range ``Im(q)`` [m]."""
        return xp.imag(self.q)

    @property
    def z0(self) -> Any:
        """Distance to waist ``-Re(q)`` [m] (positive ahead / converging, negative behind)."""
        return -xp.real(self.q)

    @property
    def w0(self) -> Any:
        """Waist radius [m]."""
        return xp.sqrt(self.z_r * self.wavelength / (np.pi * self.n))

    @property
    def gouy_phase(self) -> Any:
        """Branch-cut-free accumulated Gouy phase ``-Im(log_a)`` [rad]."""
        return -xp.imag(self.log_a)

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> GaussianBeam:
        """Scale complex amplitude by ``coeff`` and optionally update ``frame``."""
        return replace(self, amplitude=self.amplitude * coeff, frame=self.frame if frame_out is None else frame_out)

    @property
    def divergence_angle(self) -> Any:
        """Far-field divergence half-angle ``wavelength / (pi * n * w0)`` [rad]."""
        return self.wavelength / (np.pi * self.w0 * self.n)

    @property
    def NA(self) -> Any:
        """Numerical aperture ``n * divergence_angle = wavelength / (pi * w0)``."""
        return self.wavelength / (np.pi * self.w0)

    @property
    def power(self) -> Any:
        """Integrated transverse power ``|a|^2 * (pi / (2 * sqrt(det M_I))) * ||jones||^2``."""
        M_I = self._intensity_matrix()
        det_M_I = M_I[0, 0] * M_I[1, 1] - M_I[0, 1] * M_I[1, 0]
        amp_sq = xp.real(self.amplitude) ** 2 + xp.imag(self.amplitude) ** 2
        base_power = amp_sq * (np.pi / (2.0 * xp.sqrt(det_M_I)))
        if self.jones is None:
            return base_power
        jones_sq = xp.real(xp.sum(xp.conj(self.jones) * self.jones))
        return base_power * jones_sq

    def overlap_with(self, other: GaussianBeam) -> Any:
        """Power coupling efficiency in ``[0, 1]`` between two general astigmatic Gaussian beams."""
        require(
            xp.abs(self.n - other.n) <= 1e-6,
            "Cannot calculate overlap between beams in different media.",
        )
        require(
            xp.abs(self.wavelength - other.wavelength)
            <= 1e-6 * xp.maximum(xp.abs(self.wavelength), xp.abs(other.wavelength)),
            "Cannot calculate overlap between beams of different wavelengths.",
        )
        M1 = -xp.imag(self.Q_inv)
        M2 = -xp.imag(other.Q_inv)
        det1 = M1[0, 0] * M1[1, 1] - M1[0, 1] * M1[1, 0]
        det2 = M2[0, 0] * M2[1, 1] - M2[0, 1] * M2[1, 0]
        diff = xp.conj(self.Q_inv) - other.Q_inv
        det_diff = diff[0, 0] * diff[1, 1] - diff[0, 1] * diff[1, 0]
        spatial_overlap = 4.0 * xp.sqrt(det1 * det2) / xp.abs(det_diff)
        if self.jones is not None and other.jones is not None:
            j1 = self.jones
            j2 = other.jones
            n1_sq = xp.real(xp.sum(xp.conj(j1) * j1))
            n2_sq = xp.real(xp.sum(xp.conj(j2) * j2))
            inner = xp.sum(xp.conj(j1) * j2)
            inner_sq = xp.real(inner) ** 2 + xp.imag(inner) ** 2
            denom = n1_sq * n2_sq
            pol_overlap = xp.where(denom > 0.0, inner_sq / xp.where(denom > 0.0, denom, 1.0), 0.0)
            return spatial_overlap * pol_overlap
        return spatial_overlap

    # -----------
    # Ergonomic factories
    # -----------

    @classmethod
    def from_q(
        cls,
        q: complex | Node | tuple[Any, Any],
        wavelength: float | Node,
        n: float | Node = 1.0,
        *,
        centroid: Any = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> GaussianBeam:
        """Create a ``GaussianBeam`` from scalar ``q`` or astigmatic ``(qx, qy)``."""
        qx, qy = _unpack_pair(q)
        _require_q_concrete(qx)
        _require_q_concrete(qy)
        _require_positive_concrete(wavelength, "wavelength")
        _require_positive_concrete(n, "n")
        Q_inv = _build_diag_q_inv(1.0 / qx, 1.0 / qy)
        log_a = _initial_gouy_log_a(qx, qy)
        kwargs: dict[str, Any] = {
            "Q_inv": Q_inv,
            "wavelength": wavelength,
            "n": n,
            "centroid": centroid,
            "amplitude": amplitude,
            "log_a": log_a,
            "jones": jones,
            "label": label,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    @classmethod
    def from_waist(
        cls,
        w0: float | Node | tuple[Any, Any],
        wavelength: float | Node,
        z0: float | Node | tuple[Any, Any] = 0.0,
        n: float | Node = 1.0,
        *,
        centroid: Any = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> GaussianBeam:
        """Create a ``GaussianBeam`` from waist radius ``w0`` (or ``(w0x, w0y)``) and waist position ``z0``."""
        w0x, w0y = _unpack_pair(w0)
        z0x, z0y = _unpack_pair(z0)
        _require_positive_concrete(w0x, "w0")
        _require_positive_concrete(w0y, "w0")
        _require_positive_concrete(wavelength, "wavelength")
        _require_positive_concrete(n, "n")
        _require_finite_real_concrete(z0x, "z0")
        _require_finite_real_concrete(z0y, "z0")

        z_rx = (np.pi * w0x * w0x * n) / wavelength
        z_ry = (np.pi * w0y * w0y * n) / wavelength
        qx = -z0x + 1j * z_rx
        qy = -z0y + 1j * z_ry
        return cls.from_q(
            (qx, qy),
            wavelength=wavelength,
            n=n,
            centroid=centroid,
            amplitude=amplitude,
            jones=jones,
            frame=frame,
            label=label,
        )

    @classmethod
    def from_w_and_R(
        cls,
        w: float | Node | tuple[Any, Any],
        R: float | Node | tuple[Any, Any],
        wavelength: float | Node,
        n: float | Node = 1.0,
        *,
        centroid: Any = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> GaussianBeam:
        """Create a ``GaussianBeam`` from radius ``w`` and wavefront curvature ``R`` (scalar or 2-tuple)."""
        wx, wy = _unpack_pair(w)
        Rx, Ry = _unpack_pair(R)
        _require_positive_concrete(wx, "w")
        _require_positive_concrete(wy, "w")
        _require_positive_concrete(wavelength, "wavelength")
        _require_positive_concrete(n, "n")

        def _inv_q(w_axis: Any, R_axis: Any) -> Any:
            inv_imag = -wavelength / (np.pi * n * w_axis * w_axis)
            if _is_node(R_axis):
                inv_real = 1.0 / R_axis
            else:
                require(
                    xp.all(~xp.isnan(R_axis) & (R_axis != 0)),
                    "R must be nonzero and not NaN; infinity is allowed.",
                )
                is_inf = xp.isinf(R_axis)
                inv_real = xp.where(is_inf, 0.0, 1.0 / xp.where(is_inf, 1.0, R_axis))
            return inv_real + 1j * inv_imag

        inv_qx = _inv_q(wx, Rx)
        inv_qy = _inv_q(wy, Ry)
        Q_inv = _build_diag_q_inv(inv_qx, inv_qy)
        qx = 1.0 / inv_qx
        qy = 1.0 / inv_qy
        log_a = _initial_gouy_log_a(qx, qy)
        kwargs: dict[str, Any] = {
            "Q_inv": Q_inv,
            "wavelength": wavelength,
            "n": n,
            "centroid": centroid,
            "amplitude": amplitude,
            "log_a": log_a,
            "jones": jones,
            "label": label,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    @classmethod
    def from_divergence(
        cls,
        theta: float | Node | tuple[Any, Any],
        wavelength: float | Node,
        n: float | Node = 1.0,
        *,
        centroid: Any = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> GaussianBeam:
        """Create a ``GaussianBeam`` at its waist from far-field divergence half-angle ``theta``."""
        tx, ty = _unpack_pair(theta)
        _require_positive_concrete(tx, "theta")
        _require_positive_concrete(ty, "theta")
        _require_positive_concrete(wavelength, "wavelength")
        _require_positive_concrete(n, "n")
        w0x = wavelength / (np.pi * tx * n)
        w0y = wavelength / (np.pi * ty * n)
        return cls.from_waist(
            (w0x, w0y),
            wavelength=wavelength,
            z0=0.0,
            n=n,
            centroid=centroid,
            amplitude=amplitude,
            jones=jones,
            frame=frame,
            label=label,
        )

    @classmethod
    def from_fiber_tip(
        cls,
        wavelength: float | Node,
        NA: float | Node | None = None,
        MFD: float | Node | None = None,
        n: float | Node = 1.0,
        *,
        centroid: Any = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> GaussianBeam:
        """Create a ``GaussianBeam`` leaving a single-mode fiber tip from ``NA`` or ``MFD``."""
        if NA is None and MFD is None:
            raise ValueError("Must provide either 'NA' or 'MFD' to characterize the fiber tip.")
        if NA is not None and MFD is not None:
            raise ValueError("Give either 'NA' or 'MFD', not both; they describe the same mode.")
        _require_positive_concrete(wavelength, "wavelength")
        _require_positive_concrete(n, "n")
        if NA is not None:
            _require_positive_concrete(NA, "NA")
            w0 = wavelength / (np.pi * NA)
        else:
            _require_positive_concrete(MFD, "MFD")
            w0 = MFD / 2.0
        return cls.from_waist(
            w0,
            wavelength=wavelength,
            z0=0.0,
            n=n,
            centroid=centroid,
            amplitude=amplitude,
            jones=jones,
            frame=frame,
            label=label,
        )


# ---------------------------------------------------------------------------
# FusedABCDNode & GaussianFamily
# ---------------------------------------------------------------------------


def _register_atomic_roots(node: AtomicNode, ctx: Any) -> dict[str, Any]:
    return {
        "element": node.element.register_roots(ctx),
        "frame_in": node.frame_in.register_roots(ctx),
        "frame_out": node.frame_out.register_roots(ctx),
        "n_in": ctx.add_root(node.n_in),
        "n_out": ctx.add_root(node.n_out),
    }


@dataclass(frozen=True)
class GaussianStepNode(IRNode):
    """Single Gaussian operator node with ``op.length`` registered uniformly for OPL tracking."""

    atomic: AtomicNode

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register operator, frames, refractive indices, and operator length."""
        return _register_atomic_roots(self.atomic, ctx)


@dataclass(frozen=True)
class FusedABCDNode(IRNode):
    """Unprobed contiguous chain of elementary ABCD steps fused into one compiled stage.

    Elementary Gouy phase increments ``-0.5 * log_det_2x2_schur(W*)`` are accumulated
    step-by-step inside the fused execution to preserve branch-cut freedom across foci.
    """

    nodes: tuple[AtomicNode, ...]
    label: str = ""

    def register_roots(self, ctx: Any) -> tuple[dict[str, Any], ...]:
        """Register all child nodes' operators, frames, and refractive indices."""
        return tuple(_register_atomic_roots(node, ctx) for node in self.nodes)


def _is_fusable_abcd(node: IRNode) -> bool:
    """Return True if ``node`` is an unprobed pure-ABCD AtomicNode."""
    if not isinstance(node, AtomicNode) or node.probe_index is not None:
        return False
    el = node.element
    if isinstance(el, JonesMask):
        return False
    if isinstance(el, FieldMask) and Symmetry.UNIFORM in el.symmetries:
        return False
    if el.interface_branch is not None:
        return bool(getattr(el, "surface", None) is not None and el.surface.is_paraxial_exact)
    if el.diffraction_order_params is not None:
        return True
    return el.is_propagation or isinstance(el, Paraxial4x4)


class _Width(NamedTuple):
    """How a family keeps the width of its beam. The geometry below serves every such family."""

    step: Any  # ``abcd_step``: (width, u, log_a, M, s) -> (width, u, log_a, d_log_a)
    turn: Any  # (width, R): the width in transverse axes turned by the 2x2 matrix ``R``
    mirror: Any  # (width, s2, s4): the width with the axes mirrored where the signs are -1


_Q_INV = _Width(
    step=abcd_step,
    turn=lambda Q_inv, R: xp.dot(R, xp.dot(Q_inv, R.T)),
    mirror=lambda Q_inv, s2, s4: _mirrored(Q_inv, s2),
)


# The frame of a Gaussian beam is the frame of the beam itself: its z axis is the
# reference axis of the beam, which only refraction and reflection turn. At each
# element the frame takes the position and transverse axes of the element, and the
# centroid and ``Q_inv`` are expressed in it.


def _tilt(v: Any, a: Any, b: Any) -> Any:
    """Turn ``v``, normal to the unit vector ``a``, by the smallest rotation from ``a`` to ``b``."""
    return v - (xp.dot(v, b) / (1.0 + xp.dot(a, b))) * (a + b)


def _beam_frame(origin: Any, axes: tuple[Any, Any, Any], nominal: Frame) -> Frame:
    """Numeric frame of the beam with position ``origin`` and axes ``(x, y, z)``.

    The frame keeps the exact rotation matrix for the next step. Its angles come from
    that matrix, in the Euler representation closest to the angles of ``nominal``, so
    a frame with the orientation of ``nominal`` reads like it.
    """
    R = xp.stack(axes, axis=1)

    def angles() -> tuple[Any, Any, Any]:
        given = (nominal.yaw, nominal.pitch, nominal.roll)
        yaw, pitch, roll = _extract_euler_xp(R)

        def near(found: tuple[Any, Any, Any]) -> Any:
            # Whole turns are dropped through arctan2, which keeps the derivative of ``found``.
            return xp.stack([g + xp.arctan2(xp.sin(f - g), xp.cos(f - g)) for f, g in zip(found, given)])

        one = near((yaw, pitch, roll))
        other = near((np.pi - yaw, pitch + np.pi, roll + np.pi))  # the same orientation
        nominal_angles = xp.stack([1.0 * g for g in given])
        closer = xp.sum(xp.abs(one - nominal_angles)) <= xp.sum(xp.abs(other - nominal_angles))
        nearest = xp.where(closer, one, other)
        return nearest[0], nearest[1], nearest[2]

    return _make_turned_frame(origin[0], origin[1], origin[2], R, angles, label=nominal.label)


def _arrive(
    Q_inv: Any,
    u: Any,
    log_a: Any,
    jones: Any | None,
    frame: Frame,
    target: Frame,
    *,
    keep_axes: bool,
    advance: bool,
    width: _Width = _Q_INV,
) -> tuple[Any, Any, Any, Any, Any | None, Frame, Any, Any]:
    """Take the beam to the plane of the ``target`` frame and express it there.

    Parameters
    ----------
    keep_axes : bool
        Keep the transverse axes of the beam (mirrors) instead of taking those of ``target``.

    Returns
    -------
    Q_inv, u, log_a, d_log_a, jones, beam, distance, side, target_axes, G
        The state in the ``beam`` frame and the ``distance`` propagated along the beam
        axis. ``side`` is -1 if the beam reaches ``target`` from behind.
        ``target_axes`` (3x2) are the x and y axes of ``target`` turned normal to the
        beam, with x mirrored in that case, and ``G`` is its rotation matrix.
    """
    if not keep_axes and frame._upright and target._upright:
        # Neither is rotated (most benches): the general path below reduces to this.
        if advance:
            distance = target.z - frame.z
            Q_inv, u, log_a, d_log_a = width.step(Q_inv, u, log_a, abcd_free_space(distance))
        else:  # The gap before an unrotated element is a Space of its own.
            distance, d_log_a = 0.0, 0.0
        shift = xp.stack([frame.x - target.x, frame.y - target.y])
        u = xp.concatenate([u[:2] + shift, u[2:]])
        G = np.eye(3)
        return Q_inv, u, log_a, d_log_a, jones, target, distance, 1.0, G[:, :2], G

    F = frame.rotation_matrix()
    G = target.rotation_matrix()
    o_beam = frame.position()
    o_target = target.position()
    axis = F[:, 2]
    side = xp.where(xp.dot(axis, G[:, 2]) >= 0.0, 1.0, -1.0)
    normal = side * G[:, 2]

    # A soft aperture makes the centroid complex; geometry uses its real part.
    point = o_beam + xp.real(u[0]) * F[:, 0] + xp.real(u[1]) * F[:, 1]
    cos_axis = xp.dot(axis, normal)
    require(xp.all(cos_axis > 1e-12), "A Gaussian beam runs parallel to the plane of an element.")
    distance = xp.dot(o_target - point, normal) / cos_axis
    Q_inv, u, log_a, d_log_a = width.step(Q_inv, u, log_a, abcd_free_space(distance))
    origin = o_target + xp.dot(point + distance * axis - o_target, axis) * axis

    target_axes = xp.stack([_tilt(side * G[:, 0], normal, axis), _tilt(G[:, 1], normal, axis)], axis=1)
    if keep_axes:
        x_axis, y_axis = F[:, 0], F[:, 1]
    else:
        x_axis, y_axis = target_axes[:, 0], target_axes[:, 1]
    new_axes = xp.stack([x_axis, y_axis])
    turn = xp.dot(new_axes, F[:, :2])  # 2x2 rotation from the old axes to the new
    shift = xp.dot(new_axes, o_beam - o_target)
    Q_inv = width.turn(Q_inv, turn)
    u = xp.concatenate([xp.dot(turn, u[:2]) + shift, xp.dot(turn, u[2:])])
    if jones is not None:
        jones = xp.dot(turn, jones)

    beam = _beam_frame(origin, (x_axis, y_axis, axis), target)
    return Q_inv, u, log_a, d_log_a, jones, beam, distance, side, target_axes, G


def _mirrored(M: Any, signs: Any) -> Any:
    """``S @ M @ S`` for the diagonal matrix ``S`` of ``signs``."""
    return signs[:, None] * M * signs[None, :]


def _flip_x(side: Any) -> tuple[Any, Any]:
    """Signs of ``(x, y)`` and of the central ray that mirror the x axis where ``side`` is -1."""
    o = 0.0 * side + 1.0
    return xp.stack([side, o]), xp.stack([side, o, side, o])


def _apply_atomic_raw(
    Q_inv: Any,
    u: Any,
    log_a: Any,
    amplitude: Any,
    opl: Any,
    jones: Any | None,
    n_cur: Any,
    wavelength: Any,
    frame_cur: Frame,
    node: AtomicNode,
    node_slots: dict[str, Any],
    values: Any,
    width: _Width = _Q_INV,
) -> tuple[Any, Any, Any, Any, Any, Any | None, Any, Frame]:
    """Execute one elementary Gaussian ABCD/Jones/Filter step on raw numeric arrays.

    ``Q_inv`` is the width of the beam in the form that ``width`` handles.
    """
    el = node.element
    el_num = el.with_values(node_slots["element"], values)
    frame_out = node.frame_out.with_values(node_slots["frame_out"], values)
    n_out = values[node_slots["n_out"]]

    # A propagation ends at its exit plane; every other element acts at its own frame.
    target = frame_out if el.is_propagation else node.frame_in.with_values(node_slots["frame_in"], values)
    mirror = el.interface_branch == "r" or el.diffraction_order_params is not None
    Q_inv, u, log_a, d_log_a, jones, beam, distance, side, target_axes, G = _arrive(
        Q_inv, u, log_a, jones, frame_cur, target, keep_axes=mirror, advance=el.is_propagation, width=width
    )
    amplitude = amplitude * xp.exp(d_log_a)
    opl = opl + n_cur * distance

    if el.is_propagation or is_identity_element(el):
        return Q_inv, u, log_a, amplitude, opl, jones, n_out, beam

    if el.diffraction_order_params is not None:
        period, order, reflective = el_num.diffraction_order_params  # type: ignore[misc]
        n_in = values[node_slots["n_in"]]
        F = beam.rotation_matrix()
        x_axis, y_axis, axis = F[:, 0], F[:, 1], F[:, 2]
        origin = beam.position()
        o_target = target.position()
        hit = origin + xp.real(u[0]) * x_axis + xp.real(u[1]) * y_axis

        R_out_local, M, _ = diffraction_order_step(
            xp.dot(G.T, F),
            n_in,
            n_out,
            wavelength,
            period,
            order,
            reflective,
        )
        if reflective:
            flip_2, flip_4 = _flip_x(-1.0)
            Q_inv = width.mirror(Q_inv, flip_2, flip_4)
            u = u * flip_4
            if jones is not None:
                jones = -(jones * flip_2)

        Q_inv_1, u_1, log_a_1, d_log_a = width.step(Q_inv, u, log_a, M)
        amp_1 = amplitude * xp.exp(d_log_a)
        R_out_world = xp.dot(G, R_out_local)
        d_out_w = R_out_world[:, 2]
        origin_out = o_target + xp.dot(hit - o_target, d_out_w) * d_out_w
        axes = (R_out_world[:, 0], R_out_world[:, 1], d_out_w)
        exit_frame = _beam_frame(origin_out, axes, frame_out)
        return Q_inv_1, u_1, log_a_1, amp_1, opl, jones, n_out, exit_frame

    s2, s4 = _flip_x(side)

    if el.interface_branch in ("t", "r"):
        surface = el_num.surface
        F = beam.rotation_matrix()
        normal = side * G[:, 2]
        # Surface curvature in the transverse axes of the beam. Seen from behind, it changes sign.
        turn = xp.dot(F[:, :2].T, target_axes)
        C_surf = side * xp.dot(turn, xp.dot(_mirrored(surface.curvature(), s2), turn.T))

        cos_i, sin2_i, cos_phi, sin_phi = _incidence_geometry(target.relative_to(beam))
        C_ts = _rotate_2x2(C_surf, cos_phi, -sin_phi)

        if el.interface_branch == "t":
            n1 = values[node_slots["n_in"]]
            n2 = n_out
            M_ts = abcd_oblique_interface(n1, n2, C_ts, cos_theta_i=cos_i, sin2_theta_i=sin2_i)
        else:
            M_ts = abcd_curved_mirror(C_ts, cos_theta_i=cos_i)
        M = _rotate_4x4(M_ts, cos_phi, sin_phi)
        Q_inv_1, u_1, log_a_1, d_log_a = width.step(Q_inv, u, log_a, M)
        amp_1 = amplitude * xp.exp(d_log_a)

        x_axis, y_axis, axis = F[:, 0], F[:, 1], F[:, 2]
        origin = beam.position()
        o_target = target.position()
        if el.interface_branch == "t" and beam._upright:  # Met head on: axis and origin stay.
            return Q_inv_1, u_1, log_a_1, amp_1, opl, jones, n_out, beam
        if el.interface_branch == "t":
            # Snell's law turns the axis; the new origin stays on the line through the vertex.
            ratio = n1 / n2
            cos_t = xp.sqrt(1.0 - ratio * ratio * sin2_i)
            new_axis = ratio * axis + (cos_t - ratio * cos_i) * normal
            hit = origin + xp.real(u[0]) * x_axis + xp.real(u[1]) * y_axis
            origin = o_target + xp.dot(hit - o_target, new_axis) * new_axis
            axes = (_tilt(x_axis, axis, new_axis), _tilt(y_axis, axis, new_axis), new_axis)
        else:
            refl = el_num.reflectivity
            refl_pos = refl > 0.0
            amp_1 = amp_1 * xp.where(refl_pos, xp.sqrt(xp.where(refl_pos, refl, 1.0)), 0.0)

            def reflected(v: Any) -> Any:
                return v - 2.0 * xp.dot(v, normal) * normal

            origin = o_target + reflected(origin - o_target)
            # The reflected frame stays right-handed, so its x axis is mirrored.
            axes = (-reflected(x_axis), reflected(y_axis), reflected(axis))
            flip_2, flip_4 = _flip_x(-1.0)
            Q_inv_1 = width.mirror(Q_inv_1, flip_2, flip_4)
            u_1 = u_1 * flip_4
            if jones is not None:  # E -> -E + 2 (n . E) n, in the mirrored axes: (jx, -jy).
                jones = -(jones * flip_2)
        exit_frame = _beam_frame(origin, axes, frame_out)
        return Q_inv_1, u_1, log_a_1, amp_1, opl, jones, n_out, exit_frame

    if isinstance(el, JonesMask):
        J = _mirrored(el_num.jones(0.0, 0.0, wavelength), s2)
        j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if jones is None else jones
        jones_1 = xp.dot(J, j_in)
        return Q_inv, u, log_a, amplitude, opl, jones_1, n_out, beam

    if isinstance(el, FieldMask) and Symmetry.UNIFORM in el.symmetries:
        mask_val = el_num.mask(0.0, 0.0, wavelength)
        m_arr = mask_val if hasattr(mask_val, "shape") else xp.asarray(mask_val)
        if m_arr.ndim == 2 and m_arr.shape == (2, 2):
            j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if jones is None else jones
            jones_1 = xp.dot(_mirrored(m_arr, s2), j_in)
            return Q_inv, u, log_a, amplitude, opl, jones_1, n_out, beam
        amp_1 = amplitude * mask_val
        return Q_inv, u, log_a, amp_1, opl, jones, n_out, beam

    if isinstance(el, Paraxial4x4):
        M, offset = el_num.paraxial_4x4(n_cur, wavelength)
        M = _mirrored(M, s4)
        Q_inv_1, u_1, log_a_1, d_log_a = width.step(Q_inv, u, log_a, M, offset * s4)
        amp_1 = amplitude * xp.exp(d_log_a)
        length = el_num.element_length
        opl_1 = opl + n_out * length
        if beam._upright and frame_out._upright:
            exit_frame = _make_numeric_frame(
                x=beam.x, y=beam.y, z=beam.z + length, label=frame_out.label, upright=True
            )
        else:
            F = beam.rotation_matrix()
            exit_frame = _beam_frame(
                beam.position() + length * F[:, 2], (F[:, 0], F[:, 1], F[:, 2]), frame_out
            )
        return Q_inv_1, u_1, log_a_1, amp_1, opl_1, jones, n_out, exit_frame

    raise TypeError(f"GaussianFamily cannot lower element {type(el).__name__}.")


class GaussianFamily(Family):
    """Propagation family for paraxial 4x4 general astigmatic Gaussian beams."""

    name = "gaussian"
    produces: ClassVar[type[OpticalState]] = GaussianBeam

    def __init__(self, fallback: Family | None = None):
        self._fallback = fallback

    @property
    def fallback(self) -> Family | None:
        """Lazy fallback to ``FieldFamily`` (avoids circular imports)."""
        if self._fallback is not None:
            return self._fallback
        from diffractix.states.field import field_family
        return field_family

    @fallback.setter
    def fallback(self, value: Family | None) -> None:
        self._fallback = value

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        """Accept any state class implementing ``GaussianLike``."""
        return issubclass(state_cls, GaussianLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        """Support probes, spaces, paraxial interfaces/mirrors, uniform Jones/masks, and Paraxial4x4."""
        if element.interface_branch is not None:
            return bool(getattr(element, "surface", None) is not None and element.surface.is_paraxial_exact)
        if element.diffraction_order_params is not None:
            return True
        if is_identity_element(element) or element.is_propagation:
            return True
        if isinstance(element, JonesMask):
            return Symmetry.UNIFORM in element.symmetries
        if isinstance(element, FieldMask) and Symmetry.UNIFORM in element.symmetries:
            return True
        if isinstance(element, Paraxial4x4):
            return True
        return False

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        """Prepend ``EnterNode`` and fuse unprobed contiguous pure-ABCD runs into ``FusedABCDNode``."""
        nodes = list(segment.nodes)
        fused: list[IRNode] = []

        if not nodes or not isinstance(nodes[0], EnterNode):
            fused.append(
                EnterNode(
                    source_family=segment.source_family,
                    target_family=self,
                    label="enter_gaussian",
                )
            )

        i = 0
        n_nodes = len(nodes)
        while i < n_nodes:
            node = nodes[i]
            if _is_fusable_abcd(node):
                run: list[AtomicNode] = [node]  # type: ignore[list-item]
                j = i + 1
                while j < n_nodes and _is_fusable_abcd(nodes[j]):
                    run.append(nodes[j])  # type: ignore[arg-type]
                    j += 1
                if len(run) > 1:
                    label = "+".join(item.label for item in run if item.label)
                    fused.append(FusedABCDNode(nodes=tuple(run), label=label))
                else:
                    fused.append(GaussianStepNode(atomic=run[0]))
                i = j
            elif isinstance(node, AtomicNode):
                fused.append(GaussianStepNode(atomic=node))
                i += 1
            else:
                fused.append(node)
                i += 1

        return replace(segment, nodes=tuple(fused))

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        """Lower ``EnterNode``, ``AtomicNode``, or ``FusedABCDNode`` into a ``CompiledStage``."""
        if isinstance(node, EnterNode):
            def execute_enter(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                if isinstance(state, GaussianBeam):
                    return state, None
                gs = state.gaussian_state()  # type: ignore[attr-defined]
                beam = _make_numeric_gaussian(
                    Q_inv=gs.Q_inv,
                    centroid=gs.centroid,
                    amplitude=gs.amplitude,
                    log_a=0.0j,
                    opl=0.0,
                    jones=gs.jones,
                    wavelength=state.wavelength,  # type: ignore[attr-defined]
                    n=state.n,
                    frame=state.frame,
                    label=state.label,
                )
                return beam, Diagnostics(method="gaussian_enter")

            return CompiledStage(execute=execute_enter, label=node.label or "enter_gaussian")

        if isinstance(node, FusedABCDNode):
            child_nodes = node.nodes
            child_slots = slots

            def execute_fused(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                assert isinstance(state, GaussianBeam)
                Q_inv = state.Q_inv
                u = state.centroid
                log_a = state.log_a
                amp = state.amplitude
                opl = state.opl
                jones = state.jones
                n_cur = state.n
                frame_cur = state.frame
                wl = state.wavelength

                for c_node, c_slots in zip(child_nodes, child_slots, strict=True):
                    Q_inv, u, log_a, amp, opl, jones, n_cur, frame_cur = _apply_atomic_raw(
                        Q_inv, u, log_a, amp, opl, jones, n_cur, wl, frame_cur, c_node, c_slots, values
                    )

                out = _make_numeric_gaussian(
                    Q_inv=Q_inv,
                    centroid=u,
                    amplitude=amp,
                    log_a=log_a,
                    opl=opl,
                    jones=jones,
                    wavelength=wl,
                    n=n_cur,
                    frame=frame_cur,
                    label=state.label,
                )
                return out, Diagnostics(method="gaussian_abcd_fused", approximations=("paraxial",))

            return CompiledStage(execute=execute_fused, label=node.label or "fused_abcd")

        if isinstance(node, (AtomicNode, GaussianStepNode)):
            atomic = node.atomic if isinstance(node, GaussianStepNode) else node
            atomic_slots = slots

            def execute_atomic(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                assert isinstance(state, GaussianBeam)
                Q_inv, u, log_a, amp, opl, jones, n_cur, frame_cur = _apply_atomic_raw(
                    state.Q_inv,
                    state.centroid,
                    state.log_a,
                    state.amplitude,
                    state.opl,
                    state.jones,
                    state.n,
                    state.wavelength,
                    state.frame,
                    atomic,
                    atomic_slots,
                    values,
                )
                out = _make_numeric_gaussian(
                    Q_inv=Q_inv,
                    centroid=u,
                    amplitude=amp,
                    log_a=log_a,
                    opl=opl,
                    jones=jones,
                    wavelength=state.wavelength,
                    n=n_cur,
                    frame=frame_cur,
                    label=state.label,
                )
                return out, Diagnostics(method="gaussian_abcd", approximations=("paraxial",))

            return CompiledStage(
                execute=execute_atomic,
                probe_index=atomic.probe_index,
                record_before=atomic.record_before,
                record_after=atomic.record_after,
                label=atomic.label,
            )

        raise TypeError(f"GaussianFamily cannot lower IR node {type(node).__name__}.")


gaussian_family = GaussianFamily()
GaussianBeam.native_family = gaussian_family
