"""Non-ideal M^2 second-moment beam state (``MomentBeam``) and ``MomentFamily``."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Real
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.backend import require, xp
from diffractix.compiler.ir import AtomicNode, EnterNode, IRNode, IRSegment
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import (
    FieldMask,
    JonesMask,
    Paraxial4x4,
    PhaseGradient,
    is_identity_element,
)
from diffractix.geometry import Frame
from diffractix.graph import Node
from diffractix.kernels.abcd import (
    abcd_curved_mirror,
    abcd_free_space,
    abcd_oblique_interface,
    incidence_geometry as _incidence_geometry,
    rotate_2x2 as _rotate_2x2,
    rotate_4x4 as _rotate_4x4,
)
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.protocols import Diagnostics, MomentLike, MomentState
from diffractix.states.state import Beam, OpticalState
from diffractix.system.symbols import WAVELENGTH


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_node(value: Any) -> bool:
    return isinstance(value, Node)


def _eval_entry(entry: Any, bindings: dict[Any, Any]) -> Any:
    if isinstance(entry, Node):
        return entry.evaluate(bindings=bindings)
    return entry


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


def _det_3x3(
    a00: Any, a01: Any, a02: Any,
    a10: Any, a11: Any, a12: Any,
    a20: Any, a21: Any, a22: Any,
) -> Any:
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _det_4x4(M: Any) -> Any:
    """Explicit 4x4 cofactor determinant in pure ``xp`` (works on Autograd, JAX, CasADi)."""
    m00, m01, m02, m03 = M[0, 0], M[0, 1], M[0, 2], M[0, 3]
    m10, m11, m12, m13 = M[1, 0], M[1, 1], M[1, 2], M[1, 3]
    m20, m21, m22, m23 = M[2, 0], M[2, 1], M[2, 2], M[2, 3]
    m30, m31, m32, m33 = M[3, 0], M[3, 1], M[3, 2], M[3, 3]

    c0 = _det_3x3(m11, m12, m13, m21, m22, m23, m31, m32, m33)
    c1 = _det_3x3(m10, m12, m13, m20, m22, m23, m30, m32, m33)
    c2 = _det_3x3(m10, m11, m13, m20, m21, m23, m30, m31, m33)
    c3 = _det_3x3(m10, m11, m12, m20, m21, m22, m30, m31, m32)
    return m00 * c0 - m01 * c1 + m02 * c2 - m03 * c3


def _make_numeric_moment(
    *,
    V: Any,
    centroid: Any,
    power: Any,
    wavelength: Any,
    n: Any,
    frame: Frame,
    label: str | None = None,
) -> MomentBeam:
    num_cls = MomentBeam.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "V", V)
    object.__setattr__(inst, "centroid", centroid)
    object.__setattr__(inst, "power", power)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


# ---------------------------------------------------------------------------
# MomentBeam state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class MomentBeam(Beam):
    """Non-ideal ``M^2`` beam parameterized by its 4x4 second-moment covariance matrix ``V``.

    Coordinates are physical-angle ``u = [x, y, theta_x, theta_y]``. Under lossless
    real first-order ABCD evolution ``V_1 = M V_0 M^T``, both ``n^4 * det(V)`` and
    the canonical reduced determinant ``det(V_red) = det(S_n V S_n)`` with
    ``S_n = diag(1, 1, n, n)`` are exact invariants across index-changing interfaces.
    """

    V: Any
    centroid: Any = None
    power: Node = 1.0

    result_columns: ClassVar[tuple[str, ...]] = ("wx", "wy", "M2_x", "M2_y")

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            if self.centroid is None:
                object.__setattr__(self, "centroid", xp.zeros(4))
            return

        v_arr = np.asarray(self.V, dtype=object)
        if v_arr.shape != (4, 4):
            raise ValueError(f"V must have shape (4, 4), got {v_arr.shape}.")
        if not any(isinstance(v, Node) for v in v_arr.flat):
            v_arr = np.asarray(self.V, dtype=float)
        object.__setattr__(self, "V", v_arr)

        if self.centroid is not None:
            c_arr = np.asarray(self.centroid, dtype=object)
            if c_arr.shape != (4,):
                raise ValueError(f"centroid must have shape (4,), got {c_arr.shape}.")
            if not any(isinstance(v, Node) for v in c_arr.flat):
                c_arr = np.asarray(self.centroid, dtype=float)
            object.__setattr__(self, "centroid", c_arr)

    # -----------
    # Compilation & numeric conversion
    # -----------

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register ``frame``, scalar parameters, ``V``, and ``centroid``."""
        base_slots = super().register_roots(ctx)
        v_slots = tuple(
            tuple(ctx.add_root(self.V[i, j]) for j in range(4))
            for i in range(4)
        )
        centroid_slots = (
            None
            if self.centroid is None
            else tuple(ctx.add_root(self.centroid[i]) for i in range(4))
        )
        return {
            **base_slots,
            "V": v_slots,
            "centroid": centroid_slots,
        }

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a lightweight numeric ``MomentBeam`` from compiled ``values``."""
        frame = self.frame.with_values(slots["frame"], values)
        param_slots = slots["params"]
        v_slots = slots["V"]
        V = xp.stack([
            xp.stack([1.0 * values[v_slots[i][j]] for j in range(4)])
            for i in range(4)
        ])
        if slots["centroid"] is None:
            centroid = xp.zeros(4)
        else:
            c_slots = slots["centroid"]
            centroid = xp.stack([1.0 * values[c_slots[i]] for i in range(4)])
        return _make_numeric_moment(
            V=V,
            centroid=centroid,
            power=values[param_slots["power"]],
            wavelength=values[param_slots["wavelength"]],
            n=values[param_slots["n"]],
            frame=frame,
            label=self.label,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        bindings = {} if bindings is None else bindings
        """Return a numerical copy of this beam with all expressions evaluated."""
        if getattr(type(self), "_is_numerical", False):
            return self
        V = xp.array(
            [
                [float(_eval_entry(self.V[i, j], bindings)) for j in range(4)]
                for i in range(4)
            ],
            dtype=float,
        )
        if self.centroid is None:
            centroid = xp.zeros(4)
        else:
            centroid = xp.array(
                [float(_eval_entry(self.centroid[i], bindings)) for i in range(4)],
                dtype=float,
            )
        return _make_numeric_moment(
            V=V,
            centroid=centroid,
            power=self.power.evaluate(bindings=bindings),
            wavelength=self.wavelength.evaluate(bindings=bindings),
            n=self.n.evaluate(bindings=bindings),
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    # -----------
    # State Protocol (MomentLike)
    # -----------

    def moment_state(self) -> MomentState:
        """Return the frozen numeric ``MomentState`` carrier struct."""
        centroid = xp.zeros(4) if self.centroid is None else self.centroid
        return MomentState(V=self.V, centroid=centroid, power=self.power)

    # -----------
    # Bindings & observables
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
    def wx(self) -> Any:
        """ISO 11146 second-moment beam radius along ``x`` [m]."""
        return 2.0 * xp.sqrt(self.V[0, 0])

    @property
    def wy(self) -> Any:
        """ISO 11146 second-moment beam radius along ``y`` [m]."""
        return 2.0 * xp.sqrt(self.V[1, 1])

    @property
    def beam_width(self) -> Any:
        """ISO 11146 generalized RMS beam radius ``sqrt((wx^2 + wy^2) / 2)`` [m]."""
        return xp.sqrt(2.0 * (self.V[0, 0] + self.V[1, 1]))

    @property
    def M2_x(self) -> Any:
        """Beam quality factor ``M_x^2`` along ``x``."""
        det_x = self.V[0, 0] * self.V[2, 2] - self.V[0, 2] * self.V[2, 0]
        return (4.0 * np.pi * self.n / self.wavelength) * xp.sqrt(det_x)

    @property
    def M2_y(self) -> Any:
        """Beam quality factor ``M_y^2`` along ``y``."""
        det_y = self.V[1, 1] * self.V[3, 3] - self.V[1, 3] * self.V[3, 1]
        return (4.0 * np.pi * self.n / self.wavelength) * xp.sqrt(det_y)

    @property
    def bpp(self) -> Any:
        """Geometric-mean beam parameter product ``4 * det(V)^(1/4)`` [m*rad]."""
        return 4.0 * xp.sqrt(xp.sqrt(_det_4x4(self.V)))

    @property
    def canonical_V(self) -> Any:
        """Canonical covariance ``V_red = S_n @ V @ S_n`` in reduced slopes ``[x, y, n*theta_x, n*theta_y]``."""
        n = self.n
        s = xp.stack([1.0 + 0.0 * n, 1.0 + 0.0 * n, n, n])
        return (s[:, None] * self.V) * s[None, :]

    def invariants(self) -> tuple[Any, Any]:
        """Return the two propagation invariants ``(n^4 * det(V), det(V_red))``."""
        det_v = _det_4x4(self.V)
        det_v_red = _det_4x4(self.canonical_V)
        return (self.n ** 4) * det_v, det_v_red

    # -----------
    # Factory
    # -----------

    @classmethod
    def from_m2(
        cls,
        wx: float | Node,
        wy: float | Node | None = None,
        M2_x: float | Node = 1.0,
        M2_y: float | Node | None = None,
        wavelength: float | Node | None = None,
        *,
        Rx: float | Node = np.inf,
        Ry: float | Node = np.inf,
        n: float | Node = 1.0,
        centroid: Any = None,
        power: float | Node = 1.0,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> MomentBeam:
        """Create an uncoupled astigmatic ``MomentBeam`` from radii ``(wx, wy)`` and ``(M2_x, M2_y)``."""
        if wavelength is None:
            raise ValueError("wavelength is required to construct a MomentBeam.")
        if wy is None:
            wy = wx
        if M2_y is None:
            M2_y = M2_x

        _require_positive_concrete(wx, "wx")
        _require_positive_concrete(wy, "wy")
        _require_positive_concrete(M2_x, "M2_x")
        _require_positive_concrete(M2_y, "M2_y")
        _require_positive_concrete(wavelength, "wavelength")
        _require_positive_concrete(n, "n")
        if not _is_node(M2_x):
            require(xp.all(M2_x >= 1.0), "M2_x must be >= 1.")
        if not _is_node(M2_y):
            require(xp.all(M2_y >= 1.0), "M2_y must be >= 1.")

        xx = 0.25 * wx * wx
        yy = 0.25 * wy * wy
        inv_Rx = 0.0 if (not _is_node(Rx) and np.isinf(Rx)) else (1.0 / Rx)
        inv_Ry = 0.0 if (not _is_node(Ry) and np.isinf(Ry)) else (1.0 / Ry)
        xtx = xx * inv_Rx
        yty = yy * inv_Ry

        scale_x = (wavelength * M2_x) / (4.0 * np.pi * n)
        scale_y = (wavelength * M2_y) / (4.0 * np.pi * n)
        txtx = (xtx * xtx + scale_x * scale_x) / xx
        tyty = (yty * yty + scale_y * scale_y) / yy

        entries = [
            [xx, 0.0, xtx, 0.0],
            [0.0, yy, 0.0, yty],
            [xtx, 0.0, txtx, 0.0],
            [0.0, yty, 0.0, tyty],
        ]
        has_node = any(_is_node(v) for row in entries for v in row)
        V = np.array(entries, dtype=object if has_node else float)

        kwargs: dict[str, Any] = {
            "V": V,
            "centroid": centroid,
            "power": power,
            "wavelength": wavelength,
            "n": n,
            "label": label,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> MomentBeam:
        """Scale beam power by ``|coeff|^2`` and optionally update ``frame``."""
        power_scale = xp.real(coeff * xp.conj(coeff))
        return replace(self, power=self.power * power_scale, frame=self.frame if frame_out is None else frame_out)


# ---------------------------------------------------------------------------
# MomentFamily
# ---------------------------------------------------------------------------


def _moment_step(
    V: Any,
    centroid: Any,
    power: Any,
    n_cur: Any,
    wavelength: Any,
    frame_cur: Frame,
    node: AtomicNode,
    node_slots: dict[str, Any],
    values: Any,
) -> tuple[Any, Any, Any, Any, Frame]:
    """Execute one real lossless ABCD step on ``(V, centroid, power)``."""
    el = node.element
    el_num = el.with_values(node_slots["element"], values)
    frame_out = node.frame_out.with_values(node_slots["frame_out"], values)
    n_out = values[node_slots["n_out"]]

    if is_identity_element(el):
        return V, centroid, power, n_out, frame_out

    if el.is_propagation:
        d = el_num.element_length
        M = abcd_free_space(d)
        s = None
        power_1 = power
    elif el.interface_branch == "t":
        surface = el_num.surface
        n1 = values[node_slots["n_in"]]
        n2 = n_out
        C_surf = surface.curvature()
        frame_in = node.frame_in.with_values(node_slots["frame_in"], values)
        rel = frame_in.relative_to(frame_cur)
        cos_i, sin2_i, cos_phi, sin_phi = _incidence_geometry(rel)
        C_ts = _rotate_2x2(C_surf, cos_phi, -sin_phi)
        M_ts = abcd_oblique_interface(n1, n2, C_ts, cos_theta_i=cos_i, sin2_theta_i=sin2_i)
        M = _rotate_4x4(M_ts, cos_phi, sin_phi)
        s = None
        power_1 = power
    elif el.interface_branch == "r":
        surface = el_num.surface
        refl = el_num.reflectivity
        C_surf = surface.curvature()
        frame_in = node.frame_in.with_values(node_slots["frame_in"], values)
        rel = frame_in.relative_to(frame_cur)
        cos_i, _, cos_phi, sin_phi = _incidence_geometry(rel)
        C_ts = _rotate_2x2(C_surf, cos_phi, -sin_phi)
        M_ts = abcd_curved_mirror(C_ts, cos_theta_i=cos_i)
        M = _rotate_4x4(M_ts, cos_phi, sin_phi)
        s = None
        power_1 = power * refl
    elif isinstance(el, Paraxial4x4):
        M, s = el_num.paraxial_4x4(n_cur, wavelength)
        power_1 = power
    else:
        raise TypeError(f"MomentFamily cannot lower element {type(el).__name__}.")

    V_1 = xp.dot(xp.dot(M, V), M.T)
    V_1 = 0.5 * (V_1 + V_1.T)
    centroid_1 = xp.dot(M, centroid)
    if s is not None:
        centroid_1 = centroid_1 + s
    return V_1, centroid_1, power_1, n_out, frame_out


def _probe_node_value(node: Any, bindings: Any) -> Any:
    from diffractix.graph import InputNode, Literal, Parameter

    cur = node.node if isinstance(node, InputNode) else node
    if isinstance(cur, Literal):
        return cur.value
    if isinstance(cur, Parameter):
        return cur.value
    if isinstance(cur, Node):
        try:
            return cur.evaluate(bindings=bindings)
        except KeyError:
            return 1.0
    return cur


def _is_real_lossless_first_order(el: OpticalElement, ctx: Any) -> bool:
    """Verify via open protocols that ``el`` represents a real lossless first-order ABCD."""
    if isinstance(el, FieldMask) and not isinstance(el, PhaseGradient):
        return False
    from diffractix.compiler.context import CompileContext

    bindings = ctx.bindings if ctx is not None else {}
    probe_ctx = CompileContext(
        bindings=bindings,
        ambient_n=ctx.ambient_n if ctx is not None else 1.0,
    )
    try:
        el_slots = el.register_roots(probe_ctx)
        probe_vals = tuple(_probe_node_value(r, bindings) for r in probe_ctx.roots)
        el_num = el.with_values(el_slots, probe_vals)
        M, s = el_num.paraxial_4x4(1.0, 532e-9)  # type: ignore[attr-defined]
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    M_np = np.asarray(M)
    s_np = np.asarray(s)
    return bool(
        np.all(np.abs(np.imag(M_np)) <= 1e-12)
        and np.all(np.abs(np.imag(s_np)) <= 1e-12)
    )


class MomentFamily(Family):
    """Propagation family for non-ideal ``M^2`` second-moment covariance beams."""

    name = "moment"
    produces: ClassVar[type[OpticalState]] = MomentBeam
    fallback: Family | None = None

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        """Accept any state class implementing ``MomentLike``."""
        return issubclass(state_cls, MomentLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        """Support probes, spaces, paraxial interfaces/mirrors, and real lossless Paraxial4x4."""
        if is_identity_element(element) or element.is_propagation:
            return True
        if element.interface_branch is not None:
            return bool(getattr(element, "surface", None) is not None and element.surface.is_paraxial_exact)
        if isinstance(element, JonesMask):
            return False
        if isinstance(element, Paraxial4x4):
            return _is_real_lossless_first_order(element, ctx)
        return False

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        """Prepend an ``EnterNode`` if not already present."""
        nodes = list(segment.nodes)
        if not nodes or not isinstance(nodes[0], EnterNode):
            nodes.insert(
                0,
                EnterNode(
                    source_family=segment.source_family,
                    target_family=self,
                    label="enter_moment",
                ),
            )
        return replace(segment, nodes=tuple(nodes))

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        """Lower ``EnterNode`` or ``AtomicNode`` into a ``CompiledStage``."""
        if isinstance(node, EnterNode):
            def execute_enter(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                if isinstance(state, MomentBeam):
                    return state, None
                ms = state.moment_state()  # type: ignore[attr-defined]
                beam = _make_numeric_moment(
                    V=ms.V,
                    centroid=ms.centroid,
                    power=ms.power,
                    wavelength=state.wavelength,  # type: ignore[attr-defined]
                    n=state.n,
                    frame=state.frame,
                    label=state.label,
                )
                return beam, Diagnostics(method="moment_enter")

            return CompiledStage(execute=execute_enter, label=node.label or "enter_moment")

        if isinstance(node, AtomicNode):
            atomic = node
            atomic_slots = slots

            def execute_atomic(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                assert isinstance(state, MomentBeam)
                V_1, centroid_1, power_1, n_out, frame_out = _moment_step(
                    state.V,
                    state.centroid,
                    state.power,
                    state.n,
                    state.wavelength,
                    state.frame,
                    atomic,
                    atomic_slots,
                    values,
                )
                out = _make_numeric_moment(
                    V=V_1,
                    centroid=centroid_1,
                    power=power_1,
                    wavelength=state.wavelength,
                    n=n_out,
                    frame=frame_out,
                    label=state.label,
                )
                return out, Diagnostics(method="moment_abcd", approximations=("paraxial",))

            return CompiledStage(
                execute=execute_atomic,
                probe_index=atomic.probe_index,
                record_before=atomic.record_before,
                record_after=atomic.record_after,
                label=atomic.label,
            )

        raise TypeError(f"MomentFamily cannot lower IR node {type(node).__name__}.")


moment_family = MomentFamily()
MomentBeam.native_family = moment_family
