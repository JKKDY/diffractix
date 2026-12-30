"""Coherent Gaussian beamlets state (``Beamlets``) and ``BeamletFamily``."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.backend import xp
from diffractix.compiler.ir import AtomicNode, EnterNode, IRNode, IRSegment
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import (
    FieldMask,
    JonesMask,
    Paraxial4x4,
    PhaseGradient,
    is_identity_element,
)
from diffractix.geometry import Frame, Symmetry
from diffractix.graph import Node
from diffractix.kernels.beamlets import (
    _inv_2x2_batch,
    _transverse_frame,
    beamlets_free_space,
    beamlets_reflect_surface,
    beamlets_refract_surface,
    beamlets_synthesize,
    beamlets_thin_abcd,
)
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.protocols import (
    BeamletLike,
    BeamletState,
    Diagnostics,
    FieldGridHint,
)
from diffractix.states.state import Beam, OpticalState
from diffractix.system.symbols import WAVELENGTH


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _eval_entry(entry: Any, bindings: dict[Any, Any]) -> Any:
    if isinstance(entry, Node):
        return entry.evaluate(bindings=bindings)
    return entry


def _make_numeric_beamlets(
    *,
    origins: Any,
    directions: Any,
    Q_inv: Any,
    amplitudes: Any,
    opl: Any,
    jones: Any | None,
    wavelength: Any,
    n: Any,
    frame: Frame,
    label: str | None = None,
) -> Beamlets:
    num_cls = Beamlets.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "origins", origins)
    object.__setattr__(inst, "directions", directions)
    object.__setattr__(inst, "Q_inv", Q_inv)
    object.__setattr__(inst, "amplitudes", amplitudes)
    object.__setattr__(inst, "opl", opl)
    object.__setattr__(inst, "jones", jones)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


def _register_array(ctx: Any, arr: np.ndarray) -> Any:
    if arr.ndim == 0:
        return ctx.add_root(arr.item())
    return tuple(_register_array(ctx, arr[i]) for i in range(arr.shape[0]))


def _build_array(slots: Any, values: Any, *, is_complex: bool = False) -> Any:
    if isinstance(slots, int):
        v = 1.0 * values[slots]
        return (v + 0.0j) if is_complex else v
    return xp.stack([_build_array(s, values, is_complex=is_complex) for s in slots], axis=0)


def _eval_array(arr: np.ndarray, bindings: dict[Any, Any], *, dtype: type) -> Any:
    flat = [dtype(_eval_entry(v, bindings)) for v in arr.flat]
    return xp.array(np.array(flat, dtype=dtype).reshape(arr.shape))


# ---------------------------------------------------------------------------
# Beamlets state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class Beamlets(Beam):
    """Coherent Gaussian beamlet decomposition implementing ``BeamletLike`` and ``FieldLike``.

    Each beamlet ``j`` carries a 3D base ray ``(origins[j], directions[j], opl[j])``,
    a 2x2 complex symmetric inverse beam parameter ``Q_inv[j]`` in its local
    transverse frame, and a complex amplitude ``amplitudes[j]``.
    """

    origins: Any
    directions: Any
    Q_inv: Any
    amplitudes: Any
    opl: Any
    jones: Any | None = None

    result_columns: ClassVar[tuple[str, ...]] = ("beam_width",)

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return

        def _norm(arr: Any, expected_ndim: int, name: str, dtype: type) -> np.ndarray:
            a = np.asarray(arr, dtype=object)
            if a.ndim != expected_ndim:
                raise ValueError(f"{name} must have ndim={expected_ndim}, got shape {a.shape}.")
            if not any(isinstance(v, Node) for v in a.flat):
                a = np.asarray(arr, dtype=dtype)
            return a

        origins = _norm(self.origins, 2, "origins", float)
        directions = _norm(self.directions, 2, "directions", float)
        Q_inv = _norm(self.Q_inv, 3, "Q_inv", complex)
        amplitudes = _norm(self.amplitudes, 1, "amplitudes", complex)
        opl = _norm(self.opl, 1, "opl", float)

        n_b = origins.shape[0]
        if origins.shape != (n_b, 3):
            raise ValueError(f"origins must have shape (N, 3), got {origins.shape}.")
        if directions.shape != (n_b, 3):
            raise ValueError(f"directions must have shape (N, 3), got {directions.shape}.")
        if Q_inv.shape != (n_b, 2, 2):
            raise ValueError(f"Q_inv must have shape (N, 2, 2), got {Q_inv.shape}.")
        if amplitudes.shape != (n_b,):
            raise ValueError(f"amplitudes must have shape (N,), got {amplitudes.shape}.")
        if opl.shape != (n_b,):
            raise ValueError(f"opl must have shape (N,), got {opl.shape}.")

        object.__setattr__(self, "origins", origins)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "Q_inv", Q_inv)
        object.__setattr__(self, "amplitudes", amplitudes)
        object.__setattr__(self, "opl", opl)

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> Beamlets:
        """Scale beamlet complex amplitudes by ``coeff`` and optionally update ``frame``."""
        return replace(self, amplitudes=self.amplitudes * coeff, frame=self.frame if frame_out is None else frame_out)

        if self.jones is not None:
            j_arr = np.asarray(self.jones, dtype=object)
            if j_arr.shape != (2,):
                raise ValueError(f"jones must have shape (2,), got {j_arr.shape}.")
            if not any(isinstance(v, Node) for v in j_arr.flat):
                j_arr = np.asarray(self.jones, dtype=complex)
            object.__setattr__(self, "jones", j_arr)

    # -----------
    # Compilation & numeric conversion
    # -----------

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register ``frame``, scalar parameters, and all beamlet arrays on ``ctx``."""
        base_slots = super().register_roots(ctx)
        jones_slots = (
            None
            if self.jones is None
            else (ctx.add_root(self.jones[0]), ctx.add_root(self.jones[1]))
        )
        return {
            **base_slots,
            "origins": _register_array(ctx, self.origins),
            "directions": _register_array(ctx, self.directions),
            "Q_inv": _register_array(ctx, self.Q_inv),
            "amplitudes": _register_array(ctx, self.amplitudes),
            "opl": _register_array(ctx, self.opl),
            "jones": jones_slots,
        }

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a lightweight numeric ``Beamlets`` state from compiled ``values``."""
        frame = self.frame.with_values(slots["frame"], values)
        param_slots = slots["params"]
        if slots["jones"] is None:
            jones = None
        else:
            j0, j1 = slots["jones"]
            jones = xp.stack([1.0 * values[j0] + 0.0j, 1.0 * values[j1] + 0.0j])

        return _make_numeric_beamlets(
            origins=_build_array(slots["origins"], values, is_complex=False),
            directions=_build_array(slots["directions"], values, is_complex=False),
            Q_inv=_build_array(slots["Q_inv"], values, is_complex=True),
            amplitudes=_build_array(slots["amplitudes"], values, is_complex=True),
            opl=_build_array(slots["opl"], values, is_complex=False),
            jones=jones,
            wavelength=values[param_slots["wavelength"]],
            n=values[param_slots["n"]],
            frame=frame,
            label=self.label,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        bindings = {} if bindings is None else bindings
        """Return a numerical copy of this beamlets state with all expressions evaluated."""
        if getattr(type(self), "_is_numerical", False):
            return self
        if self.jones is None:
            jones = None
        else:
            jones = xp.array(
                [complex(_eval_entry(self.jones[0], bindings)), complex(_eval_entry(self.jones[1], bindings))],
                dtype=complex,
            )
        return _make_numeric_beamlets(
            origins=_eval_array(self.origins, bindings, dtype=float),
            directions=_eval_array(self.directions, bindings, dtype=float),
            Q_inv=_eval_array(self.Q_inv, bindings, dtype=complex),
            amplitudes=_eval_array(self.amplitudes, bindings, dtype=complex),
            opl=_eval_array(self.opl, bindings, dtype=float),
            jones=jones,
            wavelength=self.wavelength.evaluate(bindings=bindings),
            n=self.n.evaluate(bindings=bindings),
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    # -----------
    # State Protocols (BeamletLike, FieldLike)
    # -----------

    def beamlet_state(self) -> BeamletState:
        """Return the frozen numeric ``BeamletState`` carrier struct."""
        return BeamletState(
            origins=self.origins,
            directions=self.directions,
            Q_inv=self.Q_inv,
            amplitudes=self.amplitudes,
            opl=self.opl,
            jones=self.jones,
        )

    def sample_field(self, x: Any, y: Any, *, z: Any = 0.0) -> Any:
        """Coherently synthesize the 2D field at ``(x, y, z)`` via ``beamlets_synthesize``."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        k_vac = 2.0 * xp.pi / state.wavelength
        k_out = state.n * k_vac
        return beamlets_synthesize(
            x,
            y,
            state.origins,
            state.directions,
            state.Q_inv,
            state.amplitudes,
            state.opl,
            k_vac,
            k_out,
            z=z,
            jones=state.jones,
        )

    def grid_hint(self) -> FieldGridHint:
        """Return spatial bounds and transverse spatial-frequency bandwidth for field sampling."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        k = float(2.0 * np.pi * state.n / state.wavelength)
        M_neg_im = -np.imag(np.asarray(state.Q_inv))
        det_m = M_neg_im[:, 0, 0] * M_neg_im[:, 1, 1] - M_neg_im[:, 0, 1] * M_neg_im[:, 1, 0]
        det_safe = np.maximum(det_m, 1e-30)
        inv_00 = np.maximum(M_neg_im[:, 1, 1] / det_safe, 0.0)
        inv_11 = np.maximum(M_neg_im[:, 0, 0] / det_safe, 0.0)
        w_x = np.sqrt(np.maximum(2.0 * inv_00 / k, 1e-30))
        w_y = np.sqrt(np.maximum(2.0 * inv_11 / k, 1e-30))
        pad_x = 4.0 * float(np.max(w_x))
        pad_y = 4.0 * float(np.max(w_y))
        orig = np.asarray(state.origins, dtype=float)
        x_min, x_max = float(np.min(orig[:, 0])) - pad_x, float(np.max(orig[:, 0])) + pad_x
        y_min, y_max = float(np.min(orig[:, 1])) - pad_y, float(np.max(orig[:, 1])) + pad_y
        dirs = np.asarray(state.directions, dtype=float)
        max_slope = float(np.max(np.sqrt(dirs[:, 0] ** 2 + dirs[:, 1] ** 2)))
        nu_beamlet = 4.0 / float(min(np.min(w_x), np.min(w_y)))
        max_freq = float(min(0.99 * k, nu_beamlet + k * max_slope))
        return FieldGridHint(
            x_bounds=(x_min, x_max),
            y_bounds=(y_min, y_max),
            max_freq=max_freq,
        )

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

    def _beamlet_weights(self) -> Any:
        w = xp.real(self.amplitudes * xp.conj(self.amplitudes))
        total = xp.sum(w)
        return w / xp.where(total > 1e-30, total, 1.0)

    @property
    def centroid(self) -> Any:
        """Power-weighted transverse centroid ``[x_c, y_c]`` [m]."""
        w = self._beamlet_weights()
        xc = xp.sum(w * self.origins[:, 0])
        yc = xp.sum(w * self.origins[:, 1])
        return xp.stack([xc, yc])

    @property
    def beam_width(self) -> Any:
        """Power-weighted RMS transverse radius including individual beamlet widths [m]."""
        w = self._beamlet_weights()
        xc = xp.sum(w * self.origins[:, 0])
        yc = xp.sum(w * self.origins[:, 1])
        dx = self.origins[:, 0] - xc
        dy = self.origins[:, 1] - yc
        k = 2.0 * xp.pi * self.n / self.wavelength
        inv_neg_im = _inv_2x2_batch(-xp.imag(self.Q_inv))
        wx2_b = (2.0 / k) * inv_neg_im[:, 0, 0]
        wy2_b = (2.0 / k) * inv_neg_im[:, 1, 1]
        mean_r2 = xp.sum(w * (dx * dx + dy * dy + 0.25 * (wx2_b + wy2_b)))
        return xp.sqrt(2.0 * xp.where(mean_r2 > 0.0, mean_r2, 0.0))

    # -----------
    # Factory
    # -----------

    @classmethod
    def from_gaussian_lattice(
        cls,
        w0: float,
        wavelength: float | Node,
        *,
        n_grid: int = 5,
        spacing: float | None = None,
        overlap: float = 1.5,
        n: float | Node = 1.0,
        z0: float = 0.0,
        amplitude: float | complex | Node = 1.0,
        reg: float = 1e-10,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> Beamlets:
        """Decompose a Gaussian beam onto a 2D spatial lattice of coherent Gaussian beamlets.

        Uses Gabor overlap ratio ``w_b / spacing = overlap`` (default ``1.5`` in ``[1.5, 2.0]``)
        and regularized least-squares projection ``(G^H G + reg * I) a = G^H u_0``.
        For ``n_grid == 1``, returns an exact single-beamlet representation.
        """
        n_grid = int(n_grid)
        if n_grid < 1:
            raise ValueError(f"n_grid must be >= 1, got {n_grid}.")

        wl_f = float(wavelength.evaluate()) if isinstance(wavelength, Node) else float(wavelength)
        n_f = float(n.evaluate()) if isinstance(n, Node) else float(n)
        k_f = 2.0 * np.pi * n_f / wl_f

        if n_grid == 1:
            q_target = -z0 + 1j * (np.pi * w0 * w0 * n_f / wl_f)
            inv_q = 1.0 / q_target
            origins = np.array([[0.0, 0.0, 0.0]], dtype=float)
            directions = np.array([[0.0, 0.0, 1.0]], dtype=float)
            Q_inv = np.array([[[inv_q, 0.0], [0.0, inv_q]]], dtype=complex)
            amps = np.array([amplitude], dtype=object if isinstance(amplitude, Node) else complex)
            opl = np.array([0.0], dtype=float)
        else:
            half_span = 2.0 * float(w0)
            dx_b = (2.0 * half_span / (n_grid - 1)) if spacing is None else float(spacing)
            coords = (np.arange(n_grid) - 0.5 * (n_grid - 1)) * dx_b
            gx, gy = np.meshgrid(coords, coords, indexing="ij")
            bx = gx.ravel()
            by = gy.ravel()
            n_b = len(bx)

            w_b = float(overlap) * dx_b
            q_b = 1j * (np.pi * w_b * w_b * n_f / wl_f)
            inv_qb = 1.0 / q_b

            # Evaluate target Gaussian and beamlet basis on a fine collocation grid
            n_sample = max(4 * n_grid + 1, 21)
            s_coords = np.linspace(-3.0 * float(w0), 3.0 * float(w0), n_sample)
            sx, sy = np.meshgrid(s_coords, s_coords, indexing="ij")
            sx_f = sx.ravel()
            sy_f = sy.ravel()

            q_target = -z0 + 1j * (np.pi * w0 * w0 * n_f / wl_f)
            inv_qt_conj = np.conj(1.0 / q_target)
            u0 = np.exp(0.5j * k_f * inv_qt_conj * (sx_f * sx_f + sy_f * sy_f))

            dx_mat = sx_f[:, None] - bx[None, :]
            dy_mat = sy_f[:, None] - by[None, :]
            G = np.exp(0.5j * k_f * np.conj(inv_qb) * (dx_mat * dx_mat + dy_mat * dy_mat))

            gram = G.conj().T @ G + float(reg) * np.eye(n_b)
            rhs = G.conj().T @ u0
            unit_amps = np.linalg.solve(gram, rhs)

            origins = np.stack([bx, by, np.zeros(n_b)], axis=-1)
            directions = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (n_b, 3)).copy()
            Q_inv = np.zeros((n_b, 2, 2), dtype=complex)
            Q_inv[:, 0, 0] = inv_qb
            Q_inv[:, 1, 1] = inv_qb
            if isinstance(amplitude, Node):
                amps = np.array([amplitude * complex(a) for a in unit_amps], dtype=object)
            else:
                amps = unit_amps * complex(amplitude)
            opl = np.zeros(n_b, dtype=float)

        kwargs: dict[str, Any] = {
            "origins": origins,
            "directions": directions,
            "Q_inv": Q_inv,
            "amplitudes": amps,
            "opl": opl,
            "wavelength": wavelength,
            "n": n,
            "jones": jones,
            "label": label,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# BeamletFamily
# ---------------------------------------------------------------------------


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


def _is_real_first_order(element: OpticalElement, ctx: Any) -> bool:
    """Verify via open protocols that ``element`` represents a real first-order ABCD."""
    if isinstance(element, FieldMask) and not isinstance(element, PhaseGradient):
        return False
    from diffractix.compiler.context import CompileContext

    bindings = ctx.bindings if ctx is not None else {}
    probe_ctx = CompileContext(
        bindings=bindings,
        ambient_n=ctx.ambient_n if ctx is not None else 1.0,
    )
    try:
        el_slots = element.register_roots(probe_ctx)
        probe_vals = tuple(_probe_node_value(r, bindings) for r in probe_ctx.roots)
        el_num = element.with_values(el_slots, probe_vals)
        M, s = el_num.paraxial_4x4(1.0, 532e-9)  # type: ignore[attr-defined]
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    M_np = np.asarray(M)
    s_np = np.asarray(s)
    return bool(
        np.all(np.abs(np.imag(M_np)) <= 1e-12)
        and np.all(np.abs(np.imag(s_np)) <= 1e-12)
    )


def _transform_beamlets_to_frame(
    origins: Any,
    directions: Any,
    Q_inv: Any,
    jones: Any | None,
    frame_src: Frame,
    frame_dst: Frame,
) -> tuple[Any, Any, Any, Any | None]:
    """Express beamlet origins, directions, ``Q_inv``, and optional ``jones`` in ``frame_dst``."""
    rel = frame_dst.relative_to(frame_src)
    r = rel.r
    R = rel.R
    origins_dst = xp.dot(origins - r[None, :], R)
    d_rot = xp.dot(directions, R)
    d_norm_sq = xp.sum(d_rot * d_rot, axis=-1, keepdims=True)
    directions_dst = d_rot / xp.sqrt(xp.where(d_norm_sq > 0.0, d_norm_sq, 1.0))

    e1_src, e2_src = _transverse_frame(directions)
    e1_rot = xp.dot(e1_src, R)
    e2_rot = xp.dot(e2_src, R)
    e1_dst, e2_dst = _transverse_frame(directions_dst)
    u00 = xp.sum(e1_dst * e1_rot, axis=-1)
    u01 = xp.sum(e1_dst * e2_rot, axis=-1)
    u10 = xp.sum(e2_dst * e1_rot, axis=-1)
    u11 = xp.sum(e2_dst * e2_rot, axis=-1)
    U = xp.stack([
        xp.stack([u00, u01], axis=-1),
        xp.stack([u10, u11], axis=-1),
    ], axis=-2)
    Q_inv_dst = xp.einsum("bij,bjk,blk->bil", U, Q_inv, U)
    Q_inv_dst = 0.5 * (Q_inv_dst + xp.swapaxes(Q_inv_dst, -1, -2))

    if jones is None:
        return origins_dst, directions_dst, Q_inv_dst, None
    d_mean = xp.mean(directions, axis=0)
    dz_m = d_mean[2]
    dz_safe = xp.where(xp.abs(dz_m) > 1e-12, dz_m, 1.0)
    ez = -(d_mean[0] * jones[0] + d_mean[1] * jones[1]) / dz_safe
    e_src = xp.stack([1.0 * jones[0] + 0.0j, 1.0 * jones[1] + 0.0j, ez])
    e_dst = xp.dot(R.T, e_src)
    return origins_dst, directions_dst, Q_inv_dst, xp.stack([e_dst[0], e_dst[1]])


class BeamletFamily(Family):
    """Propagation family for coherent Gaussian beamlets."""

    name = "beamlet"
    produces: ClassVar[type[OpticalState]] = Beamlets

    def __init__(self, fallback: Family | None = None):
        self._fallback = fallback

    @property
    def fallback(self) -> Family | None:
        """Lazy fallback to ``FieldFamily`` (avoids circular imports)."""
        if self._fallback is not None:
            return self._fallback
        try:
            from diffractix.states.field import field_family
            return field_family
        except ImportError:
            return None

    @fallback.setter
    def fallback(self, value: Family | None) -> None:
        self._fallback = value

    def accepts_type(self, state_cls: type[OpticalState]) -> bool:
        """Accept any state class implementing ``BeamletLike``."""
        return issubclass(state_cls, BeamletLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        """Support probes, propagation, interfaces/mirrors, uniform ``JonesMask``/``FieldMask``, and real ``Paraxial4x4``."""
        if is_identity_element(element) or element.is_propagation:
            return True
        if element.interface_branch in ("t", "r"):
            return getattr(element, "surface", None) is not None
        if isinstance(element, JonesMask):
            return Symmetry.UNIFORM in element.symmetries
        if isinstance(element, FieldMask) and Symmetry.UNIFORM in element.symmetries:
            return True
        if isinstance(element, Paraxial4x4):
            return _is_real_first_order(element, ctx)
        return False

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        """Prepend an ``EnterNode`` to the beamlet segment."""
        nodes: list[IRNode] = []
        if not segment.nodes or not isinstance(segment.nodes[0], EnterNode):
            nodes.append(
                EnterNode(
                    source_family=segment.source_family,
                    target_family=self,
                    label="enter_beamlet",
                )
            )
        nodes.extend(segment.nodes)
        return replace(segment, nodes=tuple(nodes))

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        """Lower ``EnterNode`` or ``AtomicNode`` into a ``CompiledStage``."""
        if isinstance(node, EnterNode):
            def execute_enter(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                if isinstance(state, Beamlets):
                    return state, None
                bs = state.beamlet_state()  # type: ignore[attr-defined]
                beam = _make_numeric_beamlets(
                    origins=bs.origins,
                    directions=bs.directions,
                    Q_inv=bs.Q_inv,
                    amplitudes=bs.amplitudes,
                    opl=bs.opl,
                    jones=bs.jones,
                    wavelength=state.wavelength,  # type: ignore[attr-defined]
                    n=state.n,
                    frame=state.frame,
                    label=state.label,
                )
                return beam, Diagnostics(method="beamlet_enter")

            return CompiledStage(execute=execute_enter, label=node.label or "enter_beamlet")

        if isinstance(node, AtomicNode):
            atomic = node
            atomic_slots = slots

            def execute_atomic(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                assert isinstance(state, Beamlets)
                el = atomic.element
                el_slots = atomic_slots["element"]
                el_num = el.with_values(el_slots, values)
                frame_in = atomic.frame_in.with_values(atomic_slots["frame_in"], values)
                frame_out = atomic.frame_out.with_values(atomic_slots["frame_out"], values)
                n_out = values[atomic_slots["n_out"]]
                wl = state.wavelength

                origins = state.origins
                directions = state.directions
                Q_inv = state.Q_inv
                amplitudes = state.amplitudes
                opl = state.opl
                jones = state.jones

                if is_identity_element(el):
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_out
                    )
                elif el.is_propagation:
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_in
                    )
                    d = el_num.element_length
                    origins, directions, Q_inv, amplitudes, opl = beamlets_free_space(
                        origins, directions, Q_inv, amplitudes, opl, d, n_out
                    )
                    frame_exit = frame_in.translated(dz=d)
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, frame_exit, frame_out
                    )
                elif el.interface_branch == "t":
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_in
                    )
                    surface = el_num.surface  # type: ignore[attr-defined]
                    n1 = values[atomic_slots["n_in"]]
                    n2 = values[atomic_slots["n_out"]]
                    hit = surface.intersect(origins, directions)
                    hit_t = hit.t
                    hit_origins = xp.stack(
                        [hit.x, hit.y, origins[:, 2] + hit_t * directions[:, 2]], axis=-1
                    )
                    normals = surface.normal(hit.x, hit.y)
                    curvature = surface.curvature()
                    origins, directions, Q_inv, amplitudes, opl = beamlets_refract_surface(
                        origins, directions, Q_inv, amplitudes, opl,
                        hit_t, hit_origins, normals, curvature, n1, n2,
                    )
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, frame_in, frame_out
                    )
                elif el.interface_branch == "r":
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_in
                    )
                    surface = el_num.surface  # type: ignore[attr-defined]
                    refl = el_num.reflectivity  # type: ignore[attr-defined]
                    hit = surface.intersect(origins, directions)
                    hit_t = hit.t
                    hit_origins = xp.stack(
                        [hit.x, hit.y, origins[:, 2] + hit_t * directions[:, 2]], axis=-1
                    )
                    normals = surface.normal(hit.x, hit.y)
                    curvature = surface.curvature()
                    if jones is not None:
                        n_mean = xp.mean(normals, axis=0)
                        n_mean = n_mean / xp.sqrt(xp.sum(n_mean * n_mean))
                        d_mean = xp.mean(directions, axis=0)
                        dz_m = d_mean[2]
                        dz_safe = xp.where(xp.abs(dz_m) > 1e-12, dz_m, 1.0)
                        ez = -(d_mean[0] * jones[0] + d_mean[1] * jones[1]) / dz_safe
                        e_in = xp.stack([1.0 * jones[0] + 0.0j, 1.0 * jones[1] + 0.0j, ez])
                        e_ref = -e_in + 2.0 * xp.sum(n_mean * e_in) * n_mean
                        jones = xp.stack([e_ref[0], e_ref[1]])
                    origins, directions, Q_inv, amplitudes, opl = beamlets_reflect_surface(
                        origins, directions, Q_inv, amplitudes, opl,
                        hit_t, hit_origins, normals, curvature, state.n, reflectivity=refl,
                    )
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, frame_in, frame_out
                    )
                elif isinstance(el, JonesMask):
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_in
                    )
                    J = el_num.jones(0.0, 0.0, wl)
                    j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if jones is None else jones
                    jones = xp.dot(J, j_in)
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, frame_in, frame_out
                    )
                elif isinstance(el, FieldMask) and Symmetry.UNIFORM in el.symmetries:
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_in
                    )
                    mask = el_num.mask(0.0, 0.0, wl)
                    m_arr = mask if hasattr(mask, "shape") else xp.asarray(mask)
                    if m_arr.ndim == 2 and m_arr.shape == (2, 2):
                        j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if jones is None else jones
                        jones = xp.dot(m_arr, j_in)
                    else:
                        amplitudes = amplitudes * mask
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, frame_in, frame_out
                    )
                elif isinstance(el, Paraxial4x4):
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, state.frame, frame_in
                    )
                    M, s = el_num.paraxial_4x4(state.n, wl)
                    op_len = el_num.element_length
                    opl_offset = n_out * op_len
                    origins, directions, Q_inv, amplitudes, opl = beamlets_thin_abcd(
                        origins, directions, Q_inv, amplitudes, opl, M, s=s, n_in=state.n, opl_offset=opl_offset
                    )
                    frame_exit = frame_in.translated(dz=op_len)
                    origins, directions, Q_inv, jones = _transform_beamlets_to_frame(
                        origins, directions, Q_inv, jones, frame_exit, frame_out
                    )
                else:
                    raise TypeError(f"BeamletFamily cannot lower element {type(el).__name__}.")

                out = _make_numeric_beamlets(
                    origins=origins,
                    directions=directions,
                    Q_inv=Q_inv,
                    amplitudes=amplitudes,
                    opl=opl,
                    jones=jones,
                    wavelength=wl,
                    n=n_out,
                    frame=frame_out,
                    label=state.label,
                )
                return out, Diagnostics(method="beamlet_parabasal", approximations=("parabasal",))

            return CompiledStage(
                execute=execute_atomic,
                probe_index=atomic.probe_index,
                record_before=atomic.record_before,
                record_after=atomic.record_after,
                label=atomic.label,
            )

        raise TypeError(f"BeamletFamily cannot lower IR node {type(node).__name__}.")


beamlet_family = BeamletFamily()
Beamlets.native_family = beamlet_family
