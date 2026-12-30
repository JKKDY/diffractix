"""Plane-wave optical state (``PlaneWave``) and algebraic ``PlaneWaveFamily``."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar, Self

import numpy as np

from diffractix.backend import tracing_errors, xp
from diffractix.compiler.fuse import collapse_flat_stacks
from diffractix.compiler.ir import AtomicNode, EnterNode, FlatStackNode, IRNode, IRSegment
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import FieldMask, JonesMask, is_identity_element
from diffractix.geometry import Frame, Symmetry
from diffractix.graph import InputNode, Node
from diffractix.kernels.fresnel import (
    _outgoing_sqrt,
    _safe_denom,
    bare_fresnel_cartesian,
    coated_stack_fresnel_with_diag,
)
from diffractix.kernels.observables import Z_VAC
from diffractix.kernels.phase import reduced_phasor
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.protocols import (
    Diagnostics,
    FieldGridHint,
    PlaneWaveLike,
    PlaneWaveState,
)
from diffractix.states.state import Beam, OpticalState
from diffractix.system.symbols import WAVELENGTH


def _eval_entry(entry: Any, bindings: dict[Any, Any]) -> Any:
    if isinstance(entry, Node):
        return entry.evaluate(bindings=bindings)
    return entry


def _as_array(value: Any) -> Any:
    return value if hasattr(value, "shape") else xp.asarray(value)


def _normalize_jones_init(jones: Any | None) -> Any | None:
    if jones is None:
        return None
    j_arr = np.asarray(jones, dtype=object)
    if j_arr.shape != (2,):
        raise ValueError(f"jones must have shape (2,), got {j_arr.shape}.")
    if not any(isinstance(v, Node) for v in j_arr.flat):
        j_arr = np.asarray(jones, dtype=complex)
    return j_arr


def _make_numeric_plane_wave(
    *,
    kx: Any,
    ky: Any,
    amplitude: Any,
    jones: Any | None,
    carrier: Any,
    wavelength: Any,
    n: Any,
    frame: Frame,
    label: str | None = None,
) -> PlaneWave:
    num_cls = PlaneWave.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "kx", kx)
    object.__setattr__(inst, "ky", ky)
    object.__setattr__(inst, "amplitude", amplitude)
    object.__setattr__(inst, "jones", jones)
    object.__setattr__(inst, "carrier", carrier)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


def _reconstruct_e3(kx: Any, ky: Any, kz: Any, jones: Any | None, amplitude: Any) -> Any:
    """Build transverse + longitudinal 3D electric vector ``E`` from ``(kx, ky, kz, jones, amplitude)``."""
    if jones is None:
        ex = 1.0 * amplitude + 0.0j
        ey = 0.0 * amplitude + 0.0j
    else:
        j_arr = _as_array(jones)
        ex = amplitude * j_arr[0]
        ey = amplitude * j_arr[1]
    kz_safe = _safe_denom(kz)
    ez = -(kx * ex + ky * ey) / kz_safe
    return xp.stack([ex, ey, ez])


def _reconstruct_e3_unit_pol(kx: Any, ky: Any, kz: Any, jones: Any | None) -> Any:
    """Build 3D polarization vector (without multiplying scalar ``amplitude``)."""
    if jones is None:
        ex = 1.0 + 0.0 * (kx + ky) + 0.0j
        ey = 0.0 * (kx + ky) + 0.0j
    else:
        j_arr = _as_array(jones)
        ex = 1.0 * j_arr[0] + 0.0j
        ey = 1.0 * j_arr[1] + 0.0j
    kz_safe = _safe_denom(kz)
    ez = -(kx * ex + ky * ey) / kz_safe
    return xp.stack([ex, ey, ez])


# ---------------------------------------------------------------------------
# PlaneWave state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class PlaneWave(Beam):
    """Monochromatic plane wave characterized by ``(kx, ky)``, ``amplitude``, and optional ``jones``.

    Satisfies both ``PlaneWaveLike`` and ``FieldLike``. Because a plane wave has
    infinite transverse extent, :meth:`grid_hint` raises ``ValueError`` asking
    for an explicit ``Field(..., width=...)``.
    """

    kx: Node = 0.0
    ky: Node = 0.0
    amplitude: Node = 1.0
    jones: Any | None = None
    carrier: Any = 0.0

    native_family: ClassVar[Family]

    def __post_init__(self):
        super().__post_init__()
        if getattr(type(self), "_is_numerical", False):
            return
        object.__setattr__(self, "jones", _normalize_jones_init(self.jones))

    # ------------------------------------------------------------------
    # Compilation & numeric conversion
    # ------------------------------------------------------------------

    def register_roots(self, ctx: Any) -> dict[str, Any]:
        """Register ``frame``, scalar parameters, ``carrier``, and optional ``jones``."""
        base_slots = super().register_roots(ctx)
        jones_slots = (
            None
            if self.jones is None
            else (ctx.add_root(self.jones[0]), ctx.add_root(self.jones[1]))
        )
        carrier_slot = ctx.add_root(self.carrier)
        return {**base_slots, "jones": jones_slots, "carrier": carrier_slot}

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a lightweight numeric ``PlaneWave`` from compiled ``values``."""
        frame = self.frame.with_values(slots["frame"], values)
        param_slots = slots["params"]
        if slots["jones"] is None:
            jones = None
        else:
            j0, j1 = slots["jones"]
            jones = xp.stack([1.0 * values[j0] + 0.0j, 1.0 * values[j1] + 0.0j])
        return _make_numeric_plane_wave(
            kx=values[param_slots["kx"]],
            ky=values[param_slots["ky"]],
            amplitude=values[param_slots["amplitude"]],
            jones=jones,
            carrier=values[slots["carrier"]],
            wavelength=values[param_slots["wavelength"]],
            n=values[param_slots["n"]],
            frame=frame,
            label=self.label,
        )

    def numeric(self, bindings: dict[Any, Any] | None = None) -> Self:
        """Return a numerical copy of this plane wave with all expressions evaluated."""
        bindings = {} if bindings is None else bindings
        if getattr(type(self), "_is_numerical", False):
            return self
        if self.jones is None:
            jones = None
        else:
            jones = xp.array(
                [
                    complex(_eval_entry(self.jones[0], bindings)),
                    complex(_eval_entry(self.jones[1], bindings)),
                ],
                dtype=complex,
            )
        return _make_numeric_plane_wave(
            kx=self.kx.evaluate(bindings=bindings),
            ky=self.ky.evaluate(bindings=bindings),
            amplitude=self.amplitude.evaluate(bindings=bindings),
            jones=jones,
            carrier=_eval_entry(self.carrier, bindings),
            wavelength=self.wavelength.evaluate(bindings=bindings),
            n=self.n.evaluate(bindings=bindings),
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> PlaneWave:
        """Scale complex amplitude by ``coeff`` and optionally update ``frame``."""
        return replace(self, amplitude=self.amplitude * coeff, frame=self.frame if frame_out is None else frame_out)

    # ------------------------------------------------------------------
    # State Protocols (PlaneWaveLike, FieldLike)
    # ------------------------------------------------------------------

    def plane_wave_state(self) -> PlaneWaveState:
        """Return the frozen numeric ``PlaneWaveState`` carrier struct."""
        return PlaneWaveState(
            kx=self.kx,
            ky=self.ky,
            amplitude=self.amplitude,
            jones=self.jones,
        )

    def sample_field(self, x: Any, y: Any) -> Any:
        """Evaluate the plane-wave field at ``(x, y)`` including ``carrier`` and ``jones``."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        phase = state.kx * x + state.ky * y + state.carrier
        phasor, _ = reduced_phasor(phase, 0.0)
        scalar_field = state.amplitude * phasor
        if state.jones is None:
            return scalar_field
        return xp.stack([state.jones[0] * scalar_field, state.jones[1] * scalar_field], axis=0)

    def grid_hint(self) -> FieldGridHint:
        """Raise ``ValueError`` because a plane wave has infinite transverse extent."""
        raise ValueError(
            "PlaneWave has infinite extent; pass explicit Field(..., width=...) to sample it."
        )

    # ------------------------------------------------------------------
    # Bindings, symmetries, and electromagnetic observables
    # ------------------------------------------------------------------

    @property
    def bindings(self) -> dict[Any, Any]:
        """Expose ``WAVELENGTH`` binding for downstream elements."""
        wl = self.wavelength.node if isinstance(self.wavelength, InputNode) else self.wavelength
        if wl is None:
            return {}
        return {WAVELENGTH.key: self.wavelength}

    @property
    def symmetries(self) -> Symmetry:
        """``UNIFORM`` only at normal incidence (``kx == ky == 0``)."""
        try:
            if abs(float(self.kx)) <= 1e-15 and abs(float(self.ky)) <= 1e-15:
                return Symmetry.UNIFORM
        except (TypeError, ValueError, *tracing_errors()):
            return Symmetry.NONE
        return Symmetry.NONE

    @property
    def k_vac(self) -> Any:
        """Vacuum wavenumber ``2 * pi / wavelength`` [rad/m]."""
        return (2.0 * np.pi) / self.wavelength

    @property
    def k(self) -> Any:
        """Medium wavenumber ``n * k_vac`` [rad/m]."""
        return self.n * self.k_vac

    @property
    def kz(self) -> Any:
        """Longitudinal wavenumber ``sqrt(k^2 - kx^2 - ky^2)`` (outgoing/decaying branch)."""
        rad = self.k * self.k - self.kx * self.kx - self.ky * self.ky
        return _outgoing_sqrt(rad)

    @property
    def k_vec(self) -> Any:
        """3D wavevector ``[kx, ky, kz]`` in ``self.frame``."""
        return xp.stack([1.0 * self.kx, 1.0 * self.ky, self.kz])

    @property
    def E(self) -> Any:
        """3D electric field vector ``[Ex, Ey, Ez]`` with carrier restored."""
        e3 = _reconstruct_e3(self.kx, self.ky, self.kz, self.jones, self.amplitude)
        phase, _ = reduced_phasor(self.carrier, 0.0) if not isinstance(self.carrier, float) or self.carrier != 0.0 else (1.0, 0.0)
        return e3 * phase

    @property
    def H(self) -> Any:
        """3D magnetic field vector ``(k x E) / (k_vac * Z_VAC)``."""
        return xp.cross(self.k_vec, self.E) / (self.k_vac * Z_VAC)

    @property
    def irradiance(self) -> Any:
        """Exact normal Poynting irradiance ``S_z`` [W/m^2] (zero if evanescent)."""
        k_val = self.k
        rad = k_val * k_val - self.kx * self.kx - self.ky * self.ky
        prop = xp.real(rad) > 0.0
        prop_mask = xp.where(prop, 1.0, 0.0)
        kz_real = xp.where(prop, xp.sqrt(xp.where(prop, xp.real(rad), 1.0)), 1.0)
        if self.jones is None:
            ex = 1.0 * self.amplitude + 0.0j
            ey = 0.0 * self.amplitude + 0.0j
        else:
            j_arr = _as_array(self.jones)
            ex = self.amplitude * j_arr[0]
            ey = self.amplitude * j_arr[1]
        k_sq = k_val * k_val
        num = (
            (k_sq - self.ky * self.ky) * (xp.real(ex) ** 2 + xp.imag(ex) ** 2)
            + (k_sq - self.kx * self.kx) * (xp.real(ey) ** 2 + xp.imag(ey) ** 2)
            + 2.0 * self.kx * self.ky * xp.real(ex * xp.conj(ey))
        )
        return prop_mask * num / (2.0 * self.k_vac * Z_VAC * kz_real)

    @property
    def power(self) -> Any:
        """Alias for normal Poynting irradiance ``S_z`` (unit area)."""
        return self.irradiance


# ---------------------------------------------------------------------------
# PlaneWaveFamily
# ---------------------------------------------------------------------------


def _apply_uniform_jones_pw(state: PlaneWave, J: Any) -> PlaneWave:
    J_arr = _as_array(J)
    if state.jones is None:
        j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j])
    else:
        j_in = _as_array(state.jones)
    j_out = xp.dot(J_arr, j_in)
    return replace(state, jones=j_out)


class PlaneWaveFamily(Family):
    """Algebraic propagation family for monochromatic ``PlaneWave`` states."""

    name = "plane_wave"
    produces: ClassVar[type[OpticalState]] = PlaneWave

    def __init__(self, fallback: Family | None = None):
        self._fallback = fallback

    @property
    def fallback(self) -> Family | None:
        """Lazy fallback to ``field_family`` (avoids circular imports)."""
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
        return issubclass(state_cls, PlaneWaveLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        if is_identity_element(element) or element.is_propagation:
            return True
        if element.interface_branch is not None:
            return bool(getattr(element, "surface", None) is not None and element.surface.is_planar)
        if isinstance(element, (JonesMask, FieldMask)):
            return Symmetry.UNIFORM in element.symmetries
        return False

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        """Collapse flat multilayer stacks via Redheffer S-matrix and prepend ``EnterNode``."""
        collapsed = collapse_flat_stacks(segment.nodes)
        nodes: list[IRNode] = []
        if not collapsed or not isinstance(collapsed[0], EnterNode):
            nodes.append(
                EnterNode(
                    source_family=segment.source_family,
                    target_family=self,
                    label="enter_plane_wave",
                )
            )
        nodes.extend(collapsed)
        return replace(segment, nodes=tuple(nodes))

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        if isinstance(node, EnterNode):
            def enter_exec(state: OpticalState, values: tuple[Any, ...]):
                if isinstance(state, PlaneWave):
                    return state, Diagnostics(method="plane_wave.enter", valid=True)
                pw = state.plane_wave_state()  # type: ignore[attr-defined]
                beam = _make_numeric_plane_wave(
                    kx=pw.kx,
                    ky=pw.ky,
                    amplitude=pw.amplitude,
                    jones=pw.jones,
                    carrier=0.0,
                    wavelength=state.wavelength,  # type: ignore[attr-defined]
                    n=state.n,
                    frame=state.frame,
                    label=state.label,
                )
                return beam, Diagnostics(method="plane_wave.handoff", valid=True)

            return CompiledStage(execute=enter_exec, label=node.label or "enter_plane_wave")

        if isinstance(node, FlatStackNode):
            def stack_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                n_in = values[slots["n_in"]]
                n_out = values[slots["n_out"]]
                n_layers = tuple(values[ns] for ns, _ in slots["layers"])
                d_layers = tuple(values[ds] for _, ds in slots["layers"])

                rel_in = frame_in.relative_to(state.frame)
                R_in = rel_in.R
                k_state = xp.stack([1.0 * state.kx, 1.0 * state.ky, state.kz])
                e_state = _reconstruct_e3_unit_pol(state.kx, state.ky, state.kz, state.jones)
                k_local = xp.dot(R_in.T, k_state)
                e_local = xp.dot(R_in.T, e_state)

                sign_k = xp.where(k_local[2] >= 0.0, 1.0, -1.0)
                N_local = xp.stack([0.0 * sign_k, 0.0 * sign_k, sign_k])
                t_s, t_p, r_s, r_p, a_t, b_t, a_r, b_r, ct_apply, _, diag = (
                    coated_stack_fresnel_with_diag(
                        k_local, N_local, n_in, n_out, n_layers, d_layers, state.wavelength
                    )
                )
                del r_s, r_p, a_t, b_t, a_r, b_r
                e_t_local = ct_apply(e_local)
                k_t_local = xp.stack([k_local[0], k_local[1], sign_k * xp.real(diag["K1"])])

                rel_out = frame_out.relative_to(frame_in)
                R_out = rel_out.R
                k_t_out = xp.dot(R_out.T, k_t_local)
                e_t_out = xp.dot(R_out.T, e_t_local)

                out = _make_numeric_plane_wave(
                    kx=xp.real(k_t_out[0]),
                    ky=xp.real(k_t_out[1]),
                    amplitude=state.amplitude,
                    jones=xp.stack([e_t_out[0], e_t_out[1]]),
                    carrier=state.carrier,
                    wavelength=state.wavelength,
                    n=n_out,
                    frame=frame_out,
                    label=state.label,
                )
                valid = bool(np.all(~np.asarray(diag["is_tir"]))) if not _is_traced(diag["is_tir"]) else True
                grad_valid = bool(np.all(np.asarray(diag["grad_valid"]))) if not _is_traced(diag["grad_valid"]) else True
                near_crit = bool(np.any(np.asarray(diag["near_critical"]))) if not _is_traced(diag["near_critical"]) else False
                return out, Diagnostics(
                    method="plane_wave.coated_stack",
                    valid=valid,
                    grad_valid=grad_valid,
                    metrics={
                        "t_s": t_s,
                        "t_p": t_p,
                        "near_critical": near_crit,
                        "is_tir": diag["is_tir"],
                    },
                )

            return CompiledStage(execute=stack_exec, label=node.label or "coated_stack")

        assert isinstance(node, AtomicNode)
        el = node.element
        el_slots = slots["element"]
        n_in_slot = slots["n_in"]
        n_out_slot = slots["n_out"]

        if is_identity_element(el):
            def id_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                return replace(state, frame=frame_out), Diagnostics(method="plane_wave.identity", valid=True)

            return CompiledStage(execute=id_exec, label=node.label)

        if el.is_propagation:
            def prop_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                el_num = el.with_values(el_slots, values)
                d = el_num.element_length
                n_out = values[n_out_slot]
                frame_out = node.frame_out.with_values(slots["frame_out"], values)
                k = 2.0 * np.pi * n_out / state.wavelength
                k_par_sq = state.kx * state.kx + state.ky * state.ky
                rad = k * k - k_par_sq
                kz = _outgoing_sqrt(rad)
                k_re = xp.real(k)
                kz_re = xp.real(kz)
                kz_im = xp.imag(kz)
                denom_k_safe = _safe_denom(kz_re + k_re)
                use_diff = (xp.real(rad) > 0.0) & (xp.abs(xp.imag(k)) == 0.0)
                phi_rel = xp.where(use_diff, (-k_par_sq * d) / denom_k_safe, (kz_re - k_re) * d)
                phasor, _ = reduced_phasor(phi_rel, 0.0)
                atten = xp.exp(-kz_im * d)
                return (
                    replace(
                        state,
                        amplitude=state.amplitude * phasor * atten,
                        carrier=state.carrier + k_re * d,
                        n=n_out,
                        frame=frame_out,
                    ),
                    Diagnostics(method="plane_wave.propagate", valid=True),
                )

            return CompiledStage(execute=prop_exec, label=node.label)

        if el.interface_branch == "t":
            def refract_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                n1 = values[n_in_slot]
                n2 = values[n_out_slot]
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)

                rel_in = frame_in.relative_to(state.frame)
                R_in = rel_in.R
                k_state = xp.stack([1.0 * state.kx, 1.0 * state.ky, state.kz])
                e_state = _reconstruct_e3_unit_pol(state.kx, state.ky, state.kz, state.jones)
                k_local = xp.dot(R_in.T, k_state)
                e_local = xp.dot(R_in.T, e_state)
                sign_k = xp.where(xp.real(k_local[2]) >= 0.0, 1.0, -1.0)
                N_local = xp.stack([0.0 * sign_k, 0.0 * sign_k, sign_k])

                e_t_local, _, k_t_local, _, diag = bare_fresnel_cartesian(
                    e_local, k_local, N_local, n1, n2
                )
                rel_out = frame_out.relative_to(frame_in)
                R_out = rel_out.R
                k_t_out = xp.dot(R_out.T, xp.real(k_t_local))
                e_t_out = xp.dot(R_out.T, e_t_local)

                out = _make_numeric_plane_wave(
                    kx=xp.real(k_t_out[0]),
                    ky=xp.real(k_t_out[1]),
                    amplitude=state.amplitude,
                    jones=xp.stack([e_t_out[0], e_t_out[1]]),
                    carrier=state.carrier,
                    wavelength=state.wavelength,
                    n=n2,
                    frame=frame_out,
                    label=state.label,
                )
                valid = bool(np.all(~np.asarray(diag["is_tir"]))) if not _is_traced(diag["is_tir"]) else True
                grad_valid = bool(np.all(np.asarray(diag["grad_valid"]))) if not _is_traced(diag["grad_valid"]) else True
                return out, Diagnostics(
                    method="plane_wave.refract",
                    valid=valid,
                    grad_valid=grad_valid,
                    metrics={
                        "delta_D": diag["delta_D"],
                        "near_critical": diag["near_critical"],
                        "is_tir": diag["is_tir"],
                    },
                )

            return CompiledStage(execute=refract_exec, label=node.label)

        if el.interface_branch == "r":
            def reflect_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                el_num = el.with_values(el_slots, values)
                refl = el_num.reflectivity
                frame_in = node.frame_in.with_values(slots["frame_in"], values)
                frame_out = node.frame_out.with_values(slots["frame_out"], values)

                rel_in = frame_in.relative_to(state.frame)
                R_in = rel_in.R
                k_state = xp.stack([1.0 * state.kx, 1.0 * state.ky, state.kz])
                e_state = _reconstruct_e3_unit_pol(state.kx, state.ky, state.kz, state.jones)
                k_local = xp.dot(R_in.T, k_state)
                e_local = xp.dot(R_in.T, e_state)

                N_local = xp.array([0.0, 0.0, 1.0])
                K0 = xp.sum(k_local * N_local)
                k_r_local = k_local - 2.0 * K0 * N_local
                n_dot_e = xp.sum(e_local * N_local)
                refl_pos = refl > 0.0
                amp_r = xp.where(refl_pos, xp.sqrt(xp.where(refl_pos, refl, 1.0)), 0.0)
                e_r_local = amp_r * (-e_local + 2.0 * n_dot_e * N_local)

                rel_out = frame_out.relative_to(frame_in)
                R_out = rel_out.R
                k_r_out = xp.dot(R_out.T, k_r_local)
                e_r_out = xp.dot(R_out.T, e_r_local)

                jones_out = None if state.jones is None else xp.stack([e_r_out[0], e_r_out[1]])
                amp_out = -state.amplitude * amp_r if state.jones is None else state.amplitude
                out = _make_numeric_plane_wave(
                    kx=xp.real(k_r_out[0]),
                    ky=xp.real(k_r_out[1]),
                    amplitude=amp_out,
                    jones=jones_out,
                    carrier=state.carrier,
                    wavelength=state.wavelength,
                    n=state.n,
                    frame=frame_out,
                    label=state.label,
                )
                return out, Diagnostics(method="plane_wave.reflect", valid=True)

            return CompiledStage(execute=reflect_exec, label=node.label)

        if isinstance(el, JonesMask) and Symmetry.UNIFORM in el.symmetries:
            def jones_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                el_num = el.with_values(el_slots, values)
                J = el_num.jones(0.0, 0.0, state.wavelength)
                return _apply_uniform_jones_pw(state, J), Diagnostics(method="plane_wave.jones", valid=True)

            return CompiledStage(execute=jones_exec, label=node.label)

        if isinstance(el, FieldMask) and Symmetry.UNIFORM in el.symmetries:
            def mask_exec(state: OpticalState, values: tuple[Any, ...]):
                assert isinstance(state, PlaneWave)
                el_num = el.with_values(el_slots, values)
                m = el_num.mask(0.0, 0.0, state.wavelength)
                m_arr = _as_array(m)
                if m_arr.ndim == 2 and m_arr.shape == (2, 2):
                    return _apply_uniform_jones_pw(state, m_arr), Diagnostics(method="plane_wave.mask_jones", valid=True)
                return (
                    replace(state, amplitude=state.amplitude * m_arr),
                    Diagnostics(method="plane_wave.mask", valid=True),
                )

            return CompiledStage(execute=mask_exec, label=node.label)

        raise NotImplementedError(f"Unsupported element {type(el).__name__} in PlaneWaveFamily.")


def _is_traced(value: Any) -> bool:
    try:
        np.asarray(value)
        return False
    except (*tracing_errors(), TypeError, ValueError):
        return True


plane_wave_family = PlaneWaveFamily()
PLANE_WAVE_FAMILY = plane_wave_family
PlaneWave.native_family = plane_wave_family
