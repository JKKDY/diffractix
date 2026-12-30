"""TEM (Hermite-Gaussian and Laguerre-Gaussian) modal beam state and ``ModalFamily``."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal, Self

import numpy as np

from diffractix.backend import tracing_errors, xp
from diffractix.compiler.ir import AtomicNode, EnterNode, IRNode, IRSegment
from diffractix.elements.element import OpticalElement
from diffractix.elements.protocols import (
    FieldMask,
    JonesMask,
    Paraxial4x4,
    is_identity_element,
)
from diffractix.geometry import Frame, Symmetry
from diffractix.graph import Node
from diffractix.kernels.abcd import (
    abcd_curved_mirror,
    abcd_free_space,
    abcd_oblique_interface,
    incidence_geometry as _incidence_geometry,
    rotate_2x2 as _rotate_2x2,
    rotate_4x4 as _rotate_4x4,
)
from diffractix.kernels.modal import (
    convert_hg_to_lg,
    convert_lg_to_hg,
    modal_abcd_step_hg,
    modal_abcd_step_lg,
    modal_apply_mask_hg,
    modal_field_hg,
    modal_field_lg,
)
from diffractix.simulation.info import CompiledStage
from diffractix.states.family import Family
from diffractix.states.protocols import (
    Diagnostics,
    FieldGridHint,
    ModalLike,
    ModalState,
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


def _unpack_pair(value: Any) -> tuple[Any, Any]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected a scalar or 2-tuple, got length {len(value)}.")
        return value[0], value[1]
    return value, value


def _make_numeric_modal(
    *,
    basis: Literal["hg", "lg"],
    coeffs: Any,
    qx: Any,
    qy: Any,
    opl: Any,
    jones: Any | None,
    wavelength: Any,
    n: Any,
    frame: Frame,
    label: str | None = None,
) -> ModalBeam:
    num_cls = ModalBeam.numerical_type()
    inst = object.__new__(num_cls)
    object.__setattr__(inst, "_constraints", ())
    object.__setattr__(inst, "label", label)
    object.__setattr__(inst, "basis", basis)
    object.__setattr__(inst, "coeffs", coeffs)
    object.__setattr__(inst, "qx", qx)
    object.__setattr__(inst, "qy", qy)
    object.__setattr__(inst, "opl", opl)
    object.__setattr__(inst, "jones", jones)
    object.__setattr__(inst, "wavelength", wavelength)
    object.__setattr__(inst, "n", n)
    object.__setattr__(inst, "frame", frame)
    return inst


def _hg_moments(coeffs: Any, wx0: Any, wy0: Any) -> tuple[Any, Any, Any, Any]:
    """Compute exact analytic ``(xc, yc, wx, wy)`` from an HG coefficient table."""
    M, N = coeffs.shape
    abs2 = xp.real(coeffs * xp.conj(coeffs))
    power = xp.sum(abs2)
    safe_p = xp.where(power > 1e-30, power, 1.0)

    m_idx = np.arange(M, dtype=float)[:, None]
    n_idx = np.arange(N, dtype=float)[None, :]

    # First moments
    if M >= 2:
        sq_m1 = np.sqrt(np.arange(1, M, dtype=float))[:, None]
        xc = (wx0 / safe_p) * xp.sum(xp.real(xp.conj(coeffs[:-1, :]) * sq_m1 * coeffs[1:, :]))
    else:
        xc = 0.0 * wx0

    if N >= 2:
        sq_n1 = np.sqrt(np.arange(1, N, dtype=float))[None, :]
        yc = (wy0 / safe_p) * xp.sum(xp.real(xp.conj(coeffs[:, :-1]) * sq_n1 * coeffs[:, 1:]))
    else:
        yc = 0.0 * wy0

    # Second moments
    x2_diag = xp.sum((2.0 * m_idx + 1.0) * abs2)
    if M >= 3:
        sq_m2 = np.sqrt(np.arange(1, M - 1, dtype=float) * np.arange(2, M, dtype=float))[:, None]
        x2_off = 2.0 * xp.sum(xp.real(xp.conj(coeffs[:-2, :]) * sq_m2 * coeffs[2:, :]))
    else:
        x2_off = 0.0
    mean_x2 = (0.25 * wx0 * wx0 / safe_p) * (x2_diag + x2_off)

    y2_diag = xp.sum((2.0 * n_idx + 1.0) * abs2)
    if N >= 3:
        sq_n2 = np.sqrt(np.arange(1, N - 1, dtype=float) * np.arange(2, N, dtype=float))[None, :]
        y2_off = 2.0 * xp.sum(xp.real(xp.conj(coeffs[:, :-2]) * sq_n2 * coeffs[:, 2:]))
    else:
        y2_off = 0.0
    mean_y2 = (0.25 * wy0 * wy0 / safe_p) * (y2_diag + y2_off)

    var_x = mean_x2 - xc * xc
    var_y = mean_y2 - yc * yc
    wx = 2.0 * xp.sqrt(xp.where(var_x > 0.0, var_x, 0.0))
    wy = 2.0 * xp.sqrt(xp.where(var_y > 0.0, var_y, 0.0))
    return xc, yc, wx, wy


# ---------------------------------------------------------------------------
# ModalBeam state
# ---------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class ModalBeam(Beam):
    """Transverse electromagnetic (TEM) modal superposition in HG or LG basis.

    Implements ``ModalLike`` and ``FieldLike``. First-order ABCD elements evolve
    ``ModalBeam`` in ``O(N_modes)`` without spatial grids; non-first-order masks
    couple modes via Gauss-Hermite quadrature.
    """

    basis: Literal["hg", "lg"] = "hg"
    coeffs: Any
    qx: Node
    qy: Node
    opl: Node = 0.0
    jones: Any | None = None

    def scale(self, coeff: Any, *, frame_out: Frame | None = None) -> ModalBeam:
        """Scale modal coefficients by ``coeff`` and optionally update ``frame``."""
        return replace(self, coeffs=self.coeffs * coeff, frame=self.frame if frame_out is None else frame_out)

    result_columns: ClassVar[tuple[str, ...]] = ("power", "beam_width")

    def __post_init__(self):
        super().__post_init__()
        if self.basis not in ("hg", "lg"):
            raise ValueError(f"basis must be 'hg' or 'lg', got {self.basis!r}.")
        if getattr(type(self), "_is_numerical", False):
            return

        c_arr = np.asarray(self.coeffs, dtype=object)
        if c_arr.ndim != 2:
            raise ValueError(f"coeffs must be a 2D array, got shape {c_arr.shape}.")
        if not any(isinstance(v, Node) for v in c_arr.flat):
            c_arr = np.asarray(self.coeffs, dtype=complex)
        object.__setattr__(self, "coeffs", c_arr)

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
        """Register ``frame``, scalar parameters, ``coeffs``, and ``jones``."""
        base_slots = super().register_roots(ctx)
        rows, cols = self.coeffs.shape
        coeff_slots = tuple(
            tuple(ctx.add_root(self.coeffs[i, j]) for j in range(cols))
            for i in range(rows)
        )
        jones_slots = (
            None
            if self.jones is None
            else (ctx.add_root(self.jones[0]), ctx.add_root(self.jones[1]))
        )
        return {
            **base_slots,
            "coeffs": coeff_slots,
            "jones": jones_slots,
        }

    def with_values(self, slots: dict[str, Any], values: Any) -> Self:
        """Build a lightweight numeric ``ModalBeam`` from compiled ``values``."""
        frame = self.frame.with_values(slots["frame"], values)
        param_slots = slots["params"]
        c_slots = slots["coeffs"]
        coeffs = xp.stack([
            xp.stack([1.0 * values[s] + 0.0j for s in row])
            for row in c_slots
        ])
        if slots["jones"] is None:
            jones = None
        else:
            j0, j1 = slots["jones"]
            jones = xp.stack([1.0 * values[j0] + 0.0j, 1.0 * values[j1] + 0.0j])

        return _make_numeric_modal(
            basis=self.basis,
            coeffs=coeffs,
            qx=1.0 * values[param_slots["qx"]] + 0.0j,
            qy=1.0 * values[param_slots["qy"]] + 0.0j,
            opl=values[param_slots["opl"]],
            jones=jones,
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
        rows, cols = self.coeffs.shape
        coeffs = xp.array(
            [
                [complex(_eval_entry(self.coeffs[i, j], bindings)) for j in range(cols)]
                for i in range(rows)
            ],
            dtype=complex,
        )
        if self.jones is None:
            jones = None
        else:
            jones = xp.array(
                [complex(_eval_entry(self.jones[0], bindings)), complex(_eval_entry(self.jones[1], bindings))],
                dtype=complex,
            )
        return _make_numeric_modal(
            basis=self.basis,
            coeffs=coeffs,
            qx=complex(self.qx.evaluate(bindings=bindings)),
            qy=complex(self.qy.evaluate(bindings=bindings)),
            opl=self.opl.evaluate(bindings=bindings),
            jones=jones,
            wavelength=self.wavelength.evaluate(bindings=bindings),
            n=self.n.evaluate(bindings=bindings),
            frame=self.frame.numeric(bindings=bindings),
            label=self.label,
        )

    # -----------
    # State Protocols (ModalLike, FieldLike)
    # -----------

    def modal_state(self) -> ModalState:
        """Return the frozen numeric ``ModalState`` carrier struct."""
        return ModalState(
            coeffs=self.coeffs,
            basis=self.basis,
            qx=self.qx,
            qy=self.qy,
            jones=self.jones,
        )

    def to_basis(self, basis: Literal["hg", "lg"]) -> ModalBeam:
        """Convert this beam unitarily between ``"hg"`` and ``"lg"`` bases."""
        if basis not in ("hg", "lg"):
            raise ValueError(f"basis must be 'hg' or 'lg', got {basis!r}.")
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        if state.basis == basis:
            return state
        if basis == "lg":
            try:
                if abs(complex(state.qx) - complex(state.qy)) > 1e-10 * max(abs(complex(state.qx)), 1.0):
                    raise ValueError("Cannot convert astigmatic HG beam (qx != qy) to circular LG basis.")
            except (TypeError, *tracing_errors()):
                pass
            new_coeffs = convert_hg_to_lg(state.coeffs)
            new_qy = state.qx
        else:
            new_coeffs = convert_lg_to_hg(state.coeffs)
            new_qy = state.qy

        return _make_numeric_modal(
            basis=basis,
            coeffs=new_coeffs,
            qx=state.qx,
            qy=new_qy,
            opl=state.opl,
            jones=state.jones,
            wavelength=state.wavelength,
            n=state.n,
            frame=state.frame,
            label=state.label,
        )

    def sample_field(self, x: Any, y: Any) -> Any:
        """Evaluate the 2D modal field at ``(x, y)`` under ``exp(-i * omega * t)``."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        k = 2.0 * xp.pi * state.n / state.wavelength
        if state.basis == "hg":
            scalar_field = modal_field_hg(state.coeffs, x, y, state.qx, state.qy, k)
        else:
            scalar_field = modal_field_lg(state.coeffs, x, y, state.qx, k)
        if state.jones is None:
            return scalar_field
        return xp.stack([state.jones[0] * scalar_field, state.jones[1] * scalar_field], axis=0)

    def grid_hint(self) -> FieldGridHint:
        """Return spatial bounds and transverse spatial-frequency bandwidth for field sampling."""
        state = self if getattr(type(self), "_is_numerical", False) else self.numeric()
        wx = float(state.wx)
        wy = float(state.wy)
        c = state.centroid
        xc = float(c[0])
        yc = float(c[1])
        k = float(2.0 * np.pi * state.n / state.wavelength)
        max_ord = (state.coeffs.shape[0] - 1) if state.basis == "hg" else (state.coeffs.shape[1] // 2)
        order_scale = math.sqrt(2.0 * max_ord + 1.0)
        inv_rx = float(abs(np.real(1.0 / complex(state.qx))))
        inv_ry = float(abs(np.real(1.0 / complex(state.qy))))
        nu_x = 4.0 * order_scale / max(wx, 1e-12) + k * 4.0 * wx * inv_rx
        nu_y = 4.0 * order_scale / max(wy, 1e-12) + k * 4.0 * wy * inv_ry
        max_freq = float(min(0.99 * k, max(nu_x, nu_y)))
        return FieldGridHint(
            x_bounds=(xc - 4.0 * wx, xc + 4.0 * wx),
            y_bounds=(yc - 4.0 * wy, yc + 4.0 * wy),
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

    @property
    def power(self) -> Any:
        """Total modal power ``sum(|coeffs|^2)`` (times ``||jones||^2`` if polarized)."""
        base = xp.sum(xp.real(self.coeffs * xp.conj(self.coeffs)))
        if self.jones is None:
            return base
        return base * xp.real(xp.sum(xp.conj(self.jones) * self.jones))

    def _fundamental_radii(self) -> tuple[Any, Any]:
        k = 2.0 * xp.pi * self.n / self.wavelength
        wx0 = xp.sqrt(-2.0 / (k * xp.imag(1.0 / self.qx)))
        wy0 = xp.sqrt(-2.0 / (k * xp.imag(1.0 / self.qy)))
        return wx0, wy0

    def _hg_coeffs(self) -> Any:
        return self.coeffs if self.basis == "hg" else convert_lg_to_hg(self.coeffs)

    @property
    def centroid(self) -> Any:
        """Transverse intensity centroid ``[x_c, y_c]`` [m]."""
        wx0, wy0 = self._fundamental_radii()
        xc, yc, _, _ = _hg_moments(self._hg_coeffs(), wx0, wy0)
        return xp.stack([xc, yc])

    @property
    def wx(self) -> Any:
        """ISO 11146 second-moment beam radius along ``x`` [m]."""
        wx0, wy0 = self._fundamental_radii()
        _, _, wx, _ = _hg_moments(self._hg_coeffs(), wx0, wy0)
        return wx

    @property
    def wy(self) -> Any:
        """ISO 11146 second-moment beam radius along ``y`` [m]."""
        wx0, wy0 = self._fundamental_radii()
        _, _, _, wy = _hg_moments(self._hg_coeffs(), wx0, wy0)
        return wy

    @property
    def beam_width(self) -> Any:
        """ISO 11146 generalized RMS beam radius ``sqrt((wx^2 + wy^2) / 2)`` [m]."""
        wx0, wy0 = self._fundamental_radii()
        _, _, wx, wy = _hg_moments(self._hg_coeffs(), wx0, wy0)
        return xp.sqrt(0.5 * (wx * wx + wy * wy))

    # -----------
    # Factories
    # -----------

    @classmethod
    def hg(
        cls,
        m: int,
        n: int,
        w0: float | Node | tuple[Any, Any],
        wavelength: float | Node,
        *,
        z0: float | Node | tuple[Any, Any] = 0.0,
        n_index: float | Node = 1.0,
        max_order: int | None = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> ModalBeam:
        """Create a pure Hermite-Gaussian ``HG_{m,n}`` modal beam."""
        m, n_mode = int(m), int(n)
        if m < 0 or n_mode < 0:
            raise ValueError(f"HG indices (m, n) must be >= 0, got ({m}, {n_mode}).")
        N_max = (m + n_mode) if max_order is None else int(max_order)
        if m + n_mode > N_max:
            raise ValueError(f"Mode order m + n = {m + n_mode} exceeds max_order = {N_max}.")

        w0x, w0y = _unpack_pair(w0)
        z0x, z0y = _unpack_pair(z0)
        qx = -z0x + 1j * (np.pi * w0x * w0x * n_index / wavelength)
        qy = -z0y + 1j * (np.pi * w0y * w0y * n_index / wavelength)

        dtype = object if isinstance(amplitude, Node) else complex
        coeffs = np.zeros((N_max + 1, N_max + 1), dtype=dtype)
        coeffs[m, n_mode] = amplitude

        kwargs: dict[str, Any] = {
            "basis": "hg",
            "coeffs": coeffs,
            "qx": qx,
            "qy": qy,
            "wavelength": wavelength,
            "n": n_index,
            "jones": jones,
            "label": label,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)

    @classmethod
    def lg(
        cls,
        p: int,
        l: int,
        w0: float | Node,
        wavelength: float | Node,
        *,
        z0: float | Node = 0.0,
        n: float | Node = 1.0,
        max_order: int | None = None,
        amplitude: float | complex | Node = 1.0,
        jones: Any | None = None,
        frame: Frame | None = None,
        label: str | None = None,
    ) -> ModalBeam:
        """Create a pure Laguerre-Gaussian ``LG_{p,l}`` modal beam."""
        p, l_val = int(p), int(l)
        if p < 0:
            raise ValueError(f"LG radial index p must be >= 0, got {p}.")
        N_ord = 2 * p + abs(l_val)
        N_max = N_ord if max_order is None else int(max_order)
        if N_ord > N_max:
            raise ValueError(f"Mode order 2p + |l| = {N_ord} exceeds max_order = {N_max}.")

        q = -z0 + 1j * (np.pi * w0 * w0 * n / wavelength)
        dtype = object if isinstance(amplitude, Node) else complex
        coeffs = np.zeros((N_max // 2 + 1, 2 * N_max + 1), dtype=dtype)
        coeffs[p, l_val + N_max] = amplitude

        kwargs: dict[str, Any] = {
            "basis": "lg",
            "coeffs": coeffs,
            "qx": q,
            "qy": q,
            "wavelength": wavelength,
            "n": n,
            "jones": jones,
            "label": label,
        }
        if frame is not None:
            kwargs["frame"] = frame
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# ModalFamily
# ---------------------------------------------------------------------------


def _unwrap_primal(value: Any) -> Any:
    while hasattr(value, "_value"):
        value = value._value
    return value


def _classify_abcd(element: OpticalElement | None, M: Any, s: Any = None) -> tuple[bool, bool, bool]:
    """Return ``(is_real, is_separable, is_isotropic)`` for a 4x4 ABCD step ``(M, s)``."""
    try:
        M_np = np.asarray(_unwrap_primal(M))
        s_np = None if s is None else np.asarray(_unwrap_primal(s))
    except (TypeError, ValueError, *tracing_errors()):
        m_dtype = getattr(M, "dtype", None)
        s_dtype = None if s is None else getattr(s, "dtype", None)
        is_complex = (m_dtype is not None and xp.issubdtype(m_dtype, xp.complexfloating)) or (
            s_dtype is not None and xp.issubdtype(s_dtype, xp.complexfloating)
        )
        is_real = not is_complex
        sym = Symmetry.NONE if element is None else element.symmetries
        is_separable = is_real and (
            (Symmetry.ROTATIONAL in sym) or (Symmetry.SEPARABLE in sym)
        )
        is_isotropic = is_real and (Symmetry.ROTATIONAL in sym)
        return is_real, is_separable, is_isotropic

    is_real = bool(np.all(np.abs(np.imag(M_np)) <= 1e-12)) and (
        s_np is None or bool(np.all(np.abs(np.imag(s_np)) <= 1e-12))
    )
    no_shift = True if s_np is None else bool(np.all(np.abs(s_np) <= 1e-12))
    off_diag = (
        M_np[0, 1], M_np[0, 3], M_np[1, 0], M_np[1, 2],
        M_np[2, 1], M_np[2, 3], M_np[3, 0], M_np[3, 2],
    )
    no_coupling = max(abs(complex(v)) for v in off_diag) <= 1e-12
    is_separable = is_real and no_coupling and no_shift
    mx = np.array([
        [float(np.real(M_np[0, 0])), float(np.real(M_np[0, 2]))],
        [float(np.real(M_np[2, 0])), float(np.real(M_np[2, 2]))],
    ])
    my = np.array([
        [float(np.real(M_np[1, 1])), float(np.real(M_np[1, 3]))],
        [float(np.real(M_np[3, 1])), float(np.real(M_np[3, 3]))],
    ])
    is_isotropic = is_separable and bool(np.allclose(mx, my, atol=1e-12, rtol=1e-12))
    return is_real, is_separable, is_isotropic


def _is_isotropic_abcd(M: Any, s: Any = None, element: OpticalElement | None = None) -> bool:
    """Return True if a 4x4 ABCD step is real, unshifted, uncoupled, and x-y isotropic."""
    _, _, is_isotropic = _classify_abcd(element, M, s)
    return is_isotropic


class ModalFamily(Family):
    """Propagation family for TEM (HG/LG) modal expansions."""

    name = "modal"
    produces: ClassVar[type[OpticalState]] = ModalBeam

    def __init__(self, fallback: Family | None = None, n_quad: int = 32):
        self._fallback = fallback
        self.n_quad = int(n_quad)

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
        """Accept any state class implementing ``ModalLike``."""
        return issubclass(state_cls, ModalLike)

    def supports(self, element: OpticalElement, ctx: Any) -> bool:
        """Support probes, propagation, paraxial interfaces/mirrors, uniform ``JonesMask``, separable real ``Paraxial4x4``, and ``FieldMask``."""
        if is_identity_element(element) or element.is_propagation:
            return True
        if element.interface_branch in ("t", "r"):
            return bool(getattr(element, "surface", None) is not None and element.surface.is_paraxial_exact)  # type: ignore[attr-defined]
        if isinstance(element, JonesMask):
            return Symmetry.UNIFORM in element.symmetries
        if isinstance(element, FieldMask):
            return True
        if isinstance(element, Paraxial4x4):
            try:
                el_num = element.numeric(getattr(ctx, "bindings", None) or {})
                n_val = 1.0
                wl_val = 532e-9
                M, s = el_num.paraxial_4x4(n_val, wl_val)
                is_real, is_sep, _ = _classify_abcd(element, M, s)
                return is_real and is_sep
            except Exception:
                sym = element.symmetries
                return (Symmetry.ROTATIONAL in sym) or (Symmetry.SEPARABLE in sym)
        return False

    def optimize(self, segment: IRSegment, ctx: Any) -> IRSegment:
        """Prepend an ``EnterNode`` to the modal segment."""
        nodes: list[IRNode] = []
        if not segment.nodes or not isinstance(segment.nodes[0], EnterNode):
            nodes.append(
                EnterNode(
                    source_family=segment.source_family,
                    target_family=self,
                    label="enter_modal",
                )
            )
        nodes.extend(segment.nodes)
        return replace(segment, nodes=tuple(nodes))

    def lower(self, node: IRNode, slots: Any, ctx: Any) -> CompiledStage:
        """Lower ``EnterNode`` or ``AtomicNode`` into a ``CompiledStage``."""
        if isinstance(node, EnterNode):
            def execute_enter(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                if isinstance(state, ModalBeam):
                    return state, None
                ms = state.modal_state()  # type: ignore[attr-defined]
                beam = _make_numeric_modal(
                    basis=ms.basis,
                    coeffs=ms.coeffs,
                    qx=ms.qx,
                    qy=ms.qy,
                    opl=0.0,
                    jones=ms.jones,
                    wavelength=state.wavelength,  # type: ignore[attr-defined]
                    n=state.n,
                    frame=state.frame,
                    label=state.label,
                )
                return beam, Diagnostics(method="modal_enter")

            return CompiledStage(execute=execute_enter, label=node.label or "enter_modal")

        if isinstance(node, AtomicNode):
            atomic = node
            atomic_slots = slots
            n_quad = self.n_quad

            def execute_atomic(state: OpticalState, values: Any) -> tuple[OpticalState, Diagnostics | None]:
                assert isinstance(state, ModalBeam)
                el = atomic.element
                el_slots = atomic_slots["element"]
                el_num = el.with_values(el_slots, values)
                frame_out = atomic.frame_out.with_values(atomic_slots["frame_out"], values)
                n_out = values[atomic_slots["n_out"]]
                wl = state.wavelength
                basis = state.basis
                coeffs = state.coeffs
                qx, qy = state.qx, state.qy
                opl = state.opl
                jones = state.jones

                if is_identity_element(el):
                    out = _make_numeric_modal(
                        basis=basis, coeffs=coeffs, qx=qx, qy=qy, opl=opl,
                        jones=jones, wavelength=wl, n=n_out, frame=frame_out, label=state.label,
                    )
                    return out, Diagnostics(method="modal_identity")

                if isinstance(el, JonesMask):
                    J = el_num.jones(0.0, 0.0, wl)
                    j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if jones is None else jones
                    jones_1 = xp.dot(J, j_in)
                    out = _make_numeric_modal(
                        basis=basis, coeffs=coeffs, qx=qx, qy=qy, opl=opl,
                        jones=jones_1, wavelength=wl, n=n_out, frame=frame_out, label=state.label,
                    )
                    return out, Diagnostics(method="modal_jones")

                if isinstance(el, FieldMask) and Symmetry.UNIFORM in el.symmetries:
                    mask = el_num.mask(0.0, 0.0, wl)
                    m_arr = mask if hasattr(mask, "shape") else xp.asarray(mask)
                    if m_arr.ndim == 2 and m_arr.shape == (2, 2):
                        j_in = xp.array([1.0 + 0.0j, 0.0 + 0.0j]) if jones is None else jones
                        jones_1 = xp.dot(m_arr, j_in)
                        out = _make_numeric_modal(
                            basis=basis, coeffs=coeffs, qx=qx, qy=qy, opl=opl,
                            jones=jones_1, wavelength=wl, n=n_out, frame=frame_out, label=state.label,
                        )
                        return out, Diagnostics(method="modal_jones")
                    out = _make_numeric_modal(
                        basis=basis, coeffs=coeffs * mask, qx=qx, qy=qy, opl=opl,
                        jones=jones, wavelength=wl, n=n_out, frame=frame_out, label=state.label,
                    )
                    return out, Diagnostics(method="modal_mask_uniform")

                precomputed_abcd: tuple[Any, Any] | None = None
                use_quadrature = False
                if isinstance(el, FieldMask):
                    if isinstance(el, Paraxial4x4):
                        M_cand, s_cand = el_num.paraxial_4x4(state.n, wl)
                        is_real, is_sep, _ = _classify_abcd(el, M_cand, s_cand)
                        if is_real and is_sep:
                            precomputed_abcd = (M_cand, s_cand)
                        else:
                            use_quadrature = True
                    else:
                        use_quadrature = True

                if use_quadrature:
                    k = 2.0 * xp.pi * state.n / wl

                    def mask_fn(x_arr: Any, y_arr: Any) -> Any:
                        return el_num.mask(x_arr, y_arr, wl)

                    if basis == "lg":
                        hg_c = convert_lg_to_hg(coeffs)
                        hg_out, eps_trunc = modal_apply_mask_hg(hg_c, mask_fn, qx, qy, k, n_quad=n_quad)
                        coeffs_1 = convert_hg_to_lg(hg_out)
                    else:
                        coeffs_1, eps_trunc = modal_apply_mask_hg(coeffs, mask_fn, qx, qy, k, n_quad=n_quad)

                    out = _make_numeric_modal(
                        basis=basis, coeffs=coeffs_1, qx=qx, qy=qy, opl=opl,
                        jones=jones, wavelength=wl, n=n_out, frame=frame_out, label=state.label,
                    )
                    return out, Diagnostics(
                        method="modal_quadrature",
                        approximations=("paraxial",),
                        metrics={"eps_trunc": eps_trunc},
                    )

                # First-order ABCD step (O(N_modes) diagonal Gouy phase)
                amp_scale: Any = 1.0
                s_vec: Any = None
                if el.is_propagation:
                    d = el_num.element_length
                    M = abcd_free_space(d)
                    opl = opl + n_out * d
                elif el.interface_branch == "t":
                    C_surf = el_num.surface.curvature()  # type: ignore[attr-defined]
                    n1 = values[atomic_slots["n_in"]]
                    n2 = values[atomic_slots["n_out"]]
                    frame_in = atomic.frame_in.with_values(atomic_slots["frame_in"], values)
                    rel = frame_in.relative_to(state.frame)
                    cos_i, sin2_i, cos_phi, sin_phi = _incidence_geometry(rel)
                    C_ts = _rotate_2x2(C_surf, cos_phi, -sin_phi)
                    M_ts = abcd_oblique_interface(n1, n2, C_ts, cos_theta_i=cos_i, sin2_theta_i=sin2_i)
                    M = _rotate_4x4(M_ts, cos_phi, sin_phi)
                elif el.interface_branch == "r":
                    C_surf = el_num.surface.curvature()  # type: ignore[attr-defined]
                    refl = el_num.reflectivity  # type: ignore[attr-defined]
                    frame_in = atomic.frame_in.with_values(atomic_slots["frame_in"], values)
                    rel = frame_in.relative_to(state.frame)
                    cos_i, _, cos_phi, sin_phi = _incidence_geometry(rel)
                    C_ts = _rotate_2x2(C_surf, cos_phi, -sin_phi)
                    M_ts = abcd_curved_mirror(C_ts, cos_theta_i=cos_i)
                    M = _rotate_4x4(M_ts, cos_phi, sin_phi)
                    refl_pos = refl > 0.0
                    amp_scale = xp.where(refl_pos, xp.sqrt(xp.where(refl_pos, refl, 1.0)), 0.0)
                elif isinstance(el, Paraxial4x4):
                    if precomputed_abcd is not None:
                        M, s_vec = precomputed_abcd
                    else:
                        M, s_vec = el_num.paraxial_4x4(state.n, wl)
                    opl = opl + n_out * el_num.element_length
                else:
                    raise TypeError(f"ModalFamily cannot lower element {type(el).__name__}.")

                if basis == "lg" and _is_isotropic_abcd(M, s=s_vec, element=el):
                    coeffs_1, q_1, _ = modal_abcd_step_lg(coeffs, qx, M)
                    qx_1, qy_1 = q_1, q_1
                    out_basis: Literal["hg", "lg"] = "lg"
                else:
                    hg_c = coeffs if basis == "hg" else convert_lg_to_hg(coeffs)
                    coeffs_1, qx_1, qy_1, _, _ = modal_abcd_step_hg(hg_c, qx, qy, M)
                    out_basis = "hg"

                coeffs_1 = coeffs_1 * amp_scale
                out = _make_numeric_modal(
                    basis=out_basis, coeffs=coeffs_1, qx=qx_1, qy=qy_1, opl=opl,
                    jones=jones, wavelength=wl, n=n_out, frame=frame_out, label=state.label,
                )
                return out, Diagnostics(method="modal_abcd", approximations=("paraxial",))

            return CompiledStage(
                execute=execute_atomic,
                probe_index=atomic.probe_index,
                record_before=atomic.record_before,
                record_after=atomic.record_after,
                label=atomic.label,
            )

        raise TypeError(f"ModalFamily cannot lower IR node {type(node).__name__}.")


modal_family = ModalFamily()
ModalBeam.native_family = modal_family
