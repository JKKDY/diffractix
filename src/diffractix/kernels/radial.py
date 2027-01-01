"""Rotational-symmetry radial kernels: QDHT, Gauss-Legendre, and curved ``Q_{m,b}^{s's}`` (Core Invariant C7).

All numerical routines operate on plain ``diffractix.backend.xp`` arrays under
the ``exp(-i * omega * t)`` time convention and Hankel convention (Math §4.2.1):

    F_m(nu) = int_0^inf f(r) J_m(nu r) r dr
    f(r)    = int_0^inf F_m(nu) J_m(nu r) nu dnu

Host-side root and quadrature tables (``scipy.special.jn_zeros`` and
``numpy.polynomial.legendre.leggauss``) are cached with fixed shapes for AD on
both Autograd and JAX.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from diffractix.backend import xp
from diffractix.kernels.fresnel import _outgoing_sqrt, _real_mask, _safe_denom, bare_fresnel_cartesian
from diffractix.kernels.phase import reduced_phasor


def _neg_order_sign(order: int) -> float:
    """Return ``(-1)^|order|`` for negative integer Bessel orders, else ``+1``."""
    return -1.0 if (order < 0 and (abs(order) % 2 == 1)) else 1.0


def _pow_i(q: int) -> complex:
    """Exact integer power ``i**q`` without floating-point drift."""
    return (1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j)[q % 4]


@lru_cache(maxsize=64)
def _qdht_tables(order: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Cached dimensionless QDHT nodes, transform matrix, scaling, and orthogonality defect."""
    m = int(order)
    m_abs = abs(m)
    n = int(n)
    if n < 1:
        raise ValueError(f"QDHT sample count n must be >= 1, got {n}.")

    from scipy.special import jn_zeros, jv  # SciPy is optional: import it where it is used.

    zeros = jn_zeros(m_abs, n + 1)
    alpha = zeros[:n]
    s_max = float(zeros[n])

    # |J_{|m|+1}(alpha_k)| is strictly positive at all positive zeros of J_{|m|}.
    j_next_abs = np.abs(jv(m_abs + 1, alpha))
    arg = np.outer(alpha, alpha) / s_max
    j_mat = _neg_order_sign(m) * jv(m_abs, arg)

    t_mat = (2.0 / s_max) * j_mat / np.outer(j_next_abs, j_next_abs)
    orth_defect = float(np.linalg.norm(t_mat.T @ t_mat - np.eye(n), ord=2))
    return alpha, j_next_abs, t_mat, s_max, orth_defect


@lru_cache(maxsize=64)
def _leggauss_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n < 1:
        raise ValueError(f"Gauss-Legendre order n must be >= 1, got {n}.")
    return np.polynomial.legendre.leggauss(n)


def _bessel_j_table(orders: Sequence[int], x: Any) -> np.ndarray:
    """Evaluate exact integer-order ``J_k(x)`` on concrete radial node product ``x``."""
    from scipy.special import jv

    x_np = np.asarray(x, dtype=np.float64)
    return np.stack([jv(int(k), x_np) for k in orders], axis=0)


def _radial_transfer(nu: Any, k: Any, d: Any, carrier: Any) -> tuple[Any, Any, Any]:
    """Cancellation-free radial ASM propagator ``exp(i * (k_z - k) * d)`` on ``nu < k``."""
    nu_sq = nu * nu
    k_sq = k * k
    rad = k_sq - nu_sq
    mask = rad > 0.0
    rad_safe = xp.where(mask, rad, 1.0)
    kz = xp.where(mask, xp.sqrt(rad_safe), k)
    phi_rel = xp.where(mask, -nu_sq * d / (kz + k), 0.0)
    phasor, _ = reduced_phasor(phi_rel, 0.0)
    transfer = xp.where(mask, phasor, 0.0)
    return transfer, carrier + k * d, kz


# ---------------------------------------------------------------------------
# Order-m Quasi-Discrete Hankel Transform (QDHT)
# ---------------------------------------------------------------------------


def qdht_setup(
    order: int,
    r_max: float,
    n: int,
) -> tuple[Any, Any, Any, Any, Any, float]:
    """Build order-``m`` QDHT nodes, orthogonal matrix, scalings, and defect.

    Parameters
    ----------
    order : int
        Integer azimuthal Bessel order ``m``.
    r_max : float
        Radial window upper bound [m], strictly positive.
    n : int
        Number of radial / spectral quadrature samples (``n >= 1``).

    Returns
    -------
    r, nu, T_matrix, scale_r, scale_nu, orth_defect
        Radial nodes [m], spectral nodes [rad/m], symmetric near-orthogonal
        ``(n, n)`` transform matrix, radial/spectral scaling vectors satisfying
        Math §4.2.1 normalization, and spectral-norm defect ``||T^T T - I||_2``.
    """
    r_max_f = float(r_max)
    if r_max_f <= 0.0:
        raise ValueError(f"r_max must be positive, got {r_max_f}.")
    alpha, j_next_abs, t_np, s_max, orth_defect = _qdht_tables(int(order), int(n))

    nu_max = s_max / r_max_f
    r_np = (alpha / s_max) * r_max_f
    nu_np = alpha / r_max_f
    scale_r_np = j_next_abs / r_max_f
    scale_nu_np = j_next_abs / nu_max

    return (
        xp.asarray(r_np, dtype=xp.float64),
        xp.asarray(nu_np, dtype=xp.float64),
        xp.asarray(t_np, dtype=xp.float64),
        xp.asarray(scale_r_np, dtype=xp.float64),
        xp.asarray(scale_nu_np, dtype=xp.float64),
        orth_defect,
    )


def qdht_forward(f: Any, T_matrix: Any, scale_r: Any, scale_nu: Any) -> Any:
    """Forward order-``m`` QDHT approximating ``int f(r) J_m(nu r) r dr`` along last axis."""
    return xp.matmul(f / scale_r, T_matrix.T) * scale_nu


def qdht_inverse(F: Any, T_matrix: Any, scale_r: Any, scale_nu: Any) -> Any:
    """Inverse order-``m`` QDHT approximating ``int F(nu) J_m(nu r) nu dnu`` along last axis."""
    return xp.matmul(F / scale_nu, T_matrix.T) * scale_r


def propagate_radial_qdht(
    f: Any,
    order: int,
    r_max: float,
    n: int,
    k: Any,
    d: Any,
    carrier: Any = 0.0,
) -> tuple[Any, Any]:
    """Propagate a radial order-``m`` profile over distance ``d`` using QDHT and ``reduced_phasor``.

    Supports scalar ``m = 0``, radial/azimuthal ``E_r``/``E_phi`` (``order = 1``),
    and circular/linear components with orders ``m - s``.
    """
    _, nu, t_mat, scale_r, scale_nu, _ = qdht_setup(order, r_max, n)
    spec = qdht_forward(f, t_mat, scale_r, scale_nu)
    transfer, new_carrier, _ = _radial_transfer(nu, k, d, carrier)
    return qdht_inverse(spec * transfer, t_mat, scale_r, scale_nu), new_carrier


def propagate_radial_vector_qdht(
    E_r: Any,
    r_max: float,
    n: int,
    k: Any,
    d: Any,
    carrier: Any = 0.0,
    r_z: Any | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Propagate a radially polarized (``m = 0``) beam, returning ``(E_r_d, E_z_d, r_z, new_carrier)``.

    Transforms ``E_r`` with ``J_1`` and reconstructs the longitudinal focus component
    ``E_z(r) = +i * int (nu / k_z) a_r(nu) exp(i k_z d) J_0(nu r) nu dnu`` with ``J_0``
    on ``r_z`` (defaults to the ``J_0`` QDHT nodes; may include ``r = 0`` explicitly).
    """
    r_max_f = float(r_max)
    _, nu_1, t_1, scale_r_1, scale_nu_1, _ = qdht_setup(1, r_max_f, n)
    alpha_1, j2_abs, _, _, _ = _qdht_tables(1, int(n))
    # Spectral quadrature weights matching F_1(nu_k) -> f(r) = sum_k w_k F_1(nu_k) J_1(nu_k r).
    w_nu_1 = xp.asarray(2.0 / ((r_max_f * r_max_f) * (j2_abs * j2_abs)), dtype=xp.float64)

    a_r = qdht_forward(E_r, t_1, scale_r_1, scale_nu_1)
    transfer, new_carrier, kz = _radial_transfer(nu_1, k, d, carrier)
    a_r_d = a_r * transfer
    E_r_d = qdht_inverse(a_r_d, t_1, scale_r_1, scale_nu_1)

    if r_z is None:
        r_z_arr, _, _, _, _, _ = qdht_setup(0, r_max_f, n)
    else:
        r_z_arr = xp.asarray(r_z, dtype=xp.float64)

    from scipy.special import jv

    r_z_np = np.asarray(r_z_arr, dtype=np.float64)
    nu_1_np = alpha_1 / r_max_f
    j0_mat = xp.asarray(jv(0, np.outer(r_z_np, nu_1_np)), dtype=xp.float64)

    mask = (k * k - nu_1 * nu_1) > 0.0
    kz_safe = xp.where(mask, kz, k)
    obliquity = xp.where(mask, nu_1 / kz_safe, 0.0)
    a_z_weighted = 1j * obliquity * a_r_d * w_nu_1
    E_z_d = xp.matmul(a_z_weighted, j0_mat.T)
    return E_r_d, E_z_d, r_z_arr, new_carrier


# ---------------------------------------------------------------------------
# Gauss-Legendre 1D radial quadrature
# ---------------------------------------------------------------------------


def gl_radial_nodes_weights(
    x_max: float,
    n: int,
    x_min: float = 0.0,
) -> tuple[Any, Any]:
    """Return Gauss-Legendre ``(nodes, weights)`` mapped onto ``[x_min, x_max]``."""
    a, b = float(x_min), float(x_max)
    if b <= a:
        raise ValueError(f"Expected x_max > x_min, got x_min={a}, x_max={b}.")
    t, wt = _leggauss_cached(int(n))
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    nodes = mid + half * t
    weights = half * wt
    return xp.asarray(nodes, dtype=xp.float64), xp.asarray(weights, dtype=xp.float64)


def propagate_radial_gl(
    f: Any,
    r: Any,
    w_r: Any,
    nu: Any,
    w_nu: Any,
    order: int,
    k: Any,
    d: Any,
    carrier: Any = 0.0,
    r_out: Any | None = None,
) -> tuple[Any, Any]:
    """Propagate an order-``m`` radial field via 1D Gauss-Legendre Hankel quadrature."""
    from scipy.special import jv

    m = int(order)
    m_abs = abs(m)
    sign = _neg_order_sign(m)

    r_np = np.asarray(r, dtype=np.float64)
    nu_np = np.asarray(nu, dtype=np.float64)
    r_out_arr = r if r_out is None else r_out
    r_out_np = r_np if r_out is None else np.asarray(r_out_arr, dtype=np.float64)

    j_fwd = xp.asarray(sign * jv(m_abs, np.outer(nu_np, r_np)), dtype=xp.float64)
    j_inv = xp.asarray(sign * jv(m_abs, np.outer(r_out_np, nu_np)), dtype=xp.float64)

    spec = xp.matmul(f * (w_r * r), j_fwd.T)
    transfer, new_carrier, _ = _radial_transfer(nu, k, d, carrier)
    f_d = xp.matmul((spec * transfer) * (w_nu * nu), j_inv.T)
    return f_d, new_carrier


# ---------------------------------------------------------------------------
# Exact curved coaxial interface kernel Q_{m,b}^{s's}(r, nu)
# ---------------------------------------------------------------------------


def _eval_bare_curved_T(
    nu_3d: Any,
    dh_3d: Any,
    delta_3d: Any,
    n1: Any,
    n2: Any,
    k_vac: Any,
    branch: str,
    polarized: bool,
) -> Any:
    """Evaluate bare Fresnel ``T_b(r, nu, delta)`` at output azimuth ``phi = 0``."""
    k1 = n1 * k_vac
    k2 = n2 * k_vac
    k1_sq = k1 * k1
    k2_sq = k2 * k2
    rad_i = k1_sq - nu_3d * nu_3d
    prop_i = rad_i > 0.0
    kzi = xp.where(prop_i, xp.sqrt(xp.where(prop_i, rad_i, 1.0)), 0.0)
    prop_i_mask = _real_mask(prop_i)

    inv_norm = 1.0 / xp.sqrt(1.0 + dh_3d * dh_3d)
    if not polarized:
        K0 = (kzi - nu_3d * dh_3d * xp.cos(delta_3d)) * inv_norm
        D_t = k2_sq - k1_sq + K0 * K0
        K1 = _outgoing_sqrt(D_t)
        ds = _safe_denom(K0 + K1)
        if branch == "t":
            prop_t = _real_mask(xp.real(D_t) > 0.0)
            return prop_i_mask * prop_t * (2.0 * K0) / ds
        return prop_i_mask * (K0 - K1) / ds

    # Polarized circular basis e_s = (1, i*s) / sqrt(2), s in (+1, -1), at output phi = 0.
    cos_d = xp.cos(delta_3d)
    sin_d = xp.sin(delta_3d)
    kx = nu_3d * cos_d
    ky = nu_3d * sin_d
    kzi_safe = _safe_denom(kzi)

    k_i = xp.stack([kx, ky, kzi], axis=-1)
    nx = -dh_3d * inv_norm
    ny = 0.0 * nx
    nz = inv_norm
    N = xp.stack([nx, ny, nz], axis=-1)

    inv_s2 = 1.0 / np.sqrt(2.0)
    zero = 0.0 * kx
    one = 1.0 + zero
    ep_z = -(kx * inv_s2 + ky * (1j * inv_s2)) / kzi_safe
    em_z = -(kx * inv_s2 - ky * (1j * inv_s2)) / kzi_safe
    e_plus = xp.stack([inv_s2 * one, (1j * inv_s2) * one, ep_z], axis=-1)
    e_minus = xp.stack([inv_s2 * one, (-1j * inv_s2) * one, em_z], axis=-1)

    et_p, er_p, _, _, _ = bare_fresnel_cartesian(e_plus, k_i, N, n1, n2)
    et_m, er_m, _, _, _ = bare_fresnel_cartesian(e_minus, k_i, N, n1, n2)
    out_p = et_p if branch == "t" else er_p
    out_m = et_m if branch == "t" else er_m

    # Project transverse outgoing fields onto e_{s'}^H = (1, -i*s') / sqrt(2).
    t_pp = inv_s2 * (out_p[..., 0] - 1j * out_p[..., 1])
    t_mp = inv_s2 * (out_p[..., 0] + 1j * out_p[..., 1])
    t_pm = inv_s2 * (out_m[..., 0] - 1j * out_m[..., 1])
    t_mm = inv_s2 * (out_m[..., 0] + 1j * out_m[..., 1])

    col_p = xp.stack([t_pp, t_mp], axis=-1)
    col_m = xp.stack([t_pm, t_mm], axis=-1)
    return prop_i_mask[..., None, None] * xp.stack([col_p, col_m], axis=-1)


def _azimuthal_fourier_sum(
    c_q: Any,
    q_vals: Sequence[int],
    x_rn: Any,
    base_order: int,
) -> Any:
    """Sum ``sum_q i^q c_q(r, nu) J_{base_order + q}(x_rn)`` from FFT bins along last axis."""
    orders = [base_order + q for q in q_vals]
    j_table = xp.asarray(_bessel_j_table(orders, x_rn), dtype=xp.float64)
    phase = xp.asarray(np.array([_pow_i(q) for q in q_vals], dtype=np.complex128))
    # c_q has shape (n_r, n_nu, n_az); move q axis first to match j_table (n_az, n_r, n_nu).
    c_perm = xp.moveaxis(c_q, -1, 0)
    return xp.sum((phase[:, None, None] * j_table) * c_perm, axis=0)


def radial_curved_kernel(
    r: Any,
    nu: Any,
    h_r: Any,
    dh_r: Any,
    n1: Any,
    n2: Any,
    k_vac: Any,
    order: int,
    branch: str = "t",
    jones_fn: Callable[..., Any] | None = None,
    n_azimuth: int = 32,
    polarized: bool = False,
) -> Any:
    """Compute exact curved coaxial radial kernel ``Q_{m,b}(r, nu)`` or ``Q_{m,b}^{s's}(r, nu)``.

    Uses a negative-exponent 1D FFT over relative azimuth ``delta`` to obtain
    ``c_q = (1 / N_delta) * sum_delta T_b(r, nu, delta) * exp(-i q delta)`` and
    evaluates ``sum_q i^q c_q J_{m - s + q}(nu * r)`` with exact integer-order
    Bessel functions on common radial nodes.

    Parameters
    ----------
    r : array_like, shape (n_r,)
        Radial nodes [m].
    nu : array_like, shape (n_nu,)
        Radial spatial-frequency nodes [rad/m].
    h_r : array_like, shape (n_r,)
        Surface sag profile ``h(r)`` [m]. (Retained for interface consistency with
        ``radial_curved_refract``, which applies ``exp(i * k_{z,i} * h(r))``.)
    dh_r : array_like, shape (n_r,)
        Surface slope ``h'(r)`` [dimensionless].
    n1, n2 : float or array_like
        Incident and transmitted medium refractive indices.
    k_vac : float or array_like
        Vacuum wavenumber ``2 * pi / wavelength`` [rad/m].
    order : int
        Azimuthal mode order ``m``.
    branch : {"t", "r"}, optional
        Transmitted (``"t"``) or reflected (``"r"``) branch.
    jones_fn : callable, optional
        Custom interaction kernel ``jones_fn(r_3d, nu_3d, delta_3d)`` returning
        either scalar ``T_b`` of shape ``(n_r, n_nu, n_azimuth)`` or circular-basis
        ``2x2`` matrix ``T_b^{s's}`` of shape ``(n_r, n_nu, n_azimuth, 2, 2)``.
        When ``None``, evaluates bare Fresnel at output azimuth ``phi = 0``.
    n_azimuth : int, optional
        Number of uniform relative-azimuth samples in ``[0, 2*pi)``.
    polarized : bool, optional
        When ``jones_fn is None``, return the ``2x2`` circular-basis matrix kernel
        ``(n_r, n_nu, 2, 2)`` (with ``s in (+1, -1)``) instead of scalar ``t_s``/``r_s``.
    """
    del h_r  # Applied as exp(i * k_{z,i} * h(r)) in radial_curved_refract.
    if branch not in ("t", "r"):
        raise ValueError(f"branch must be 't' or 'r', got {branch!r}.")
    n_az = int(n_azimuth)
    if n_az < 1:
        raise ValueError(f"n_azimuth must be >= 1, got {n_az}.")

    r_arr = r if hasattr(r, "shape") else xp.asarray(r, dtype=xp.float64)
    nu_arr = nu if hasattr(nu, "shape") else xp.asarray(nu, dtype=xp.float64)
    dh_arr = dh_r if hasattr(dh_r, "shape") else xp.asarray(dh_r, dtype=xp.float64)

    delta_np = (2.0 * np.pi / n_az) * np.arange(n_az, dtype=np.float64)
    delta = xp.asarray(delta_np, dtype=xp.float64)

    r_3d = r_arr[:, None, None] + 0.0 * nu_arr[None, :, None] + 0.0 * delta[None, None, :]
    nu_3d = 0.0 * r_arr[:, None, None] + nu_arr[None, :, None] + 0.0 * delta[None, None, :]
    dh_3d = dh_arr[:, None, None] + 0.0 * nu_arr[None, :, None] + 0.0 * delta[None, None, :]
    delta_3d = 0.0 * r_arr[:, None, None] + 0.0 * nu_arr[None, :, None] + delta[None, None, :]

    if jones_fn is None:
        T_vals = _eval_bare_curved_T(nu_3d, dh_3d, delta_3d, n1, n2, k_vac, branch, polarized)
    else:
        T_vals = jones_fn(r_3d, nu_3d, delta_3d)

    q_vals = [int(round(f * n_az)) for f in np.fft.fftfreq(n_az)]
    x_rn = r_arr[:, None] * nu_arr[None, :]
    m = int(order)

    if T_vals.ndim == 3:
        c_q = xp.fft.fft(T_vals + 0j, axis=-1) / float(n_az)
        return _azimuthal_fourier_sum(c_q, q_vals, x_rn, base_order=m)

    if T_vals.ndim == 5 and T_vals.shape[-2:] == (2, 2):
        # Negative-exponent FFT over azimuth axis (axis = 2).
        c_q = xp.fft.fft(T_vals + 0j, axis=2) / float(n_az)
        s_vals = (1, -1)
        cols = []
        for s_idx, s_in in enumerate(s_vals):
            rows = []
            for sp_idx in range(2):
                entry_q = c_q[:, :, :, sp_idx, s_idx]
                rows.append(_azimuthal_fourier_sum(entry_q, q_vals, x_rn, base_order=m - s_in))
            cols.append(xp.stack(rows, axis=-1))
        return xp.stack(cols, axis=-1)

    raise ValueError(
        f"T_b(r, nu, delta) must have shape (n_r, n_nu, n_az) or (n_r, n_nu, n_az, 2, 2), got {T_vals.shape}."
    )


def radial_curved_refract(
    F_m: Any,
    r: Any,
    nu: Any,
    w_nu: Any,
    h_r: Any,
    dh_r: Any,
    n1: Any,
    n2: Any,
    k_vac: Any,
    order: int,
    branch: str = "t",
    jones_fn: Callable[..., Any] | None = None,
    n_azimuth: int = 32,
    polarized: bool = False,
    carrier: Any = 0.0,
) -> tuple[Any, Any]:
    """Apply curved coaxial refraction/reflection operator ``W_{g,b,m}`` to Hankel spectrum ``F_m``.

    Evaluates ``psi_out(r) = int Q_{m,b}(r, nu) exp(i k_{z,i}(nu) h(r)) F_m(nu) nu dnu``
    with float64 phase reduction and full AD through surface height ``h_r``,
    slope ``dh_r``, refractive indices, and ``jones_fn`` parameters.
    """
    Q = radial_curved_kernel(
        r,
        nu,
        h_r,
        dh_r,
        n1,
        n2,
        k_vac,
        order,
        branch=branch,
        jones_fn=jones_fn,
        n_azimuth=n_azimuth,
        polarized=polarized,
    )
    h_arr = h_r if hasattr(h_r, "shape") else xp.asarray(h_r, dtype=xp.float64)
    nu_arr = nu if hasattr(nu, "shape") else xp.asarray(nu, dtype=xp.float64)
    k1 = n1 * k_vac
    rad_i = k1 * k1 - nu_arr * nu_arr
    prop_i = rad_i > 0.0
    kzi = xp.where(prop_i, xp.sqrt(xp.where(prop_i, rad_i, 1.0)), 0.0)
    surf_phasor, new_carrier = reduced_phasor(h_arr[:, None] * kzi[None, :], carrier)
    surf_phase = _real_mask(prop_i)[None, :] * surf_phasor

    weighted = F_m * (w_nu * nu_arr)
    if Q.ndim == 2:
        kernel = Q * surf_phase
        return xp.matmul(weighted, kernel.T), new_carrier

    kernel = Q * surf_phase[:, :, None, None]
    out = xp.einsum("rnjk,...kn->...jr", kernel, weighted)
    return out, new_carrier
