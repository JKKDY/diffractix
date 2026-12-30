"""Pure ``xp`` numerical kernels for TEM (Hermite-Gaussian and Laguerre-Gaussian) modes.

Implements Core Invariant C10 under the ``exp(-i * omega * t)`` convention with
``q = z + i * z_R`` (``Im(q) > 0``):

- Overflow-free 3-term normalized HG and singularity-free LG spatial modes.
- ``O(N_modes)`` diagonal ABCD modal evolution with continuous elementary Gouy phase.
- Exact unitary block-diagonal tridiagonal ``HG <-> LG`` basis conversion.
- Gauss-Hermite quadrature modal coupling and exact ``L^2`` truncation monitor.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from diffractix.backend import xp


# ---------------------------------------------------------------------------
# Normalized Hermite-Gaussian (1D & 2D) via overflow-free 3-term recurrence
# ---------------------------------------------------------------------------


def _beam_w_and_inv_r(q: Any, k: Any) -> tuple[Any, Any]:
    """Return ``(w, 1/R)`` from complex beam parameter ``q`` and medium wavenumber ``k``."""
    inv_q = 1.0 / q
    inv_r = xp.real(inv_q)
    w = xp.sqrt(-2.0 / (k * xp.imag(inv_q)))
    return w, inv_r


def hg_1d_basis(max_m: int, x: Any, q: Any, k: Any) -> Any:
    """Evaluate normalized 1D Hermite-Gaussian modes ``m = 0 .. max_m`` at ``x``.

    Returns an array of shape ``(max_m + 1, *x.shape)`` satisfying
    ``int |u_m(x)|^2 dx = 1`` without factorial overflow.
    """
    if max_m < 0:
        raise ValueError(f"max_m must be >= 0, got {max_m}.")
    w, inv_r = _beam_w_and_inv_r(q, k)
    xi = (math.sqrt(2.0) / w) * x
    prefactor = xp.sqrt(math.sqrt(2.0) / w) * xp.exp(0.5j * k * inv_r * x * x)

    psi_0 = (math.pi ** -0.25) * xp.exp(-0.5 * xi * xi)
    modes = [psi_0]
    if max_m >= 1:
        psi_1 = math.sqrt(2.0) * xi * psi_0
        modes.append(psi_1)
        prev2, prev1 = psi_0, psi_1
        for n in range(1, max_m):
            nxt = math.sqrt(2.0 / (n + 1)) * xi * prev1 - math.sqrt(n / (n + 1)) * prev2
            modes.append(nxt)
            prev2, prev1 = prev1, nxt

    return xp.stack([prefactor * m_val for m_val in modes], axis=0)


def hg_1d(m: int, x: Any, q: Any, k: Any) -> Any:
    """Evaluate the normalized 1D Hermite-Gaussian mode ``u_m(x; q, k)``."""
    return hg_1d_basis(int(m), x, q, k)[int(m)]


def hg_2d(m: int, n: int, x: Any, y: Any, qx: Any, qy: Any, k: Any) -> Any:
    """Evaluate the normalized 2D Hermite-Gaussian mode ``u_{m,n}(x, y; qx, qy, k)``."""
    return hg_1d(m, x, qx, k) * hg_1d(n, y, qy, k)


def modal_field_hg(coeffs: Any, x: Any, y: Any, qx: Any, qy: Any, k: Any) -> Any:
    """Synthesize a 2D field from HG mode coefficients of shape ``(M, N)``."""
    M, N = coeffs.shape
    ux = hg_1d_basis(M - 1, x, qx, k)
    uy = hg_1d_basis(N - 1, y, qy, k)
    return xp.einsum("mn,m...,n...->...", coeffs, ux, uy)


# ---------------------------------------------------------------------------
# Normalized Laguerre-Gaussian (2D) — singularity-free at r = 0
# ---------------------------------------------------------------------------


def _laguerre_poly(p: int, alpha: int, u: Any) -> Any:
    """Evaluate generalized Laguerre polynomial ``L_p^alpha(u)`` via 3-term recurrence."""
    if p == 0:
        return 0.0 * u + 1.0
    l0 = 0.0 * u + 1.0
    l1 = (1.0 + alpha) - u
    if p == 1:
        return l1
    prev2, prev1 = l0, l1
    for j in range(1, p):
        nxt = ((2.0 * j + 1.0 + alpha - u) * prev1 - (j + alpha) * prev2) / (j + 1.0)
        prev2, prev1 = prev1, nxt
    return prev1


def lg_2d(p: int, l: int, x: Any, y: Any, q: Any, k: Any) -> Any:
    """Evaluate the normalized 2D Laguerre-Gaussian mode ``u_{p,l}(x, y; q, k)``.

    Uses the circular Fock-state phase convention with ``(-1)^p`` and the
    coordinate-singularity-free azimuthal factor ``(x + i * sgn(l) * y)^|l|``
    so that it matches ``hg_to_lg_matrix`` pointwise and differentiates smoothly at ``r = 0``.
    """
    p = int(p)
    l = int(l)
    if p < 0:
        raise ValueError(f"Radial index p must be >= 0, got {p}.")
    abs_l = abs(l)
    w, inv_r = _beam_w_and_inv_r(q, k)

    r2 = x * x + y * y
    u = (2.0 / (w * w)) * r2
    lag = _laguerre_poly(p, abs_l, u)

    sign = -1.0 if (p % 2 == 1) else 1.0
    norm = sign * math.exp(0.5 * (math.lgamma(p + 1) - math.lgamma(p + abs_l + 1))) / math.sqrt(math.pi)
    scale = math.sqrt(2.0) / w

    if abs_l == 0:
        azim = 1.0
    elif l > 0:
        azim = (scale * (x + 1j * y)) ** abs_l
    else:
        azim = (scale * (x - 1j * y)) ** abs_l

    env = xp.exp(-0.5 * u + 0.5j * k * inv_r * r2)
    return (norm * scale) * azim * lag * env


def modal_field_lg(coeffs: Any, x: Any, y: Any, q: Any, k: Any) -> Any:
    """Synthesize a 2D field from LG mode coefficients of shape ``(P_dim, 2 * L_max + 1)``."""
    P_dim, L_dim = coeffs.shape
    if L_dim % 2 != 1:
        raise ValueError(f"LG coefficient table axis 1 must be odd (2*L_max + 1), got {L_dim}.")
    L_max = L_dim // 2
    total: Any = 0.0 * (x + y) + 0.0j
    for p in range(P_dim):
        for l_idx in range(L_dim):
            l_val = l_idx - L_max
            total = total + coeffs[p, l_idx] * lg_2d(p, l_val, x, y, q, k)
    return total


# ---------------------------------------------------------------------------
# O(N_modes) diagonal ABCD modal evolution
# ---------------------------------------------------------------------------


def _extract_2x2_blocks(M_x: Any, M_y: Any | None) -> tuple[Any, Any]:
    if M_y is not None:
        return M_x, M_y
    if M_x.shape == (4, 4):
        mx = xp.stack([
            xp.stack([M_x[0, 0], M_x[0, 2]]),
            xp.stack([M_x[2, 0], M_x[2, 2]]),
        ])
        my = xp.stack([
            xp.stack([M_x[1, 1], M_x[1, 3]]),
            xp.stack([M_x[3, 1], M_x[3, 3]]),
        ])
        return mx, my
    return M_x, M_x


def modal_abcd_step_hg(
    coeffs: Any,
    qx: Any,
    qy: Any,
    M_x: Any,
    M_y: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Propagate HG mode coefficients through an elementary separable ABCD step.

    Updates ``(qx, qy)`` and multiplies each coefficient by its exact order-dependent
    continuous Gouy phase ``exp(-i * ((m + 0.5) * zeta_x + (n + 0.5) * zeta_y))``
    in ``O(N_modes)`` work.

    Returns ``(coeffs_1, qx_1, qy_1, zeta_x, zeta_y)``.
    """
    mx, my = _extract_2x2_blocks(M_x, M_y)
    ax, bx, cx, dx = mx[0, 0], mx[0, 1], mx[1, 0], mx[1, 1]
    ay, by, cy, dy = my[0, 0], my[0, 1], my[1, 0], my[1, 1]

    qx_1 = (ax * qx + bx) / (cx * qx + dx)
    qy_1 = (ay * qy + by) / (cy * qy + dy)

    wx_conj = xp.conj(ax + bx / qx)
    wy_conj = xp.conj(ay + by / qy)
    zeta_x = xp.imag(xp.log(wx_conj))
    zeta_y = xp.imag(xp.log(wy_conj))

    m_idx = np.arange(coeffs.shape[0], dtype=float)[:, None]
    n_idx = np.arange(coeffs.shape[1], dtype=float)[None, :]
    phase = -((m_idx + 0.5) * zeta_x + (n_idx + 0.5) * zeta_y)
    coeffs_1 = coeffs * xp.exp(1j * phase)
    return coeffs_1, qx_1, qy_1, zeta_x, zeta_y


def modal_abcd_step_lg(
    coeffs: Any,
    q: Any,
    M: Any,
) -> tuple[Any, Any, Any]:
    """Propagate circular LG mode coefficients through an elementary isotropic ABCD step.

    Updates ``q`` and multiplies each coefficient by ``exp(-i * (2p + |l| + 1) * zeta)``
    in ``O(N_modes)`` work.

    Returns ``(coeffs_1, q_1, zeta)``.
    """
    mx, _ = _extract_2x2_blocks(M, None)
    a, b, c, d = mx[0, 0], mx[0, 1], mx[1, 0], mx[1, 1]

    q_1 = (a * q + b) / (c * q + d)
    w_conj = xp.conj(a + b / q)
    zeta = xp.imag(xp.log(w_conj))

    P_dim, L_dim = coeffs.shape
    L_max = L_dim // 2
    p_idx = np.arange(P_dim, dtype=float)[:, None]
    abs_l = np.abs(np.arange(-L_max, L_max + 1, dtype=float))[None, :]
    order = 2.0 * p_idx + abs_l + 1.0
    coeffs_1 = coeffs * xp.exp(-1j * order * zeta)
    return coeffs_1, q_1, zeta


# ---------------------------------------------------------------------------
# Exact unitary block-diagonal tridiagonal HG <-> LG conversion
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def hg_to_lg_matrix(N_order: int) -> np.ndarray:
    """Return the exact ``(N+1) x (N+1)`` unitary matrix ``U`` mapping HG to LG at order ``N``.

    Input HG ordering: ``m = 0, 1, ..., N`` with ``n = N - m``.
    Output LG ordering: ``l = -N, -N+2, ..., N`` with ``p = (N - |l|) // 2``.

    Constructed by diagonalizing the real symmetric tridiagonal angular-momentum
    matrix ``S_{m-1, m} = sqrt(m * (N - m + 1))`` with phase gauge ``D_m = i^(N - m)``
    and sign-fixing ``v[N] > 0`` so that ``U^H U = I`` and the transformed modes
    match ``lg_2d`` pointwise to machine precision.
    """
    N = int(N_order)
    if N < 0:
        raise ValueError(f"N_order must be >= 0, got {N}.")
    if N == 0:
        return np.array([[1.0 + 0.0j]], dtype=np.complex128)

    S = np.zeros((N + 1, N + 1), dtype=np.float64)
    for m in range(1, N + 1):
        val = math.sqrt(m * (N - m + 1))
        S[m - 1, m] = val
        S[m, m - 1] = val

    _, V = np.linalg.eigh(S)
    # Fix sign ambiguity so the m = N component <N, 0 | n_+, n_-> is strictly positive.
    signs = np.where(V[N, :] < 0.0, -1.0, 1.0)
    V = V * signs[None, :]

    m_arr = np.arange(N + 1)
    D = (1j) ** (N - m_arr)
    U_lg_to_hg = D[:, None] * V
    return U_lg_to_hg.conj().T


@lru_cache(maxsize=32)
def _full_hg_to_lg_operator(N_max: int) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Precompute the block-diagonal conversion matrix between flat HG and LG tables."""
    hg_shape = (N_max + 1, N_max + 1)
    P_dim = N_max // 2 + 1
    L_dim = 2 * N_max + 1
    lg_shape = (P_dim, L_dim)

    M_full = np.zeros((P_dim * L_dim, (N_max + 1) * (N_max + 1)), dtype=np.complex128)
    for N_ord in range(N_max + 1):
        U = hg_to_lg_matrix(N_ord)
        hg_indices = [m * (N_max + 1) + (N_ord - m) for m in range(N_ord + 1)]
        lg_indices = []
        for idx in range(N_ord + 1):
            l_val = -N_ord + 2 * idx
            p_val = (N_ord - abs(l_val)) // 2
            lg_indices.append(p_val * L_dim + (l_val + N_max))
        for r_i, lg_flat in enumerate(lg_indices):
            for c_i, hg_flat in enumerate(hg_indices):
                M_full[lg_flat, hg_flat] = U[r_i, c_i]

    return M_full, hg_shape, lg_shape


def convert_hg_to_lg(coeffs_hg: Any, max_order: int | None = None) -> Any:
    """Convert an HG coefficient table of shape ``(N_max + 1, N_max + 1)`` to LG coefficients."""
    M, N = coeffs_hg.shape
    N_max = (M - 1) if max_order is None else int(max_order)
    if M != N_max + 1 or N != N_max + 1:
        raise ValueError(
            f"Expected square HG table of shape ({N_max + 1}, {N_max + 1}), got {coeffs_hg.shape}."
        )
    M_full, _, lg_shape = _full_hg_to_lg_operator(N_max)
    flat_lg = xp.dot(xp.array(M_full), xp.reshape(coeffs_hg, (-1,)))
    return xp.reshape(flat_lg, lg_shape)


def convert_lg_to_hg(coeffs_lg: Any) -> Any:
    """Convert an LG coefficient table of shape ``(N_max // 2 + 1, 2 * N_max + 1)`` to HG coefficients."""
    P_dim, L_dim = coeffs_lg.shape
    if L_dim % 2 != 1:
        raise ValueError(f"LG coefficient table axis 1 must be odd (2*N_max + 1), got {L_dim}.")
    N_max = L_dim // 2
    M_full, hg_shape, expected_lg_shape = _full_hg_to_lg_operator(N_max)
    if (P_dim, L_dim) != expected_lg_shape:
        raise ValueError(f"Expected LG table of shape {expected_lg_shape}, got {coeffs_lg.shape}.")
    flat_hg = xp.dot(xp.array(M_full.conj().T), xp.reshape(coeffs_lg, (-1,)))
    return xp.reshape(flat_hg, hg_shape)


# ---------------------------------------------------------------------------
# Gauss-Hermite quadrature modal coupling & exact L^2 truncation monitor
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _gauss_hermite_basis(max_order: int, n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(xi_nodes, phi)`` where ``phi[m, q] = psi_m(xi_q) * exp(xi_q^2 / 2) * sqrt(w_q)``.

    Satisfies ``phi @ phi.T == I`` to machine precision for ``max_order < n_quad``
    with zero exponential overflow.
    """
    xi, w = np.polynomial.hermite.hermgauss(int(n_quad))
    phi = np.zeros((max_order + 1, len(xi)), dtype=np.float64)
    phi[0] = (math.pi ** -0.25) * np.sqrt(w)
    if max_order >= 1:
        phi[1] = math.sqrt(2.0) * xi * phi[0]
        for n in range(1, max_order):
            phi[n + 1] = math.sqrt(2.0 / (n + 1)) * xi * phi[n] - math.sqrt(n / (n + 1)) * phi[n - 1]
    return xi, phi


def modal_truncation_error(coeffs: Any, field_norm_sq: Any) -> Any:
    """Exact ``L^2`` truncation residual ``sqrt(max(0, 1 - sum(|c|^2) / ||u||_2^2))``."""
    modal_power = xp.sum(xp.real(coeffs * xp.conj(coeffs)))
    safe_norm = xp.where(field_norm_sq > 1e-30, field_norm_sq, 1.0)
    deficit = 1.0 - modal_power / safe_norm
    pos = deficit > 0.0
    safe_def = xp.where(pos, deficit, 1.0)
    return xp.where((field_norm_sq > 1e-30) & pos, xp.sqrt(safe_def), 0.0)


def modal_coupling_hg(
    mask_fn: Callable[[Any, Any], Any],
    qx: Any,
    qy: Any,
    k: Any,
    max_order: int,
    n_quad: int = 32,
) -> Any:
    """Assemble the ``((max_order+1)^2, (max_order+1)^2)`` HG modal coupling matrix for ``mask_fn(x, y)``.

    Uses Gauss-Hermite quadrature scaled to the current beam radii ``(wx, wy)``
    with overflow-free 3-term modal recurrences.
    """
    max_order = int(max_order)
    n_quad = max(int(n_quad), max_order + 2)
    xi_np, phi_np = _gauss_hermite_basis(max_order, n_quad)
    xi = xp.array(xi_np)
    phi = xp.array(phi_np)  # (M, Q)

    wx, _ = _beam_w_and_inv_r(qx, k)
    wy, _ = _beam_w_and_inv_r(qy, k)
    xq = (wx / math.sqrt(2.0)) * xi
    yq = (wy / math.sqrt(2.0)) * xi
    X = xq[:, None] + 0.0 * yq[None, :]
    Y = 0.0 * xq[:, None] + yq[None, :]

    T = mask_fn(X, Y)  # (Q, Q)
    # H[m', n', m, n] = sum_{q, r} phi[m', q] * phi[n', r] * T[q, r] * phi[m, q] * phi[n, r]
    # Factor via two contractions:
    # A[m', m, r] = sum_q phi[m', q] * phi[m, q] * T[q, r]
    A = xp.einsum("aq,bq,qr->abr", phi, phi, T)
    H4 = xp.einsum("abr,cr,dr->acbd", A, phi, phi)
    M = max_order + 1
    return xp.reshape(H4, (M * M, M * M))


def modal_apply_mask_hg(
    coeffs: Any,
    mask_fn: Callable[[Any, Any], Any],
    qx: Any,
    qy: Any,
    k: Any,
    n_quad: int = 32,
) -> tuple[Any, Any]:
    """Apply ``mask_fn(x, y)`` to HG ``coeffs`` via Gauss-Hermite quadrature.

    Returns ``(coeffs_out, eps_trunc)`` where ``eps_trunc`` is the exact ``L^2``
    truncation residual at the quadrature nodes.
    """
    M, N = coeffs.shape
    max_ord = max(M, N) - 1
    n_quad = max(int(n_quad), max_ord + 4)
    xi_np, phi_np = _gauss_hermite_basis(max_ord, n_quad)
    xi = xp.array(xi_np)
    phi_x = xp.array(phi_np[:M])  # (M, Q)
    phi_y = xp.array(phi_np[:N])  # (N, Q)

    wx, _ = _beam_w_and_inv_r(qx, k)
    wy, _ = _beam_w_and_inv_r(qy, k)
    xq = (wx / math.sqrt(2.0)) * xi
    yq = (wy / math.sqrt(2.0)) * xi
    X = xq[:, None] + 0.0 * yq[None, :]
    Y = 0.0 * xq[:, None] + yq[None, :]

    T = mask_fn(X, Y)
    u_quad = xp.einsum("mq,nr,mn->qr", phi_x, phi_y, coeffs)
    u_masked = T * u_quad
    coeffs_out = xp.einsum("mq,nr,qr->mn", phi_x, phi_y, u_masked)
    field_norm_sq = xp.sum(xp.real(u_masked * xp.conj(u_masked)))
    eps_trunc = modal_truncation_error(coeffs_out, field_norm_sq)
    return coeffs_out, eps_trunc
