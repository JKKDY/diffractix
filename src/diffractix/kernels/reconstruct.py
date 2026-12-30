"""Curved-surface spectral reconstruction: paired-trace B_{g,n} and regularized A_{g,eps}^+ (Core Invariant C6).

Implements:
- Direct paired-trace Green's identity (scalar) and cross-Poynting pairing (vector)
  ``B_{g,n}`` with zero linear solves and exact surface-height AD.
- Regularized weighted normal equations ``A_{g,eps}^+`` solving
  ``(A^H W A + eps I) x = A^H W y`` with ``eps = eps_rel * lambda_max(A^H W A)``,
  dense Cholesky for ``N_modes <= 1000``, matrix-free ``c128`` CG for larger
  systems, true-residual verification, and exact 4-term implicit VJP including
  moving ``W``, moving ``eps``, and the residual ``(dA)^H W r`` term (§2.3 item 3).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from diffractix.backend import current_backend, custom_vjp, xp
from diffractix.kernels.curved import _fd_grad_2d, _is_identity_rotation, _is_zero_vec, _surface_points, adj_jacobi_anger
from diffractix.kernels.observables import Z_VAC
from diffractix.kernels.phase import reduced_phasor


# ---------------------------------------------------------------------------
# Surface transform T_g and direct paired-trace recovery B_{g,n}
# ---------------------------------------------------------------------------


def _surface_coords_and_normal(
    x: Any,
    y: Any,
    h: Any,
    *,
    hx: Any | None = None,
    hy: Any | None = None,
    r0: Any | None = None,
    R: Any | None = None,
    N: Any | None = None,
    dx: float | None = None,
    dy: float | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Return ``(gx, gy, gz, N_unit, J_g)`` on the surface chart."""
    gx, gy, gz = _surface_points(x, y, h, r0, R)
    if hx is None or hy is None:
        if dx is None:
            dx = float(xp.abs(x[1] - x[0])) if xp.ndim(x) == 1 and int(x.shape[0]) > 1 else 1.0
        if dy is None:
            dy = float(xp.abs(y[1] - y[0])) if xp.ndim(y) == 1 and int(y.shape[0]) > 1 else 1.0
        fx, fy = _fd_grad_2d(h, float(dx), float(dy))
        hx = fx if hx is None else hx
        hy = fy if hy is None else hy

    j_g = xp.sqrt(1.0 + hx * hx + hy * hy)
    if N is not None:
        n_unit = N
    else:
        nx_l, ny_l, nz_l = -hx / j_g, -hy / j_g, 1.0 / j_g
        if R is None:
            n_unit = xp.stack([nx_l, ny_l, nz_l], axis=0)  # (3, Ny, Nx)
        else:
            n_unit = xp.stack(
                [
                    R[0, 0] * nx_l + R[0, 1] * ny_l + R[0, 2] * nz_l,
                    R[1, 0] * nx_l + R[1, 1] * ny_l + R[1, 2] * nz_l,
                    R[2, 0] * nx_l + R[2, 1] * ny_l + R[2, 2] * nz_l,
                ],
                axis=0,
            )
    return gx, gy, gz, n_unit, j_g


def _surface_transform_Tg(
    f: Any,
    kx: Any,
    ky: Any,
    kz: Any,
    k: Any,
    mask: Any,
    x: Any,
    y: Any,
    h: Any,
    gx: Any,
    gy: Any,
    gz: Any,
    w_pq: Any,
    j_g: Any,
    *,
    r0: Any | None = None,
    R: Any | None = None,
    dx: float | None = None,
    dy: float | None = None,
    x0: float = 0.0,
    y0: float = 0.0,
    method: str = "auto",
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    carrier: Any = 0.0,
    tol: float = 1e-12,
) -> Any:
    """Evaluate ``T_g[f](k) = sum_{p,q} w_pq * J_g * f * exp(-i * (k . g - carrier))``."""
    weighted = f * (w_pq * j_g)
    m_s = int(np.prod(h.shape))
    m_k = int(np.prod(kx.shape))
    is_aligned = _is_identity_rotation(R) and _is_zero_vec(r0)
    can_use_ja = (
        is_aligned
        and dx is not None
        and dy is not None
        and tuple(h.shape) == tuple(kx.shape)
    )
    use_ja = (method == "jacobi_anger") or (method == "auto" and can_use_ja and m_s * m_k > 262_144)

    if use_ja:
        if not can_use_ja:
            raise ValueError("jacobi_anger surface transform requires an aligned matching uniform grid.")
        ny, nx = int(h.shape[-2]), int(h.shape[-1])
        box_area = float(nx * ny) * float(dx) * float(dy)
        # Note: adj_jacobi_anger computes (1 / box_area) * sum y * exp(-i * (k . g - new_carrier)).
        # Shift back by exp(+i * (new_carrier - carrier)) if caller expects phase relative to carrier.
        raw = adj_jacobi_anger(
            weighted,
            kx,
            ky,
            k,
            h,
            float(dx),
            float(dy),
            x0=x0,
            y0=y0,
            carrier=carrier,
            h_c=h_c,
            delta_h=delta_h,
            kz_c=kz_c,
            delta_k=delta_k,
            order=order,
            tol=tol,
        )
        # Account for internal kz_c * h_c carrier used inside adj_jacobi_anger.
        if h_c is None:
            h_np = np.asarray(h, dtype=np.float64)
            hc_val = 0.5 * (float(np.min(h_np)) + float(np.max(h_np)))
        else:
            hc_val = float(h_c)
        if kz_c is None:
            kz_np = np.asarray(kz, dtype=np.float64)
            mask_np = np.asarray(mask, dtype=bool)
            kzc_val = 0.5 * (float(np.min(kz_np[mask_np])) + float(np.max(kz_np[mask_np]))) if np.any(mask_np) else float(k)
        else:
            kzc_val = float(kz_c)
        shift_ph, _ = reduced_phasor(-kzc_val * hc_val, 0.0)
        return xp.where(mask, (box_area * shift_ph) * raw, 0.0)

    # Direct exact oscillatory sum (chunked over k modes for bounded memory).
    lead = weighted.shape[:-h.ndim]
    w_flat = xp.reshape(weighted, lead + (m_s,))
    kx_f = xp.reshape(kx, (-1,))
    ky_f = xp.reshape(ky, (-1,))
    kz_f = xp.reshape(kz, (-1,))
    gx_f = xp.reshape(gx, (-1,))
    gy_f = xp.reshape(gy, (-1,))
    gz_f = xp.reshape(gz, (-1,))

    chunk_size = 256
    pieces = []
    for start in range(0, m_k, chunk_size):
        stop = min(start + chunk_size, m_k)
        phase = -(
            kx_f[start:stop, None] * gx_f[None, :]
            + ky_f[start:stop, None] * gy_f[None, :]
            + kz_f[start:stop, None] * gz_f[None, :]
        )
        phasor, _ = reduced_phasor(phase, -carrier)
        pieces.append(xp.matmul(w_flat, xp.transpose(phasor)))
    out_flat = xp.concatenate(pieces, axis=-1) if len(pieces) > 1 else pieces[0]
    out = xp.reshape(out_flat, lead + kx.shape)
    return xp.where(mask, out, 0.0)


def reconstruct_paired_trace_scalar(
    U: Any,
    D_N: Any,
    kx: Any,
    ky: Any,
    k: Any,
    x: Any,
    y: Any,
    h: Any,
    w_pq: Any,
    *,
    hx: Any | None = None,
    hy: Any | None = None,
    r0: Any | None = None,
    R: Any | None = None,
    N: Any | None = None,
    dx: float | None = None,
    dy: float | None = None,
    x0: float = 0.0,
    y0: float = 0.0,
    method: str = "auto",
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    carrier: Any = 0.0,
    tol: float = 1e-12,
) -> Any:
    """Direct scalar Green's identity spectral recovery ``B_{g,n}`` (zero linear solves).

    Computes ``a(k) = (k . T_g[N U] - i T_g[D_N]) / (2 k_z)`` on ``Omega``
    with surface Jacobian ``J_g = sqrt(1 + h_x^2 + h_y^2)`` and quadrature weights
    ``w_pq`` (Math §5.4.1, Numerical §3.5). Fully differentiable w.r.t. ``h``.
    """
    nu_sq = kx * kx + ky * ky
    rad = k * k - nu_sq
    mask = rad > 0.0
    kz = xp.where(mask, xp.sqrt(xp.where(mask, rad, 1.0)), 1.0)

    gx, gy, gz, n_unit, j_g = _surface_coords_and_normal(
        x, y, h, hx=hx, hy=hy, r0=r0, R=R, N=N, dx=dx, dy=dy
    )
    # Normal oriented toward +z: shape (3, Ny, Nx); broadcast against U of shape (..., Ny, Nx).
    s_ndim = h.ndim
    n_slc = (slice(None),) + (None,) * 0
    del n_slc
    nu_stack = xp.stack([n_unit[0] * U, n_unit[1] * U, n_unit[2] * U], axis=-s_ndim - 1)
    # Stack (NU_x, NU_y, NU_z, D_N) into one transform call for efficiency.
    fields = xp.concatenate([nu_stack, xp.expand_dims(D_N, axis=-s_ndim - 1)], axis=-s_ndim - 1)
    tg = _surface_transform_Tg(
        fields,
        kx,
        ky,
        kz,
        k,
        mask,
        x,
        y,
        h,
        gx,
        gy,
        gz,
        w_pq,
        j_g,
        r0=r0,
        R=R,
        dx=dx,
        dy=dy,
        x0=x0,
        y0=y0,
        method=method,
        h_c=h_c,
        delta_h=delta_h,
        kz_c=kz_c,
        delta_k=delta_k,
        order=order,
        carrier=carrier,
        tol=tol,
    )
    k_ndim = kx.ndim
    tg_nu_x = _slice_axis(tg, 0, -k_ndim - 1)
    tg_nu_y = _slice_axis(tg, 1, -k_ndim - 1)
    tg_nu_z = _slice_axis(tg, 2, -k_ndim - 1)
    tg_dn = _slice_axis(tg, 3, -k_ndim - 1)

    num = (kx * tg_nu_x + ky * tg_nu_y + kz * tg_nu_z) - 1j * tg_dn
    return xp.where(mask, num / (2.0 * kz), 0.0)


def _slice_axis(arr: Any, idx: int, axis: int) -> Any:
    """Differentiable single-index extraction (Autograd lacks a VJP for ``np.take``)."""
    ax = axis % arr.ndim
    slc = [slice(None)] * arr.ndim
    slc[ax] = idx
    return arr[tuple(slc)]


def _cross_3_channel(a: Any, b: Any, axis: int) -> Any:
    """Compute 3D cross product ``a x b`` along component axis ``axis``."""
    ax, ay, az = _slice_axis(a, 0, axis), _slice_axis(a, 1, axis), _slice_axis(a, 2, axis)
    bx, by, bz = _slice_axis(b, 0, axis), _slice_axis(b, 1, axis), _slice_axis(b, 2, axis)
    return xp.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], axis=axis)


def reconstruct_paired_trace_vector(
    E: Any,
    H: Any,
    kx: Any,
    ky: Any,
    k: Any,
    k_vac: Any,
    x: Any,
    y: Any,
    h: Any,
    w_pq: Any,
    *,
    hx: Any | None = None,
    hy: Any | None = None,
    r0: Any | None = None,
    R: Any | None = None,
    N: Any | None = None,
    z_vac: float = Z_VAC,
    dx: float | None = None,
    dy: float | None = None,
    x0: float = 0.0,
    y0: float = 0.0,
    method: str = "auto",
    h_c: float | None = None,
    delta_h: float | None = None,
    kz_c: float | None = None,
    delta_k: float | None = None,
    order: int | None = None,
    carrier: Any = 0.0,
    tol: float = 1e-12,
) -> Any:
    """Direct vector cross-Poynting spectral recovery ``B_{g,n}`` (zero linear solves).

    Accepts ``E, H`` of shape ``(..., 3, Ny, Nx)`` and computes
    ``a_alpha(k) = (mu_0 omega / (2 k_z)) * (h_alpha^H T_g[N x E] - e_alpha^H T_g[N x H])``
    projected onto the transverse reference basis ``Pi_0 sum_alpha e_alpha a_alpha``
    of shape ``(..., 2, Ny_k, Nx_k)`` (Math §5.4.1, Numerical §3.5).
    """
    nu_sq = kx * kx + ky * ky
    rad = k * k - nu_sq
    mask = rad > 0.0
    kz = xp.where(mask, xp.sqrt(xp.where(mask, rad, 1.0)), 1.0)

    gx, gy, gz, n_unit, j_g = _surface_coords_and_normal(
        x, y, h, hx=hx, hy=hy, r0=r0, R=R, N=N, dx=dx, dy=dy
    )
    s_ndim = h.ndim
    c_axis = -s_ndim - 1
    n_b = n_unit
    while n_b.ndim < E.ndim:
        n_b = n_b[None, ...]
    n_cross_e = _cross_3_channel(n_b, E, axis=c_axis)
    n_cross_h = _cross_3_channel(n_b, H, axis=c_axis)

    stacked = xp.concatenate([n_cross_e, n_cross_h], axis=c_axis)
    tg = _surface_transform_Tg(
        stacked,
        kx,
        ky,
        kz,
        k,
        mask,
        x,
        y,
        h,
        gx,
        gy,
        gz,
        w_pq,
        j_g,
        r0=r0,
        R=R,
        dx=dx,
        dy=dy,
        x0=x0,
        y0=y0,
        method=method,
        h_c=h_c,
        delta_h=delta_h,
        kz_c=kz_c,
        delta_k=delta_k,
        order=order,
        carrier=carrier,
        tol=tol,
    )
    k_ndim = kx.ndim
    k_c_axis = -k_ndim - 1
    t_ne_x, t_ne_y, t_ne_z = (
        _slice_axis(tg, 0, k_c_axis),
        _slice_axis(tg, 1, k_c_axis),
        _slice_axis(tg, 2, k_c_axis),
    )
    t_nh_x, t_nh_y, t_nh_z = (
        _slice_axis(tg, 3, k_c_axis),
        _slice_axis(tg, 4, k_c_axis),
        _slice_axis(tg, 5, k_c_axis),
    )

    # Singularity-free orthonormal polarization basis (e1, e2) orthogonal to real k on kz > 0.
    v1_x = xp.ones_like(kx)
    v1_y = xp.zeros_like(kx)
    v1_z = -kx / kz
    v1_norm = xp.sqrt(v1_x * v1_x + v1_z * v1_z)
    e1_x, e1_y, e1_z = v1_x / v1_norm, v1_y / v1_norm, v1_z / v1_norm

    kh_x, kh_y, kh_z = kx / k, ky / k, kz / k
    e2_x = kh_y * e1_z - kh_z * e1_y
    e2_y = kh_z * e1_x - kh_x * e1_z
    e2_z = kh_x * e1_y - kh_y * e1_x

    mu_omega = k_vac * z_vac
    scale = mu_omega / (2.0 * kz)
    inv_mu_omega = 1.0 / mu_omega

    def _pair(ex: Any, ey: Any, ez: Any) -> Any:
        hx_a = (ky * ez - kz * ey) * inv_mu_omega
        hy_a = (kz * ex - kx * ez) * inv_mu_omega
        hz_a = (kx * ey - ky * ex) * inv_mu_omega
        dot_e = hx_a * t_ne_x + hy_a * t_ne_y + hz_a * t_ne_z
        dot_h = ex * t_nh_x + ey * t_nh_y + ez * t_nh_z
        return scale * (dot_e - dot_h)

    a1 = _pair(e1_x, e1_y, e1_z)
    a2 = _pair(e2_x, e2_y, e2_z)

    psi_x = xp.where(mask, e1_x * a1 + e2_x * a2, 0.0)
    psi_y = xp.where(mask, e1_y * a1 + e2_y * a2, 0.0)
    return xp.stack([psi_x, psi_y], axis=k_c_axis)


# ---------------------------------------------------------------------------
# Regularized weighted normal equations A_{g,eps}^+ with exact 4-term VJP
# ---------------------------------------------------------------------------


def _apply_W(W: Any, v: Any) -> Any:
    """Apply diagonal vector ``W`` of shape ``(M,)`` or full matrix ``(M, M)`` to ``v``."""
    if W.ndim == 1:
        return W[:, None] * v if v.ndim == 2 else W * v
    return xp.matmul(W, v)


def _solve_cholesky_f64(H: Any, rhs: Any) -> Any:
    """Solve Hermitian SPD system ``H x = rhs`` in ``f64``/``c128`` via Cholesky."""
    H_herm = 0.5 * (H + xp.conj(xp.transpose(H)))
    L = xp.linalg.cholesky(H_herm)
    y_tmp = xp.linalg.solve(L, rhs)
    return xp.linalg.solve(xp.conj(xp.transpose(L)), y_tmp)


def _cg_solve_c128(
    matvec: Any,
    rhs: Any,
    rtol: float,
    atol: float,
    maxiter: int,
) -> tuple[Any, float, int, bool]:
    """Matrix-free ``c128`` Conjugate Gradient with true-residual verification."""
    b = rhs
    if _backend_is_jax():
        import jax

        rhs_norm = xp.linalg.norm(b)
        tol_abs = atol + rtol * rhs_norm
        x0 = xp.zeros_like(b)
        r0 = b - matvec(x0)
        p0 = r0
        rs0 = xp.real(xp.sum(xp.conj(r0) * r0))

        def _cond(state: Any) -> Any:
            _, r, _, rs, k = state
            return (k < maxiter) & (xp.sqrt(xp.maximum(0.0, rs)) > tol_abs)

        def _body(state: Any) -> Any:
            x, r, p, rs, k = state
            Ap = matvec(p)
            denom = xp.real(xp.sum(xp.conj(p) * Ap))
            denom_safe = xp.where(denom > 1e-30, denom, 1.0)
            alpha = xp.where(denom > 1e-30, rs / denom_safe, 0.0)
            x_new = x + alpha * p
            r_new = r - alpha * Ap
            rs_new = xp.real(xp.sum(xp.conj(r_new) * r_new))
            beta = xp.where(rs > 1e-30, rs_new / xp.where(rs > 1e-30, rs, 1.0), 0.0)
            p_new = r_new + beta * p
            return (x_new, r_new, p_new, rs_new, k + 1)

        x_f, _, _, _, iters = jax.lax.while_loop(_cond, _body, (x0, r0, p0, rs0, 0))
        true_res = xp.linalg.norm(b - matvec(x_f))
        converged = true_res <= tol_abs
        return x_f, true_res, iters, converged

    # NumPy / Autograd float64/complex128 path (always promote to c128 if complex).
    b_np = np.asarray(b, dtype=np.complex128 if np.iscomplexobj(b) else np.float64)
    rhs_norm = float(np.linalg.norm(b_np))
    tol_abs = float(atol) + float(rtol) * rhs_norm
    x = np.zeros_like(b_np)
    r = b_np.copy()
    p = r.copy()
    rs = float(np.real(np.vdot(r, r)))
    iters = 0
    if np.sqrt(max(0.0, rs)) > tol_abs:
        for k in range(1, maxiter + 1):
            Ap = np.asarray(matvec(p), dtype=b_np.dtype)
            denom = float(np.real(np.vdot(p, Ap)))
            if denom <= 1e-30:
                iters = k
                break
            alpha = rs / denom
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = float(np.real(np.vdot(r, r)))
            iters = k
            if np.sqrt(max(0.0, rs_new)) <= tol_abs:
                break
            p = r + (rs_new / rs) * p
            rs = rs_new
    true_res = float(np.linalg.norm(b_np - np.asarray(matvec(x), dtype=b_np.dtype)))
    return x, true_res, iters, (true_res <= tol_abs)


def _backend_is_jax() -> bool:
    return current_backend() == "jax"


def _top_eigenpair_lanczos_np(matvec: Any, n: int, steps: int = 40) -> tuple[float, float, np.ndarray, bool]:
    """Estimate top-2 eigenvalues and top unit eigenvector of Hermitian PSD ``G``."""
    m = min(int(steps), int(n))
    rng = np.random.default_rng(0)
    q = rng.normal(size=n) + 1j * rng.normal(size=n)
    q /= np.linalg.norm(q)
    Q = np.zeros((n, m), dtype=np.complex128)
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(m - 1, dtype=np.float64)
    q_prev = np.zeros(n, dtype=np.complex128)
    beta_prev = 0.0
    actual_m = 0
    for j in range(m):
        Q[:, j] = q
        w = np.asarray(matvec(q), dtype=np.complex128) - beta_prev * q_prev
        alpha = float(np.real(np.vdot(q, w)))
        w = w - alpha * q
        # Full reorthogonalization keeps Ritz pairs accurate.
        for prev in range(j + 1):
            w -= np.vdot(Q[:, prev], w) * Q[:, prev]
        alphas[j] = alpha
        actual_m = j + 1
        beta = float(np.linalg.norm(w))
        if j < m - 1:
            if beta <= 1e-14:
                break
            betas[j] = beta
            q_prev = q
            q = w / beta
            beta_prev = beta
    T = np.diag(alphas[:actual_m])
    if actual_m > 1:
        off = betas[: actual_m - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(T)
    lam_max = float(max(0.0, evals[-1]))
    lam_min = float(max(0.0, evals[0]))
    u_vec = Q[:, :actual_m] @ evecs[:, -1]
    u_vec /= np.linalg.norm(u_vec)
    eig_tie = False
    if actual_m >= 2:
        gap = abs(float(evals[-1] - evals[-2]))
        eig_tie = gap <= 1e-6 * max(lam_max, 1e-30)
    return lam_max, lam_min, u_vec, eig_tie


def _normal_equations_solve(
    A: Any,
    W: Any,
    y: Any,
    eps_rel: Any,
    *,
    rtol: float,
    atol: float,
    maxiter: int | None,
    solver: str,
    cholesky_max_modes: int,
) -> tuple[Any, Any, Any, Any, Any, Any, dict[str, Any]]:
    """Solve ``(A^H W A + eps I) x = A^H W y`` in ``f64``/``c128`` and return solver state."""
    is_jax = _backend_is_jax()
    dtype_c = np.result_type(A.dtype, W.dtype, y.dtype, np.float64)
    if np.issubdtype(np.dtype(dtype_c), np.complexfloating):
        work_dtype = np.complex128
    else:
        work_dtype = np.float64

    A_w = A.astype(work_dtype)
    W_w = W.astype(work_dtype) if np.issubdtype(np.dtype(W.dtype), np.complexfloating) else W.astype(np.float64)
    y_w = y.astype(work_dtype)
    y_1d = y_w.ndim == 1
    y_mat = y_w[:, None] if y_1d else y_w
    n_modes = int(A_w.shape[1])
    use_chol = (solver == "cholesky") or (solver == "auto" and n_modes <= int(cholesky_max_modes))

    AH = xp.conj(xp.transpose(A_w))
    rhs = xp.matmul(AH, _apply_W(W_w, y_mat))
    iter_cap = int(maxiter) if maxiter is not None else max(200, 4 * n_modes)

    if use_chol:
        G = xp.matmul(AH, _apply_W(W_w, A_w))
        G = 0.5 * (G + xp.conj(xp.transpose(G)))
        evals, evecs = xp.linalg.eigh(G)
        lam_max = xp.maximum(0.0, xp.real(evals[-1]))
        lam_min = xp.maximum(0.0, xp.real(evals[0]))
        u_max = evecs[:, -1]
        eig_tie = (
            (xp.abs(evals[-1] - evals[-2]) <= 1e-6 * xp.maximum(lam_max, 1e-30))
            if n_modes >= 2
            else False
        )
        eps = eps_rel * lam_max
        H = G + eps * xp.eye(n_modes, dtype=work_dtype)
        x_mat = _solve_cholesky_f64(H, rhs)
        rhs_norm = xp.linalg.norm(rhs)
        res_norm = xp.linalg.norm(xp.matmul(H, x_mat) - rhs)
        fwd_valid = res_norm <= (atol + rtol * rhs_norm)
        kappa_2 = (lam_max + eps) / xp.maximum(lam_min + eps, 1e-30)
        diag = {
            "eps": eps,
            "lambda_max": lam_max,
            "eig_tie": eig_tie,
            "kappa_2": kappa_2,
            "residual": res_norm,
            "rhs_norm": rhs_norm,
            "iters": 1,
            "method": "cholesky",
            "fwd_valid": fwd_valid,
            "precision": "c128" if work_dtype == np.complex128 else "f64",
        }
        return x_mat, (x_mat[ :, 0] if y_1d else x_mat), H, lam_max, u_max, eps, diag

    # Matrix-free CG in f64/c128 (never c64!).
    def _G_mv(vec: Any) -> Any:
        return xp.matmul(AH, _apply_W(W_w, xp.matmul(A_w, vec)))

    if is_jax:
        # Power iteration fallback for pure JAX tracing without host callbacks.
        u = xp.ones((n_modes,), dtype=work_dtype) / np.sqrt(float(n_modes))
        for _ in range(30):
            u_next = _G_mv(u)
            nrm = xp.linalg.norm(u_next)
            u = u_next / xp.where(nrm > 1e-30, nrm, 1.0)
        lam_max = xp.maximum(0.0, xp.real(xp.sum(xp.conj(u) * _G_mv(u))))
        lam_min = 0.0
        u_max = u
        eig_tie = False
    else:
        lam_max, lam_min, u_max, eig_tie = _top_eigenpair_lanczos_np(_G_mv, n_modes)

    eps = eps_rel * lam_max

    def _H_mv(vec: Any) -> Any:
        return _G_mv(vec) + eps * vec

    # Solve each column in rhs via c128/f64 CG.
    cols = []
    max_res = 0.0
    max_it = 0
    all_ok = True
    for c_idx in range(rhs.shape[1]):
        x_c, res_c, it_c, ok_c = _cg_solve_c128(_H_mv, rhs[:, c_idx], rtol, atol, iter_cap)
        cols.append(x_c)
        if is_jax:
            max_res = xp.maximum(max_res, res_c)
            max_it = xp.maximum(max_it, it_c)
            all_ok = all_ok & ok_c
        else:
            max_res = max(float(max_res), float(res_c))
            max_it = max(int(max_it), int(it_c))
            all_ok = bool(all_ok and ok_c)
    x_mat = xp.stack(cols, axis=1)
    kappa_2 = (lam_max + eps) / xp.maximum(lam_min + eps, 1e-30)
    diag = {
        "eps": eps,
        "lambda_max": lam_max,
        "eig_tie": eig_tie,
        "kappa_2": kappa_2,
        "residual": max_res,
        "rhs_norm": xp.linalg.norm(rhs),
        "iters": max_it,
        "method": "cg",
        "fwd_valid": all_ok,
        "precision": "c128" if work_dtype == np.complex128 else "f64",
    }
    return x_mat, (x_mat[:, 0] if y_1d else x_mat), None, lam_max, u_max, eps, diag


def _cast_back(val: Any, ref: Any) -> Any:
    ref_dtype = getattr(ref, "dtype", None)
    if ref_dtype is None:
        return xp.real(val)
    if not np.issubdtype(np.dtype(ref_dtype), np.complexfloating):
        val = xp.real(val)
    if getattr(val, "dtype", None) != ref_dtype:
        val = val.astype(ref_dtype)
    return val


def reconstruct_regularized(
    A: Any,
    y: Any,
    W: Any | None = None,
    eps_rel: Any = 1e-4,
    *,
    freeze_eps: bool = False,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    adj_rtol: float | None = None,
    adj_atol: float | None = None,
    maxiter: int | None = None,
    adj_maxiter: int | None = None,
    solver: str = "auto",
    cholesky_max_modes: int = 1000,
) -> Any:
    """Solve regularized weighted normal equations ``(A^H W A + eps I) x = A^H W y``.

    Uses ``eps = eps_rel * lambda_max(A^H W A)``, dense Cholesky for
    ``N_modes <= cholesky_max_modes`` (default 1000), and matrix-free ``c128`` CG
    otherwise. Exact implicit reverse-mode AD includes all four terms from
    §2.3 item 3: ``(dA)^H W r``, ``A^H (dW) r``, ``-A^H W (dA) x``, and
    ``-(d eps) x`` (including ``d(lambda_max)`` unless ``freeze_eps=True``).
    """
    if W is None:
        W_arr = xp.ones((int(A.shape[0]),), dtype=xp.float64)
    else:
        W_arr = W

    # Enforce forward tolerance <= adjoint tolerance per §3.5.
    eff_adj_rtol = float(rtol if adj_rtol is None else max(rtol, adj_rtol))
    eff_adj_atol = float(atol if adj_atol is None else max(atol, adj_atol))
    eff_adj_maxiter = adj_maxiter if adj_maxiter is not None else maxiter

    def _primal(A_a: Any, W_a: Any, y_a: Any, er_a: Any) -> Any:
        _, x_out, _, _, _, _, diag = _normal_equations_solve(
            A_a, W_a, y_a, er_a,
            rtol=rtol, atol=atol, maxiter=maxiter,
            solver=solver, cholesky_max_modes=cholesky_max_modes,
        )
        if not _backend_is_jax() and not bool(diag["fwd_valid"]):
            raise RuntimeError(
                f"reconstruct_regularized forward solve failed true residual check: "
                f"{diag['residual']} > {atol + rtol * diag['rhs_norm']}"
            )
        return x_out

    def _fwd(A_a: Any, W_a: Any, y_a: Any, er_a: Any) -> tuple[Any, Any]:
        x_mat, x_out, H_mat, lam_max, u_max, eps, diag = _normal_equations_solve(
            A_a, W_a, y_a, er_a,
            rtol=rtol, atol=atol, maxiter=maxiter,
            solver=solver, cholesky_max_modes=cholesky_max_modes,
        )
        if not _backend_is_jax() and not bool(diag["fwd_valid"]):
            raise RuntimeError(
                f"reconstruct_regularized forward solve failed true residual check: "
                f"{diag['residual']} > {atol + rtol * diag['rhs_norm']}"
            )
        return x_out, (A_a, W_a, y_a, er_a, x_mat, H_mat, lam_max, u_max, eps)

    def _bwd(res: Any, g_x_bilin: Any) -> tuple[Any, Any, Any, Any]:
        A_a, W_a, y_a, er_a, x_mat, H_mat, lam_max, u_max, eps = res
        work_dtype = np.complex128 if np.issubdtype(
            np.dtype(np.result_type(A_a.dtype, W_a.dtype, y_a.dtype, np.float64)),
            np.complexfloating,
        ) else np.float64

        A_w = A_a.astype(work_dtype)
        W_w = W_a.astype(work_dtype) if np.issubdtype(np.dtype(W_a.dtype), np.complexfloating) else W_a.astype(np.float64)
        y_w = y_a.astype(work_dtype)
        y_1d = y_w.ndim == 1
        y_mat = y_w[:, None] if y_1d else y_w
        n_modes = int(A_w.shape[1])

        # Convert incoming real-bilinear cotangent to Hermitian cotangent g_x = conj(g_x_bilin).
        g_x = xp.conj(g_x_bilin.astype(work_dtype))
        g_x_mat = g_x[:, None] if y_1d else g_x

        if H_mat is not None:
            lam_mat = _solve_cholesky_f64(H_mat, g_x_mat)
            adj_res = xp.linalg.norm(xp.matmul(H_mat, lam_mat) - g_x_mat)
            adj_rhs_norm = xp.linalg.norm(g_x_mat)
            adj_ok = adj_res <= (eff_adj_atol + eff_adj_rtol * adj_rhs_norm)
        else:
            AH = xp.conj(xp.transpose(A_w))
            iter_cap = int(eff_adj_maxiter) if eff_adj_maxiter is not None else max(200, 4 * n_modes)

            def _H_mv(vec: Any) -> Any:
                return xp.matmul(AH, _apply_W(W_w, xp.matmul(A_w, vec))) + eps * vec

            cols = []
            adj_ok = True
            adj_res = 0.0
            adj_rhs_norm = xp.linalg.norm(g_x_mat)
            for c_idx in range(g_x_mat.shape[1]):
                l_c, res_c, _, ok_c = _cg_solve_c128(_H_mv, g_x_mat[:, c_idx], eff_adj_rtol, eff_adj_atol, iter_cap)
                cols.append(l_c)
                if _backend_is_jax():
                    adj_res = xp.maximum(adj_res, res_c)
                    adj_ok = adj_ok & ok_c
                else:
                    adj_res = max(float(adj_res), float(res_c))
                    adj_ok = bool(adj_ok and ok_c)
            lam_mat = xp.stack(cols, axis=1)

        if not _backend_is_jax() and not bool(adj_ok):
            raise RuntimeError(
                f"reconstruct_regularized adjoint solve failed true residual check: "
                f"{adj_res} > {eff_adj_atol + eff_adj_rtol * adj_rhs_norm}"
            )

        # Residual r = y - A x, and intermediate vectors p = A lam, Wr = W r, Wp = W A lam.
        r_mat = y_mat - xp.matmul(A_w, x_mat)
        Wr = _apply_W(W_w, r_mat)
        p_mat = xp.matmul(A_w, lam_mat)
        Wp = _apply_W(W_w, p_mat)

        # Hermitian cotangents:
        # g_y = W A lam
        g_y_h = Wp[:, 0] if y_1d else Wp
        # g_A = (W r) lam^H - (W A lam) x^H (+ moving-eps term below)
        g_A_h = xp.matmul(Wr, xp.conj(xp.transpose(lam_mat))) - xp.matmul(Wp, xp.conj(xp.transpose(x_mat)))
        # g_W = diag: Re(sum_k conj(p) * r), full: r p^H (+ moving-eps term below)
        if W_w.ndim == 1:
            g_W_h = xp.sum(xp.conj(p_mat) * r_mat, axis=1)
        else:
            g_W_h = xp.matmul(p_mat, xp.conj(xp.transpose(r_mat)))

        # Scalar coefficient on d(eps): alpha = -Re tr(lam^H x)
        alpha = -xp.real(xp.sum(xp.conj(lam_mat) * x_mat))
        if freeze_eps:
            g_er = 0.0 * alpha
        else:
            g_er = alpha * lam_max
            # d(lambda_max) = 2 Re((W A u)^H dA u) + Re((A u)^H dW (A u))
            v_u = xp.matmul(A_w, u_max)
            wv_u = _apply_W(W_w, v_u)
            scale_e = 2.0 * alpha * er_a
            g_A_h = g_A_h + scale_e * (wv_u[:, None] * xp.conj(u_max)[None, :])
            if W_w.ndim == 1:
                g_W_h = g_W_h + (alpha * er_a) * (xp.conj(v_u) * v_u)
            else:
                g_W_h = g_W_h + (alpha * er_a) * (v_u[:, None] * xp.conj(v_u)[None, :])

        # Convert Hermitian cotangents to real-bilinear cotangents via conj(...).
        g_A_b = _cast_back(xp.conj(g_A_h), A_a)
        g_W_b = _cast_back(xp.conj(g_W_h), W_a)
        g_y_b = _cast_back(xp.conj(g_y_h), y_a)
        g_er_b = _cast_back(g_er, er_a)
        return (g_A_b, g_W_b, g_y_b, g_er_b)

    return custom_vjp(_primal, _fwd, _bwd)(A, W_arr, y, eps_rel)


def reconstruct_regularized_with_diag(
    A: Any,
    y: Any,
    W: Any | None = None,
    eps_rel: Any = 1e-4,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    maxiter: int | None = None,
    solver: str = "auto",
    cholesky_max_modes: int = 1000,
) -> tuple[Any, dict[str, Any]]:
    """Run regularized weighted normal equations and return ``(x, diag)`` without raising on non-convergence."""
    W_arr = xp.ones((int(A.shape[0]),), dtype=xp.float64) if W is None else W
    _, x_out, _, _, _, _, diag = _normal_equations_solve(
        A, W_arr, y, eps_rel,
        rtol=rtol, atol=atol, maxiter=maxiter,
        solver=solver, cholesky_max_modes=cholesky_max_modes,
    )
    diag["grad_valid"] = bool(diag["fwd_valid"]) and (not bool(diag["eig_tie"]))
    return x_out, diag
