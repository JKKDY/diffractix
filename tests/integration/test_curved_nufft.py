"""Slice 4A tests: 2D/3D NUFFT & tilted plane (C4), Jacobi-Anger, LPIA, B_{g,n} & A_{g,eps}^+ (C6)."""

from __future__ import annotations

from typing import Any

import numpy as np

from diffractix.backend import current_backend, grad, xp
from diffractix.kernels.curved import (
    adj_curved_surface,
    adj_jacobi_anger,
    eval_curved_surface,
    eval_jacobi_anger,
    jacobi_anger_order,
    lpia_weighted_reflect,
    lpia_weighted_refract,
)
from diffractix.kernels.nufft import (
    _stencil_start,
    adjoint_tilted_plane,
    nufft2d_type1,
    nufft2d_type2,
    nufft3d_type3,
    nufft3d_type3_adjoint,
    propagate_tilted_plane,
)
from diffractix.kernels.observables import Z_VAC
from diffractix.kernels.planar import fft2_scaled, ifft2_scaled, propagate_asm, spatial_freq_grid
from diffractix.kernels.reconstruct import (
    reconstruct_paired_trace_scalar,
    reconstruct_paired_trace_vector,
    reconstruct_regularized,
    reconstruct_regularized_with_diag,
)
from diffractix.units import um


def _rot_y(theta: Any):
    c = xp.cos(theta)
    s = xp.sin(theta)
    z = 0.0 * c
    o = 1.0 + 0.0 * c
    return xp.stack(
        [
            xp.stack([c, z, s]),
            xp.stack([z, o, z]),
            xp.stack([-s, z, c]),
        ],
        axis=0,
    )


def _rot_xy(tx, ty):
    cx, sx = xp.cos(tx), xp.sin(tx)
    cy, sy = xp.cos(ty), xp.sin(ty)
    z, o = 0.0 * cx, 1.0 + 0.0 * cx
    rx = xp.stack([xp.stack([o, z, z]), xp.stack([z, cx, -sx]), xp.stack([z, sx, cx])], axis=0)
    ry = xp.stack([xp.stack([cy, z, sy]), xp.stack([z, o, z]), xp.stack([-sy, z, cy])], axis=0)
    return xp.matmul(ry, rx)


def _exact_nufft2d_type1(x, y, c, nx, ny, isign=1):
    mx = np.arange(nx, dtype=np.float64) - nx // 2
    my = np.arange(ny, dtype=np.float64) - ny // 2
    mx_g, my_g = np.meshgrid(mx, my, indexing="xy")
    sgn = 1.0 if isign >= 0 else -1.0
    phase = sgn * (mx_g.reshape(-1, 1) * x[None, :] + my_g.reshape(-1, 1) * y[None, :])
    mat = np.exp(1j * phase)
    out = np.einsum("ms,...s->...m", mat, c)
    return out.reshape(c.shape[:-1] + (ny, nx))


# ---------------------------------------------------------------------------
# C4: Spreading index rule, 2D Type-1/2 NUFFT, 3D Type-3, tilted plane + AD
# ---------------------------------------------------------------------------


def test_c4_spreading_index_rule_even_and_odd():
    # §3.2 rule: ceil(t) - w//2 for even w, round(t) - w//2 for odd w.
    pts = xp.asarray(np.array([10.0, 10.3, 10.5, 10.7, 9.9999999999999], dtype=np.float64))
    for w in (4, 14):
        got = np.asarray(_stencil_start(pts, w))
        expected = np.ceil(np.asarray(pts)) - (w // 2)
        np.testing.assert_array_equal(got, expected)
    for w in (5, 13):
        got = np.asarray(_stencil_start(pts, w))
        expected = np.round(np.asarray(pts)) - (w // 2)
        np.testing.assert_array_equal(got, expected)


def test_c4_nufft2d_accuracy_adjoint_and_coord_ad():
    rng = np.random.default_rng(101)
    m_pts = 45
    nx, ny = 12, 10
    x_np = rng.uniform(-np.pi, np.pi, size=m_pts)
    y_np = rng.uniform(-np.pi, np.pi, size=m_pts)
    c_np = rng.normal(size=(2, 2, m_pts)) + 1j * rng.normal(size=(2, 2, m_pts))
    f_np = rng.normal(size=(2, 2, ny, nx)) + 1j * rng.normal(size=(2, 2, ny, nx))

    x, y, c, f = xp.asarray(x_np), xp.asarray(y_np), xp.asarray(c_np), xp.asarray(f_np)

    # Type-1 accuracy vs exact DFT (default even width and explicit odd width).
    for width in (None, 15):
        out = np.asarray(nufft2d_type1(x, y, c, nx, ny, isign=1, tol=1e-12, width=width))
        ref = _exact_nufft2d_type1(x_np, y_np, c_np, nx, ny, isign=1)
        rel_err = np.linalg.norm(out - ref) / np.linalg.norm(ref)
        assert rel_err < 1e-11

    # Exact discrete adjoint duality <T1(c), f> == <c, T2(f)> to < 1e-12 (even & odd dims/widths).
    for nx_t, ny_t, width in ((12, 10, 14), (11, 9, 13)):
        f_t = xp.asarray(rng.normal(size=(2, 2, ny_t, nx_t)) + 1j * rng.normal(size=(2, 2, ny_t, nx_t)))
        t1 = np.asarray(nufft2d_type1(x, y, c, nx_t, ny_t, isign=1, width=width))
        t2 = np.asarray(nufft2d_type2(x, y, f_t, isign=-1, width=width))
        lhs = np.vdot(t1, np.asarray(f_t))
        rhs = np.vdot(c_np, t2)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)

    # Coordinate AD vs finite differences for both Type-1 and Type-2.
    def loss_t1(xv):
        out = nufft2d_type1(xv, y, c, nx, ny, isign=1, tol=1e-13)
        return xp.sum(xp.real(xp.conj(f) * out))

    g_x1 = np.asarray(grad(loss_t1)(x))
    eps = 1e-7
    fd_x1 = np.zeros(m_pts)
    for idx in (0, 7, 23, 44):
        e = np.zeros(m_pts)
        e[idx] = eps
        fd_x1[idx] = (float(loss_t1(x + xp.asarray(e))) - float(loss_t1(x - xp.asarray(e)))) / (2.0 * eps)
        np.testing.assert_allclose(g_x1[idx], fd_x1[idx], rtol=1e-6, atol=1e-6)

    def loss_t2(yv):
        out = nufft2d_type2(x, yv, f, isign=-1, tol=1e-13)
        return xp.sum(xp.real(xp.conj(c) * out))

    g_y2 = np.asarray(grad(loss_t2)(y))
    for idx in (1, 14, 31):
        e = np.zeros(m_pts)
        e[idx] = eps
        fd_val = (float(loss_t2(y + xp.asarray(e))) - float(loss_t2(y - xp.asarray(e)))) / (2.0 * eps)
        np.testing.assert_allclose(g_y2[idx], fd_val, rtol=1e-6, atol=1e-6)


def test_c4_tilted_plane_pi_g_L_adjoint_and_tilt_ad():
    wl = 1.0 * um
    k = 2.0 * np.pi / wl
    nx, ny = 16, 16
    dx = dy = 0.45 * wl
    kx, ky = spatial_freq_grid(nx, ny, dx, dy)
    Lx, Ly = nx * dx, ny * dy
    x0, y0 = -0.5 * Lx, -0.5 * Ly
    x_grid = x0 + np.arange(nx) * dx
    y_grid = y0 + np.arange(ny) * dy
    X, Y = np.meshgrid(x_grid, y_grid, indexing="xy")

    # Polarized P=2 Gaussian beam with nonzero tilt carrier -> strong Ez.
    w0 = 1.8 * wl
    env = np.exp(-(X * X + Y * Y) / (w0 * w0))
    psi = np.stack(
        [
            np.stack([env, (0.35 + 0.5j) * env], axis=0),
        ],
        axis=0,
    )
    psi_k = fft2_scaled(xp.asarray(psi), dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    # Band-limit cleanly inside propagating cone (nu_max = 0.65 * k).
    nu_max = 0.65 * k
    mask_np = (np.asarray(kx) ** 2 + np.asarray(ky) ** 2) <= nu_max ** 2
    psi_k = xp.where(mask_np, psi_k, 0.0)

    # 1. Aligned plane R = I, r0 = [0, 0, d] matches propagate_asm + ifft2_scaled.
    d = 1.4 * wl
    r0_aligned = xp.asarray(np.array([0.0, 0.0, d]))
    R_id = xp.asarray(np.eye(3))
    out_nu, car_nu = propagate_tilted_plane(
        psi_k, kx, ky, k, r0_aligned, R_id, xp.asarray(x_grid), xp.asarray(y_grid), dx, dy
    )
    asm_k, car_asm = propagate_asm(psi_k, kx, ky, k, d, nu_max=nu_max)
    out_asm = ifft2_scaled(asm_k, dx, dy, kx=kx, ky=ky, x0=x0, y0=y0)
    np.testing.assert_allclose(float(car_nu), float(car_asm), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(out_nu), np.asarray(out_asm), rtol=1e-10, atol=1e-10)

    # 2. Tilted plane R != I, nonzero r0: matches exact direct 3D Fourier sum with Pi_g L.
    theta0 = 0.22
    ty0 = -0.11
    R_tilt = _rot_xy(xp.asarray(theta0), xp.asarray(ty0))
    r0 = xp.asarray(np.array([0.2 * wl, -0.15 * wl, 1.8 * wl]))
    out_tilt, car_tilt = propagate_tilted_plane(
        psi_k, kx, ky, k, r0, R_tilt, xp.asarray(x_grid), xp.asarray(y_grid), dx, dy, tol=1e-12
    )
    # Direct reference
    kx_np, ky_np = np.asarray(kx), np.asarray(ky)
    rad = k * k - (kx_np ** 2 + ky_np ** 2)
    mask = rad > 0.0
    kz_np = np.where(mask, np.sqrt(np.where(mask, rad, 1.0)), 1.0)
    spec_np = np.asarray(psi_k)
    ex_k = np.where(mask, spec_np[:, 0], 0.0)
    ey_k = np.where(mask, spec_np[:, 1], 0.0)
    ez_k = np.where(mask, -(kx_np * ex_k + ky_np * ey_k) / kz_np, 0.0)
    R_np = np.asarray(R_tilt)
    r0_np = np.asarray(r0)
    ex_p = R_np[0, 0] * ex_k + R_np[1, 0] * ey_k + R_np[2, 0] * ez_k
    ey_p = R_np[0, 1] * ex_k + R_np[1, 1] * ey_k + R_np[2, 1] * ez_k
    dk_scale = 1.0 / (Lx * Ly)
    ref_full = np.zeros_like(np.asarray(out_tilt))
    for iy_o in (2, 7, 13):
        for ix_o in (3, 8, 12):
            g_pt = r0_np + R_np @ np.array([x_grid[ix_o], y_grid[iy_o], 0.0])
            ph = np.exp(1j * (kx_np * g_pt[0] + ky_np * g_pt[1] + kz_np * g_pt[2] - float(car_tilt)))
            ref_full[:, 0, iy_o, ix_o] = dk_scale * np.sum(ex_p * ph * mask, axis=(-2, -1))
            ref_full[:, 1, iy_o, ix_o] = dk_scale * np.sum(ey_p * ph * mask, axis=(-2, -1))
            np.testing.assert_allclose(
                np.asarray(out_tilt)[:, :, iy_o, ix_o],
                ref_full[:, :, iy_o, ix_o],
                rtol=1e-10,
                atol=1e-10,
            )

    # 3. Exact discrete adjoint dot-test <T(psi_k), v> == <psi_k, T^H(v)> to < 1e-12.
    rng = np.random.default_rng(7)
    v = xp.asarray(rng.normal(size=out_tilt.shape) + 1j * rng.normal(size=out_tilt.shape))
    adj_k, _ = adjoint_tilted_plane(
        v, kx, ky, k, r0, R_tilt, xp.asarray(x_grid), xp.asarray(y_grid), dx, dy
    )
    lhs = np.vdot(np.asarray(out_tilt), np.asarray(v))
    rhs = np.vdot(np.asarray(psi_k), np.asarray(adj_k))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # Scalar adjoint dot-test as well.
    psi_k_s = psi_k[:, 0]
    v_s = v[:, 0]
    out_s, _ = propagate_tilted_plane(
        psi_k_s, kx, ky, k, r0, R_tilt, xp.asarray(x_grid), xp.asarray(y_grid), dx, dy
    )
    adj_s, _ = adjoint_tilted_plane(
        v_s, kx, ky, k, r0, R_tilt, xp.asarray(x_grid), xp.asarray(y_grid), dx, dy
    )
    np.testing.assert_allclose(
        np.vdot(np.asarray(out_s), np.asarray(v_s)),
        np.vdot(np.asarray(psi_k_s), np.asarray(adj_s)),
        rtol=1e-12,
        atol=1e-12,
    )

    # 4. Tilt-angle AD vs central finite differences (tests Pi_g L + NUFFT coord VJP!).
    def tilt_loss(angle):
        R_a = _rot_y(angle)
        field_a, _ = propagate_tilted_plane(
            psi_k, kx, ky, k, r0, R_a, xp.asarray(x_grid), xp.asarray(y_grid), dx, dy, tol=1e-13
        )
        return xp.sum(xp.real(xp.conj(v) * field_a))

    g_theta = float(grad(tilt_loss)(0.20))
    eps = 1e-6
    fd_theta = (float(tilt_loss(0.20 + eps)) - float(tilt_loss(0.20 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_theta, fd_theta, rtol=1e-6, atol=1e-6)


def test_c4_nufft3d_type3_accuracy_adjoint_and_ad():
    rng = np.random.default_rng(19)
    m_src, m_tgt = 24, 20
    x = rng.uniform(-1.5, 1.5, size=m_src)
    y = rng.uniform(-1.5, 1.5, size=m_src)
    z = rng.uniform(-0.8, 0.8, size=m_src)
    s = rng.uniform(-1.8, 1.8, size=m_tgt)
    t = rng.uniform(-1.4, 1.4, size=m_tgt)
    u = rng.uniform(-1.2, 1.2, size=m_tgt)
    c = rng.normal(size=(2, m_src)) + 1j * rng.normal(size=(2, m_src))
    v = rng.normal(size=(2, m_tgt)) + 1j * rng.normal(size=(2, m_tgt))

    xa, ya, za = xp.asarray(x), xp.asarray(y), xp.asarray(z)
    sa, ta, ua = xp.asarray(s), xp.asarray(t), xp.asarray(u)
    ca, va = xp.asarray(c), xp.asarray(v)

    got = np.asarray(nufft3d_type3(xa, ya, za, ca, sa, ta, ua, isign=1, tol=1e-12))
    phase = s[:, None] * x[None, :] + t[:, None] * y[None, :] + u[:, None] * z[None, :]
    ref = c @ np.exp(1j * phase).T
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-10

    adj = np.asarray(nufft3d_type3_adjoint(xa, ya, za, va, sa, ta, ua, isign=1, tol=1e-12))
    np.testing.assert_allclose(np.vdot(got, v), np.vdot(c, adj), rtol=1e-12, atol=1e-12)

    # Pass a frozen plan when differentiating z coordinates (matches JAX DTO contract).
    plan_t3 = None
    def loss_z(z_in):
        out = nufft3d_type3(xa, ya, z_in, ca, sa, ta, ua, isign=1, tol=1e-12, plan=plan_t3)
        return xp.sum(xp.real(xp.conj(va) * out))

    from diffractix.kernels.nufft import plan_nufft3d_type3
    plan_t3 = plan_nufft3d_type3(xa, ya, za, sa, ta, ua, tol=1e-12)

    g_z = np.asarray(grad(loss_z)(za))
    eps = 1e-7
    for idx in (0, 5, 19):
        e = np.zeros(m_src)
        e[idx] = eps
        fd = (float(loss_z(za + xp.asarray(e))) - float(loss_z(za - xp.asarray(e)))) / (2.0 * eps)
        np.testing.assert_allclose(g_z[idx], fd, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# C6: Jacobi-Anger, dispatch, paired-trace B_{g,n}, LPIA, regularized A_{g,eps}^+
# ---------------------------------------------------------------------------


def test_c6_jacobi_anger_accuracy_adjoint_ad_and_dispatch():
    wl = 1.0 * um
    k = 2.0 * np.pi / wl
    nx, ny = 16, 16
    dx = dy = 0.55 * wl
    kx, ky = spatial_freq_grid(nx, ny, dx, dy)
    Lx, Ly = nx * dx, ny * dy
    x0, y0 = -0.5 * Lx, -0.5 * Ly
    x = x0 + np.arange(nx) * dx
    y = y0 + np.arange(ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")

    # Moderate-sag smooth lens (b ~ 5-15) for fast accurate test.
    rng = np.random.default_rng(55)
    nu_max = 0.72 * k
    mask_np = (np.asarray(kx) ** 2 + np.asarray(ky) ** 2) <= nu_max ** 2
    psi_k_np = np.where(mask_np, rng.normal(size=(2, ny, nx)) + 1j * rng.normal(size=(2, ny, nx)), 0.0)
    psi_k = xp.asarray(psi_k_np)

    sag_amp = 1.2 * wl
    h_np = sag_amp * np.cos(2.0 * np.pi * X / Lx) + 0.5 * sag_amp * np.sin(2.0 * np.pi * Y / Ly)
    h = xp.asarray(h_np)

    # Frozen DTO envelope & order.
    kx_np, ky_np = np.asarray(kx), np.asarray(ky)
    kz_np = np.where(mask_np, np.sqrt(np.where(mask_np, k * k - kx_np ** 2 - ky_np ** 2, 1.0)), 1.0)
    kzc = 0.5 * (float(np.min(kz_np[mask_np])) + float(np.max(kz_np[mask_np])))
    dk = 0.5 * (float(np.max(kz_np[mask_np])) - float(np.min(kz_np[mask_np])))
    hc = 0.5 * (float(np.min(h_np)) + float(np.max(h_np)))
    dh = 0.5 * (float(np.max(h_np)) - float(np.min(h_np)))
    ord_fixed = jacobi_anger_order(dk * dh, tol=1e-12)

    out_ja, car_ja = eval_jacobi_anger(
        psi_k, kx, ky, k, h, dx, dy,
        x0=x0, y0=y0, h_c=hc, delta_h=dh, kz_c=kzc, delta_k=dk, order=ord_fixed,
    )
    # Direct oscillatory sum reference
    phase = (
        kx_np.reshape(1, -1) * X.reshape(-1, 1)
        + ky_np.reshape(1, -1) * Y.reshape(-1, 1)
        + kz_np.reshape(1, -1) * h_np.reshape(-1, 1)
        - float(car_ja)
    )
    ref_flat = (psi_k_np * mask_np).reshape(2, -1) @ np.exp(1j * phase).T / (Lx * Ly)
    ref = ref_flat.reshape(2, ny, nx)
    rel_err = np.linalg.norm(np.asarray(out_ja) - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-11

    # Exact discrete Hermitian adjoint dot-test <A x, y> == <x, A^H y> to < 1e-12.
    y_rand = xp.asarray(rng.normal(size=out_ja.shape) + 1j * rng.normal(size=out_ja.shape))
    adj = adj_jacobi_anger(
        y_rand, kx, ky, k, h, dx, dy,
        x0=x0, y0=y0, h_c=hc, delta_h=dh, kz_c=kzc, delta_k=dk, order=ord_fixed,
    )
    np.testing.assert_allclose(
        np.vdot(np.asarray(out_ja), np.asarray(y_rand)),
        np.vdot(psi_k_np, np.asarray(adj)),
        rtol=1e-12,
        atol=1e-12,
    )

    # Surface-height AD with frozen envelope & order (DTO rule).
    dh_env = 1.2 * dh
    ord_env = jacobi_anger_order(dk * dh_env, tol=1e-12)

    def h_loss(scale_s):
        h_s = scale_s * h
        ev, _ = eval_jacobi_anger(
            psi_k, kx, ky, k, h_s, dx, dy,
            x0=x0, y0=y0, h_c=hc, delta_h=dh_env, kz_c=kzc, delta_k=dk, order=ord_env,
        )
        return xp.sum(xp.real(xp.conj(y_rand) * ev))

    g_s = float(grad(h_loss)(1.0))
    eps = 1e-6
    fd_s = (float(h_loss(1.0 + eps)) - float(h_loss(1.0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_s, fd_s, rtol=1e-6, atol=1e-6)

    # Dispatch rules: aligned low-b -> JA; tilted R != I -> 3D Type-3 NUFFT; high-b -> 3D Type-3 NUFFT.
    _, _, info_ja = eval_curved_surface(psi_k, kx, ky, k, xp.asarray(x), xp.asarray(y), h, dx=dx, dy=dy, x0=x0, y0=y0)
    assert info_ja["method"] == "jacobi_anger"

    R_tilt = _rot_y(xp.asarray(0.18))
    out_t, _, info_t = eval_curved_surface(
        psi_k, kx, ky, k, xp.asarray(x), xp.asarray(y), h, R=R_tilt, dx=dx, dy=dy, x0=x0, y0=y0
    )
    assert info_t["method"] == "nufft3d_type3"
    adj_t = adj_curved_surface(
        y_rand, kx, ky, k, xp.asarray(x), xp.asarray(y), h, R=R_tilt, dx=dx, dy=dy, x0=x0, y0=y0
    )
    np.testing.assert_allclose(
        np.vdot(np.asarray(out_t), np.asarray(y_rand)),
        np.vdot(psi_k_np, np.asarray(adj_t)),
        rtol=1e-12,
        atol=1e-12,
    )

    h_deep = xp.asarray(35.0 * wl * np.cos(2.0 * np.pi * X / Lx))
    _, _, info_deep = eval_curved_surface(
        psi_k, kx, ky, k, xp.asarray(x), xp.asarray(y), h_deep, dx=dx, dy=dy, x0=x0, y0=y0, n_reuse=1, max_nufft_grid=100_000
    )
    assert info_deep["method"] == "nufft3d_type3"
    assert info_deep["b"] >= 80.0


def test_c6_paired_trace_exact_recovery_and_surface_height_ad():
    wl = 1.0 * um
    k_vac = 2.0 * np.pi / wl
    n_med = 1.4
    k = n_med * k_vac
    nx, ny = 24, 24
    dx = dy = 0.60 * wl / n_med  # Nyquist resolves k_x, k_y modes
    Lx, Ly = nx * dx, ny * dy
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")
    kx, ky = spatial_freq_grid(nx, ny, dx, dy)
    kx_np, ky_np = np.asarray(kx), np.asarray(ky)
    w_pq = dx * dy

    # Exact discrete periodic plane-wave superposition with 3 active propagating modes.
    modes = [(0, 0, 1.0 + 0.2j, -0.4 + 0.7j), (1, 0, 0.5 - 0.3j, 0.6 + 0.1j), (0, -1, -0.2 + 0.8j, 0.3 - 0.5j)]
    true_spec_s = np.zeros((ny, nx), dtype=np.complex128)
    true_spec_v = np.zeros((2, ny, nx), dtype=np.complex128)
    for ix_m, iy_m, ax, ay in modes:
        true_spec_s[iy_m % ny, ix_m % nx] = (Lx * Ly) * ax
        true_spec_v[0, iy_m % ny, ix_m % nx] = (Lx * Ly) * ax
        true_spec_v[1, iy_m % ny, ix_m % nx] = (Lx * Ly) * ay

    # Periodic curved surface z = h(x, y) with analytic derivatives hx, hy.
    def _surf(amp):
        ang_x = 2.0 * np.pi * X / Lx
        ang_y = 2.0 * np.pi * Y / Ly
        h_s = amp * (xp.cos(xp.asarray(ang_x)) + 0.5 * xp.sin(xp.asarray(ang_y)))
        hx_s = amp * (-(2.0 * np.pi / Lx) * xp.sin(xp.asarray(ang_x)))
        hy_s = amp * (0.5 * (2.0 * np.pi / Ly) * xp.cos(xp.asarray(ang_y)))
        return h_s, hx_s, hy_s

    def _eval_exact_traces(amp_val):
        h_s = amp_val * (np.cos(2.0 * np.pi * X / Lx) + 0.5 * np.sin(2.0 * np.pi * Y / Ly))
        hx_s = amp_val * (-(2.0 * np.pi / Lx) * np.sin(2.0 * np.pi * X / Lx))
        hy_s = amp_val * (0.5 * (2.0 * np.pi / Ly) * np.cos(2.0 * np.pi * Y / Ly))
        jg = np.sqrt(1.0 + hx_s ** 2 + hy_s ** 2)
        n_vec = np.stack([-hx_s / jg, -hy_s / jg, 1.0 / jg], axis=0)

        U = np.zeros((ny, nx), dtype=np.complex128)
        DN = np.zeros((ny, nx), dtype=np.complex128)
        E = np.zeros((3, ny, nx), dtype=np.complex128)
        H = np.zeros((3, ny, nx), dtype=np.complex128)
        inv_mu_w = 1.0 / (k_vac * Z_VAC)
        for ix_m, iy_m, ax, ay in modes:
            km_x = kx_np[iy_m % ny, ix_m % nx]
            km_y = ky_np[iy_m % ny, ix_m % nx]
            km_z = np.sqrt(k * k - km_x * km_x - km_y * km_y)
            ph = np.exp(1j * (km_x * X + km_y * Y + km_z * h_s))
            k_dot_n = km_x * n_vec[0] + km_y * n_vec[1] + km_z * n_vec[2]
            U += ax * ph
            DN += 1j * k_dot_n * ax * ph

            ez = -(km_x * ax + km_y * ay) / km_z
            e_m = np.array([ax, ay, ez])
            h_m = np.cross(np.array([km_x, km_y, km_z]), e_m) * inv_mu_w
            E += e_m[:, None, None] * ph[None, :, :]
            H += h_m[:, None, None] * ph[None, :, :]
        return U, DN, E, H

    amp0 = 0.25 * wl
    U_np, DN_np, E_np, H_np = _eval_exact_traces(amp0)
    h0, hx0, hy0 = _surf(xp.asarray(amp0))

    # Scalar B_{g,n} recovers exact spectrum with zero linear solves (direct and JA).
    for method in ("direct", "jacobi_anger"):
        rec_s = np.asarray(
            reconstruct_paired_trace_scalar(
                xp.asarray(U_np), xp.asarray(DN_np), kx, ky, k, xp.asarray(x), xp.asarray(y),
                h0, w_pq, hx=hx0, hy=hy0, dx=dx, dy=dy, method=method,
            )
        )
        np.testing.assert_allclose(rec_s, true_spec_s, rtol=1e-9, atol=1e-9 * Lx * Ly)

    # Vector B_{g,n} recovers exact polarized spectrum (direct and JA).
    for method in ("direct", "jacobi_anger"):
        rec_v = np.asarray(
            reconstruct_paired_trace_vector(
                xp.asarray(E_np), xp.asarray(H_np), kx, ky, k, k_vac, xp.asarray(x), xp.asarray(y),
                h0, w_pq, hx=hx0, hy=hy0, dx=dx, dy=dy, method=method,
            )
        )
        np.testing.assert_allclose(rec_v, true_spec_v, rtol=1e-9, atol=1e-9 * Lx * Ly)

    # Surface-height AD vs finite differences (holding trace arrays fixed, differentiating h, hx, hy, J_g).
    rng = np.random.default_rng(33)
    w_k = xp.asarray(rng.normal(size=(ny, nx)) + 1j * rng.normal(size=(ny, nx)))
    U_xp, DN_xp = xp.asarray(U_np), xp.asarray(DN_np)
    E_xp, H_xp = xp.asarray(E_np), xp.asarray(H_np)
    w_kv = xp.asarray(rng.normal(size=(2, ny, nx)) + 1j * rng.normal(size=(2, ny, nx)))

    def scalar_h_loss(amp):
        hs, hxs, hys = _surf(amp)
        ak = reconstruct_paired_trace_scalar(
            U_xp, DN_xp, kx, ky, k, xp.asarray(x), xp.asarray(y),
            hs, w_pq, hx=hxs, hy=hys, dx=dx, dy=dy, method="direct",
        )
        return xp.sum(xp.real(xp.conj(w_k) * ak))

    def vector_h_loss(amp):
        hs, hxs, hys = _surf(amp)
        vk = reconstruct_paired_trace_vector(
            E_xp, H_xp, kx, ky, k, k_vac, xp.asarray(x), xp.asarray(y),
            hs, w_pq, hx=hxs, hy=hys, dx=dx, dy=dy, method="direct",
        )
        return xp.sum(xp.real(xp.conj(w_kv) * vk))

    eps = 1e-7 * wl
    gs = float(grad(scalar_h_loss)(amp0))
    fds = (float(scalar_h_loss(amp0 + eps)) - float(scalar_h_loss(amp0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(gs, fds, rtol=1e-6, atol=1e-6)

    gv = float(grad(vector_h_loss)(amp0))
    fdv = (float(vector_h_loss(amp0 + eps)) - float(vector_h_loss(amp0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(gv, fdv, rtol=1e-6, atol=1e-6)


def test_c6_lpia_curved_refract_reflect_and_validity_metrics():
    wl = 1.0 * um
    k_vac = 2.0 * np.pi / wl
    n_in, n_out = 1.0, 1.5
    nx, ny = 8, 8
    dx = dy = 0.8 * wl
    Lx, Ly = nx * dx, ny * dy
    x = -0.5 * Lx + (np.arange(nx) + 0.5) * dx
    y = -0.5 * Ly + (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")
    kx, ky = spatial_freq_grid(nx, ny, dx, dy)

    # Normal-incidence plane wave on flat interface: exact analytical Fresnel E_t, H_t, E_r, H_r.
    psi_k_flat = np.zeros((1, 2, ny, nx), dtype=np.complex128)
    psi_k_flat[0, 0, 0, 0] = Lx * Ly  # unit Ex plane wave
    h_flat = xp.zeros((ny, nx))
    hx_z = xp.zeros((ny, nx))
    E_t, H_t, _, diag_t = lpia_weighted_refract(
        xp.asarray(psi_k_flat), kx, ky, n_in, n_out, wl, xp.asarray(x), xp.asarray(y), h_flat,
        hx=hx_z, hy=hx_z, hxx=hx_z, hxy=hx_z, hyy=hx_z, dx=dx, dy=dy,
    )
    E_r, H_r, _, diag_r = lpia_weighted_reflect(
        xp.asarray(psi_k_flat), kx, ky, n_in, n_out, wl, xp.asarray(x), xp.asarray(y), h_flat,
        hx=hx_z, hy=hx_z, hxx=hx_z, hxy=hx_z, hyy=hx_z, dx=dx, dy=dy,
    )
    t_exp = 2.0 * n_in / (n_in + n_out)
    r_exp = (n_in - n_out) / (n_in + n_out)
    np.testing.assert_allclose(np.asarray(E_t)[0, 0], t_exp, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(H_t)[0, 1], (n_out / Z_VAC) * t_exp, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(E_r)[0, 0], r_exp, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(H_r)[0, 1], -(n_in / Z_VAC) * r_exp, rtol=1e-11, atol=1e-11)
    assert bool(diag_t["lpia_valid"])
    assert diag_t["cur_ranks"][0] <= 6  # low-rank CUR across (Ex, Ey, Ez, Hx, Hy, Hz) on flat interface!
    assert not bool(diag_t["cur_fallback"])
    np.testing.assert_allclose(float(diag_t["eta_kappa"]), 0.0, atol=1e-14)
    # Full propagating cone bound on dx=0.8*wl grid: max active (kx, ky) is (4,4)/(8*0.8)*k_vac.
    nu_max_sq_rel = 2.0 * (4.0 / (8.0 * 0.8)) ** 2
    expected_mu_g = np.sqrt(1.0 - nu_max_sq_rel)
    expected_mu_t = np.sqrt(n_out ** 2 - nu_max_sq_rel) / n_out
    np.testing.assert_allclose(float(diag_t["mu_g"]), expected_mu_g, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(diag_t["mu_t"]), expected_mu_t, rtol=1e-12, atol=1e-12)
    assert bool(diag_r["lpia_valid"])

    # Gentle curved sphere: eta_kappa = lambda / R_s < 0.15, valid LPIA!
    R_gentle = 40.0 * wl
    c_g = 1.0 / R_gentle
    h_g = 0.5 * c_g * (X * X + Y * Y)
    _, _, _, diag_g = lpia_weighted_refract(
        xp.asarray(psi_k_flat), kx, ky, n_in, n_out, wl, xp.asarray(x), xp.asarray(y), xp.asarray(h_g),
        hx=xp.asarray(c_g * X), hy=xp.asarray(c_g * Y),
        hxx=xp.full((ny, nx), c_g), hxy=xp.zeros((ny, nx)), hyy=xp.full((ny, nx), c_g),
        dx=dx, dy=dy,
    )
    assert bool(diag_g["lpia_valid"])
    np.testing.assert_allclose(float(diag_g["eta_kappa"]), wl / R_gentle, rtol=2e-2)

    # Steep curvature (R_s = 2 * wl -> eta_kappa ~ 0.5 > 0.15): flagged invalid!
    c_steep = 0.5 / wl
    h_st = 0.5 * c_steep * (X * X + Y * Y)
    _, _, _, diag_st = lpia_weighted_refract(
        xp.asarray(psi_k_flat), kx, ky, n_in, n_out, wl, xp.asarray(x), xp.asarray(y), xp.asarray(h_st),
        hx=xp.asarray(c_steep * X), hy=xp.asarray(c_steep * Y),
        hxx=xp.full((ny, nx), c_steep), hxy=xp.zeros((ny, nx)), hyy=xp.full((ny, nx), c_steep),
        dx=dx, dy=dy,
    )
    assert not bool(diag_st["lpia_valid"])
    assert float(diag_st["eta_kappa"]) > 0.15

    # TIR detection: n_in = 1.5 -> n_out = 1.0 with steep tilted wavevector!
    # Excite mode (1, 0) where sin(theta) = lambda / (n_in * Lx) -> choose large angle directly via k_in.
    dx_tir = 0.40 * wl
    kx_t, ky_t = spatial_freq_grid(nx, ny, dx_tir, dx_tir)
    psi_tir = np.zeros((1, ny, nx), dtype=np.complex128)
    psi_tir[0, 0, 2] = (nx * dx_tir) ** 2  # kx / (1.5 * k_vac) > 1 / 1.5 => TIR!
    # Check kx_t[0, 2] = 2 / (8 * 0.4) = 0.625 / wl -> 0.625 * 2*pi = 0.625 * k_vac < k_vac; pick idx 3 -> 0.9375,
    # actually n_out = 1.0, k_vac = 1/wl, so idx 3 with dx=0.32 gives kx = 3 / (8 * 0.32) = 1.17 > 1.0 (TIR)!
    dx_tir = 0.32 * wl
    kx_t, ky_t = spatial_freq_grid(nx, ny, dx_tir, dx_tir)
    psi_tir = np.zeros((1, ny, nx), dtype=np.complex128)
    psi_tir[0, 0, 3] = (nx * dx_tir) ** 2
    U_t, D_t, _, diag_tir = lpia_weighted_refract(
        xp.asarray(psi_tir), kx_t, ky_t, 1.5, 1.0, wl,
        xp.asarray(np.arange(nx) * dx_tir), xp.asarray(np.arange(ny) * dx_tir),
        xp.zeros((ny, nx)), hx=hx_z, hy=hx_z, hxx=hx_z, hxy=hx_z, hyy=hx_z,
        dx=dx_tir, dy=dx_tir,
    )
    assert bool(diag_tir["has_tir"])
    assert float(diag_tir["mu_t"]) == 0.0
    assert not bool(diag_tir["lpia_valid"])
    # Reflected scalar trace sign check: N_r = -N => D_r = +i K0 U_r.
    U_r, D_r, _, _ = lpia_weighted_reflect(
        xp.asarray(psi_k_flat[:, 0]), kx, ky, 1.0, 1.5, wl,
        xp.asarray(x), xp.asarray(y), h_flat,
        hx=hx_z, hy=hx_z, hxx=hx_z, hxy=hx_z, hyy=hx_z, dx=dx, dy=dy,
    )
    np.testing.assert_allclose(np.asarray(U_r)[0], r_exp, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(D_r)[0], 1j * k_vac * r_exp, rtol=1e-11, atol=1e-11)
    del U_t, D_t


def test_c6_regularized_inverse_four_term_vjp_moving_w_and_eps():
    rng = np.random.default_rng(2025)
    m_obs, n_modes = 10, 6
    A_np = rng.normal(size=(m_obs, n_modes)) + 1j * rng.normal(size=(m_obs, n_modes))
    W_diag_np = rng.uniform(0.4, 2.5, size=(m_obs,))
    y_np = rng.normal(size=(m_obs,)) + 1j * rng.normal(size=(m_obs,))
    g_np = rng.normal(size=(n_modes,)) + 1j * rng.normal(size=(n_modes,))
    eps_rel0 = 0.08  # large enough that residual (dA)^H W r and moving-eps terms are prominent!

    A_xp = xp.asarray(A_np)
    W_xp = xp.asarray(W_diag_np)
    y_xp = xp.asarray(y_np)
    g_xp = xp.asarray(g_np)

    # 1. Exact 1x1 analytic cancellation: x = y / (a * (1 + eps_rel)) is independent of w => dL/dw == 0!
    def loss_1x1(w_val):
        a1 = xp.asarray([[1.2 - 0.7j]])
        y1 = xp.asarray([0.8 + 0.3j])
        w1 = xp.reshape(w_val, (1,))
        x1 = reconstruct_regularized(a1, y1, w1, 0.15)
        return xp.real((0.6 - 0.9j) * x1[0])

    np.testing.assert_allclose(float(grad(loss_1x1)(xp.asarray(2.3))), 0.0, atol=1e-13)

    # 2. Moving A (real & imag), moving diagonal W, moving y, moving eps_rel (with moving lambda_max!).
    def loss_diag(A_a, W_a, y_a, er_a):
        x_hat = reconstruct_regularized(A_a, y_a, W_a, er_a, freeze_eps=False)
        return xp.sum(xp.real(xp.conj(g_xp) * x_hat))

    def loss_param(t):
        return loss_diag(A_xp + t * dA_f, W_xp + t * dW_f, y_xp + t * dy_f, eps_rel0 + 0.03 * t)

    dA_f = xp.asarray(rng.normal(size=(m_obs, n_modes)) + 1j * rng.normal(size=(m_obs, n_modes)))
    dW_f = xp.asarray(rng.normal(size=(m_obs,)))
    dy_f = xp.asarray(rng.normal(size=(m_obs,)) + 1j * rng.normal(size=(m_obs,)))

    eps = 1e-7
    g_param = float(grad(loss_param)(0.0))
    fd_param = (float(loss_param(eps)) - float(loss_param(-eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_param, fd_param, rtol=1e-6, atol=1e-6)

    # Check individual gradients w.r.t. W, eps_rel, and complex entries of A.
    g_W = np.asarray(grad(loss_diag, 1)(A_xp, W_xp, y_xp, eps_rel0))
    for i in (0, 4, 9):
        e = np.zeros(m_obs)
        e[i] = eps
        fd = (float(loss_diag(A_xp, W_xp + xp.asarray(e), y_xp, eps_rel0)) - float(loss_diag(A_xp, W_xp - xp.asarray(e), y_xp, eps_rel0))) / (2.0 * eps)
        np.testing.assert_allclose(g_W[i], fd, rtol=1e-6, atol=1e-6)

    g_er = float(grad(loss_diag, 3)(A_xp, W_xp, y_xp, eps_rel0))
    fd_er = (float(loss_diag(A_xp, W_xp, y_xp, eps_rel0 + eps)) - float(loss_diag(A_xp, W_xp, y_xp, eps_rel0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_er, fd_er, rtol=1e-6, atol=1e-6)

    # Full 2D Hermitian W matrix check (verifies p @ r^H index order and moving-eps!).
    B_np = rng.normal(size=(m_obs, m_obs)) + 1j * rng.normal(size=(m_obs, m_obs))
    W_full_np = 0.5 * (B_np @ B_np.conj().T) + 0.5 * np.eye(m_obs)
    dB_np = rng.normal(size=(m_obs, m_obs)) + 1j * rng.normal(size=(m_obs, m_obs))
    dW_herm = xp.asarray(0.5 * (dB_np + dB_np.conj().T))
    W_full = xp.asarray(W_full_np)

    def loss_full_w(t):
        x_hat = reconstruct_regularized(A_xp + t * dA_f, y_xp + t * dy_f, W_full + t * dW_herm, eps_rel0 + 0.02 * t)
        return xp.sum(xp.real(xp.conj(g_xp) * x_hat))

    g_full = float(grad(loss_full_w)(0.0))
    fd_full = (float(loss_full_w(eps)) - float(loss_full_w(-eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_full, fd_full, rtol=1e-6, atol=1e-6)

    # Matrix-free CG path agrees with dense Cholesky and passes residual & VJP checks.
    x_chol, d_chol = reconstruct_regularized_with_diag(A_xp, y_xp, W_xp, eps_rel0, solver="cholesky")
    x_cg, d_cg = reconstruct_regularized_with_diag(A_xp, y_xp, W_xp, eps_rel0, solver="cg", rtol=1e-12, atol=1e-14)
    assert d_chol["method"] == "cholesky" and bool(d_chol["fwd_valid"]) and bool(d_chol["grad_valid"])
    assert d_cg["method"] == "cg" and bool(d_cg["fwd_valid"])
    np.testing.assert_allclose(np.asarray(x_cg), np.asarray(x_chol), rtol=1e-10, atol=1e-10)

    def loss_cg(t):
        x_hat = reconstruct_regularized(
            A_xp + t * dA_f, y_xp + t * dy_f, W_xp + t * dW_f, eps_rel0 + 0.03 * t,
            solver="cg", rtol=1e-12, atol=1e-14,
        )
        return xp.sum(xp.real(xp.conj(g_xp) * x_hat))

    # On JAX, power iteration gives slightly different eigvec only if tied; spectrum here is distinct.
    g_cg = float(grad(loss_cg)(0.0))
    fd_cg = (float(loss_cg(eps)) - float(loss_cg(-eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_cg, fd_cg, rtol=1e-5, atol=1e-5)

    # Eigenvalue-tie diagnostic check: identity A^H W A has repeated top eigenvalue.
    _, d_tie = reconstruct_regularized_with_diag(xp.asarray(np.eye(4)), xp.asarray(np.ones(4)), eps_rel=1e-4)
    assert bool(d_tie["eig_tie"])
    assert not bool(d_tie["grad_valid"])
    assert current_backend() in ("autograd", "jax", "casadi")
