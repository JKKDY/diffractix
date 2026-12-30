"""Slice 4B tests: rotational symmetry QDHT/GL/curved Q_{m,b}^{s's} (C7), mirror-parity DCT/DST (C8), y-invariant 1D FFT."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, dst, idct, idst
from scipy.special import jv

from diffractix.backend import grad, xp
from diffractix.kernels.parity import (
    dct_type2,
    dst_type2,
    idct_type2,
    idst_type2,
    parity_decompose,
    parity_reconstruct,
    propagate_mirror_parity,
    propagate_translational_y,
)
from diffractix.kernels.planar import fft2_scaled, ifft2_scaled, propagate_asm, spatial_freq_grid
from diffractix.kernels.radial import (
    gl_radial_nodes_weights,
    propagate_radial_gl,
    propagate_radial_qdht,
    propagate_radial_vector_qdht,
    qdht_forward,
    qdht_inverse,
    qdht_setup,
    radial_curved_kernel,
    radial_curved_refract,
)
from diffractix.units import mm, um


def _central_fd_scalar(fn, x: float, eps: float) -> float:
    return (float(fn(x + eps)) - float(fn(x - eps))) / (2.0 * eps)


def _direct_azimuthal_quadrature(
    T_fn,
    r: np.ndarray,
    nu: np.ndarray,
    order: int,
    s_in: int = 0,
    n_quad: int = 256,
) -> np.ndarray:
    """Independent direct 2D azimuthal integral oracle (Math §4.2.1 Eq. 1664 / 1743)."""
    delta = (2.0 * np.pi / n_quad) * np.arange(n_quad, dtype=np.float64)
    r_3d = r[:, None, None] + 0.0 * nu[None, :, None] + 0.0 * delta[None, None, :]
    nu_3d = 0.0 * r[:, None, None] + nu[None, :, None] + 0.0 * delta[None, None, :]
    delta_3d = 0.0 * r[:, None, None] + 0.0 * nu[None, :, None] + delta[None, None, :]
    ell = order - s_in
    T_vals = np.asarray(T_fn(r_3d, nu_3d, delta_3d), dtype=np.complex128)
    integrand = T_vals * np.exp(1j * nu_3d * r_3d * np.cos(delta_3d) + 1j * ell * delta_3d)
    return ((-1j) ** ell) * np.mean(integrand, axis=-1)


def _bare_curved_scalar_oracle(
    nu: np.ndarray,
    dh: np.ndarray,
    delta: np.ndarray,
    n1: float,
    n2: float,
    k_vac: float,
    branch: str,
) -> np.ndarray:
    k1 = n1 * k_vac
    k2 = n2 * k_vac
    kzi = np.sqrt(np.maximum(k1**2 - nu**2, 0.0))
    K0 = (kzi - nu * dh * np.cos(delta)) / np.sqrt(1.0 + dh**2)
    D_t = k2**2 - k1**2 + K0**2
    K1 = np.where(D_t >= 0.0, np.sqrt(np.maximum(D_t, 0.0)), 1j * np.sqrt(np.maximum(-D_t, 0.0)))
    if branch == "t":
        return np.where((nu < k1) & (D_t > 0.0), 2.0 * K0 / (K0 + K1), 0.0)
    return np.where(nu < k1, (K0 - K1) / (K0 + K1), 0.0)


# ---------------------------------------------------------------------------
# C7: Order-m QDHT setup, transform accuracy, round-trip, and batching
# ---------------------------------------------------------------------------


def test_c7_qdht_roundtrip_and_analytic_hankel():
    r_max = 1.2 * mm
    w = 0.2 * mm
    n = 64

    for order in (0, 1, 2, -1, -2):
        r, nu, T, sr, snu, orth_defect = qdht_setup(order, r_max, n)
        assert orth_defect < 1e-2
        r_np = np.asarray(r)
        nu_np = np.asarray(nu)

        # Smooth well-contained profile vanishing as r^{|m|} at origin and exp(-r^2/w^2) at boundary.
        f = (r_np / w) ** abs(order) * np.exp(-((r_np / w) ** 2))
        F = np.asarray(qdht_forward(xp.asarray(f), T, sr, snu))
        f_rec = np.asarray(qdht_inverse(xp.asarray(F), T, sr, snu))
        np.testing.assert_allclose(f_rec, f, rtol=1e-9, atol=1e-10)

        # Compare against exact analytic Hankel transforms for m = 0, +1, -1.
        if order == 0:
            F_exact = 0.5 * w * w * np.exp(-0.25 * (nu_np * w) ** 2)
            np.testing.assert_allclose(F, F_exact, rtol=1e-10, atol=1e-11 * np.max(np.abs(F_exact)))
        elif order in (1, -1):
            sign = 1.0 if order == 1 else -1.0
            F_exact = sign * 0.25 * (w**3) * nu_np * np.exp(-0.25 * (nu_np * w) ** 2)
            np.testing.assert_allclose(F, F_exact, rtol=1e-10, atol=1e-11 * np.max(np.abs(F_exact)))

    # Batched round-trip over leading coherence/wavelength dimensions
    r, _, T, sr, snu, _ = qdht_setup(0, r_max, n)
    r_np = np.asarray(r)
    batch = np.stack([
        np.exp(-((r_np / (0.18 * mm)) ** 2)),
        (1.0 + 0.5j) * np.exp(-((r_np / (0.24 * mm)) ** 2)),
        (0.3 - 0.7j) * np.exp(-((r_np / (0.15 * mm)) ** 2)),
    ])
    F_b = qdht_forward(xp.asarray(batch), T, sr, snu)
    rec_b = np.asarray(qdht_inverse(F_b, T, sr, snu))
    np.testing.assert_allclose(rec_b, batch, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# C7: Radial m=0 Gaussian propagation (QDHT + GL) and distance AD
# ---------------------------------------------------------------------------


def test_c7_radial_gaussian_propagation_qdht_and_gl():
    wl = 1.0 * um
    k = 2.0 * np.pi / wl
    w0 = 150.0 * um
    z_R = 0.5 * k * w0 * w0
    d = 0.6 * z_R  # Well in the paraxial regime (theta_0 ~ 2 mrad).

    r_max = 1.0 * mm
    n = 96
    r, _, _, _, _, _ = qdht_setup(0, r_max, n)
    r_np = np.asarray(r)
    u0 = np.exp(-((r_np / w0) ** 2))

    # Analytic paraxial Gaussian beam under exp(-i*omega*t), q = d + i*z_R.
    # Gouy factor is 1 / (1 + i*d/z_R) = (-i*z_R) / q* -> exp(-i*atan(d/z_R)).
    q_d = d + 1j * z_R
    w_d = w0 * np.sqrt(1.0 + (d / z_R) ** 2)
    u_analytic = (-1j * z_R / np.conj(q_d)) * np.exp(1j * k * d + 0.5j * k * (r_np**2) / np.conj(q_d))
    # Verify exact amplitude/waist relation: Re(i*k*r^2/(2*q*)) = -r^2/w_d^2.
    np.testing.assert_allclose(np.abs(u_analytic), (w0 / w_d) * np.exp(-((r_np / w_d) ** 2)), rtol=1e-13)

    u_qdht_rel, car_qdht = propagate_radial_qdht(xp.asarray(u0), 0, r_max, n, k, d)
    u_qdht = np.asarray(u_qdht_rel) * np.exp(1j * float(car_qdht))
    np.testing.assert_allclose(u_qdht, u_analytic, rtol=2e-5, atol=2e-5)

    # Gauss-Legendre radial quadrature on [0, a] x [0, nu_max]
    r_gl, w_r = gl_radial_nodes_weights(r_max, 64)
    nu_gl, w_nu = gl_radial_nodes_weights(10.0 / w0, 64)
    r_gl_np = np.asarray(r_gl)
    u0_gl = np.exp(-((r_gl_np / w0) ** 2))
    u_gl_rel, car_gl = propagate_radial_gl(xp.asarray(u0_gl), r_gl, w_r, nu_gl, w_nu, 0, k, d)
    u_gl = np.asarray(u_gl_rel) * np.exp(1j * float(car_gl))
    u_gl_analytic = (-1j * z_R / np.conj(q_d)) * np.exp(1j * k * d + 0.5j * k * (r_gl_np**2) / np.conj(q_d))
    np.testing.assert_allclose(u_gl, u_gl_analytic, rtol=2e-5, atol=2e-5)

    # Distance AD on QDHT checked against central finite differences
    w_ad = xp.asarray(np.linspace(1.0, 0.2, n))

    def loss_qdht(dist):
        out, _ = propagate_radial_qdht(xp.asarray(u0), 0, r_max, n, k, dist)
        return xp.real(xp.sum(out * xp.conj(out) * w_ad))

    g_ad = float(grad(loss_qdht)(d))
    g_fd = _central_fd_scalar(loss_qdht, d, eps=1e-5)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# C7: Radial polarization E_z on-axis focus, azimuthal, and circular m=±1
# ---------------------------------------------------------------------------


def test_c7_radial_polarization_ez_focus_and_azimuthal():
    wl = 1.0 * um
    k = 2.0 * np.pi / wl
    w = 2.5 * um
    r_max = 16.0 * um
    n = 96

    r1, _, _, _, _, _ = qdht_setup(1, r_max, n)
    r1_np = np.asarray(r1)
    E_r0 = (r1_np / w) * np.exp(-((r1_np / w) ** 2))

    # At d = 0, include r = 0 to check exact on-axis E_z focus against direct integral and paraxial limit.
    r_z_eval = np.array([0.0, 0.5 * um, 1.0 * um, 2.0 * um], dtype=np.float64)
    _, E_z0, r_z_out, _ = propagate_radial_vector_qdht(xp.asarray(E_r0), r_max, n, k, 0.0, r_z=r_z_eval)
    E_z0_np = np.asarray(E_z0)
    np.testing.assert_allclose(np.asarray(r_z_out), r_z_eval)

    # Analytic Hankel spectrum of E_r0(r) = (r/w) exp(-r^2/w^2): a_r(nu) = (w^3 / 4) * nu * exp(-nu^2 w^2 / 4).
    nu_ref, w_nu_ref = gl_radial_nodes_weights(0.999 * k, 256)
    nu_ref_np = np.asarray(nu_ref)
    w_nu_np = np.asarray(w_nu_ref)
    kz_ref = np.sqrt(k**2 - nu_ref_np**2)
    a_r_exact = 0.25 * (w**3) * nu_ref_np * np.exp(-0.25 * (nu_ref_np * w) ** 2)
    E_z0_exact = 1j * (a_r_exact * (nu_ref_np / kz_ref) * w_nu_np * nu_ref_np) @ jv(0, np.outer(nu_ref_np, r_z_eval))
    np.testing.assert_allclose(E_z0_np, E_z0_exact, rtol=1e-6, atol=1e-6)
    # On-axis longitudinal focus is strictly peaked at r = 0 and purely imaginary at the waist.
    assert np.abs(E_z0_np[0]) > np.abs(E_z0_np[1]) > np.abs(E_z0_np[2])
    assert np.abs(E_z0_np[0].imag) > 0.1
    # Check sign matches paraxial E_z(0) ~ (i / k) * (1/r) d(r E_r)/dr |_{r=0} = +2i / (k * w).
    assert E_z0_np[0].imag > 0.0
    np.testing.assert_allclose(E_z0_np[0].imag, 2.0 / (k * w), rtol=0.1)

    # Nonzero propagation distance matches exact Helmholtz integral for both E_r and E_z.
    d = 4.0 * um
    E_rd_rel, E_zd_rel, _, car = propagate_radial_vector_qdht(xp.asarray(E_r0), r_max, n, k, d, r_z=r_z_eval)
    E_rd = np.asarray(E_rd_rel) * np.exp(1j * float(car))
    E_zd = np.asarray(E_zd_rel) * np.exp(1j * float(car))
    prop_ref = np.exp(1j * kz_ref * d)
    E_rd_exact = (a_r_exact * prop_ref * w_nu_np * nu_ref_np) @ jv(1, np.outer(nu_ref_np, r1_np))
    E_zd_exact = 1j * (a_r_exact * (nu_ref_np / kz_ref) * prop_ref * w_nu_np * nu_ref_np) @ jv(
        0, np.outer(nu_ref_np, r_z_eval)
    )
    np.testing.assert_allclose(E_rd, E_rd_exact, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(E_zd, E_zd_exact, rtol=1e-5, atol=1e-5)

    # Azimuthal (order = 1) and circular m = +1 (orders m - s = 0, 2) round-trip under propagation (+d then -d).
    E_phi_d, car_f = propagate_radial_qdht(xp.asarray(E_r0), 1, r_max, n, k, d)
    E_phi_back, car_b = propagate_radial_qdht(E_phi_d, 1, r_max, n, k, -d, carrier=car_f)
    np.testing.assert_allclose(float(car_b), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(E_phi_back), E_r0, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# C7: Exact curved radial kernel Q_{m,b}^{s's} + non-even Jones + curvature AD
# ---------------------------------------------------------------------------


def test_c7_curved_radial_kernel_and_non_even_jones():
    wl = 1.0 * um
    k_vac = 2.0 * np.pi / wl
    n1, n2 = 1.0, 1.5
    k1 = n1 * k_vac
    c = 1.0 / (25.0 * um)

    r = np.linspace(0.5 * um, 4.0 * um, 6)
    nu = np.linspace(0.05 * k1, 0.55 * k1, 7)
    h_r = 0.5 * c * (r**2)
    dh_r = c * r

    # 1. Flat matched-index limit reduces to J_m(nu*r) (scalar) and diag(J_{m-1}, J_{m+1}) (polarized).
    Q_flat = np.asarray(
        radial_curved_kernel(r, nu, np.zeros_like(r), np.zeros_like(r), 1.5, 1.5, k_vac, order=1, n_azimuth=32)
    )
    np.testing.assert_allclose(Q_flat, jv(1, np.outer(r, nu)), rtol=1e-13, atol=1e-14)
    Q_flat_pol = np.asarray(
        radial_curved_kernel(
            r, nu, np.zeros_like(r), np.zeros_like(r), 1.5, 1.5, k_vac, order=1, n_azimuth=32, polarized=True
        )
    )
    np.testing.assert_allclose(Q_flat_pol[:, :, 0, 0], jv(0, np.outer(r, nu)), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(Q_flat_pol[:, :, 1, 1], jv(2, np.outer(r, nu)), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(Q_flat_pol[:, :, 0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(Q_flat_pol[:, :, 1, 0], 0.0, atol=1e-14)

    # 2. Bare curved scalar kernel (t & r branches) vs direct azimuthal quadrature.
    for branch in ("t", "r"):
        for order in (0, 1, -2):
            Q = np.asarray(
                radial_curved_kernel(r, nu, h_r, dh_r, n1, n2, k_vac, order=order, branch=branch, n_azimuth=64)
            )
            dh_3d = dh_r[:, None, None]
            Q_ref = _direct_azimuthal_quadrature(
                lambda rr, nn, dd: _bare_curved_scalar_oracle(nn, dh_3d, dd, n1, n2, k_vac, branch),
                r,
                nu,
                order=order,
                s_in=0,
                n_quad=256,
            )
            np.testing.assert_allclose(Q, Q_ref, rtol=1e-11, atol=1e-12)

    # 3. Bare curved polarized circular-basis kernel (naturally non-even in delta!).
    Q_pol = np.asarray(
        radial_curved_kernel(r, nu, h_r, dh_r, n1, n2, k_vac, order=1, branch="t", n_azimuth=64, polarized=True)
    )

    def bare_pol_oracle(rr, nn, dd):
        del rr
        dh_b = dh_r[:, None, None] + 0.0 * nn + 0.0 * dd
        kzi = np.sqrt(k1**2 - nn**2)
        inv_n = 1.0 / np.sqrt(1.0 + dh_b**2)
        nx, ny, nz = -dh_b * inv_n, 0.0 * dh_b, inv_n
        kx, ky = nn * np.cos(dd), nn * np.sin(dd)
        inv_s2 = 1.0 / np.sqrt(2.0)
        bshape = np.broadcast_shapes(dh_b.shape, nn.shape, dd.shape)
        out = np.zeros(bshape + (2, 2), dtype=np.complex128)
        for s_idx, s_val in enumerate((1, -1)):
            ex, ey = inv_s2, 1j * s_val * inv_s2
            ez = -(kx * ex + ky * ey) / kzi
            K0 = nx * kx + ny * ky + nz * kzi
            K1 = np.sqrt(n2**2 * k_vac**2 - k1**2 + K0**2)
            ts = 2.0 * K0 / (K0 + K1)
            beta = 2.0 * K0 * (K0 - K1) / (n2**2 * k_vac**2 * K0 + k1**2 * K1)
            ndote = nx * ex + ny * ey + nz * ez
            etx = ts * ex + beta * ndote * kx
            ety = ts * ey + beta * ndote * ky
            out[..., 0, s_idx] = inv_s2 * (etx - 1j * ety)
            out[..., 1, s_idx] = inv_s2 * (etx + 1j * ety)
        return out

    # Confirm non-evenness in delta explicitly.
    t_pos = bare_pol_oracle(r[:, None, None], nu[None, :, None], np.array([[[0.7]]]))
    t_neg = bare_pol_oracle(r[:, None, None], nu[None, :, None], np.array([[[-0.7]]]))
    assert np.max(np.abs(t_pos - t_neg)) > 1e-3

    for s_idx, s_in in enumerate((1, -1)):
        for sp_idx in range(2):
            Q_ref = _direct_azimuthal_quadrature(
                lambda rr, nn, dd: bare_pol_oracle(rr, nn, dd)[..., sp_idx, s_idx],
                r,
                nu,
                order=1,
                s_in=s_in,
                n_quad=256,
            )
            np.testing.assert_allclose(Q_pol[:, :, sp_idx, s_idx], Q_ref, rtol=1e-11, atol=1e-12)

    # 4. Custom non-even scalar azimuthal kernel (distinguishes FFT exponent sign!).
    def non_even_scalar(rr, nn, dd):
        del rr
        return 1.0 + 0.35 * xp.exp(1j * dd) + 0.12 * (nn / k1) * xp.exp(-2j * dd) + 0.08 * xp.sin(dd)

    Q_ne = np.asarray(
        radial_curved_kernel(
            r, nu, h_r, dh_r, n1, n2, k_vac, order=1, jones_fn=non_even_scalar, n_azimuth=64
        )
    )
    Q_ne_ref = _direct_azimuthal_quadrature(
        lambda rr, nn, dd: 1.0 + 0.35 * np.exp(1j * dd) + 0.12 * (nn / k1) * np.exp(-2j * dd) + 0.08 * np.sin(dd),
        r,
        nu,
        order=1,
        s_in=0,
        n_quad=256,
    )
    np.testing.assert_allclose(Q_ne, Q_ne_ref, rtol=1e-11, atol=1e-12)

    # Verify wrong positive-exponent sign would fail badly (> 1e-2).
    delta_chk = (2.0 * np.pi / 64) * np.arange(64)
    T_chk = (
        1.0
        + 0.35 * np.exp(1j * delta_chk)[None, None, :]
        + 0.12 * (nu / k1)[None, :, None] * np.exp(-2j * delta_chk)[None, None, :]
        + 0.08 * np.sin(delta_chk)[None, None, :]
    )
    c_wrong = np.fft.ifft(T_chk, axis=-1)  # Wrong positive-exponent convention.
    q_vals = [int(round(f * 64)) for f in np.fft.fftfreq(64)]
    Q_wrong = sum(
        ((1j) ** q) * c_wrong[:, :, idx] * jv(1 + q, np.outer(r, nu)) for idx, q in enumerate(q_vals)
    )
    assert np.max(np.abs(Q_wrong - Q_ne_ref)) > 1e-2

    # 5. Custom non-even 2x2 azimuthal Jones kernel (all 4 circular entries).
    def non_even_jones(rr, nn, dd):
        del rr
        t_pp = 0.8 + 0.2 * xp.exp(1j * dd)
        t_pm = 0.15 * (nn / k1) * xp.exp(-2j * dd)
        t_mp = 0.12 * xp.sin(dd) + 0.07j * xp.exp(1j * dd)
        t_mm = 0.9 - 0.18 * xp.exp(-1j * dd)
        return xp.stack([xp.stack([t_pp, t_mp], axis=-1), xp.stack([t_pm, t_mm], axis=-1)], axis=-1)

    Q_nej = np.asarray(
        radial_curved_kernel(
            r, nu, h_r, dh_r, n1, n2, k_vac, order=1, jones_fn=non_even_jones, n_azimuth=64
        )
    )

    def non_even_jones_np(rr, nn, dd):
        del rr
        out = np.zeros(nn.shape + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = 0.8 + 0.2 * np.exp(1j * dd)
        out[..., 0, 1] = 0.15 * (nn / k1) * np.exp(-2j * dd)
        out[..., 1, 0] = 0.12 * np.sin(dd) + 0.07j * np.exp(1j * dd)
        out[..., 1, 1] = 0.9 - 0.18 * np.exp(-1j * dd)
        return out

    for s_idx, s_in in enumerate((1, -1)):
        for sp_idx in range(2):
            Q_ref = _direct_azimuthal_quadrature(
                lambda rr, nn, dd: non_even_jones_np(rr, nn, dd)[..., sp_idx, s_idx],
                r,
                nu,
                order=1,
                s_in=s_in,
                n_quad=256,
            )
            np.testing.assert_allclose(Q_nej[:, :, sp_idx, s_idx], Q_ref, rtol=1e-11, atol=1e-12)


def test_c7_curved_radial_refract_curvature_ad():
    wl = 1.0 * um
    k_vac = 2.0 * np.pi / wl
    n1, n2 = 1.0, 1.52
    r, _ = gl_radial_nodes_weights(5.0 * um, 16, x_min=0.1 * um)
    nu, w_nu = gl_radial_nodes_weights(0.55 * n1 * k_vac, 16)
    F0 = xp.asarray(np.exp(-((np.asarray(nu) / (0.25 * n1 * k_vac)) ** 2)) + 0j)
    F_pol = xp.stack([F0, 0.4j * F0], axis=0)
    c0 = 1.0 / (40.0 * um)

    def loss_scalar(curv):
        h = 0.5 * curv * (r * r)
        dh = curv * r
        psi, _ = radial_curved_refract(F0, r, nu, w_nu, h, dh, n1, n2, k_vac, order=0, n_azimuth=32)
        return xp.real(xp.sum(psi * xp.conj(psi) * r))

    g_ad_s = float(grad(loss_scalar)(c0))
    g_fd_s = _central_fd_scalar(loss_scalar, c0, eps=1e-1)
    np.testing.assert_allclose(g_ad_s, g_fd_s, rtol=1e-6, atol=1e-10)

    def loss_pol(curv):
        h = 0.5 * curv * (r * r)
        dh = curv * r
        psi, _ = radial_curved_refract(
            F_pol, r, nu, w_nu, h, dh, n1, n2, k_vac, order=1, n_azimuth=32, polarized=True
        )
        return xp.real(xp.sum(psi * xp.conj(psi) * r[None, :]))

    g_ad_p = float(grad(loss_pol)(c0))
    g_fd_p = _central_fd_scalar(loss_pol, c0, eps=1e-1)
    np.testing.assert_allclose(g_ad_p, g_fd_p, rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# C8: Pure-xp DCT-II / DST-II, mirror parity D_x = diag(-1, 1), and AD
# ---------------------------------------------------------------------------


def test_c8_dct_dst_type2_match_scipy_and_ad():
    rng = np.random.default_rng(7)
    for n in (1, 7, 16):
        x_real = rng.normal(size=(4, n))
        x_cplx = rng.normal(size=(4, n)) + 1j * rng.normal(size=(4, n))

        for arr in (x_real, x_cplx):
            X_c = np.asarray(dct_type2(xp.asarray(arr), axis=-1))
            np.testing.assert_allclose(X_c, dct(arr, type=2, axis=-1), rtol=1e-12, atol=1e-12)
            rec_c = np.asarray(idct_type2(xp.asarray(X_c), axis=-1))
            np.testing.assert_allclose(rec_c, arr, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rec_c, idct(X_c, type=2, axis=-1), rtol=1e-12, atol=1e-12)

            X_s = np.asarray(dst_type2(xp.asarray(arr), axis=-1))
            np.testing.assert_allclose(X_s, dst(arr, type=2, axis=-1), rtol=1e-12, atol=1e-12)
            rec_s = np.asarray(idst_type2(xp.asarray(X_s), axis=-1))
            np.testing.assert_allclose(rec_s, arr, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rec_s, idst(X_s, type=2, axis=-1), rtol=1e-12, atol=1e-12)

        # Also test non-last axis (axis = 0)
        x_ax0 = x_cplx.T
        np.testing.assert_allclose(
            np.asarray(dct_type2(xp.asarray(x_ax0), axis=0)), dct(x_ax0, type=2, axis=0), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(dst_type2(xp.asarray(x_ax0), axis=0)), dst(x_ax0, type=2, axis=0), rtol=1e-12, atol=1e-12
        )

    # AD through DCT-II and DST-II
    w = rng.normal(size=8)
    x0 = rng.normal(size=8)

    def loss_dct(v):
        return xp.sum(dct_type2(v) * xp.asarray(w))

    def loss_dst(v):
        return xp.sum(dst_type2(v) * xp.asarray(w))

    g_dct = np.asarray(grad(loss_dct)(xp.asarray(x0)))
    g_dst = np.asarray(grad(loss_dst)(xp.asarray(x0)))
    for i in range(8):
        ei = np.zeros(8)
        ei[i] = 1e-6
        np.testing.assert_allclose(
            g_dct[i], (float(loss_dct(xp.asarray(x0 + ei))) - float(loss_dct(xp.asarray(x0 - ei)))) / 2e-6, rtol=1e-6
        )
        np.testing.assert_allclose(
            g_dst[i], (float(loss_dst(xp.asarray(x0 + ei))) - float(loss_dst(xp.asarray(x0 - ei)))) / 2e-6, rtol=1e-6
        )


def test_c8_mirror_parity_vector_asm_exact_and_ad():
    wl = 0.633 * um
    k = 2.0 * np.pi / wl
    d = 12.0 * um
    n_half = 16
    nx = 2 * n_half
    ny = 24
    dx = 0.5 * um
    dy = 0.5 * um
    x = (np.arange(nx, dtype=np.float64) - n_half + 0.5) * dx
    y = (np.arange(ny, dtype=np.float64) - ny / 2.0) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")

    kx, ky = spatial_freq_grid(nx, ny, dx, dy)

    def full_asm(field):
        spec = fft2_scaled(field, dx, dy, kx, ky)
        spec_d, car = propagate_asm(spec, kx, ky, k, d)
        return ifft2_scaled(spec_d, dx, dy, kx, ky), car

    # 1. Scalar field: decompose -> propagate even & odd separately -> reconstruct vs full 2D ASM.
    psi_s = (np.exp(-((X - 0.8 * um) ** 2 + (Y + 0.5 * um) ** 2) / (3.0 * um) ** 2) * (1.0 + 0.4j * X / um)).astype(
        np.complex128
    )
    ev_s, od_s = parity_decompose(xp.asarray(psi_s), axis=-1, polarized=False)
    np.testing.assert_allclose(np.asarray(parity_reconstruct(ev_s, od_s, axis=-1)), psi_s, rtol=1e-13, atol=1e-14)

    ev_sd, car_e = propagate_mirror_parity(ev_s, dx, dy, k, d, parity="even", polarized=False)
    od_sd, car_o = propagate_mirror_parity(od_s, dx, dy, k, d, parity="odd", polarized=False)
    rec_sd = np.asarray(parity_reconstruct(ev_sd, od_sd, axis=-1))
    ref_sd, car_ref = full_asm(xp.asarray(psi_s))
    np.testing.assert_allclose(float(car_e), float(car_ref), rtol=1e-14)
    np.testing.assert_allclose(float(car_o), float(car_ref), rtol=1e-14)
    np.testing.assert_allclose(rec_sd, np.asarray(ref_sd), rtol=1e-12, atol=1e-12)

    # 2. Vector polarized field (P = 2, D_x = diag(-1, 1)).
    Ex = np.exp(-((X - 1.1 * um) ** 2 + (Y - 0.3 * um) ** 2) / (2.8 * um) ** 2) * np.exp(0.3j * X / um)
    Ey = np.exp(-((X + 0.7 * um) ** 2 + (Y + 0.6 * um) ** 2) / (3.2 * um) ** 2) * (0.6 - 0.5j * Y / um)
    psi_v = np.stack([Ex, Ey], axis=0)[None, :, :, :]  # (1, 2, Ny, Nx)

    ev_v, od_v = parity_decompose(xp.asarray(psi_v), axis=-1, polarized=True, pol_axis=-3)
    rec_v0 = np.asarray(parity_reconstruct(ev_v, od_v, axis=-1, polarized=True, pol_axis=-3))
    np.testing.assert_allclose(rec_v0, psi_v, rtol=1e-13, atol=1e-14)

    # Verify G_x eigenvalues explicitly on reconstructed pure sectors: G_x psi_even = +psi_even, G_x psi_odd = -psi_odd.
    zeros_v = xp.zeros_like(ev_v)
    full_ev = np.asarray(parity_reconstruct(ev_v, zeros_v, polarized=True))
    full_od = np.asarray(parity_reconstruct(zeros_v, od_v, polarized=True))
    gx_ev = np.concatenate([-full_ev[:, 0:1, :, ::-1], full_ev[:, 1:2, :, ::-1]], axis=1)
    gx_od = np.concatenate([-full_od[:, 0:1, :, ::-1], full_od[:, 1:2, :, ::-1]], axis=1)
    np.testing.assert_allclose(gx_ev, full_ev, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(gx_od, -full_od, rtol=1e-13, atol=1e-14)

    ev_vd, _ = propagate_mirror_parity(ev_v, dx, dy, k, d, parity="even", polarized=True)
    od_vd, _ = propagate_mirror_parity(od_v, dx, dy, k, d, parity="odd", polarized=True)
    rec_vd = np.asarray(parity_reconstruct(ev_vd, od_vd, axis=-1, polarized=True, pol_axis=-3))
    ref_vd, _ = full_asm(xp.asarray(psi_v))
    np.testing.assert_allclose(rec_vd, np.asarray(ref_vd), rtol=1e-12, atol=1e-12)

    # 3. Distance AD for both even and odd polarized sectors checked against finite differences.
    weight = xp.asarray(np.linspace(0.5, 1.5, ny)[:, None] * np.linspace(1.0, 0.3, n_half)[None, :])
    for parity in ("even", "odd"):
        sector = ev_v if parity == "even" else od_v

        def loss_d(dist):
            out, _ = propagate_mirror_parity(sector, dx, dy, k, dist, parity=parity, polarized=True)
            return xp.real(xp.sum(out * xp.conj(out) * weight[None, None, :, :]))

        g_ad = float(grad(loss_d)(d))
        g_fd = _central_fd_scalar(loss_d, d, eps=1e-9)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Translational y-invariant 1D FFT propagation (Numerical §4.1.2)
# ---------------------------------------------------------------------------


def test_translational_y_matches_2d_asm_and_skips_out_of_cone():
    wl = 0.633 * um
    k = 2.0 * np.pi / wl
    d = 15.0 * um
    nx, ny = 32, 24
    dx, dy = 0.3 * um, 0.3 * um
    nu_max = 0.7 * k

    kx_1d = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    # Confirm some |ky| bins lie outside nu_max so the channel-skip path is exercised.
    assert np.any(np.abs(ky_1d) > nu_max)
    assert np.any(np.abs(ky_1d) <= nu_max)

    rng = np.random.default_rng(19)
    psi_xy = rng.normal(size=(ny, nx)) + 1j * rng.normal(size=(ny, nx))
    kx_2d, ky_2d = spatial_freq_grid(nx, ny, dx, dy)
    spec_2d = fft2_scaled(xp.asarray(psi_xy), dx, dy, kx_2d, ky_2d)
    spec_2d_d, car_ref = propagate_asm(spec_2d, kx_2d, ky_2d, k, d, nu_max=nu_max)
    ref_xy = np.asarray(ifft2_scaled(spec_2d_d, dx, dy, kx_2d, ky_2d))

    # Transform only along y to obtain (N_ky, Nx) representation.
    psi_x_ky = np.fft.fft(psi_xy, axis=0)
    out_x_ky, car_y = propagate_translational_y(xp.asarray(psi_x_ky), kx_1d, ky_1d, k, d, nu_max=nu_max)
    out_xy = np.fft.ifft(np.asarray(out_x_ky), axis=0)
    np.testing.assert_allclose(float(car_y), float(car_ref), rtol=1e-14)
    np.testing.assert_allclose(out_xy, ref_xy, rtol=1e-12, atol=1e-12)
    # Out-of-cone ky channels are strictly zero.
    np.testing.assert_allclose(np.asarray(out_x_ky)[np.abs(ky_1d) > nu_max], 0.0, atol=1e-15)

    # Also test Numerical §4.1.2 5D layout (N_lam, N_ky, K, P, Nx).
    psi_5d = np.tile(psi_x_ky[None, :, None, None, :], (1, 1, 2, 2, 1))
    out_5d, _ = propagate_translational_y(xp.asarray(psi_5d), kx_1d, ky_1d, k, d, nu_max=nu_max)
    assert out_5d.shape == (1, ny, 2, 2, nx)
    np.testing.assert_allclose(np.asarray(out_5d)[0, :, 0, 0, :], np.asarray(out_x_ky), rtol=1e-13, atol=1e-13)

    # Distance AD on y-invariant channel propagator
    w_x = xp.asarray(np.linspace(0.5, 1.5, nx))

    def loss_y(dist):
        out, _ = propagate_translational_y(xp.asarray(psi_x_ky), kx_1d, ky_1d, k, dist, nu_max=nu_max)
        return xp.real(xp.sum(out * xp.conj(out) * w_x[None, :]))

    g_ad = float(grad(loss_y)(d))
    g_fd = _central_fd_scalar(loss_y, d, eps=1e-11)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-6)
