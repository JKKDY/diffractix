"""Slice 3A tests: singularity-free Fresnel (C5), differentiable rays (C11), PlaneWaveFamily, RayFamily."""

from __future__ import annotations

import numpy as np
import pytest

import diffractix as dx
from diffractix.backend import grad, hessian, xp
from diffractix.compiler.ir import FlatStackNode
from diffractix.composites.coating import Coating
from diffractix.elements.aperture import Aperture
from diffractix.elements.interface import Interface
from diffractix.elements.jones import Polarizer, Retarder
from diffractix.elements.mirror import Mirror
from diffractix.elements.plane import Plane
from diffractix.elements.space import Space
from diffractix.elements.thin_lens import ThinLens
from diffractix.geometry import Asphere
from diffractix.kernels.fresnel import (
    bare_fresnel_cartesian,
    coated_stack_fresnel,
    coated_stack_fresnel_with_diag,
    redheffer_star,
)
from diffractix.kernels.rays import (
    asphere_sag_and_grad,
    implicit_intersection_derivs,
    intersect_asphere,
    intersect_conic,
    intersect_plane,
    ray_mask_deflect,
    snell_vector,
)
from diffractix.states.field import Field
from diffractix.states.plane_wave import PLANE_WAVE_FAMILY, PlaneWave, plane_wave_family
from diffractix.states.ray import Ray
from diffractix.states.ray_bundle import RAY_FAMILY, RayBundle, ray_family
from diffractix.units import deg, mm, nm, um


# ---------------------------------------------------------------------------
# Independent exact 2x2 transfer-matrix oracle for coated multilayer stacks
# ---------------------------------------------------------------------------


def _tmm_oracle(
    k_par: float,
    n_in: float,
    n_out: float,
    n_layers: list[float],
    d_layers: list[float],
    wavelength: float,
    pol: str,
) -> tuple[complex, complex]:
    """Exact Abeles 2x2 characteristic transfer matrix oracle for s or p polarization."""
    k0 = 2.0 * np.pi / wavelength

    def kz(n_val: float) -> complex:
        rad = (n_val * k0) ** 2 - k_par ** 2 + 0j
        z = np.sqrt(rad)
        if z.imag < 0 or (z.imag == 0 and z.real < 0):
            z = -z
        return z

    def adm(n_val: float) -> complex:
        kj = kz(n_val)
        return kj if pol == "s" else (n_val * k0) ** 2 / kj

    M = np.eye(2, dtype=np.complex128)
    for n_l, d_l in zip(n_layers, d_layers):
        kl = kz(n_l)
        yl = adm(n_l)
        delta = kl * d_l
        c = np.cos(delta)
        s = np.sin(delta)
        Mj = np.array([[c, -1j * s / yl], [-1j * yl * s, c]], dtype=np.complex128)
        M = M @ Mj

    y0 = adm(n_in)
    ys = adm(n_out)
    B = M[0, 0] + M[0, 1] * ys
    C = M[1, 0] + M[1, 1] * ys
    denom = y0 * B + C
    r = (y0 * B - C) / denom
    t = 2.0 * y0 / denom
    if pol == "p":
        r = -r
        t = t * (n_out * kz(n_in)) / (n_in * kz(n_out))
    return t, r


def _central_fd(fn, x, eps=1e-6):
    x = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x)
    for i in range(x.size):
        dx_vec = np.zeros_like(x)
        dx_vec.flat[i] = eps
        g.flat[i] = (float(fn(x + dx_vec)) - float(fn(x - dx_vec))) / (2.0 * eps)
    return g


def _central_fd_hessian(fn, x, eps=1e-5):
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    H = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        ei = np.zeros(n, dtype=np.float64)
        ei[i] = eps
        for j in range(n):
            ej = np.zeros(n, dtype=np.float64)
            ej[j] = eps
            f_pp = float(fn(x + ei + ej))
            f_pm = float(fn(x + ei - ej))
            f_mp = float(fn(x - ei + ej))
            f_mm = float(fn(x - ei - ej))
            H[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
    return H


# ---------------------------------------------------------------------------
# C5: Singularity-free bare Fresnel
# ---------------------------------------------------------------------------


def test_c5_bare_fresnel_normal_incidence_and_ad():
    n1, n2 = 1.0, 1.5
    wl = 633 * nm
    k0 = 2.0 * np.pi / wl
    N = np.array([0.0, 0.0, 1.0])

    # Normal incidence (k_par = 0): zero (s, p) singularity!
    k_i = np.array([0.0, 0.0, n1 * k0])
    E_i = np.array([0.8 + 0.1j, -0.3 + 0.4j, 0.0 + 0.0j])
    E_t, E_r, k_t, k_r, diag = bare_fresnel_cartesian(E_i, k_i, N, n1, n2)

    ts_expected = 2.0 * n1 / (n1 + n2)
    rs_expected = (n1 - n2) / (n1 + n2)
    np.testing.assert_allclose(np.asarray(E_t), ts_expected * E_i, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(E_r), rs_expected * E_i, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(k_t), [0.0, 0.0, n2 * k0], rtol=1e-13)
    np.testing.assert_allclose(np.asarray(k_r), [0.0, 0.0, -n1 * k0], rtol=1e-13)
    assert bool(diag["is_tir"]) is False
    assert bool(diag["near_critical"]) is False
    assert bool(diag["grad_valid"]) is True
    assert float(diag["delta_D"]) > 0.5

    # AD right at k_par = 0 w.r.t. [kx, ky, n1, n2]
    def loss(params):
        kx, ky, n1_v, n2_v = params[0], params[1], params[2], params[3]
        ki_sq = (n1_v * k0) ** 2
        kz = xp.sqrt(ki_sq - kx * kx - ky * ky)
        kv = xp.stack([kx, ky, kz])
        # Keep E_i transverse to k_i while staying smooth at (0, 0)
        ez = -(kx * 1.0 + ky * 0.5) / kz
        ev = xp.stack([1.0 + 0.0 * kx, 0.5 + 0.0 * ky, ez])
        et, er, _, _, _ = bare_fresnel_cartesian(ev, kv, xp.array([0.0, 0.0, 1.0]), n1_v, n2_v)
        return xp.real(xp.sum(et * xp.conj(et)) + 0.3 * xp.sum(er * xp.conj(er)))

    p0 = xp.array([0.0, 0.0, 1.0, 1.5])
    g_ad = np.asarray(grad(loss)(p0), dtype=np.float64)
    # Use scaled perturbations for kx, ky (O(k0)) and indices (O(1))
    assert np.all(np.isfinite(g_ad))
    eps = np.array([1e-3 * k0, 1e-3 * k0, 1e-6, 1e-6])
    g_fd = np.zeros(4)
    for i in range(4):
        dp = np.zeros(4)
        dp[i] = eps[i]
        g_fd[i] = (float(loss(p0 + dp)) - float(loss(p0 - dp))) / (2.0 * eps[i])
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-12)


def test_c5_bare_fresnel_oblique_brewster_and_tir():
    n1, n2 = 1.0, 1.5
    wl = 532 * nm
    k0 = 2.0 * np.pi / wl
    N = np.array([0.0, 0.0, 1.0])

    # General oblique elliptical polarization: continuity, transversality, power balance
    theta = 37.0 * deg
    k_i = np.array([n1 * k0 * np.sin(theta) * 0.8, n1 * k0 * np.sin(theta) * 0.6, n1 * k0 * np.cos(theta)])
    e_trans = np.array([0.7 + 0.2j, -0.5 + 0.3j])
    e_z = -(k_i[0] * e_trans[0] + k_i[1] * e_trans[1]) / k_i[2]
    E_i = np.array([e_trans[0], e_trans[1], e_z])
    E_t, E_r, k_t, k_r, diag = bare_fresnel_cartesian(E_i, k_i, N, n1, n2)

    np.testing.assert_allclose(np.dot(k_t, E_t), 0.0, atol=1e-11 * np.linalg.norm(k_t))
    np.testing.assert_allclose(np.dot(k_r, E_r), 0.0, atol=1e-11 * np.linalg.norm(k_r))
    # Tangential E continuity
    np.testing.assert_allclose(E_i[:2] + E_r[:2], E_t[:2], rtol=1e-12, atol=1e-14)
    # Normal D continuity
    np.testing.assert_allclose(n1**2 * (E_i[2] + E_r[2]), n2**2 * E_t[2], rtol=1e-12, atol=1e-14)
    # Poynting power balance
    K0, K1 = float(np.real(diag["K0"])), float(np.real(diag["K1"]))
    p_inc = K0 * np.sum(np.abs(E_i) ** 2)
    p_out = K0 * np.sum(np.abs(E_r) ** 2) + K1 * np.sum(np.abs(E_t) ** 2)
    np.testing.assert_allclose(p_out, p_inc, rtol=1e-12)

    # Brewster's angle: zero p-pol reflection
    theta_b = np.arctan(n2 / n1)
    k_b = np.array([n1 * k0 * np.sin(theta_b), 0.0, n1 * k0 * np.cos(theta_b)])
    E_p = np.array([np.cos(theta_b), 0.0, -np.sin(theta_b)])
    _, E_rb, _, _, diag_b = bare_fresnel_cartesian(E_p, k_b, N, n1, n2)
    np.testing.assert_allclose(np.asarray(E_rb), 0.0, atol=1e-13)
    np.testing.assert_allclose(abs(complex(diag_b["r_p"])), 0.0, atol=1e-13)

    # Both sides of TIR (glass -> air)
    ng, na = 1.5, 1.0
    theta_c = np.arcsin(na / ng)

    # Below critical angle
    th_below = theta_c - 5.0 * deg
    k_below = np.array([ng * k0 * np.sin(th_below), 0.0, ng * k0 * np.cos(th_below)])
    E_below = np.array([np.cos(th_below), 0.5, -np.sin(th_below)])
    Et_b, Er_b, _, _, d_b = bare_fresnel_cartesian(E_below, k_below, N, ng, na)
    assert bool(d_b["is_tir"]) is False
    assert bool(d_b["near_critical"]) is False
    assert bool(d_b["grad_valid"]) is True
    assert float(np.sum(np.abs(Et_b) ** 2)) > 0.0

    # Near critical angle (|K1|/kt < 1e-3)
    sin_near = (na / ng) * np.sqrt(1.0 - (5e-4) ** 2)
    k_near = np.array([ng * k0 * sin_near, 0.0, ng * k0 * np.sqrt(1.0 - sin_near**2)])
    _, _, _, _, d_near = bare_fresnel_cartesian(np.array([0.0, 1.0, 0.0]), k_near, N, ng, na)
    assert bool(d_near["is_tir"]) is False
    assert bool(d_near["near_critical"]) is True

    # Exact branch point D_t == 0
    k_bp = np.array([na * k0, 0.0, np.sqrt((ng * k0) ** 2 - (na * k0) ** 2)])
    _, _, _, _, d_bp = bare_fresnel_cartesian(np.array([0.0, 1.0, 0.0]), k_bp, N, ng, na)
    assert bool(d_bp["near_critical"]) is True
    assert bool(d_bp["grad_valid"]) is False

    # Beyond TIR: strictly zero transmitted field, unit reflectance, smooth phase AD
    th_tir = theta_c + 8.0 * deg
    k_tir = np.array([ng * k0 * np.sin(th_tir), 0.0, ng * k0 * np.cos(th_tir)])
    E_tir = np.array([np.cos(th_tir), 0.6, -np.sin(th_tir)])
    Et_t, Er_t, _, _, d_t = bare_fresnel_cartesian(E_tir, k_tir, N, ng, na)
    assert bool(d_t["is_tir"]) is True
    assert bool(d_t["near_critical"]) is True
    assert bool(d_t["grad_valid"]) is True
    np.testing.assert_allclose(np.asarray(Et_t), 0.0, atol=1e-15)
    np.testing.assert_allclose(abs(complex(d_t["r_s"])), 1.0, rtol=1e-13)
    np.testing.assert_allclose(abs(complex(d_t["r_p"])), 1.0, rtol=1e-13)
    np.testing.assert_allclose(np.sum(np.abs(Er_t) ** 2), np.sum(np.abs(E_tir) ** 2), rtol=1e-13)

    # AD of TIR reflection phase w.r.t. incidence angle
    def tir_phase(th):
        kv = xp.stack([ng * k0 * xp.sin(th), 0.0 * th, ng * k0 * xp.cos(th)])
        ev = xp.stack([xp.cos(th), 0.0 * th + 0.5, -xp.sin(th)])
        _, er, _, _, _ = bare_fresnel_cartesian(ev, kv, xp.array([0.0, 0.0, 1.0]), ng, na)
        return xp.angle(er[1])

    g_ad = float(grad(tir_phase)(th_tir))
    g_fd = (float(tir_phase(th_tir + 1e-6)) - float(tir_phase(th_tir - 1e-6))) / 2e-6
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# C5: Coated multilayer Fresnel (dual-number Redheffer S-matrix)
# ---------------------------------------------------------------------------


def test_c5_redheffer_star_and_coated_stack_against_tmm_oracle():
    # Scalar Redheffer star sanity on symmetric Fabry-Perot slab
    r = 0.2
    t = np.sqrt(1.0 - r * r)
    p = np.exp(1j * 0.7)
    s_in = (r, t, t, -r)
    s_prop = (0.0, p, p, 0.0)
    s_out = (-r, t, t, r)
    s_tot = redheffer_star(redheffer_star(s_in, s_prop), s_out)
    r_expected = r * (1.0 - p * p) / (1.0 - r * r * p * p)
    t_expected = (1.0 - r * r) * p / (1.0 - r * r * p * p)
    np.testing.assert_allclose(s_tot[0], r_expected, rtol=1e-13)
    np.testing.assert_allclose(s_tot[2], t_expected, rtol=1e-13)

    wl = 550 * nm
    k0 = 2.0 * np.pi / wl
    N = np.array([0.0, 0.0, 1.0])

    # 1. Zero-layer limit matches bare_fresnel_cartesian identically
    th = 28.0 * deg
    k_i = np.array([1.0 * k0 * np.sin(th), 0.0, 1.0 * k0 * np.cos(th)])
    E_i = np.array([np.cos(th) * 0.7, 0.4 - 0.2j, -np.sin(th) * 0.7])
    Et_b, Er_b, _, _, db = bare_fresnel_cartesian(E_i, k_i, N, 1.0, 1.52)
    ts, tp, rs, rp, _, _, _, _, ct, cr = coated_stack_fresnel(k_i, N, 1.0, 1.52, (), (), wl)
    np.testing.assert_allclose(complex(ts), complex(db["t_s"]), rtol=1e-12)
    np.testing.assert_allclose(complex(tp), complex(db["t_p"]), rtol=1e-12)
    np.testing.assert_allclose(complex(rs), complex(db["r_s"]), rtol=1e-12)
    np.testing.assert_allclose(complex(rp), complex(db["r_p"]), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ct(E_i)), np.asarray(Et_b), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(cr(E_i)), np.asarray(Er_b), rtol=1e-12)

    # 2. Quarter-wave AR coating at normal incidence: zero reflection
    n_sub = 1.5
    n_ar = np.sqrt(n_sub)
    d_ar = wl / (4.0 * n_ar)
    k_norm = np.array([0.0, 0.0, k0])
    _, _, rs_ar, rp_ar, _, _, _, _, _, _ = coated_stack_fresnel(
        k_norm, N, 1.0, n_sub, (n_ar,), (d_ar,), wl
    )
    np.testing.assert_allclose(abs(complex(rs_ar)), 0.0, atol=1e-14)
    np.testing.assert_allclose(abs(complex(rp_ar)), 0.0, atol=1e-14)

    # 3. 5-layer Bragg stack at normal and oblique incidence vs TMM oracle
    n_in, n_out = 1.0, 1.52
    n_layers = [2.3, 1.46, 2.3, 1.46, 2.3]
    d_layers = [wl / (4.0 * n_l) * (0.9 + 0.05 * i) for i, n_l in enumerate(n_layers)]
    for angle in (0.0, 32.0 * deg):
        k_par = n_in * k0 * np.sin(angle)
        kv = np.array([k_par * 0.6, k_par * 0.8, n_in * k0 * np.cos(angle)])
        ts_c, tp_c, rs_c, rp_c, _, _, _, _, ct_c, cr_c, diag_c = coated_stack_fresnel_with_diag(
            kv, N, n_in, n_out, n_layers, d_layers, wl
        )
        ts_o, rs_o = _tmm_oracle(k_par, n_in, n_out, n_layers, d_layers, wl, "s")
        tp_o, rp_o = _tmm_oracle(k_par, n_in, n_out, n_layers, d_layers, wl, "p")
        np.testing.assert_allclose(complex(ts_c), ts_o, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(complex(rs_c), rs_o, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(complex(tp_c), tp_o, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(complex(rp_c), rp_o, rtol=1e-12, atol=1e-13)

        # Verify transversality & power conservation for arbitrary 3D transverse E_i
        e_xy = np.array([0.5 - 0.3j, 0.8 + 0.1j])
        e_z = -(kv[0] * e_xy[0] + kv[1] * e_xy[1]) / kv[2]
        e3 = np.array([e_xy[0], e_xy[1], e_z])
        et3 = np.asarray(ct_c(e3))
        er3 = np.asarray(cr_c(e3))
        K0, K1 = float(np.real(diag_c["K0"])), float(np.real(diag_c["K1"]))
        kt3 = np.array([kv[0], kv[1], K1])
        kr3 = np.array([kv[0], kv[1], -K0])
        np.testing.assert_allclose(np.dot(kt3, et3), 0.0, atol=1e-11 * k0)
        np.testing.assert_allclose(np.dot(kr3, er3), 0.0, atol=1e-11 * k0)
        p_inc = K0 * np.sum(np.abs(e3) ** 2)
        p_out = K0 * np.sum(np.abs(er3) ** 2) + K1 * np.sum(np.abs(et3) ** 2)
        np.testing.assert_allclose(p_out, p_inc, rtol=1e-12)

    # 4. Reverse incidence matches reversed oracle
    kv_rev = np.array([n_out * k0 * np.sin(20.0 * deg), 0.0, n_out * k0 * np.cos(20.0 * deg)])
    ts_r, tp_r, rs_r, rp_r, _, _, _, _, _, _ = coated_stack_fresnel(
        kv_rev, N, n_in, n_out, n_layers, d_layers, wl, reverse=True
    )
    ts_ro, rs_ro = _tmm_oracle(
        float(kv_rev[0]), n_out, n_in, list(reversed(n_layers)), list(reversed(d_layers)), wl, "s"
    )
    tp_ro, rp_ro = _tmm_oracle(
        float(kv_rev[0]), n_out, n_in, list(reversed(n_layers)), list(reversed(d_layers)), wl, "p"
    )
    np.testing.assert_allclose(complex(ts_r), ts_ro, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(complex(rs_r), rs_ro, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(complex(tp_r), tp_ro, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(complex(rp_r), rp_ro, rtol=1e-12, atol=1e-13)

    # 5. Thick evanescent layer inside TIR stack stays finite & unconditionally stable
    k_tir = np.array([1.5 * k0 * np.sin(60.0 * deg), 0.0, 1.5 * k0 * np.cos(60.0 * deg)])
    _, _, rs_ftir, rp_ftir, _, _, _, _, ct_ftir, _, diag_ftir = coated_stack_fresnel_with_diag(
        k_tir, N, 1.5, 1.0, (1.0, 2.0), (50 * um, 100 * nm), wl
    )
    assert bool(diag_ftir["is_tir"]) is True
    assert bool(diag_ftir["near_critical"]) is True
    np.testing.assert_allclose(abs(complex(rs_ftir)), 1.0, rtol=1e-12)
    np.testing.assert_allclose(abs(complex(rp_ftir)), 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ct_ftir(np.array([0.0, 1.0, 0.0]))), 0.0, atol=1e-15)


def test_c5_coated_stack_ad_at_normal_and_oblique_incidence():
    wl = 550 * nm
    k0 = 2.0 * np.pi / wl

    for kx_frac in (0.0, 0.35):
        def loss(params):
            kx, ky, n0, n1, d0_nm, d1_nm = params
            ki_sq = (1.0 * k0) ** 2
            kz = xp.sqrt(ki_sq - kx * kx - ky * ky)
            kv = xp.stack([kx, ky, kz])
            ez = -(kx * 0.7 + ky * 0.4) / kz
            ev = xp.stack([0.7 + 0.0 * kx, 0.4 + 0.0 * ky, ez])
            _, _, _, _, _, _, _, _, ct, cr = coated_stack_fresnel(
                kv,
                xp.array([0.0, 0.0, 1.0]),
                1.0,
                1.52,
                (n0, n1),
                (d0_nm * nm, d1_nm * nm),
                wl,
            )
            et = ct(ev)
            er = cr(ev)
            return xp.real(xp.sum(et * xp.conj(et)) + 0.5 * xp.sum(er * xp.conj(er)))

        p0 = xp.array([kx_frac * k0, 0.0, 2.1, 1.42, 65.0, 95.0])
        g_ad = np.asarray(grad(loss)(p0), dtype=np.float64)
        assert np.all(np.isfinite(g_ad))
        steps = np.array([1e-3 * k0, 1e-3 * k0, 1e-5, 1e-5, 1e-3, 1e-3])
        g_fd = np.zeros_like(g_ad)
        for i, h in enumerate(steps):
            dp = np.zeros_like(g_ad)
            dp[i] = h
            g_fd[i] = (float(loss(p0 + dp)) - float(loss(p0 - dp))) / (2.0 * h)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-10)


# ---------------------------------------------------------------------------
# PlaneWaveFamily end-to-end (Coating Redheffer stack + Solver optimization)
# ---------------------------------------------------------------------------


def test_plane_wave_family_coating_and_protocols():
    wl = 633 * nm
    pw = PlaneWave(wavelength=wl, kx=0.0, ky=0.0, amplitude=1.0, jones=[1.0, 0.0], n=1.0)

    # PlaneWave has infinite extent -> grid_hint must raise ValueError
    with pytest.raises(ValueError, match="infinite extent"):
        pw.grid_hint()

    # Sampling into Field with explicit width succeeds
    fld = Field(pw, width=2 * mm, samples=16)
    assert fld.psi.shape == (1, 2, 16, 16)
    pw_scalar = PlaneWave(wavelength=wl, kx=0.0, ky=0.0, amplitude=1.0, jones=None, n=1.0)
    assert Field(pw_scalar, width=2 * mm, samples=16).psi.shape == (1, 1, 16, 16)
    assert plane_wave_family is PLANE_WAVE_FAMILY
    assert ray_family is RAY_FAMILY

    # Quarter-wave AR Coating collapses into a single FlatStackNode even under record="all"
    n_sub = 1.5
    n_ar = np.sqrt(n_sub)
    d_ar = wl / (4.0 * n_ar)
    coating = Coating([(n_ar, d_ar)], ambient_n=1.0, substrate_n=n_sub, label="ar")
    sys = dx.System(source=pw, ambient_n=1.0)
    sys.add(coating, z=10 * mm)
    sys.add(Polarizer(angle=0.0), d=5 * mm)
    sys.add(Retarder(angle=45 * deg, retardance=90 * deg), d=5 * mm)
    sys.add(Mirror(reflectivity=0.9), d=10 * mm, angle=45 * deg)
    sys.add(Plane(label="det"), d=20 * mm)

    sim = sys.build(model=PLANE_WAVE_FAMILY, record="all")
    assert any(isinstance(s.label, str) and "ar" in s.label for s in sim.stages)

    # Standalone Coating irradiance equals incident irradiance (100% AR transmission!)
    sys_ar = dx.System(source=pw, ambient_n=1.0)
    sys_ar.add(coating, z=5 * mm)
    sys_ar.add(Space(d=10 * mm, n=n_sub))
    sim_ar = sys_ar.build(record="all")
    res_ar = sim_ar.run()
    np.testing.assert_allclose(float(res_ar.final.irradiance), float(res_ar.source.irradiance), rtol=1e-12)

    # Verify optimization collapses Coating into FlatStackNode
    seg = dx.compiler.build_atomic_ir(dx.compiler.flatten_and_resolve(sys_ar, record="all"))
    from diffractix.compiler import CompileContext, IRSegment

    ctx = CompileContext(bindings=pw.bindings, ambient_n=dx.graph.Literal(1.0))
    opt = PLANE_WAVE_FAMILY.optimize(IRSegment(family=PLANE_WAVE_FAMILY, nodes=seg), ctx)
    assert any(isinstance(n, FlatStackNode) for n in opt.nodes)


def test_plane_wave_ar_coating_optimization():
    wl = 550 * nm
    n_sub = 1.52
    n_ar = np.sqrt(n_sub)
    d_target = wl / (4.0 * n_ar)
    pw = PlaneWave(wavelength=wl, kx=0.0, ky=0.0, amplitude=1.0, jones=[1.0, 0.0], n=1.0)

    d_param = dx.Parameter(value=0.6 * d_target, bounds=(10 * nm, 250 * nm), name="d_ar", variable=True)
    coating = Coating([(n_ar, d_param)], ambient_n=1.0, substrate_n=n_sub, label="ar")
    sys = dx.System(source=pw, ambient_n=1.0)
    sys.add(coating, z=1 * mm)
    sim = sys.build(record="final")

    p_inc = float(sim.run().source.irradiance)
    solver = dx.Solver(sim)
    solver.target(value=sim.symbolic.final.irradiance, target=p_inc)
    sol = solver.solve(optimizer="scipy")
    assert sol.success
    np.testing.assert_allclose(float(sol.value(d_param)), d_target, rtol=1e-2)
    np.testing.assert_allclose(float(sol.run().final.irradiance), p_inc, rtol=1e-4)


# ---------------------------------------------------------------------------
# C11: Differentiable geometric ray kernels
# ---------------------------------------------------------------------------


def test_c11_intersect_plane_and_citardauq_conic():
    # Plane intersection and grazing rejection
    X = np.array([[0.0, 0.0, -10 * mm], [1 * mm, 0.0, -10 * mm]])
    d = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    t, X_hit, valid = intersect_plane(X, d, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert bool(valid[0]) is True
    assert bool(valid[1]) is False
    np.testing.assert_allclose(float(t[0]), 10 * mm, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(X_hit[0]), [0.0, 0.0, 0.0], atol=1e-15)

    # Conic cases: dz > 0, dz < 0, c -> 0, dz == 0 across sphere/paraboloid/ellipsoid/hyperboloid
    cases = [
        # (X, d, c, kappa)
        (np.array([5 * mm, 2 * mm, -20 * mm]), np.array([0.05, -0.02, 1.0]), 1.0 / (50 * mm), 0.0),      # dz > 0 sphere
        (np.array([5 * mm, 2 * mm, +20 * mm]), np.array([0.05, -0.02, -1.0]), 1.0 / (50 * mm), -1.0),    # dz < 0 paraboloid
        (np.array([3 * mm, -4 * mm, -15 * mm]), np.array([0.02, 0.01, 1.0]), 1e-10, -0.5),               # c -> 0 ellipsoid
        (np.array([4 * mm, 1 * mm, 12 * mm]), np.array([0.1, -0.05, -1.0]), -1.0 / (40 * mm), -1.8),     # dz < 0 hyperboloid
        (np.array([-10.0, 0.0, 0.5]), np.array([1.0, 0.0, 0.0]), 0.1, 0.0),                              # dz == 0 exact
    ]
    for X0, d_raw, c, kappa in cases:
        d0 = d_raw / np.linalg.norm(d_raw)
        t_c, X_h, v_c = intersect_conic(X0, d0, c, kappa)
        assert bool(v_c) is True
        xh, yh, zh = np.asarray(X_h, dtype=np.float64)
        res = c * (xh * xh + yh * yh + (1.0 + kappa) * zh * zh) - 2.0 * zh
        np.testing.assert_allclose(res, 0.0, atol=1e-13 * max(1.0, abs(c) * (xh * xh + yh * yh)))
        np.testing.assert_allclose(np.asarray(X_h), X0 + float(t_c) * d0, rtol=1e-13, atol=1e-14)

    # Exact flat-limit derivative dt/dc at c = 0
    X_flat = xp.array([3 * mm, 4 * mm, -10 * mm])
    d_flat = xp.array([0.0, 0.0, 1.0])
    dt_dc = float(grad(lambda c_v: intersect_conic(X_flat, d_flat, c_v, -0.5)[0])(0.0))
    np.testing.assert_allclose(dt_dc, 0.5 * ((3 * mm) ** 2 + (4 * mm) ** 2), rtol=1e-12)


def test_c11_asphere_implicit_first_and_second_derivatives():
    # Single asphere hit + Hessian vs finite differences & §4.6 item 4 formula
    def t_fn(params):
        ox, oy, dx_raw, c, kappa, a4 = params
        X = xp.stack([ox, oy, -15.0 * mm])
        dy = 0.04
        dz = xp.sqrt(1.0 - dx_raw * dx_raw - dy * dy)
        d = xp.stack([dx_raw, dy, dz])
        t, _, _ = intersect_asphere(X, d, c, kappa, (a4,))
        return t

    p0 = xp.array([4.0 * mm, -2.0 * mm, 0.08, 1.0 / (40.0 * mm), -0.6, 5.0e3])
    t0, X_hit, valid = intersect_asphere(
        xp.array([4.0 * mm, -2.0 * mm, -15.0 * mm]),
        xp.array([0.08, 0.04, np.sqrt(1.0 - 0.08**2 - 0.04**2)]),
        1.0 / (40.0 * mm),
        -0.6,
        (5.0e3,),
    )
    assert bool(valid) is True
    sag0, _, _ = asphere_sag_and_grad(X_hit[0], X_hit[1], 1.0 / (40.0 * mm), -0.6, (5.0e3,))
    np.testing.assert_allclose(float(X_hit[2] - sag0), 0.0, atol=1e-14)

    # First derivative check
    g_ad = np.asarray(grad(t_fn)(p0), dtype=np.float64)
    steps = np.array([1e-6, 1e-6, 1e-6, 1e-4, 1e-5, 1.0])
    g_fd = np.zeros_like(g_ad)
    for i, h in enumerate(steps):
        dp = np.zeros_like(g_ad)
        dp[i] = h
        g_fd[i] = (float(t_fn(p0 + dp)) - float(t_fn(p0 - dp))) / (2.0 * h)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-10)

    # Second derivative (Hessian) check on normalized coordinates
    scales = np.array([1e-3, 1e-3, 0.05, 10.0, 0.5, 1e3])

    def t_scaled(u):
        return t_fn(p0 + u * scales)

    u0 = xp.zeros(6)
    H_ad = np.asarray(hessian(t_scaled)(u0), dtype=np.float64)
    H_fd = _central_fd_hessian(t_scaled, u0, eps=1e-4)
    np.testing.assert_allclose(H_ad, H_fd, rtol=1e-4, atol=1e-8)

    # Verify directly against explicit §4.6 item 4 implicit-function formula
    t_star = float(t0)

    def F_fixed_t(t_val, u):
        p = p0 + u * scales
        ox, oy, dx_raw, c, kappa, a4 = p[0], p[1], p[2], p[3], p[4], p[5]
        dy = 0.04
        dz = xp.sqrt(1.0 - dx_raw * dx_raw - dy * dy)
        xh = ox + t_val * dx_raw
        yh = oy + t_val * dy
        zh = -15.0 * mm + t_val * dz
        sag, _, _ = asphere_sag_and_grad(xh, yh, c, kappa, (a4,))
        return zh - sag

    F_t = float(grad(lambda tv: F_fixed_t(tv, u0))(t_star))
    F_tt = float(grad(grad(lambda tv: F_fixed_t(tv, u0)))(t_star))
    F_u = np.asarray(grad(lambda u: F_fixed_t(t_star, u))(u0), dtype=np.float64)
    F_tu = np.asarray(grad(lambda u: grad(lambda tv: F_fixed_t(tv, u))(t_star))(u0), dtype=np.float64)
    F_uu = np.asarray(hessian(lambda u: F_fixed_t(t_star, u))(u0), dtype=np.float64)
    dt_imp, H_imp = implicit_intersection_derivs(F_t, F_u, F_tt, F_tu, F_uu)
    np.testing.assert_allclose(np.asarray(grad(t_scaled)(u0)), np.asarray(dt_imp), rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(H_ad, np.asarray(H_imp), rtol=1e-10, atol=1e-12)


def test_c11_multi_surface_hessian_and_snell_and_mask():
    # Two-surface aspheric doublet: exact 1st & 2nd derivatives of final ray height
    def trace_two_aspheres(u):
        c1 = 1.0 / (35.0 * mm) + 2.0 * u[0]
        a4_1 = 2.0e3 + 5.0e2 * u[1]
        c2 = -1.0 / (45.0 * mm) + 2.0 * u[2]
        a4_2 = -1.0e3 + 5.0e2 * u[3]

        X = xp.array([6.0 * mm, 2.0 * mm, -5.0 * mm])
        d = xp.array([0.0, 0.0, 1.0])
        N_ref = xp.array([0.0, 0.0, 1.0])

        # Surface 1: air -> glass (1.55)
        _, X1, _ = intersect_asphere(X, d, c1, -0.3, (a4_1,))
        _, hx1, hy1 = asphere_sag_and_grad(X1[0], X1[1], c1, -0.3, (a4_1,))
        N1 = xp.stack([-hx1, -hy1, 1.0 + 0.0 * hx1])
        N1 = N1 / xp.sqrt(xp.sum(N1 * N1))
        d1, _, _ = snell_vector(d, N1, 1.0, 1.55)

        # Shift into surface 2 frame (thickness = 8 mm)
        X1_s2 = xp.stack([X1[0], X1[1], X1[2] - 8.0 * mm])
        _, X2, _ = intersect_asphere(X1_s2, d1, c2, 0.2, (a4_2,))
        _, hx2, hy2 = asphere_sag_and_grad(X2[0], X2[1], c2, 0.2, (a4_2,))
        N2 = xp.stack([-hx2, -hy2, 1.0 + 0.0 * hx2])
        N2 = N2 / xp.sqrt(xp.sum(N2 * N2))
        d2, _, _ = snell_vector(d1, N2, 1.55, 1.0)

        # Propagate to detector plane 25 mm past surface 2
        _, X3, _ = intersect_plane(X2, d2, xp.array([0.0, 0.0, 25.0 * mm]), N_ref)
        return X3[0]

    u0 = xp.zeros(4)
    g_ad = np.asarray(grad(trace_two_aspheres)(u0), dtype=np.float64)
    g_fd = _central_fd(trace_two_aspheres, u0, eps=1e-6)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-11)

    H_ad = np.asarray(hessian(trace_two_aspheres)(u0), dtype=np.float64)
    H_fd = _central_fd_hessian(trace_two_aspheres, u0, eps=1e-4)
    np.testing.assert_allclose(H_ad, H_fd, rtol=1e-4, atol=1e-8)

    # Vector Snell law + TIR check
    d_inc = np.array([np.sin(30 * deg), 0.0, np.cos(30 * deg)])
    N = np.array([0.0, 0.0, 1.0])
    d_t, d_r, tir = snell_vector(d_inc, N, 1.0, 1.5)
    assert bool(tir) is False
    np.testing.assert_allclose(np.linalg.norm(d_t), 1.0, rtol=1e-14)
    np.testing.assert_allclose(1.0 * d_inc[0], 1.5 * float(d_t[0]), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(d_r), [d_inc[0], 0.0, -d_inc[2]], rtol=1e-14)

    d_tir = np.array([np.sin(55 * deg), 0.0, np.cos(55 * deg)])
    _, d_rt, is_tir = snell_vector(d_tir, N, 1.5, 1.0)
    assert bool(is_tir) is True
    np.testing.assert_allclose(np.linalg.norm(d_rt), 1.0, rtol=1e-14)

    # ray_mask_deflect evanescent kick flagged invalid
    d_ok, v_ok = ray_mask_deflect(np.array([0.0, 0.0, 1.0]), 1.0, 500 * nm, 0.2 * (2 * np.pi / (500 * nm)), 0.0)
    assert bool(v_ok) is True
    np.testing.assert_allclose(np.linalg.norm(d_ok), 1.0, rtol=1e-14)
    d_ev, v_ev = ray_mask_deflect(np.array([0.0, 0.0, 1.0]), 1.0, 500 * nm, 1.2 * (2 * np.pi / (500 * nm)), 0.0)
    assert bool(v_ev) is False
    assert float(d_ev[2]) == 0.0


# ---------------------------------------------------------------------------
# End-to-end Ray / RayBundle / RayFamily + thick aspheric lens + folded mirror
# ---------------------------------------------------------------------------


def test_ray_and_ray_bundle_features_and_coating():
    wl = 550 * nm
    # Single Ray preserved through RayFamily
    r0 = Ray.from_angle(x=1 * mm, theta=0.05, y=0.0, phi=0.0, wavelength=wl, jones=[1.0, 0.0])
    sys_r = dx.System(source=r0, ambient_n=1.0)
    sys_r.add(Space(d=20 * mm, n=1.0))
    res_r = sys_r.build(model=RAY_FAMILY).run()
    assert isinstance(res_r.final, Ray)
    np.testing.assert_allclose(float(res_r.final.x), 1 * mm + 20 * mm * np.tan(0.05), rtol=1e-12)
    np.testing.assert_allclose(float(res_r.final.opl), 20 * mm / np.cos(0.05), rtol=1e-12)

    # RayBundle factories + Aperture clipping + ThinLens phase-gradient focusing
    bundle = RayBundle.parallel(radius=4 * mm, count=9, wavelength=wl, jones=[1.0, 0.0])
    f_lens = 50 * mm
    sys_b = dx.System(source=bundle, ambient_n=1.0)
    sys_b.add(Aperture(radius=2.5 * mm), z=5 * mm)
    sys_b.add(ThinLens(f=f_lens), z=5 * mm)
    sys_b.add(Plane(label="focus"), d=f_lens)
    res_b = sys_b.build(record="all").run()
    out_b = res_b.final
    assert isinstance(out_b, RayBundle)
    # Only |x| <= 2.5 mm survive (indices 2..6: -2, -1, 0, 1, 2 mm -> 5 rays)
    assert int(np.sum(np.asarray(out_b.valid))) == 5
    np.testing.assert_allclose(float(out_b.total_power), 5.0, rtol=1e-12)
    # Paraxial thin lens focuses rays near axis to small spot at z = f
    assert float(out_b.spot_radius) < 5 * um

    # RayBundle.grid & RayBundle.converging
    bg = RayBundle.grid(width=4 * mm, count=(3, 3), wavelength=wl)
    assert bg.size == 9
    bc = RayBundle.converging(radius=2 * mm, focus=40 * mm, count=5)
    sys_c = dx.System(source=bc, ambient_n=1.0)
    sys_c.add(Space(d=40 * mm, n=1.0))
    res_c = sys_c.build().run()
    np.testing.assert_allclose(float(res_c.final.spot_radius), 0.0, atol=1e-13)

    # RayBundle with quarter-wave AR Coating collapses via Redheffer S-matrix
    n_sub = 1.5
    n_ar = np.sqrt(n_sub)
    d_ar = wl / (4.0 * n_ar)
    bundle_ar = RayBundle.parallel(radius=1 * mm, count=3, wavelength=wl, jones=[1.0, 0.0])
    sys_ar = dx.System(source=bundle_ar, ambient_n=1.0)
    sys_ar.add(Coating([(n_ar, d_ar)], ambient_n=1.0, substrate_n=n_sub, label="ar"), z=5 * mm)
    sys_ar.add(Space(d=10 * mm, n=n_sub))
    res_ar = sys_ar.build(record="all").run()
    np.testing.assert_allclose(float(res_ar.final.total_power), 3.0, rtol=1e-12)


def test_3d_thick_aspheric_lens_and_folded_mirror_optimization():
    wl = 1064 * nm
    bundle = RayBundle.grid(width=8 * mm, count=(5, 5), wavelength=wl)

    # Thick aspheric lens: front asphere (variable curvature & a4), glass thickness 6 mm,
    # flat back surface, followed by a 45-degree folded flat mirror and detector.
    front_surf = Asphere(c=1.0 / (50 * mm), kappa=-0.5, coeffs=(0.0,))
    front_surf.c.variable(bounds=(1.0 / (120 * mm), 1.0 / (20 * mm)))
    front_surf.coeffs[0].variable(bounds=(-1e5, 1e5))

    front = Interface(n1=1.0, n2=1.52, surface=front_surf, label="front")
    body = Space(d=6 * mm, n=1.52, label="glass")
    back = Interface(n1=1.52, n2=1.0, label="back")
    fold = Mirror(reflectivity=1.0, label="fold_mirror")
    det = Plane(label="det")

    d_to_mirror = 30 * mm
    d_to_det = 45 * mm  # Total back distance from lens back vertex = 75 mm

    sys = dx.System(source=bundle, ambient_n=1.0)
    sys.add(front, z=10 * mm)
    sys.add(body)
    sys.add(back)
    sys.add(fold, d=d_to_mirror, angle=45 * deg)
    sys.add(det, d=d_to_det)

    sim = sys.build(record="all")
    r_init = float(sim.run()[det].after.spot_radius)

    solver = dx.Solver(sim)
    solver.target(value=sim.symbolic[det].after.spot_radius, target=0.0)
    sol = solver.solve(optimizer="scipy")
    assert sol.success

    r_opt = float(sol.run()[det].after.spot_radius)
    assert r_opt < 0.05 * r_init
    assert r_opt < 50 * um

    # Confirm folded detector frame is centered along -x from the 45-deg mirror
    det_frame = sol.run()[det].frame
    np.testing.assert_allclose(float(det_frame.x), -d_to_det, atol=1e-12)
    np.testing.assert_allclose(float(det_frame.z), 10 * mm + 6 * mm + d_to_mirror, atol=1e-12)


def test_review_fixes_fresnel_plane_wave_and_rays():
    wl = 633 * nm
    k0 = 2.0 * np.pi / wl

    # 1. bare_fresnel_cartesian t_p with complex n1 and AD over complex scalar
    n1_c = 1.4 + 0.2j
    n2_r = 1.5
    th = 30.0 * deg
    k_c = np.array([n1_c * k0 * np.sin(th), 0.0, n1_c * k0 * np.cos(th)])
    E_p = np.array([np.cos(th), 0.0, -np.sin(th)])
    N = np.array([0.0, 0.0, 1.0])
    _, _, _, _, diag_c = bare_fresnel_cartesian(E_p, k_c, N, n1_c, n2_r)
    K0, K1 = complex(diag_c["K0"]), complex(diag_c["K1"])
    denom_p = (n2_r * k0) ** 2 * K0 + (n1_c * k0) ** 2 * K1
    tp_expected = (2.0 * n1_c * n2_r * k0 * k0 * K0) / denom_p
    np.testing.assert_allclose(complex(diag_c["t_p"]), tp_expected, rtol=1e-12)

    def complex_ad_loss(n2_v):
        n1_v = (1.4 + 0.1j) + 0.0 * n2_v
        kv = xp.stack([n1_v * k0 * np.sin(th), 0.0 * n2_v, n1_v * k0 * np.cos(th)])
        ev = xp.array([np.cos(th), 0.0, -np.sin(th)])
        et, _, _, _, _ = bare_fresnel_cartesian(ev, kv, xp.array([0.0, 0.0, 1.0]), n1_v, n2_v)
        return xp.real(xp.sum(et * xp.conj(et)))

    assert np.isfinite(float(grad(complex_ad_loss)(1.5)))

    # 2. PlaneWave sample_field includes carrier and jones; Reflect has PEC -1 and safe grad at refl=0
    pw_car = PlaneWave(wavelength=wl, kx=0.0, ky=0.0, amplitude=2.0, jones=[0.6, 0.8j], carrier=0.75, n=1.0).numeric()
    sampled = np.asarray(pw_car.sample_field(0.0, 0.0))
    assert sampled.shape == (2,)
    np.testing.assert_allclose(sampled, 2.0 * np.exp(1j * 0.75) * np.array([0.6, 0.8j]), rtol=1e-12)

    pw_s = PlaneWave(wavelength=wl, kx=0.0, ky=0.0, amplitude=1.0, jones=None, n=1.0)
    sys_prop = dx.System(source=pw_s, ambient_n=1.0)
    sys_prop.add(Space(d=10 * mm))
    sys_prop.add(Mirror(reflectivity=1.0))
    res_prop = sys_prop.build(record="all").run()
    assert float(res_prop.final.carrier) > 0.0
    np.testing.assert_allclose(complex(res_prop.final.amplitude), -1.0, rtol=1e-12)

    refl_p = dx.Parameter(value=0.0, bounds=(0.0, 1.0), name="r", variable=True)
    sys_r0 = dx.System(source=pw_s, ambient_n=1.0)
    sys_r0.add(Mirror(reflectivity=refl_p))
    sim_r0 = sys_r0.build()
    g_r0 = float(grad(lambda th_v: xp.real(sim_r0.run(th_v).final.amplitude))(xp.array([0.0]))[0])
    assert np.isfinite(g_r0)

    # 3. PlaneWave Refract flips normal when k_local[2] < 0 (180-deg rotated interface frame)
    pw_rot = PlaneWave(wavelength=wl, kx=0.0, ky=0.0, amplitude=1.0, jones=[1.0, 0.0], n=1.0)
    iface_rot = Interface(n1=1.0, n2=1.5)
    sys_rot = dx.System(source=pw_rot, ambient_n=1.0)
    sys_rot.add(iface_rot, frame=dx.geometry.Frame(yaw=np.pi))
    res_rot = sys_rot.build().run()
    assert bool(res_rot[iface_rot].diagnostics.valid) is True
    assert float(res_rot.final.irradiance) > 0.0

    # 4. RayFamily: Reflect diagnostics valid=new_valid on miss, FlatStackNode grad_valid + d_in[..., 2] < 0,
    #    and spatially varying (2, 2, N) FieldMask
    from diffractix.elements.element import OpticalElement
    from diffractix.geometry import Sphere

    class _VaryingJonesEl(OpticalElement):
        @property
        def band_limited(self) -> bool:
            return True

        def mask(self, x, y, wavelength):
            n_pts = x.shape[0]
            o = 1.0 + 0.0 * x
            z = 0.0 * x
            row0 = xp.stack([o, z], axis=0)
            row1 = xp.stack([z, 0.5 * o], axis=0)
            out = xp.stack([row0, row1], axis=0)
            assert out.shape == (2, 2, n_pts)
            return out

    rb = RayBundle.parallel(radius=1 * mm, count=3, wavelength=wl, jones=[0.0, 1.0])
    sys_vj = dx.System(source=rb, ambient_n=1.0)
    sys_vj.add(_VaryingJonesEl())
    res_vj = sys_vj.build().run()
    np.testing.assert_allclose(float(res_vj.final.total_power), 3.0 * 0.25, rtol=1e-12)

    # Missed convex mirror sets Reflect diagnostics.valid = False
    r_miss = Ray(x=20.0 * mm, y=0.0, z=-5.0 * mm, dx=0.0, dy=0.0, dz=1.0)
    mir_miss = Mirror(surface=Sphere(R=5.0 * mm))
    sys_miss = dx.System(source=r_miss, ambient_n=1.0)
    sys_miss.add(mir_miss, z=0.0)
    res_miss = sys_miss.build(record="all").run()
    assert res_miss[mir_miss].diagnostics.valid is False

    # FlatStackNode with d_in[..., 2] < 0 and grad_valid metric
    rb_back = RayBundle.parallel(radius=1 * mm, count=3, wavelength=wl, jones=[1.0, 0.0], n=1.0)
    n_ar = np.sqrt(1.5)
    coat_back = Coating([(n_ar, wl / (4.0 * n_ar))], ambient_n=1.0, substrate_n=1.5)
    sys_fs = dx.System(source=rb_back, ambient_n=1.0)
    sys_fs.add(coat_back, frame=dx.geometry.Frame(yaw=np.pi))
    sim_fs = sys_fs.build(record="all")
    res_fs = sim_fs.run()
    _, fs_diag = sim_fs._stages[-1].execute(
        rb_back.numeric(),
        sim_fs._optics_program.evaluate(xp.array([])),
    )
    assert fs_diag.valid is True
    assert fs_diag.grad_valid is True
    np.testing.assert_allclose(float(res_fs.final.total_power), 3.0, rtol=1e-12)
