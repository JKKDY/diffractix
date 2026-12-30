"""Edge-case tests for the CasADi MX backend (also safe to run on Autograd/JAX)."""

from __future__ import annotations

import numpy as np

from diffractix import Field, GaussianBeam, Interface, Space, Sphere, System
from diffractix.backend import current_backend, custom_vjp, grad, xp
from diffractix.graph import Parameter
from diffractix.units import mm, nm


def test_real_imag_properties_and_complex_zero_guards():
    """Real arrays expose .real/.imag on CasADi/JAX; complex log and divide avoid NaN gradients at safe branches."""
    if current_backend() != "autograd":
        def real_prop_fn(x):
            arr = xp.array([x, 2.0 * x])
            return xp.sum(arr.real * arr.real + arr.imag * arr.imag)

        np.testing.assert_allclose(float(grad(real_prop_fn)(3.0)), 30.0, rtol=1e-6)

    def complex_ops_fn(x):
        z = x + 1j * (0.5 * x)
        w = (1.0 + 2.0j) / z
        lg = xp.log(z)
        return xp.real(w) + xp.real(lg)

    x0 = 2.0
    g_ad = float(grad(complex_ops_fn)(x0))
    eps = 1e-6
    g_fd = (float(complex_ops_fn(x0 + eps)) - float(complex_ops_fn(x0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-7)

    # Zero-guarded branch via xp.where must yield finite gradient when inactive branch hits 0+0j
    def masked_complex_div(x):
        z = xp.where(x > 0.0, x + 0.0j, 0.0 + 0.0j)
        safe_z = xp.where(x > 0.0, z, 1.0 + 0.0j)
        out = xp.where(x > 0.0, (1.0 + 0.0j) / safe_z, 0.0 + 0.0j)
        return xp.real(out)

    g_pos = float(grad(masked_complex_div)(2.0))
    np.testing.assert_allclose(g_pos, -0.25, rtol=1e-5)


def test_custom_vjp_with_tuple_arguments():
    """custom_vjp handles tuple/list containers of traced arrays in both forward and reverse modes."""
    def _fun(pair, scale):
        a, b = pair
        return a * a * scale + b * scale

    def _fwd(pair, scale):
        return _fun(pair, scale), (pair, scale)

    def _bwd(res, g):
        (a, b), scale = res
        return ((2.0 * a * scale * g, scale * g), (a * a + b) * g)

    op = custom_vjp(_fun, _fwd, _bwd)

    def loss(theta):
        return op((theta[0], theta[1]), theta[2])

    th = np.array([2.0, 3.0, 4.0])
    val = float(loss(th))
    np.testing.assert_allclose(val, (4.0 + 3.0) * 4.0, rtol=1e-12)
    g = np.asarray(grad(loss)(th), dtype=float)
    np.testing.assert_allclose(g, np.array([16.0, 4.0, 7.0]), rtol=1e-6)


def test_curved_lpia_tracing_on_current_backend():
    """Curved LPIA refraction traces and differentiates cleanly on Autograd, CasADi MX, and JAX."""
    wl = 1064 * nm
    R_p = Parameter(100 * mm, name="R").variable(bounds=(20 * mm, 500 * mm))
    g = GaussianBeam.from_waist(w0=1.0 * mm, wavelength=wl)
    f = Field(g, width=6 * mm, samples=8)

    sys = (
        System(source=f)
        .add(Interface(n1=1.0, n2=1.5, surface=Sphere(R=R_p)))
        .add(Space(d=20 * mm))
    )
    sim = sys.build()

    def obj(theta):
        res = sim.run(theta)
        return res.final.beam_width[0]

    th0 = np.array([100 * mm])
    val = float(obj(th0))
    assert np.isfinite(val) and val > 0.0
    g_ad = np.asarray(grad(obj)(th0), dtype=float)
    assert np.all(np.isfinite(g_ad)), f"Non-finite gradient on backend {current_backend()}: {g_ad}"
