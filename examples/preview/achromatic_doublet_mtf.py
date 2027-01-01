"""Achromatic Cemented Doublet Inverse Design & Polychromatic MTF Evaluation.

Compares a dispersive N-BK7 singlet against an inverse-designed N-BK7 / N-SF11
cemented achromatic doublet across Fraunhofer F, d, and C lines (486.1, 587.6,
656.3 nm), then evaluates wave-optics PSF, MTF, Zernike OPD, and Strehl ratio.
"""

from __future__ import annotations

import numpy as np

import diffractix as dx
from diffractix.elements import Aperture, Interface, Plane, Space, ThinLens
from diffractix.geometry import Conic
from diffractix.graph import Parameter
from diffractix.states import Field, PlaneWave, Polychromatic, RayBundle
from diffractix.system import System, WAVELENGTH
from diffractix.units import mm, nm, um

# Schott Sellmeier dispersion constants (C_i in m^2)
BK7_B = (1.03961212, 0.231792344, 1.01046945)
BK7_C = (0.00600069867e-12, 0.0200179144e-12, 103.560653e-12)

SF11_B = (1.73759695, 0.313747346, 1.89878101)
SF11_C = (0.013188707e-12, 0.0623068142e-12, 155.23629e-12)

WL_F = 486.1327 * nm
WL_D = 587.5618 * nm
WL_C = 656.2725 * nm
FDC_LINES = (WL_F, WL_D, WL_C)


def paraxial_focus_offset(bundle: RayBundle) -> float:
    """Estimate paraxial axial focus offset [m] relative to the detector plane."""
    X = np.asarray(bundle.X, dtype=np.float64)
    d = np.asarray(bundle.d, dtype=np.float64)
    slope = np.abs(d[:, 0])
    nz = np.where(slope > 1e-6)[0]
    inner = nz[np.argsort(slope[nz])[:2]]
    return float(np.mean(-X[inner, 0] * d[inner, 2] / d[inner, 0]))


def main() -> None:
    n_bk7 = dx.sellmeier(BK7_B, BK7_C)
    n_sf11 = dx.sellmeier(SF11_B, SF11_C)

    n_bk7_f = float(n_bk7.evaluate(bindings={WAVELENGTH.key: WL_F}))
    n_bk7_d = float(n_bk7.evaluate(bindings={WAVELENGTH.key: WL_D}))
    n_bk7_c = float(n_bk7.evaluate(bindings={WAVELENGTH.key: WL_C}))
    n_sf11_d = float(n_sf11.evaluate(bindings={WAVELENGTH.key: WL_D}))

    print("Schott Glass Dispersion (Sellmeier):")
    print(f"  N-BK7  : n_F={n_bk7_f:.5f}, n_d={n_bk7_d:.5f}, n_C={n_bk7_c:.5f}")
    print(f"  N-SF11 : n_d={n_sf11_d:.5f}")

    # -----------------------------------------------------------------------
    # Part 1: Monochromatic N-BK7 Singlet across F/d/C lines
    # -----------------------------------------------------------------------
    pupil_radius = 4.0 * mm
    source_rays = Polychromatic(RayBundle.parallel(pupil_radius, 11), wavelengths=FDC_LINES)

    r1_singlet = (n_bk7_d - 1.0) * 100.0 * mm
    d_singlet = 4.0 * mm
    bfl_singlet = 100.0 * mm - d_singlet / n_bk7_d

    s_front = Interface(n1=1.0, n2=n_bk7, R=r1_singlet, label="singlet_front")
    s_back = Interface(n1=n_bk7, n2=1.0, label="singlet_back")
    s_det = Plane(label="singlet_det")

    sys_singlet = System(
        s_front,
        Space(d=d_singlet, n=n_bk7),
        s_back,
        Space(d=bfl_singlet, n=1.0),
        s_det,
        source=source_rays,
        ambient_n=1.0,
    )
    res_singlet = sys_singlet.build(record="all").run()
    spot_singlet = float(res_singlet.final.spot_radius)
    dz_s = [paraxial_focus_offset(ch.final) for ch in res_singlet.by_wavelength]
    shift_singlet = abs(dz_s[2] - dz_s[0])

    # -----------------------------------------------------------------------
    # Part 2: Inverse Design of an Achromatic Cemented Doublet
    # -----------------------------------------------------------------------
    c1 = Parameter(1.0 / (65.0 * mm), name="c1").variable(bounds=(1.0 / (200.0 * mm), 1.0 / (20.0 * mm)))
    c2 = Parameter(-1.0 / (55.0 * mm), name="c2").variable(bounds=(-1.0 / (15.0 * mm), -1.0 / (200.0 * mm)))
    c3 = Parameter(-1.0 / (140.0 * mm), name="c3").variable(bounds=(-1.0 / (20.0 * mm), 1.0 / (100.0 * mm)))

    d_front = Interface(n1=1.0, n2=n_bk7, surface=Conic(c=c1), label="doublet_front")
    d_mid = Interface(n1=n_bk7, n2=n_sf11, surface=Conic(c=c2), label="doublet_cement")
    d_back = Interface(n1=n_sf11, n2=1.0, surface=Conic(c=c3), label="doublet_back")
    d_det = Plane(label="doublet_det")

    sys_doublet = System(
        d_front,
        Space(d=4.0 * mm, n=n_bk7),
        d_mid,
        Space(d=2.5 * mm, n=n_sf11),
        d_back,
        Space(d=96.0 * mm, n=1.0),
        d_det,
        source=source_rays,
        ambient_n=1.0,
    )
    sim_doublet = sys_doublet.build(record="all")
    init_doublet = sim_doublet.run()

    sol = (
        dx.Solver(sim_doublet)
        .target(
            value=sim_doublet.symbolic.final.spot_radius,
            target=0.0,
            scale=10.0 * um,
            label="Polychromatic RMS spot",
        )
        .solve(optimizer="scipy", method="SLSQP")
    )
    opt_doublet = sol.run()

    spot_init = float(init_doublet.final.spot_radius)
    spot_doublet = float(opt_doublet.final.spot_radius)
    dz_d = [paraxial_focus_offset(ch.final) for ch in opt_doublet.by_wavelength]
    shift_doublet = abs(dz_d[2] - dz_d[0])

    print(f"\nSolver: success={sol.success}, iters={sol.iterations}, "
          f"initial spot={spot_init / um:.2f} um -> optimized={spot_doublet / um:.2f} um")
    print(f"Optimized radii: R1={1.0 / float(sol.value(c1)) / mm:.2f} mm, "
          f"R2={1.0 / float(sol.value(c2)) / mm:.2f} mm, "
          f"R3={1.0 / float(sol.value(c3)) / mm:.2f} mm")

    # -----------------------------------------------------------------------
    # Part 3: Wave-Optics Field PSF, MTF, Zernike OPD, and Strehl Ratio
    # -----------------------------------------------------------------------
    # 3a. RayBundle Zernike OPD (exit-pupil chromatic defocus |c_{2,0}(F) - c_{2,0}(C)|)
    grid_rays = Polychromatic(RayBundle.grid(width=2.0 * pupil_radius, count=(9, 9)), wavelengths=FDC_LINES)
    res_s_grid = System(
        s_front, Space(d=d_singlet, n=n_bk7), s_back,
        source=grid_rays, ambient_n=1.0,
    ).build(record="all").run()
    res_d_grid = System(
        Interface(n1=1.0, n2=n_bk7, surface=Conic(c=float(sol.value(c1)))),
        Space(d=4.0 * mm, n=n_bk7),
        Interface(n1=n_bk7, n2=n_sf11, surface=Conic(c=float(sol.value(c2)))),
        Space(d=2.5 * mm, n=n_sf11),
        Interface(n1=n_sf11, n2=1.0, surface=Conic(c=float(sol.value(c3)))),
        source=grid_rays, ambient_n=1.0,
    ).build(record="all").run()

    z_s_F, nm_list = res_s_grid.by_wavelength[0].final.zernike(pupil_radius, max_order=4)
    z_s_C, _ = res_s_grid.by_wavelength[2].final.zernike(pupil_radius, max_order=4)
    z_d_F, _ = res_d_grid.by_wavelength[0].final.zernike(pupil_radius, max_order=4)
    z_d_C, _ = res_d_grid.by_wavelength[2].final.zernike(pupil_radius, max_order=4)
    idx_defocus = nm_list.index((2, 0))
    d_c20_singlet = abs(float(z_s_F[idx_defocus]) - float(z_s_C[idx_defocus]))
    d_c20_doublet = abs(float(z_d_F[idx_defocus]) - float(z_d_C[idx_defocus]))

    # 3b. Wave-optics Field Strehl (at actual F/12.5 pupil) & focal-plane MTF (scaled to f=25 mm)
    # Pupil-plane Field carrying residual chromatic defocus OPD relative to f = 100 mm
    dx_p = (2.5 * pupil_radius) / 48
    c_p = (-1.25 * pupil_radius) + np.arange(48, dtype=np.float64) * dx_p
    Xp, Yp = np.meshgrid(c_p, c_p, indexing="xy")
    r2_p = Xp * Xp + Yp * Yp
    in_p = r2_p <= (pupil_radius * pupil_radius)

    def eval_pupil_strehl(dz_list: list[float]) -> tuple[float, float]:
        strehls = []
        for wl_i, dz_i in zip(FDC_LINES, dz_list, strict=True):
            k_i = 2.0 * np.pi / wl_i
            f_i = 100.0 * mm + dz_i
            opd_res = -0.5 * r2_p * (1.0 / f_i - 1.0 / (100.0 * mm))
            psi_p = np.where(in_p, np.exp(1j * k_i * opd_res), 0.0)[None, None, :, :]
            fld_p = Field(psi=psi_p, x=c_p, y=c_p, wavelength=wl_i, n=1.0)
            strehls.append(float(fld_p.strehl(pupil_radius)))
        return strehls[0], strehls[1]

    st_f_s, st_d_s = eval_pupil_strehl(dz_s)
    st_f_d, st_d_d = eval_pupil_strehl(dz_d)

    focal_w = 25.0 * mm
    r_w = 0.5 * mm
    width_w = 1.4 * mm
    samples_w = 96

    def eval_focal_mtf(dz_list: list[float]) -> tuple[float, float]:
        focal_fields = []
        for wl_i, dz_i in zip(FDC_LINES, dz_list, strict=True):
            f_i = focal_w + dz_i
            res_ch = System(
                Aperture(radius=r_w),
                ThinLens(f=f_i),
                Space(d=focal_w),
                source=Field(PlaneWave(kx=0.0, ky=0.0, wavelength=wl_i, n=1.0), width=width_w, samples=samples_w),
                ambient_n=1.0,
            ).build().run()
            focal_fields.append(res_ch.final)
        f_cutoff_d = (2.0 * r_w) / (WL_D * focal_w)
        fx_f, mtf_f_x, _, _ = focal_fields[0].mtf_slices()
        idx_f = int(np.argmin(np.abs(np.asarray(fx_f) - 0.35 * f_cutoff_d)))
        poly_foc = Polychromatic(states=focal_fields, weights=(0.25, 0.5, 0.25))
        fx, mtf_x, _, _ = poly_foc.mtf_slices()
        idx_mid = int(np.argmin(np.abs(np.asarray(fx) - 0.35 * f_cutoff_d)))
        return float(mtf_f_x[idx_f]), float(mtf_x[idx_mid])

    mtf_f_s, mtf_mid_s = eval_focal_mtf(dz_s)
    mtf_f_d, mtf_mid_d = eval_focal_mtf(dz_d)

    # -----------------------------------------------------------------------
    # Comparison Table
    # -----------------------------------------------------------------------
    print(f"\n{'Metric':<34} {'BK7 Singlet':>14} {'Achromat':>14} {'Improvement':>12}")
    print("-" * 78)
    print(f"{'Polychromatic RMS spot [um]':<34} {spot_singlet / um:>14.2f} {spot_doublet / um:>14.2f} "
          f"{spot_singlet / max(spot_doublet, 1e-12):>11.1f}x")
    print(f"{'F-C axial focal shift [mm]':<34} {shift_singlet / mm:>14.3f} {shift_doublet / mm:>14.4f} "
          f"{shift_singlet / max(shift_doublet, 1e-12):>11.1f}x")
    print(f"{'Ray Zernike |d_c20(F-C)| [um]':<34} {d_c20_singlet / um:>14.3f} {d_c20_doublet / um:>14.4f} "
          f"{d_c20_singlet / max(d_c20_doublet, 1e-12):>11.1f}x")
    print(f"{'Field Strehl @ F-line (486 nm)':<34} {st_f_s:>14.4f} {st_f_d:>14.4f} {'-':>12}")
    print(f"{'Field Strehl @ d-line (588 nm)':<34} {st_d_s:>14.4f} {st_d_d:>14.4f} {'-':>12}")
    print(f"{'Field F-line MTF @ 0.35 f_c':<34} {mtf_f_s:>14.4f} {mtf_f_d:>14.4f} "
          f"{mtf_f_d / max(mtf_f_s, 1e-12):>11.2f}x")
    print(f"{'Polychromatic MTF @ 0.35 f_c':<34} {mtf_mid_s:>14.4f} {mtf_mid_d:>14.4f} "
          f"{mtf_mid_d / max(mtf_mid_s, 1e-12):>11.2f}x")


if __name__ == "__main__":
    main()
