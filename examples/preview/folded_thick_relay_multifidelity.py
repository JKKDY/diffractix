"""3D folded thick-lens relay with astigmatism compensation and multi-fidelity verification.

A 1064 nm laser beam is routed through a compact 3D folded relay consisting of:

    Source -> ThickLens (N-BK7) -> 45-deg Concave Mirror -> CylindricalLens
           -> ThickLens (N-SF11) -> Hard Aperture Stop -> Fixed Target

At 45 degrees incidence the concave spherical fold mirror introduces strong
oblique-incidence astigmatism and off-axis coma while coupling the beam size
between the two thick refractive lenses. Simultaneously optimizing six coupled
variables (four lens surface curvatures, fold-mirror curvature, and cylindrical
compensator power) under exact 3D ray tracing collapses the geometric RMS spot
by more than two orders of magnitude while respecting a laser-damage minimum
beam radius on the mirror and clear-aperture clearance at the exit pupil.

The exact same ``System`` is then verified across three physical fidelities:
1. Non-paraxial 3D geometric ray tracing (``RayBundle``),
2. 4x4 astigmatic paraxial beam propagation (``GaussianBeam``), and
3. Automatic ``GaussianBeam -> Field`` wave-optics escalation at the hard
   aperture stop with angular-spectrum diffraction to the target plane.
"""

import numpy as np

from diffractix import (
    Aperture,
    CylindricalLens,
    GaussianBeam,
    Mirror,
    Parameter,
    Plane,
    RayBundle,
    Solver,
    System,
    ThickLens,
    units,
)
from diffractix.units import deg, mm, nm, um

WAVELENGTH = 1064 * nm
N_BK7 = 1.5168
N_SF11 = 1.7545

# Fixed mechanical layout
Z_LENS1 = 10 * mm
D_TO_MIRROR = 50 * mm
D_TO_CYL = 25 * mm
D_TO_LENS2 = 20 * mm
D_TO_STOP = 5 * mm
D_TO_TARGET = 95 * mm
STOP_RADIUS = 1.0 * mm


# ------
# DESIGN
# ------
# Six coupled design variables parameterized by curvature / optical power (1/R, 1/f)
# for smooth conditioning across flat-surface transitions.
c1_front = Parameter(1.0 / (120 * mm), name="c1_front").variable(bounds=(1.0 / (350 * mm), 1.0 / (35 * mm)))
c1_back  = Parameter(-1.0 / (180 * mm), name="c1_back").variable(bounds=(-1.0 / (35 * mm), 1.0 / (50 * mm)))
c_mirror = Parameter(1.0 / (220 * mm), name="c_mirror").variable(bounds=(1.0 / (260 * mm), 1.0 / (140 * mm)))
p_cyl    = Parameter(1.0 / (400 * mm), name="p_cyl").variable(bounds=(-1.0 / (30 * mm), 1.0 / (30 * mm)))
c2_front = Parameter(1.0 / (110 * mm), name="c2_front").variable(bounds=(1.0 / (350 * mm), 1.0 / (30 * mm)))
c2_back  = Parameter(-1.0 / (160 * mm), name="c2_back").variable(bounds=(-1.0 / (30 * mm), 1.0 / (45 * mm)))
DESIGN_VARS = (c1_front, c1_back, c_mirror, p_cyl, c2_front, c2_back)

lens1  = ThickLens(d=5 * mm, n=N_BK7, R1=1.0 / c1_front, R2=1.0 / c1_back, label="N-BK7 lens 1")
fold   = Mirror(R=1.0 / c_mirror, label="45-deg fold mirror")
cyl    = CylindricalLens(fy=1.0 / p_cyl, label="Cylindrical compensator")
lens2  = ThickLens(d=4 * mm, n=N_SF11, R1=1.0 / c2_front, R2=1.0 / c2_back, label="N-SF11 lens 2")
stop   = Aperture(radius=STOP_RADIUS, label="Exit pupil")
target = Plane(label="Target")

ray_source = RayBundle.grid(width=2.8 * mm, count=(5, 5), wavelength=WAVELENGTH)

system = System(source=ray_source, ambient_n=1.0)
system.add(lens1, z=Z_LENS1)
system.add(fold, d=D_TO_MIRROR, angle=45 * deg)
system.add(cyl, d=D_TO_CYL)
system.add(lens2, d=D_TO_LENS2)
system.add(stop, d=D_TO_STOP)
system.add(target, d=D_TO_TARGET)

sim_ray = system.build(record="all")
init_ray = sim_ray.run()


# ------------
# OPTIMIZATION
# ------------
solver = Solver(sim_ray)
sym = sim_ray.symbolic

solver.target(value=sym[target].after.spot_radius, target=0.0, scale=20 * um, label="Target RMS spot")
solver.target(value=sym[fold].before.spot_radius, target=0.95 * mm, scale=0.2 * mm, weight=0.1, label="Mirror beam size")
solver.target(value=sym[stop].before.spot_radius, target=0.45 * mm, scale=0.1 * mm, weight=0.1, label="Exit pupil fill")
solver.require(sym[fold].before.spot_radius >= 0.75 * mm, label="Mirror laser-damage min radius")
solver.require(sym[stop].before.spot_radius <= 0.65 * mm, label="Exit pupil clearance")

solution = solver.solve(optimizer="scipy", method="SLSQP")
opt_ray = solution.run()


# ---------------------------
# MULTI-FIDELITY VERIFICATION
# ---------------------------
def apply_solution(sim, sol):
    vals = sim.initial_values
    for param in DESIGN_VARS:
        vals[param] = sol.value(param)
    return vals


gb_source = GaussianBeam.from_waist(w0=1.1 * mm, wavelength=WAVELENGTH, amplitude=1.0)

# Fidelity 2: Hybrid GaussianBeam -> Field escalation at the hard Aperture stop on the exact same System.
system.set_source(gb_source)
sim_wave = system.build(escalate=True, record="all")
init_wave = sim_wave.run()
opt_wave = sim_wave.run(apply_solution(sim_wave, solution))

# Fidelity 3: Unclipped 4x4 paraxial GaussianBeam reference through the same lenses and fold mirror.
paraxial_system = System(source=gb_source, ambient_n=1.0)
paraxial_system.add(lens1, z=Z_LENS1)
paraxial_system.add(fold, d=D_TO_MIRROR, angle=45 * deg)
paraxial_system.add(cyl, d=D_TO_CYL)
paraxial_system.add(lens2, d=D_TO_LENS2)
paraxial_system.add(target, d=D_TO_STOP + D_TO_TARGET)
sim_gb = paraxial_system.build(record="final")
init_gb = sim_gb.run()
opt_gb = sim_gb.run(apply_solution(sim_gb, solution))


# -------
# RESULTS
# -------
def ray_xy_rms(bundle):
    pos = np.asarray(bundle.X)
    x = pos[:, 0] - np.mean(pos[:, 0])
    y = pos[:, 1] - np.mean(pos[:, 1])
    return float(np.sqrt(np.mean(x**2))), float(np.sqrt(np.mean(y**2)))


def row(label, before, after, unit=None):
    scale, symbol = (unit, unit.symbol) if unit is not None else (1.0, "")
    print(f"{label:<32} {float(before) / scale:>11.3f} {float(after) / scale:>11.3f} {symbol}")


print(f"Optimization: success={solution.success}, cost={solution.cost:.3e}, iterations={solution.iterations}")
print(f"\n{'Design Parameter':<32} {'Initial':>11} {'Optimized':>11}")
print("-" * 60)
for label, param in (
    ("Lens 1 front radius R1", c1_front),
    ("Lens 1 back radius R2", c1_back),
    ("Fold mirror radius R_m", c_mirror),
    ("Cylindrical focal length fy", p_cyl),
    ("Lens 2 front radius R1", c2_front),
    ("Lens 2 back radius R2", c2_back),
):
    row(label, 1.0 / float(param.value), 1.0 / float(solution.value(param)), mm)

rx0, ry0 = ray_xy_rms(init_ray[target].after)
rx1, ry1 = ray_xy_rms(opt_ray[target].after)
fw0 = np.asarray(init_wave[target].after.beam_width)
fw1 = np.asarray(opt_wave[target].after.beam_width)

print(f"\n{'Multi-Fidelity Observable':<32} {'Initial':>11} {'Optimized':>11}")
print("-" * 60)
row("Ray RMS spot radius", init_ray[target].after.spot_radius, opt_ray[target].after.spot_radius, um)
row("Ray tangential RMS rx", rx0, rx1, um)
row("Ray sagittal RMS ry", ry0, ry1, um)
row("Ray mirror spot radius", init_ray[fold].before.spot_radius, opt_ray[fold].before.spot_radius, mm)
row("Ray exit-pupil spot radius", init_ray[stop].before.spot_radius, opt_ray[stop].before.spot_radius, mm)
row("Gaussian target wx", init_gb.final.wx, opt_gb.final.wx, um)
row("Gaussian target wy", init_gb.final.wy, opt_gb.final.wy, um)
row("Field diffractive wx", fw0[0], fw1[0], um)
row("Field diffractive wy", fw0[1], fw1[1], um)

p_in = float(opt_wave[lens2.back].after.power)
p_handoff = float(opt_wave[stop].before.power)
p_out = float(opt_wave[stop].after.power)
frame = opt_ray[target].frame
print(
    f"\nWave handoff ({type(opt_wave[lens2.back].after).__name__} -> "
    f"{type(opt_wave[stop].before).__name__}): "
    f"power conservation={100 * p_handoff / p_in:.2f}%, "
    f"stop transmittance={100 * p_out / p_handoff:.2f}%"
)
print(f"Folded target frame: x={units.format(float(frame.x), mm)}, z={units.format(float(frame.z), mm)}")
