"""Correct spherical aberration in a 3D thick aspheric lens with a folded mirror.

A collimated 8 mm square ray bundle at 1064 nm passes through a thick N-BK7
plano-aspheric lens, reflects 90 degrees off a flat 45-degree fold mirror, and
focuses onto a fixed detector. Optimizing the front surface curvature and
fourth-order aspheric coefficient (a4) via implicit ray-surface differentiation
collapses the spherical aberration spot by orders of magnitude.
"""

from diffractix import (
    Asphere,
    Interface,
    Mirror,
    Plane,
    RayBundle,
    Solver,
    Space,
    System,
    units,
)
from diffractix.units import deg, mm, nm, um

WAVELENGTH = 1064 * nm
N_GLASS = 1.5168
LENS_THICKNESS = 6 * mm
DIST_TO_MIRROR = 30 * mm
DIST_TO_DETECTOR = 45 * mm


# ------
# DESIGN
# ------
source = RayBundle.grid(width=8 * mm, count=(7, 7), wavelength=WAVELENGTH)

# Start with a spherical front surface (a4 = 0) and suboptimal curvature.
front_surface = Asphere(c=1.0 / (50 * mm), kappa=-0.5, coeffs=(0.0,))
front_surface.c.variable(bounds=(1.0 / (120 * mm), 1.0 / (20 * mm)))
front_surface.coeffs[0].variable(bounds=(-1e5, 1e5))

front = Interface(n1=1.0, n2=N_GLASS, surface=front_surface, label="Aspheric front")
glass = Space(d=LENS_THICKNESS, n=N_GLASS, label="N-BK7 substrate")
back = Interface(n1=N_GLASS, n2=1.0, label="Plano back")
fold = Mirror(reflectivity=1.0, label="45-deg fold mirror")
detector = Plane(label="Detector")

system = System(source=source, ambient_n=1.0)
system.add(front, z=10 * mm)
system.add(glass)
system.add(back)
system.add(fold, d=DIST_TO_MIRROR, angle=45 * deg)
system.add(detector, d=DIST_TO_DETECTOR)

simulation = system.build(record="all")
initial = simulation.run()


# ------------
# OPTIMIZATION
# ------------
solver = Solver(simulation)
sim = simulation.symbolic
solver.target(value=sim[detector].after.spot_radius, target=0.0, scale=100 * um, label="RMS spot radius")

solution = solver.solve(optimizer="scipy", method="SLSQP")
optimized = solution.run()


# -------
# RESULTS
# -------
def row(label, before, after, unit=None):
    scale, symbol = (unit, unit.symbol) if unit is not None else (1.0, "")
    print(f"{label:<28} {float(before) / scale:>12.4f} {float(after) / scale:>12.4f} {symbol}")


c_init, c_opt = float(front_surface.c.value), float(solution.value(front_surface.c))
a4_init, a4_opt = float(front_surface.coeffs[0].value), float(solution.value(front_surface.coeffs[0]))
before, after = initial[detector].after, optimized[detector].after

print(f"Optimization: success={solution.success}, cost={solution.cost:.3e}, iterations={solution.iterations}")
print(f"\n{'Parameter / Observable':<28} {'Initial':>12} {'Optimized':>12}")
print("-" * 58)
row("Front radius of curvature", 1.0 / c_init, 1.0 / c_opt, mm)
row("Aspheric coeff a4 [m^-3]", a4_init, a4_opt)
row("RMS spot radius", before.spot_radius, after.spot_radius, um)
row("Transmitted ray power", before.total_power, after.total_power)

frame = optimized[detector].frame
print(f"\nFolded detector frame: x={units.format(float(frame.x), mm)}, z={units.format(float(frame.z), mm)}")
