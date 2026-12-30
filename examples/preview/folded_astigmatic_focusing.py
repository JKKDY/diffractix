"""Compensate oblique-mirror astigmatism in a folded Gaussian beam path.

A 1064 nm laser beam is folded 90 degrees by a concave spherical mirror at
45 degrees incidence and focused onto a fixed detector. At oblique incidence
a spherical mirror has distinct tangential and sagittal focal lengths
(f_t = R cos(theta)/2 and f_s = R / (2 cos(theta))). Adding a cylindrical lens
and optimizing its focal length together with the mirror radius eliminates the
astigmatism and brings both axes to a circular focus at the folded target.
"""

from diffractix import (
    CylindricalLens,
    GaussianBeam,
    Mirror,
    Plane,
    Solver,
    System,
    units,
)
from diffractix.units import deg, mm, nm, um

WAVELENGTH = 1064 * nm
INPUT_WAIST = 1.2 * mm
Z_MIRROR = 60 * mm
MIRROR_TO_CYL = 25 * mm
CYL_TO_TARGET = 55 * mm


# ------
# DESIGN
# ------
source = GaussianBeam.from_waist(w0=INPUT_WAIST, wavelength=WAVELENGTH)

mirror = Mirror(R=320 * mm, label="Fold mirror")
mirror.R.variable(bounds=(120 * mm, 600 * mm))

# Cylindrical lens acts along y (sagittal axis) to pull the sagittal focus onto the target.
cyl = CylindricalLens(fy=250 * mm, label="Astigmatism compensator")
cyl.fy.variable(bounds=(40 * mm, 600 * mm))

target = Plane(label="Target")

system = System(source=source)
system.add(mirror, z=Z_MIRROR, angle=45 * deg)
system.add(cyl, d=MIRROR_TO_CYL)
system.add(target, d=CYL_TO_TARGET)

simulation = system.build(record="all")
initial = simulation.run()


# ------------
# OPTIMIZATION
# ------------
solver = Solver(simulation)
sim = simulation.symbolic

# Minimize both transverse spot radii at the folded target plane so tangential
# and sagittal waists coincide on the detector.
solver.target(value=sim[target].after.wx, target=0.0, scale=50 * um, label="Tangential radius wx")
solver.target(value=sim[target].after.wy, target=0.0, scale=50 * um, label="Sagittal radius wy")

solution = solver.solve(optimizer="scipy", method="SLSQP")
optimized = solution.run()


# -------
# RESULTS
# -------
def row(label, before, after, unit=None):
    scale, symbol = (unit, unit.symbol) if unit is not None else (1.0, "")
    print(f"{label:<28} {float(before) / scale:>11.3f} {float(after) / scale:>11.3f} {symbol}")


print(f"Optimization: success={solution.success}, cost={solution.cost:.3e}, iterations={solution.iterations}")
print(f"\n{'Parameter / Observable':<28} {'Initial':>11} {'Optimized':>11}")
print("-" * 56)
row("Mirror radius R", mirror.R.value, solution.value(mirror.R), mm)
row("Cylindrical focal length fy", cyl.fy.value, solution.value(cyl.fy), mm)

before, after = initial[target].after, optimized[target].after
row("Target spot radius wx", before.wx, after.wx, um)
row("Target spot radius wy", before.wy, after.wy, um)
row("Aspect ratio wx / wy", before.wx / before.wy, after.wx / after.wy)
row("Tangential waist offset", -complex(before.qx).real, -complex(after.qx).real, mm)
row("Sagittal waist offset", -complex(before.qy).real, -complex(after.qy).real, mm)

frame = optimized[target].frame
print(f"\nFolded target frame: x={units.format(float(frame.x), mm)}, z={units.format(float(frame.z), mm)}")
