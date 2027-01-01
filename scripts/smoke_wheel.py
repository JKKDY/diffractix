"""Exercise the installed wheel; run with its clean venv's python -I."""
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

import diffractix
from diffractix import Plane, Ray, Solver, System, ThinLens
from diffractix.backend import current_backend


def main():
    location = Path(diffractix.__file__).resolve()
    if not location.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Imported {location} outside the clean environment {sys.prefix}.")
    for name in diffractix.__all__:
        if not hasattr(diffractix, name):
            raise RuntimeError(f"Missing public export: {name}")

    lens = ThinLens(f=0.2)
    lens.f.variable(bounds=(0.05, 0.5))
    target = Plane(label="Image plane")
    # Rays are not small-angle: a small height keeps the answers near the paraxial ones.
    system = System(source=Ray.from_angle(x=1e-3, wavelength=1064e-9))
    system.add(lens, z=0.1).add(target, z=0.2)
    simulation = system.build()
    np.testing.assert_allclose(simulation.run()[target].after.x, 0.0005, atol=1e-8)
    solution = Solver(simulation).target(
        value=lambda sim: sim[target].after.x, target=0.0, scale=0.01,
    ).solve()
    if not solution.success or not solution.feasible:
        raise RuntimeError(f"Inverse-design smoke failed: {solution.message}")
    np.testing.assert_allclose(solution.value(lens.f), 0.1, atol=1e-5)
    np.testing.assert_allclose(solution.run()[target].after.x, 0.0, atol=1e-6)
    np.testing.assert_allclose(lens.f.value, 0.2)
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from diffractix.plotting import plot_layout

        fig, ax = plot_layout(solution.run())
        if ax.figure is not fig:
            raise RuntimeError("Plot did not return its Figure and Axes.")
        plt.close(fig)
    print(f"Wheel smoke passed: diffractix {version('diffractix')} at {location}; backend={current_backend()}")


if __name__ == "__main__":
    main()
