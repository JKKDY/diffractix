"""The multi-station example must stay cheap to solve on the autograd backend.

There one optimizer iteration costs a backward pass per constraint row, so the
example has to be well conditioned and small. It is checked on CasADi, which takes
seconds where autograd takes minutes.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "multistation_delivery.py"

# Solving again from starts that differ by one part in 1e9 stands in for the
# rounding differences between backends and library versions.
CHECK = """
import runpy
import sys

import numpy as np

example = runpy.run_path(sys.argv[1], run_name="check")
start = np.asarray(example["simulation"]._initial_values, dtype=float)
solutions = [example["solution"]]
for seed in (1, 2):
    nudge = 1 + 1e-9 * np.random.default_rng(seed).standard_normal(start.size)
    solutions.append(example["solver"].solve(
        method=example["SOLVER_METHOD"],
        options=example["SOLVER_OPTIONS"][example["SOLVER_METHOD"]],
        x0=start * nudge,
    ))
for solution in solutions:
    assert solution.success and solution.feasible, solution.message
    assert solution.iterations <= 250, f"{solution.iterations} iterations"
count = len(solutions[0].constraints)  # 44: divergence is limited at lens surfaces only
assert count <= 50, f"{count} constraints"
"""


def test_multistation_example_solves_in_few_iterations():
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    env = dict(os.environ, DIFFRACTIX_BACKEND="casadi", PYTHONUTF8="1")
    result = subprocess.run(
        [sys.executable, "-c", CHECK, str(EXAMPLE)], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]
