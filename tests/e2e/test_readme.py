"""The README quick start runs as written and prints the output shown under it."""

import contextlib
import io
import re
from pathlib import Path

import pytest

README = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")


def test_readme_quick_start_prints_its_expected_output():
    pytest.importorskip("nlopt")
    section = README.split("## Quick start", 1)[1]
    code, expected = re.findall(r"```(?:python|text)\n(.*?)```", section, flags=re.DOTALL)[:2]

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, "README.md", "exec"), {"__name__": "readme"})

    assert output.getvalue() == expected
