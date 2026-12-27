"""Runs the code blocks of the documentation pages, which hold the derivations and their checks."""

import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("sympy")

ROOT = Path(__file__).parents[1]
IMPORTS_JAX = re.compile(r"^import jax$", re.M)
PAGES = [pytest.param(page.name, marks=[pytest.mark.jax] * bool(IMPORTS_JAX.search(page.read_text(encoding="utf-8"))))
         for page in sorted((ROOT / "docs").glob("*.md"))]


@pytest.mark.parametrize("page", PAGES)
def test_page(page, monkeypatch):
    """Every ```python block, in order and in one namespace, with the page's own line numbers in a traceback."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])        # what a page adds to the path goes with it
    path = ROOT / "docs" / page
    text = path.read_text(encoding="utf-8")
    if IMPORTS_JAX.search(text):
        pytest.importorskip("jax")
    blocks = list(re.finditer(r"^```python\n(.*?)^```$", text, re.M | re.S))
    assert blocks, f"{page} has no Python block"
    namespace = {"__name__": page}
    for block in blocks:
        padding = "\n" * text.count("\n", 0, block.start(1))
        exec(compile(padding + block.group(1), str(path), "exec"), namespace)
