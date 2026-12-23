"""Runs the Python blocks of documentation pages, so that a page cannot drift from what it claims."""

import re
from pathlib import Path

import pytest

pytest.importorskip("sympy")

DOCS = Path(__file__).parents[1] / "docs"


@pytest.mark.parametrize("page", ["dycore_equations.md"])
def test_page_runs(page):
    """The blocks run in order in one namespace; a failure reports the page's own line number."""
    path = DOCS / page
    text = path.read_text(encoding="utf-8")
    namespace = {"__name__": page}
    blocks = list(re.finditer(r"^```python\n(.*?)^```$", text, re.M | re.S))
    assert blocks
    for block in blocks:
        padding = "\n" * text.count("\n", 0, block.start(1))
        exec(compile(padding + block.group(1), str(path), "exec"), namespace)
