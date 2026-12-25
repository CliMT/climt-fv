"""The process that docs/dycore_box.md writes runs under JAX as it does on NumPy."""

import re
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import rough_state  # noqa: E402

PAGE = Path(__file__).parents[1] / "docs" / "dycore_box.md"


def test_the_pages_process_runs_under_jax():
    blocks = re.findall(r"^```python\n(.*?)^```$", PAGE.read_text(encoding="utf-8"), re.M | re.S)
    page = {}
    exec(blocks[0], page)       # the imports
    exec(next(b for b in blocks if "def processes(" in b), page)
    # far from balance: in the page's resting bubble the winds are small residuals of large forces
    config, planet = DycoreConfig((4, 1, 5), 2e3), Planet.earth()
    state, column = rough_state(config, planet, 1)
    dt = .9 * page["max_stable_dt"](state, config, planet)

    def end(start):
        return page["run"](start, config, planet, column, dt, 5, processes=page["processes"]).state

    reference, got = end(state), end(tree_map(jnp.asarray, state))
    lost = np.mean(np.sum(state.mass - reference.mass, axis=0))
    assert lost > .1                                # kg/m2: it rained; motion alone keeps the total to round-off
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(reference), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(b).max())
