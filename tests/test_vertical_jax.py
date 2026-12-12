"""JAX parity of the 3-D split step under jit (spec §5.7.2, §5.7.3)."""

import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from climt_fv.transport import split_sweeps  # noqa: E402
from tests.helpers import numpy_vs_jax  # noqa: E402
from tests.test_vertical import _sphere_case  # noqa: E402


@pytest.mark.parametrize("reverse", [False, True])
def test_parity_3d_split_sweeps(reverse):
    grid, m, cx, cy, W = _sphere_case()
    q = m / m.max()

    def fn(m, q, cx, cy, W):
        return split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                            vertical_mass_flux=W, reverse=reverse)

    numpy_vs_jax(fn, (m, q, cx, cy, W), {})
