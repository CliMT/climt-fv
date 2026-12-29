"""Three steps of every model with tracers against ``tests/golden/transport.npz``, made before ``Transport``, to 1e-12
of each field's maximum.

Tracers of exactly 0 and 1 on the sphere with "colella_sekora" are the exception: rounding tips a switch in that
limiter, so they differ between machines. Before ``Transport`` a change of one rounding error in the tracers moved
them by up to 5e-3 of the maximum, and the limiter "monotone" in its place moves them by more than TIPPED."""

import numpy as np
import pytest

from tests.golden.make_transport import CASES, FILE, _hydrostatic_sphere

pytestmark = pytest.mark.filterwarnings("ignore:.*Transport:DeprecationWarning")
TIPPED = .01


def _tolerance(case, name):
    return TIPPED if case.startswith("sphere_") and "smooth" in case and name == "tracers" else 1e-12


@pytest.mark.parametrize("case", CASES)
def test_the_old_options_give_what_they_gave(case):
    new = CASES[case]()
    with np.load(FILE) as data:
        old = {key.removeprefix(f"{case}."): data[key] for key in data.files if key.startswith(f"{case}.")}
    assert sorted(new) == sorted(old)
    for name, value in old.items():
        tolerance = _tolerance(case, name) * np.max(np.abs(value))
        np.testing.assert_allclose(new[name], value, rtol=0, atol=tolerance, err_msg=name)


@pytest.mark.parametrize("polar_filter", ("winds", "fluxes"))
def test_the_wider_tolerance_still_tells_the_limiters_apart(polar_filter):
    other = _hydrostatic_sphere(polar_filter=polar_filter, limiter="colella_sekora", tracer_positive=True)["tracers"]
    with np.load(FILE) as data:
        old = data[f"sphere_{polar_filter}_smooth_positive.tracers"]
    assert np.abs(other - old).max() > 2 * TIPPED * np.abs(old).max()
