"""The column against Ding and Pierrehumbert (2016), ApJ 822, 24."""

import pytest

from climt_fv.column import cases, olr, threshold

pytestmark = [pytest.mark.slow, pytest.mark.gate]


def test_peak_of_thick_air():
    """They find 258 W/m2 at 320 K with 1e4 kg/m2 of dry air. Measured here: 256.5 at 318.2 K."""
    config, params = cases.ding_pierrehumbert()
    top = threshold(params, config)
    print(top)
    assert top.olr == pytest.approx(258., abs=3.) and top.t_ground == pytest.approx(320., abs=3.)


def test_limit_at_high_temperature():
    """They find 210 W/m2. Measured here: 211.5 at 420 K."""
    config, params = cases.ding_pierrehumbert()
    assert olr(420., params, config) == pytest.approx(210., abs=3.)


def test_steady_state_of_thin_air():
    """Their column with 62.1 kg/m2 of dry air is steady at 279.89 K under 208.5 W/m2. Measured here: 209.4."""
    config, params = cases.ding_pierrehumbert(62.1)
    assert olr(279.89, params, config) == pytest.approx(208.5, abs=1.5)
