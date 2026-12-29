"""Grey emission to space against black bodies and a source linear in optical depth."""

import numpy as np
import pytest

from climt_fv.grey import Grey, optical_depth, outgoing

G0 = 9.8
GREY = Grey(kappa_vap=.1, tau_background=1.2, stefan_boltzmann=5.67e-8)


def test_optical_depth_of_uniform_vapour():
    """tau = (kappa q / g0 + tau_background / p_s) p at every level, the air above the top level included."""
    p = np.geomspace(10., 1e5, 21)
    expected = (.1 * .01 / G0 + 1.2 / 1e5) * p
    np.testing.assert_allclose(optical_depth(np.full(21, .01), p, GREY, G0), expected, rtol=1e-14)


def test_isothermal_air_emits_as_a_black_body():
    emission = outgoing(np.full(61, 270.), np.linspace(0., .02, 61), np.geomspace(1., 1e5, 61), GREY, G0)
    assert emission == pytest.approx(5.67e-8 * 270.**4, rel=1e-14)


def test_linear_source_and_second_order():
    """sigma T^4 = 100 + 150 tau over a ground at the air's temperature: 100 + 150 (1 - exp(-tau_s))."""
    def error(levels):
        p = np.linspace(0., 1e5, levels)
        T = ((100. + 150. * 1.2 * p / 1e5) / 5.67e-8)**.25
        return abs(outgoing(T, 0 * p, p, GREY, G0) - (100. + 150. * (1. - np.exp(-1.2))))
    errors = np.array([error(levels) for levels in (41, 81, 161)])
    assert errors[0] < .01
    ratios = errors[:-1] / errors[1:]
    assert np.all((3.9 < ratios) & (ratios < 4.1)), ratios


def test_columns_side_by_side():
    rng = np.random.default_rng(0)
    T, q = rng.uniform(200., 300., (61, 3)), rng.uniform(0., .02, (61, 3))
    p = np.geomspace(1., 1e5, 61)[:, None] * [.5, 1., 2.]
    together = outgoing(T, q, p, GREY, G0)
    alone = [outgoing(T[:, i], q[:, i], p[:, i], GREY, G0) for i in range(3)]
    np.testing.assert_allclose(together, alone, rtol=1e-14)     # NumPy adds a single column in another order
