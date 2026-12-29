"""The saturated column that holds its dry air, its emission and its runaway threshold."""

import warnings

import numpy as np
import pytest

from climt_fv import column
from climt_fv.column import Config, Params, Threshold, cases, olr, profile, threshold
from climt_fv.grey import Grey
from climt_fv.planet import Planet

PLANET = Planet.earth()._replace(g0=9.8)


def params(dry_mass, **changes):
    return Params(PLANET, Grey(.1, 1.2, 5.670374e-8), 3533., dry_mass, 1., 1., 4.)._replace(**changes)


def dry_air(air):
    """kg/m2 of dry air in a ``Profile``, the part above its top level included."""
    layers = (1 - .5 * (air.q[1:] + air.q[:-1])) * np.diff(air.p, axis=0)
    return (layers.sum(axis=0) + (1 - air.q[0]) * air.p[0]) / PLANET.g0


@pytest.mark.parametrize("dry_mass", [1e4, 1e3, 62.1, 1., 1e-3])
def test_holds_the_dry_air(dry_mass):
    air = profile(np.arange(260., 431., 10.), params(dry_mass))
    np.testing.assert_allclose(dry_air(air), dry_mass, rtol=1e-6)


def test_nan_where_no_column_exists():
    """At humidity .6 at least .4 of the molecules are dry air. Without the rule the column of 360 K held 52 times the
    dry air asked for, and the emission looked like one that rises to a limit."""
    t_ground, thin = np.array([280., 285., 300., 360.]), params(62.1, humidity=.6)
    air = profile(t_ground, thin)
    assert dry_air(air)[0] == pytest.approx(62.1, rel=1e-6)
    for field in (olr(t_ground, thin)[None], *air):
        assert np.isfinite(field[:, 0]).all() and np.isnan(field[:, 1:]).all()


@pytest.mark.parametrize("dry_mass", [62.1 * (1 - 1e-4), 62.1, 62.1 * (1 + 1e-4)])
def test_columns_close_to_the_last_one_are_found(dry_mass):
    """At humidity .9 the last column is over a ground of 302.2 K. Newton's method is slowest there."""
    config, given = cases.ding_pierrehumbert(dry_mass, humidity=.9, levels=240)
    air = profile(np.array([301., 302., 303.]), given, config)
    np.testing.assert_allclose(dry_air(air)[:2], dry_mass, rtol=1e-9)
    assert np.isnan(air.p[:, 2]).all()


def test_grid_converges():
    t_ground = np.array([300., 320.])
    fine = olr(t_ground, params(1e4), Config(960))
    np.testing.assert_allclose(olr(t_ground, params(1e4), Config(240)), fine, rtol=0, atol=.01)
    np.testing.assert_allclose(olr(t_ground, params(1e4), Config(120)), fine, rtol=0, atol=.06)


def test_steam_reaches_its_limit():
    emission = olr(np.arange(330., 431., 20.), params(.1))
    assert np.all(np.diff(emission) > 0) and emission[-1] - emission[0] < .5


@pytest.mark.parametrize("dry_mass, humidity", [(1e4, 1.), (62.1, 1.), (1e4, .6)])
def test_cold_trap_and_stratosphere(dry_mass, humidity):
    t_ground = np.array([280., 320.]) if humidity == 1. else np.array([320.])
    given = params(dry_mass, humidity=humidity, p_top=.1)       # at 1 Pa the thin column has not reached its skin
    air, emission = profile(t_ground, given), olr(t_ground, given)
    assert np.all(np.diff(air.q, axis=0) >= 0)
    np.testing.assert_allclose(air.T[0], (emission / 2 / 5.670374e-8)**.25, rtol=0, atol=1.)
    np.testing.assert_allclose(air.T[-1], t_ground, rtol=0, atol=1e-6)


def test_many_ground_temperatures_at_once():
    t_ground = np.array([[270., 300.], [330., 400.]])
    together = olr(t_ground, params(1e3))
    assert together.shape == (2, 2)
    for index, T in np.ndenumerate(t_ground):
        assert olr(T, params(1e3)) == pytest.approx(together[index], rel=1e-12)


def test_humidity_per_level():
    given = params(1e4, humidity=.8)
    profiled = given._replace(humidity=np.full(240, .8))
    np.testing.assert_array_equal(olr(np.array([300., 320.]), profiled, Config(240)),
                                  olr(np.array([300., 320.]), given, Config(240)))
    drier_aloft = np.where(np.arange(240) < 200, .6, .8)        # above about 150 hPa, the cold trap included
    assert olr(300., given._replace(humidity=drier_aloft), Config(240)) > olr(300., given, Config(240)) + .3


@pytest.mark.parametrize("changes, words", [
    (dict(dry_mass=0.), "dry_mass.*1e-3 kg/m2"), (dict(dry_mass=-1.), "dry_mass"), (dict(dry_mass=np.nan), "dry_mass"),
    (dict(humidity=0.), "humidity.*0"), (dict(humidity=1.2), "humidity.*1.2"),
    (dict(humidity=np.ones(479)), "479.*480"), (dict(p_top=0.), "p_top"),
    (dict(rounding=0.), "rounding"), (dict(dry_mass=np.array([1e4, 1e3])), "dry_mass.*one number"),
    (dict(dry_mass=1e-3, p_top=5e3), "5000.*p_top|p_top.*5000")])
def test_refuses(changes, words):
    for function in (olr, profile):
        with pytest.raises(ValueError, match=words):
            function(280., params(1e4)._replace(**changes))


def test_ground_without_a_temperature_is_nan():
    """Without a warning, and without a trace in the columns beside it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        emission = olr(np.array([np.nan, 0., -5., 300.]), params(1e4), Config(60))
    assert np.isnan(emission[:3]).all() and emission[3] == pytest.approx(olr(300., params(1e4), Config(60)), rel=1e-12)


def test_public_names():
    assert set(column.__all__) <= set(dir(column))


def test_threshold_is_the_highest():
    given = params(1e4)
    top = threshold(given, Config(240))
    assert isinstance(top, Threshold) and type(top.olr) is float
    assert olr(top.t_ground, given, Config(240)) == pytest.approx(top.olr, rel=1e-12)
    assert np.all(olr(top.t_ground + np.array([-3., -.1, .1, 3.]), given, Config(240)) < top.olr)


@pytest.mark.parametrize("dry_mass, humidity, expected", [
    (62.1, 1., 209.4), (1e3, 1., 228.6), (3e3, 1., 241.5), (1e4, 1., 256.5), (1e4, .6, 275.8)])
def test_threshold_grows_with_dry_air_and_dryness(dry_mass, humidity, expected):
    config, given = cases.ding_pierrehumbert(dry_mass, humidity, levels=240)
    assert threshold(given, config).olr == pytest.approx(expected, abs=.3)


def test_peak_below_the_end_of_the_column():
    """No column with this little dry air exists above 302 K, and the search must not mind."""
    config, given = cases.ding_pierrehumbert(62.1, humidity=.9, levels=240)
    top = threshold(given, config)
    assert top.olr == pytest.approx(213.15, abs=.3) and top.t_ground == pytest.approx(282., abs=2.)


def test_peak_just_below_the_end_of_the_column():
    """Here the next of the first 21 temperatures already has no column."""
    config, given = cases.ding_pierrehumbert(62.1, humidity=.8, levels=240)
    assert np.isfinite(olr(282., given, config)) and np.isnan(olr(292., given, config))
    top = threshold(given, config, between=(182., 382.))
    assert top.olr == pytest.approx(217.5, abs=.3) and top.t_ground == pytest.approx(284., abs=2.)


def test_no_peak_before_the_end_is_an_error():
    config, given = cases.ding_pierrehumbert(62.1, humidity=.6, levels=240)
    with pytest.raises(ValueError, match=r"28[12]\.\d+ K.*228\.\d.*no such column exists"):
        threshold(given, config)


@pytest.mark.parametrize("between", [(260., 300.), (330., 360.)])
def test_a_peak_outside_the_bracket_is_an_error(between):
    with pytest.raises(ValueError, match="between"):
        threshold(params(1e4), Config(120), between)


def test_steam_has_a_limit_and_no_peak():
    """The emission rises to its limit, so the search must send the reader there, not to a wider bracket alone."""
    config, given = cases.ding_pierrehumbert(1e-3, levels=120)
    with pytest.raises(ValueError, match="(?s)between.*little dry air.*limit.*olr"):
        threshold(given, config)


def test_background_fixed_per_kg_of_air():
    """Dry air raises the threshold by thinning a background of fixed optical depth. If the background absorbs a fixed
    share per kg, thick air hides the ground and more of it changes nothing."""
    config, given = cases.ding_pierrehumbert(levels=240)
    thicker = given._replace(dry_mass=2 * given.dry_mass)
    more_of_all = thicker._replace(grey=given.grey._replace(tau_background=2 * given.grey.tau_background))
    alone = threshold(given, config, (260., 380.)).olr
    assert abs(threshold(more_of_all, config, (260., 380.)).olr - alone) < .5
    assert threshold(thicker, config, (260., 380.)).olr - alone > 7.


def test_no_column_in_the_bracket_is_an_error():
    config, given = cases.ding_pierrehumbert(62.1, humidity=.6, levels=120)
    with pytest.raises(ValueError, match="1e-3 kg/m2"):
        threshold(given, config, between=(300., 360.))
