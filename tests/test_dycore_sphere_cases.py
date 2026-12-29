"""The cases of the hydrostatic sphere and the simple physics: published levels, balance, climt's numbers."""

from pathlib import Path

import numpy as np
import pytest

from climt_fv import angular_momentum as am
from climt_fv.dycore import cases as box_cases
from climt_fv.dycore.cases import simple_physics as sp
from climt_fv.dycore.cases import sphere as cases
from climt_fv.dycore.sphere import SphereConfig, air, from_winds, rows_of, tendency, totals, winds

PHYSICS = sp.SimplePhysics()


def test_the_sphere_is_imported_by_module():
    assert "sphere" not in getattr(box_cases, "__all__", ())
    assert cases.CYCLONE_PLANET.cp_vap == cases.PLANET.cp_dry


# ------------------------------------------------------------------ simple physics


def test_simple_physics_gives_climts_numbers():
    """40 random columns through climt's SimplePhysics kernel, which has constants in single precision; made by
    golden.py in docs/superpowers/specs/evidence/2026-12-25-hydrostatic-sphere."""
    with np.load(Path(__file__).parent / "golden/simple_physics.npz") as data:
        d = {key: data[key] for key in data.files}
    planet = cases.CYCLONE_PLANET
    T, q, mixing, rain = sp.columns(np.hypot(d["u"][-1], d["v"][-1]), d["T"], d["q"], d["p"], d["p_i"], float(d["dt"]),
                                    planet, PHYSICS)
    mass = np.diff(d["p_i"], axis=0) / planet.g0
    assert rain.max() > 0
    for name, got in dict(T=T, q=q, u=sp.mix_wind(mass, mixing, d["u"]), v=sp.mix_wind(mass, mixing, d["v"])).items():
        np.testing.assert_allclose(got, d[f"new.{name}"], rtol=0, atol=2e-7 * abs(d[f"new.{name}"]).max())
    np.testing.assert_allclose(rain / 1000., d["rain"], rtol=1e-10)


def test_mixing_keeps_angular_momentum_and_only_drag_takes_it():
    config, planet, column, state = cases.tropical_cyclone(12, 10)
    before = totals(state, config, planet, column)
    after = totals(sp.forcing(PHYSICS._replace(c_drag_0=0., c_drag_1=0., c_drag_max=0.))(
        state, 600., config, planet, column), config, planet, column)
    assert abs(after.wind - before.wind) < 1e-14 * before.rotation
    mixing, wind = sp.Mixing(np.full((4, 3), 7.), np.zeros(3)), np.random.default_rng(0).standard_normal((5, 3))
    np.testing.assert_allclose(sp.mix_wind(np.ones((5, 3)), mixing, wind).sum(0), wind.sum(0), atol=1e-14)


def test_simple_physics_needs_vapour_and_mixes_condensate():
    config, planet, column, state = cases.tropical_cyclone(12, 10)
    with pytest.raises(ValueError, match="needs vapour"):
        sp.forcing()(state._replace(water=()), 600., config, planet, column)
    share = np.where(np.arange(config.levels) == config.levels - 1, 1e-3, 0.)[:, None, None]    # at the ground only
    state = state._replace(v=state.v + 20., water=(state.water[0], share * state.mass))
    new = sp.forcing()(state, 600., config, planet, column)
    np.testing.assert_allclose(new.water[1].sum(0), state.water[1].sum(0), rtol=1e-14)
    lowest, next_up = (new.water[1] / new.mass)[-1], (new.water[1] / new.mass)[-2]
    assert lowest.max() < .995e-3 and next_up.min() > 1e-6 and new.water[1].min() >= 0
    even = sp.forcing()(state._replace(water=(state.water[0], 1e-3 * state.mass)), 600., config, planet, column)
    np.testing.assert_allclose(even.water[1], 1e-3 * state.mass, rtol=1e-13)
    np.testing.assert_array_equal(new.mass, state.mass)
    assert (new.water[0] != state.water[0]).any()


# ------------------------------------------------------------------ Held and Suarez


def test_held_suarez_leaves_its_own_equilibrium_alone():
    config, planet, column, state = cases.held_suarez(12, 10)
    at, sin2 = air(state, planet, column), np.sin(config.latitudes)[:, None]**2
    pn = at.p / 1e5
    wanted = np.maximum(200., (315 - 60 * sin2 - 10 * np.log(pn) * (1 - sin2)) * pn**(planet.r_dry / planet.cp_dry))
    zero = np.zeros(config.shape)
    calm = from_winds(state.mass, zero, zero[:, 1:], wanted, (), config, planet, column)
    new = cases.held_suarez_forcing(calm, 1200., config, planet, column)
    for a, b in zip(new[:4], calm[:4]):
        np.testing.assert_allclose(a, b, rtol=1e-13)
    warmer = cases.held_suarez_forcing(state, 1200., config, planet, column)
    T = air(warmer, planet, column).T
    assert (abs(T - wanted) < abs(at.T - wanted)).all()


def test_held_suarez_slows_only_the_lowest_layers():
    config, planet, column, state = cases.held_suarez(12, 10)
    u = np.full(config.shape, 10.)
    windy = from_winds(state.mass, u, u[:, 1:], np.full(config.shape, 280.), (), config, planet, column)
    new = winds(cases.held_suarez_forcing(windy, 1200., config, planet, column), config, planet)
    at = air(windy, planet, column)
    low = (at.p / at.p_i[-1])[:, 0, 0] > .7
    assert low.any() and not low.all()
    for wind in new:
        np.testing.assert_allclose(wind[~low], 10., rtol=1e-11)
        assert (wind[low] < 10.).all() and (wind[low] > 10. / (1 + 1200 / cases.DAY) - 1e-11).all()


# ------------------------------------------------------------------ states


@pytest.mark.parametrize("levels", [10, 20, 26, 30, 40])
def test_the_levels_are_a_coordinate(levels):
    a, b = cases.coordinate(levels)
    assert len(a) == levels + 1 and np.all(np.diff(a + b) > 0) and np.all(np.diff(b) >= 0)
    assert b[0] == 0 and a[-1] + b[-1] == pytest.approx(1)


@pytest.mark.parametrize("case", [cases.baroclinic_wave, cases.held_suarez, cases.mountain, cases.tropical_cyclone])
def test_cases_pass_their_options_on(case):
    config, planet, column, state = case(8, 6, columns=12, limiter=None, upwind=.5)
    assert config.shape == state.mass.shape == (6, 8, 12) and config.water.limiter is None and config.upwind == .5
    assert column.shares.sum() == pytest.approx(1) and np.isfinite(tendency(state, config, planet, column)[0].v).all()


def test_moist_wave_has_the_dry_ones_density():
    """Its temperature is lowered so that the virtual temperature, and with it the balance, is that of the dry wave."""
    (_, planet, column, dry), (*_, moist) = cases.baroclinic_wave(12), cases.baroclinic_wave(12, moist=True)
    z, z_moist = air(dry, planet, column).z, air(moist, planet, column).z
    np.testing.assert_allclose(z_moist, z, atol=1e-10 * z.max())
    assert .01 < (moist.water[0] / moist.mass).max() < .021


def test_steady_jets_are_balanced_to_second_order():
    """The accelerations of the balanced jets fall as the grid is refined, rows and levels together."""
    size = []
    for rows, levels in ((16, 20), (32, 40)):
        config, planet, column, state = cases.baroclinic_wave(rows, levels, bump=0.)
        rates, _ = tendency(state, config, planet, column)
        weight = np.broadcast_to(np.cos(config.latitude_edges)[:, None], rates.v.shape) * state.mass[:, 1:]
        size.append(np.sqrt((weight * rates.v**2).sum() / weight.sum()))
    assert size[0] / size[1] > 3


def _jets_on_their_side(rows, levels):
    """(config, planet, column, state): the balanced jets of ``baroclinic_wave`` on a planet that does not turn, with
    their axis in the plane of the equator, so that both winds count. Over the poles there is no wind."""
    config, planet = SphereConfig(levels, rows), cases.PLANET._replace(omega=0.)

    def turned(lon, lat):
        """(latitude about the jets' axis, the parts of their direction towards the east and the north)."""
        sine = np.cos(lat) * np.cos(lon)
        cosine = np.maximum(np.sqrt(1 - sine**2), 1e-30)      # 0 where the axis meets the equator, as is the wind
        return np.arcsin(sine), np.sin(lat) * np.cos(lon) / cosine, -np.sin(lon) / cosine
    at_u, at_v, at_centre = [turned(*np.broadcast_arrays(*points)) for points in cases._points(config)]
    low = cases._U0 * np.cos((1 - cases._ETA0) * np.pi / 2)**1.5
    ground = low**2 * cases._jw_shapes(at_centre[0])[0] / planet.g0
    column, mass, p_i = cases._column_and_mass(config, planet, 1e5, ground)
    eta = .5 * (p_i[1:] + p_i[:-1]) / 1e5
    # the axis x: the wind along x cross r has the parts sin(lat) cos(lon) and -sin(lon)
    u = cases._jw_wind(0., at_u[0], eta, 0.) * at_u[1]
    v = cases._jw_wind(0., at_v[0], eta[:, 1:], 0.) * at_v[2]
    T = cases._jw_temperature(at_centre[0], eta, planet)
    return config, planet, column, from_winds(mass, u, v, T, (), config, planet, column)


def test_jets_on_their_side_are_balanced_to_second_order():
    """The only fast check of the pressure force on u that does not rest on the prototype: the budgets close with any
    force, because the work that a force does not pay for becomes heat. Measured: 5.7e-6 and 1.5e-6 m/s2 for u, 4.2e-6
    and 1.1e-6 for v; with the column's part of the force on u doubled, u stays at 7e-5."""
    size = []
    for n in (16, 32):
        config, planet, column, state = _jets_on_their_side(n, n)
        rates, _ = tendency(state, config, planet, column)
        rows, u = rows_of(config, planet), winds(state, config, planet)[0]
        m_u, m_v = am.u_mass(state.mass) * rows.area, am.v_mass(state.mass * rows.area)
        du = (rates.angular_momentum / rows.R - u * am.u_mass(rates.mass)) / am.u_mass(state.mass)
        size.append([np.sqrt((m * q**2).sum() / m.sum()) for m, q in ((m_u, du), (m_v, rates.v))])
    print("rms of du/dt and dv/dt, m/s2:", size)
    assert size[1][0] < 2e-6 and size[1][1] < 2e-6
    assert size[0][0] > 3 * size[1][0] and size[0][1] > 3 * size[1][1]


def test_rest_over_a_mountain_is_nearly_balanced():
    """The force left on v is small beside g times the slope of the ground. The levels set it: it falls when they are
    doubled, and not with more rows. Measured: 0.011 and 0.002."""
    share = []
    for levels in (20, 40):
        config, planet, column, state = cases.mountain(24, levels)
        rates, _ = tendency(state, config, planet, column)
        slope = abs(np.diff(column.ground, axis=0)).max() / (planet.radius * np.pi / 24)
        share.append(abs(rates.v).max() / (planet.g0 * slope))
    print("force left over g times the slope:", share)
    assert share[0] < .015 and share[0] / share[1] > 3


def test_the_vortex_is_balanced():
    """The force left on the vortex, as a share of the pressure force on it, halves when the rows are doubled. It
    does not fall faster: the published profile is not smooth at its centre. Measured: 0.67, 0.32, 0.15 at 4, 2 and 1
    degree."""
    share = []
    for rows in (45, 90):
        config, planet, column, state = cases.tropical_cyclone(rows, 15)
        still = from_winds(state.mass, 0 * state.mass, 0 * state.v, air(state, planet, column).T, state.water, config,
                           planet, column)
        lat, lon = np.meshgrid(config.latitude_edges, config.longitudes, indexing="ij")
        near = (np.sin(np.pi / 18) * np.sin(lat) - np.cos(np.pi / 18) * np.cos(lat) * np.cos(lon)
                > np.cos(1e6 / planet.radius))
        left, push = [np.sqrt((tendency(s, config, planet, column)[0].v[:, near]**2).mean()) for s in (state, still)]
        share.append(left / push)
    assert share[1] < .35 and share[0] / share[1] > 1.8
