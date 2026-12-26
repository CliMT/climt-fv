"""Tests of the initial states and of the simple physics, to move to ``tests/`` with them."""

import numpy as np
import pytest

import cases
import hydrostatic as h
import simple_physics as sp

RJ = sp.SimplePhysics()


def moist_columns(n=40, nz=26, seed=0):
    k = np.random.default_rng(seed)
    a, b = cases.coordinate(nz)
    p_i = a[:, None] * 1e5 + b[:, None] * (1e5 + 1500 * k.standard_normal(n))
    p = .5 * (p_i[1:] + p_i[:-1])
    T = np.maximum(200., 300. * (p / 1e5)**.19 + k.standard_normal((nz, n)))
    q = .02 * (p / 1e5)**3 * (.6 + .6 * k.random((nz, n)))
    return k, p, p_i, T, q


def test_simple_physics_gives_climts_numbers():
    kernel = pytest.importorskip("climt._components.simple_physics.kernel")
    k, p, p_i, T, q = moist_columns()
    u, v = 20 * k.standard_normal(T.shape), 20 * k.standard_normal(T.shape)
    n, planet = T.shape[1], sp.planet_of(cases.TEST_PLANET)
    values = (planet.g0, planet.cp_dry, planet.r_dry, planet.r_vap, RJ.latent, planet.radius, planet.omega, 1000.,
              RJ.p_mixed, RJ.p_decay, RJ.c_heat, RJ.c_drag_0, RJ.c_drag_1, RJ.c_drag_max, 273.16, 610.78)
    params = kernel.SimplePhysicsParams(*(np.full(n, x) for x in values))
    flags = kernel.SimplePhysicsFlags(True, True, True, True, False, False, True)
    one = np.zeros(n)
    want = kernel.simple_physics_kernel(*(c[::-1].copy() for c in (u, v, T, q, p, p_i)), p_i[-1].copy(), one, one, one,
                                        600., params, flags)
    speed = np.hypot(u[-1], v[-1])
    T_new, q_new, mixing, rain = sp.columns(speed, T, q, p, p_i, 600., planet, RJ)
    mass = np.diff(p_i, axis=0) / planet.g0
    assert rain.max() > 0
    for got, ref in zip((T_new, sp.mix_wind(mass, mixing, u), sp.mix_wind(mass, mixing, v), q_new), want):
        np.testing.assert_allclose(got, ref[::-1], atol=2e-7 * abs(ref).max())     # the port has float32 literals
    np.testing.assert_allclose(rain / 1000., want[4], rtol=1e-10)


def test_mixing_keeps_angular_momentum_and_only_drag_takes_it():
    config = h.SphereConfig(10, 12, 24)
    planet, column, state = cases.tropical_cyclone(config, planet=sp.planet_of(cases.TEST_PLANET))
    before = h.totals(state, config, planet, column)
    after = h.totals(sp.forcing(RJ._replace(c_drag_0=0., c_drag_1=0., c_drag_max=0.))(
        state, 600., config, planet, column), config, planet, column)
    assert abs(after.wind - before.wind) < 1e-14 * before.rotation
    mass = np.ones((5, 3))
    mixing = sp.Mixing(np.full((4, 3), 7.), np.zeros(3))
    wind = np.random.default_rng(0).standard_normal((5, 3))
    np.testing.assert_allclose(sp.mix_wind(mass, mixing, wind).sum(0), wind.sum(0), atol=1e-14)


def test_the_levels_are_a_coordinate():
    for levels in (10, 20, 26, 30, 40):
        a, b = cases.coordinate(levels)
        assert np.all(np.diff(a + b) > 0) and b[0] == 0 and a[-1] + b[-1] == pytest.approx(1) and np.all(np.diff(b) >= 0)


def test_steady_jets_are_balanced_to_second_order():
    """The largest accelerations of the balanced jets fall as the grid is refined, rows and levels together."""
    size = []
    for rows, levels in ((16, 20), (32, 40)):
        config = h.SphereConfig(levels, rows, 2 * rows)
        planet, column, state = cases.baroclinic_wave(config, bump=0.)
        rates, _ = h.tendency(state, config, planet, column)
        weight = np.broadcast_to(np.cos(config.latitude_edges)[:, None], rates.v.shape)
        size.append(np.sqrt((weight * state.mass[:, 1:] * rates.v**2).sum() / (weight * state.mass[:, 1:]).sum()))
    assert size[0] / size[1] > 3


def test_the_vortex_is_balanced():
    """The force left on the vortex, as a share of the pressure force on it, halves when the rows are halved. It does
    not fall faster: the published profile is not smooth at its centre. Measured: 0.67, 0.32, 0.15 at 4, 2 and 1 degree."""
    share = []
    for rows in (45, 90):
        config = h.SphereConfig(15, rows, 2 * rows)
        planet, column, state = cases.tropical_cyclone(config)
        still = h.from_winds(state.mass, 0 * state.mass, 0 * state.v, h.air(state, planet, column).T, state.water,
                             config, planet, column)
        lat, lon = np.meshgrid(config.latitude_edges, config.grid.lon, indexing="ij")
        near = (np.sin(np.pi / 18) * np.sin(lat) - np.cos(np.pi / 18) * np.cos(lat) * np.cos(lon)
                > np.cos(1e6 / planet.radius))
        left, push = [np.sqrt((h.tendency(s, config, planet, column)[0].v[:, near]**2).mean()) for s in (state, still)]
        share.append(left / push)
    assert share[1] < .35 and share[0] / share[1] > 1.8
