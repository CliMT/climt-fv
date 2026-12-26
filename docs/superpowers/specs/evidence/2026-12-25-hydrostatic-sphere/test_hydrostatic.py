"""Tests of the hydrostatic prototype on the sphere, to move to ``tests/`` with the model. Run: pytest test_hydrostatic.py"""

import numpy as np
import pytest

import cases
import hydrostatic as h
from climt_fv import angular_momentum as am
from climt_fv.dycore.thermo import gibbs
from climt_fv.planet import Planet

PLANET = Planet.earth()


def random_state(levels=6, rows=10, columns=12, *, water=0, seed=0, wind=30., **options):
    """Noise at the grid scale in every field, over random ground, in layers of uneven mass."""
    config, k = h.SphereConfig(levels, rows, columns, **options), np.random.default_rng(seed)
    shares = (k.random(levels) + .5)[:, None, None]
    shares = shares / shares.sum()
    ground = 1500 * k.random((rows, columns))
    column = h.Column(1e4, shares, ground)
    mass = shares * (9e4 / PLANET.g0 * np.exp(-ground / 8000)) * (1 + .05 * k.standard_normal((rows, columns)))
    mass = mass * (1 + .05 * k.standard_normal(config.shape))
    u = wind * k.standard_normal(config.shape)
    v = wind * k.standard_normal((levels, rows - 1, columns))
    T = 260 * (1 + .05 * k.standard_normal(config.shape))
    waters = tuple(mass * .02 * k.random(config.shape) for _ in range(water))
    return config, h.from_winds(mass, u, v, T, waters, config, PLANET, column), column


def energy_rate(state, rates, config, column):
    """(rate of the total energy, sum of the sizes of its parts), by the chain rule: at balanced heights the energy does
    not change with the heights."""
    at, rows = h.air(state, PLANET, column), h.rows_of(config, PLANET)
    u = h.wind_u(state, config, PLANET)
    M_v = am.v_mass(state.mass * rows.area)
    dM = rates.mass * rows.area
    # d(M a) = R d(M u) + omega R^2 dM and d(M u^2 / 2) = u d(M u) - u^2 / 2 dM
    d_mu = rates.angular_momentum * rows.area / rows.R - PLANET.omega * rows.R * am.u_mass(dM)
    g_dry, *g_water = gibbs(at.T, at.p, PLANET)
    parts = [u * d_mu, -.5 * u**2 * am.u_mass(dM), M_v * state.v * rates.v, .5 * state.v**2 * am.v_mass(dM),
             (PLANET.g0 * .5 * (at.z[1:] + at.z[:-1]) + g_dry) * dM, at.T * rates.entropy * rows.area]
    parts += [(g - g_dry) * w * rows.area for g, w in zip(g_water, rates.water)]
    return sum(p.sum() for p in parts), sum(abs(p).sum() for p in parts)


OPTIONS = [dict(), dict(upwind=0., scalar_scheme="centred2", limiter=None), dict(limiter="monotone"), dict(force_v="energy")]


@pytest.mark.parametrize("water", [0, 1, 2])
@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_space_budgets(options, water):
    config, state, column = random_state(water=water, **options)
    room = tuple(w / 2e4 for w in state.water)              # so little that the outflow of many cells is cut
    rates, report = h.tendency(state, config, PLANET, column, room=room)
    area = h.rows_of(config, PLANET).area
    if water and config.limiters[1]:
        free, _ = h.tendency(state, config, PLANET, column)
        assert abs(rates.water[0] - free.water[0]).max() > .1 * room[0].max() and (rates.water[0] >= -room[0]).all()
    whole, size = energy_rate(state, rates, config, column)
    assert abs(whole) < 1e-13 * size
    turned = rates.angular_momentum * area
    assert abs(turned.sum() - report.torque) < 1e-13 * abs(turned).sum()
    for rate in (rates.mass, *rates.water):
        assert abs((rate * area).sum()) < 1e-13 * abs(rate * area).sum()


def test_energy_rate_is_the_rate_of_the_total():
    """The chain rule of the test above against differences of ``totals``."""
    config, state, column = random_state(water=2)
    rates, _ = h.tendency(state, config, PLANET, column)

    def energy(t):
        moved = h.State(*(q + t * d for q, d in zip(state[:4], rates[:4])),
                        tuple(q + t * d for q, d in zip(state.water, rates.water)))
        total = h.totals(moved, config, PLANET, column)
        return total.kinetic + total.rest

    whole, size = energy_rate(state, rates, config, column)
    config = h.SphereConfig(config.levels, config.rows, config.columns, return_heat=False)
    rates, _ = h.tendency(state, config, PLANET, column)
    leak, size = energy_rate(state, rates, config, column)
    assert abs((energy(.1) - energy(-.1)) / .2 - leak) < 1e-6 * size
    assert abs(leak) > 1e-6 * size          # negative control: without the returned heat energy is lost


def test_layers_keep_their_shares():
    """The mass of a column changes in the fixed shares, so layers started on the coordinate stay on it."""
    config, state, column = random_state()
    rates, _ = h.tendency(state, config, PLANET, column)
    np.testing.assert_allclose(rates.mass, column.shares * rates.mass.sum(axis=0), atol=1e-14 * abs(rates.mass).max())


def test_uniform_composition_stays():
    config, state, column = random_state(water=1, limiter="monotone")
    state = state._replace(water=(.01 * state.mass,))
    rates, _ = h.tendency(state, config, PLANET, column)
    np.testing.assert_allclose(rates.water[0], .01 * rates.mass, atol=1e-13 * abs(rates.mass).max())


def test_step_conserves_mass_and_angular_momentum_over_flat_ground():
    config, state, column = random_state(wind=5.)
    column = column._replace(ground=0.)
    dt = h.max_stable_dt(state, config, PLANET, column)
    start, end = h.totals(state, config, PLANET, column), None
    new = h.run(state, config, PLANET, column, dt, 5).state
    end = h.totals(new, config, PLANET, column)
    assert abs(end.mass / start.mass - 1) < 1e-14
    size = PLANET.omega * PLANET.radius**2 * start.mass
    assert abs(end.wind + end.rotation - start.wind - start.rotation) < 1e-14 * size


def test_jax_gives_numpys_tendency():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    config, state, column = random_state(water=2, limiter="monotone")
    want, _ = h.tendency(state, config, PLANET, column)
    got, _ = jax.jit(h.tendency, static_argnums=1)(jax.tree.map(jax.numpy.asarray, state), config, PLANET, column)
    for a, b in zip((*want[:4], *want.water), (*got[:4], *got.water)):
        np.testing.assert_allclose(a, b, atol=1e-12 * abs(a).max(), rtol=0)


def test_wind_over_the_poles_is_not_pushed():
    """Rigid rotation about an axis in the equator's plane, u = -W sin(lat) sin(lon), v = -W cos(lon), over a planet that does
    not turn. With the same pressure everywhere the exact acceleration is the gradient of half the wind's square. What is
    left over next to the poles must shrink with the grid's spacing; the old pole term doubled it each time."""
    left = []
    for rows in (16, 32, 64):
        config = h.SphereConfig(4, rows, 2 * rows)
        planet, column, state = cases.held_suarez_start(config, planet=cases.TEST_PLANET._replace(omega=0.))
        lat, lon = np.meshgrid(config.grid.lat, config.grid.lon - np.pi / config.columns, indexing="ij")
        edge, middle = np.meshgrid(config.latitude_edges, config.grid.lon, indexing="ij")
        W = 40.
        u = np.broadcast_to(-W * np.sin(lat) * np.sin(lon), config.shape)
        v = np.broadcast_to(-W * np.cos(middle), (4,) + edge.shape)
        state = h.from_winds(state.mass, u, v, np.full(config.shape, 280.), (), config, planet, column)
        rates, _ = h.tendency(state, config, planet, column)
        rows_, west = h.rows_of(config, planet), .5 * (state.mass + np.roll(state.mass, 1, -1))
        west_rate = .5 * (rates.mass + np.roll(rates.mass, 1, -1))
        du = (rates.angular_momentum - rows_.R * u * west_rate) / (west * rows_.R)
        exact = -W**2 * np.sin(lon) * np.cos(lon) * np.cos(lat) / planet.radius
        left.append(abs(du - exact).max() / (W**2 / planet.radius))
    print("largest false push, in W2/a:", left)
    assert left[0] > 1.6 * left[1] > 2.5 * left[2]


@pytest.mark.parametrize("change", [dict(columns=13), dict(levels=3), dict(rows=2), dict(upwind=2.), dict(limiter="none"),
                                    dict(limiter=("positive", None)),
                                    dict(scalar_scheme="upwind4"), dict(scalar_scheme="weno5js"), dict(lat_cut=0.)], ids=str)
def test_bad_settings_are_refused_by_name(change):
    name, = change
    with pytest.raises(ValueError, match=name):
        h.SphereConfig(**{**dict(levels=6, rows=10, columns=12), **change})


def small_wave(levels=6, rows=12):
    """The baroclinic wave on a coarse grid, in JAX's double precision."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    config = h.SphereConfig(levels, rows, 2 * rows)
    planet, column, state = cases.baroclinic_wave(config)
    return jax, config, planet, column, jax.tree.map(jax.numpy.asarray, state)


def test_restart_is_bit_for_bit():
    """Six steps, and three from what three steps left after a visit to NumPy, as through a file."""
    jax, config, planet, column, state = small_wave()
    whole = h.run(state, config, planet, column, 600., 6).state
    half = jax.tree.map(np.asarray, h.run(state, config, planet, column, 600., 3).state)
    again = h.run(jax.tree.map(jax.numpy.asarray, half), config, planet, column, 600., 3).state
    for a, b in zip(jax.tree.leaves(whole), jax.tree.leaves(again)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_gradient_against_a_central_difference():
    """How the kinetic energy after a step depends on the size of a warm patch in the first state."""
    jax, config, planet, column, state = small_wave(4, 8)
    patch = jax.numpy.zeros(config.shape).at[2, 5, 7].set(1.)

    def kinetic(warmth):
        moved = state._replace(entropy=state.entropy * (1 + warmth * patch))
        moved, _ = h.step(moved, config, planet, column, 600.)
        return h.totals(moved, config, planet, column).kinetic

    kinetic = jax.jit(kinetic)
    slope, small = float(jax.grad(kinetic)(0.)), 1e-4
    difference = float(kinetic(small) - kinetic(-small)) / (2 * small)
    print("gradient, central difference:", slope, difference)
    assert abs(slope) > 0 and abs(slope / difference - 1) < 1e-5


def patches(limiter):
    """(lowest q over 40 steps, change of the vapour's mass) of moist patches in dry air, noisy winds near the longest step."""
    config, state, column = random_state(levels=6, rows=12, columns=24, wind=15., limiter=limiter)
    wet = np.random.default_rng(3).random(config.shape) < .2
    state = state._replace(water=(np.where(wet, .02 * state.mass, 0.),))
    area = h.rows_of(config, PLANET).area
    dt, first, lowest = float(h.max_stable_dt(state, config, PLANET, column)), (state.water[0] * area).sum(), 0.
    for _ in range(40):
        state, _ = h.step(state, config, PLANET, column, dt)
        lowest = min(lowest, (state.water[0] / state.mass).min())
    return lowest, (state.water[0] * area).sum() / first - 1


@pytest.mark.parametrize("limiter", [(None, "monotone"), "monotone", (None, "colella_sekora"), ("colella_sekora", "monotone")],
                         ids=str)
def test_no_water_becomes_negative(limiter):
    lowest, change = patches(limiter)
    assert lowest == 0. and abs(change) < 1e-13


def test_water_becomes_negative_without_a_limiter():
    lowest, change = patches(None)
    print("lowest vapour without a limiter:", lowest)
    assert lowest < -1e-4 and abs(change) < 1e-13


def test_the_cap_on_the_outflow_leaves_smooth_water_alone():
    config, state, column = random_state(levels=6, rows=12, columns=24)
    lat, lon = np.meshgrid(config.grid.lat, config.grid.lon, indexing="ij")
    state = state._replace(water=(state.mass * .01 * (1 + .3 * np.cos(lat) * np.cos(lon)),))
    capped, free = [h.tendency(state, config, PLANET, column, room=room)[0] for room in ((state.water[0] / 600.,), None)]
    np.testing.assert_array_equal(capped.water[0], free.water[0])
    np.testing.assert_array_equal(capped.entropy, free.entropy)
