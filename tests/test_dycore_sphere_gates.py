"""Published cases of the hydrostatic model on the sphere, as in section 6 of
docs/superpowers/specs/2026-12-25-hydrostatic-sphere-design.md. Bars marked "measured" come from runs of the prototype
(evidence/2026-12-25-hydrostatic-sphere/results) and guard against getting worse; the others follow from the equations
or from a publication. ``-rP`` prints the numbers of docs/dycore_sphere.md.

The reference is climt's spectral GFS core on CAM's 26 levels, from the same initial states: one run each, with 256
longitudes for the wave and 96 for the climate, not shown to be converged. golden.py of that folder wrote them."""

import functools
import os
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = [pytest.mark.jax, pytest.mark.slow, pytest.mark.gate]
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore import sphere_sources  # noqa: E402
from climt_fv.dycore.cases import simple_physics  # noqa: E402
from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from climt_fv.dycore.sphere import (  # noqa: E402
    SphereColumn, SphereConfig, air, from_winds, max_stable_dt, rows_of, run, totals, winds)
from climt_fv.dycore.thermo import latent_heat, mixture  # noqa: E402
from tests.dycore_sphere_helpers import over_the_poles  # noqa: E402


@functools.lru_cache(maxsize=None)
def _reference():
    with np.load(Path(__file__).parent / "reference/gfs_sphere.npz") as data:
        return {key: data[key].astype(float) for key in data.files}


def _days(case, days, look, *, dt=None, forcing=None):
    """(``look`` of the state after every day, stacked, and the last state), with steps that divide the day."""
    config, planet, column, state = case
    dt = float(max_stable_dt(state, config, planet, column)) if dt is None else dt
    steps = int(np.ceil(cases.DAY / dt))
    out = run(jax.tree.map(jnp.asarray, state), config, planet, column, cases.DAY / steps, steps * days,
              forcing=forcing, save_every=steps, snapshot=look)
    return jax.tree.map(np.asarray, out.snapshots), out.state


def _surface_pressure(case):
    """In hPa, as a function of the state."""
    _, planet, column, _ = case
    return lambda state: (column.p_top + planet.g0 * jnp.sum(state.mass, axis=0)) / 100


def _rms(q, lat):
    """Over the globe."""
    return float(np.sqrt((np.cos(lat)[:, None] * q**2).sum() / np.cos(lat).sum() / q.shape[1]))


def _on_grid(field, lat, lon, new_lat, new_lon):
    """Bilinear, as in Lauritzen et al. (2010); beyond the last rows the value next to the pole."""
    order, turn = np.argsort(lat), 2 * np.pi
    lat, field = lat[order], field[order]
    wide, field = np.concatenate([lon[-1:] - turn, lon, lon[:1] + turn]), np.pad(field, ((0, 0), (1, 1)), mode="wrap")
    rows = np.stack([np.interp(new_lon % turn, wide, row) for row in field])
    return np.stack([np.interp(new_lat, lat, column) for column in rows.T], axis=1)


# ------------------------------------------------------------------ states that should stay


def test_balanced_jets_stay():
    """0.5 hPa is what Jablonowski and Williamson call held. The prototype: 0.30 hPa, waves of 1e-12."""
    case = cases.baroclinic_wave(32, bump=0.)
    p, _ = _days(case, 5, _surface_pressure(case))
    lost, waves = _rms(p[-1] - 1000, case[0].latitudes), abs(p[-1] - p[-1].mean(-1, keepdims=True)).max()
    print(f"after 5 days: rms of the surface pressure {lost:.2f} hPa, waves {waves:.0e} hPa")
    assert lost < .5 and waves < 1e-9


def test_air_at_rest_over_a_mountain():
    """Every wind is an error. Bar measured: 0.46 m/s."""
    case = cases.mountain(32)
    config, planet = case[:2]
    (u, v), _ = _days(case, 2, lambda state: tuple(jnp.max(abs(q)) for q in winds(state, config, planet)))
    print(f"largest wind of 2 days: {max(u.max(), v.max()):.2f} m/s")
    assert max(u.max(), v.max()) < .6


# ------------------------------------------------------------------ the baroclinic wave


def wave_errors(p, config):
    """The rms difference from the spectral core on days 5 to 10, hPa; ``p`` holds the surface pressure of every day."""
    ref = _reference()
    return np.array([_rms(p[int(day) - 1] - _on_grid(there, ref["wave_lat"], ref["wave_lon"], config.latitudes,
                                                     config.longitudes), config.latitudes)
                     for day, there in zip(ref["wave_days"], ref["wave_ps"])])


def test_baroclinic_wave():
    """Bars at 64 rows measured: 0.46 hPa on day 7 and 1.94 on day 9. The energy's is the equation set's, section 7."""
    errors = []
    for rows in (32, 48, 64):
        case = cases.baroclinic_wave(rows)
        config, planet, column, state = case
        p, end = _days(case, 10, _surface_pressure(case))
        errors.append(wave_errors(p, config))
        print(f"{rows} rows, days 5 to 10: rms {np.round(errors[-1], 2)} hPa, lowest {p[4:].min((1, 2)).round(1)}")
    assert (errors[0] > errors[1]).all() and (errors[1] > errors[2]).all()
    assert errors[2][2] < .55 and errors[2][4] < 2.2
    first, last = [totals(q, config, planet, column) for q in (state, end)]
    drift = float(last.kinetic + last.rest - first.kinetic - first.rest)
    drift /= 4 * np.pi * planet.radius**2 * 10 * cases.DAY
    print(f"energy {drift:+.0e} W/m2, mass {float(last.mass / first.mass - 1):+.0e}")
    assert abs(drift) < .01 and abs(last.mass / first.mass - 1) < 1e-12


def test_the_wave_hardly_notices_which_polar_filter_there_is():
    """The storms are far from the poles. The prototype at 96 rows: the same least pressure on day 10 to 0.01 hPa."""
    p = []
    for name in ("winds", "fluxes"):
        case = cases.baroclinic_wave(48, moist=True, polar_filter=name)
        config, planet, column, state = case
        daily, end = _days(case, 10, _surface_pressure(case), dt=480.)
        p.append(daily)
        first, last = [totals(q, config, planet, column) for q in (state, end)]
        drift = float(last.kinetic + last.rest - first.kinetic - first.rest)
        drift /= 4 * np.pi * planet.radius**2 * 10 * cases.DAY
        print(f"{name}: lowest on day 10 {daily[-1].min():.2f} hPa, energy {drift:+.0e} W/m2")
        assert abs(drift) < .01 and float(jnp.min(end.water[0])) >= 0
    apart = [_rms(a - b, config.latitudes) for a, b in zip(*p)]
    print("rms difference on days 1 to 10, hPa:", np.round(apart, 3))
    assert max(apart) < .1 and abs(p[0][-1].min() - p[1][-1].min()) < .2


def test_a_day_of_fast_wind_over_the_poles_at_the_longest_step():
    """60 m/s on 96 rows, where the winds' filter allows 117 s (the prototype's fastest eigenvalue)."""
    config, planet, column, state = case = over_the_poles(96, 60., polar_filter="fluxes")
    dt = float(max_stable_dt(state, config, planet, column, safety=1.))
    (u, v), _ = _days(case, 1, lambda state: winds(state, config, planet), dt=dt)
    change = [abs(a[-1] - b).max() for a, b in zip((u, v), winds(state, config, planet))]
    print(f"steps of {dt:.0f} s; largest change of u and v in a day: {np.round(change, 2)} m/s")
    assert dt > 250 and max(change) < 2


# ------------------------------------------------------------------ Held and Suarez


def climate_errors(u, config):
    """(distance of the jets from the core's in degrees, south and north; rms by mass of the zonal-mean wind, m/s)."""
    ref = _reference()
    order = np.argsort(ref["climate_lat"])
    lat, there = ref["climate_lat"][order], ref["climate_u"][:, order]

    def jets(wind, lat):
        return np.array([np.degrees(lat[half][np.argmax(wind[:, half].max(0))]) for half in (lat < 0, lat > 0)])
    here, core = [.5 * (e[1:] + e[:-1]) for e in (sum(cases.coordinate(len(q))) for q in (u, there))]
    rows = np.stack([np.interp(lat, config.latitudes, row) for row in u])
    ours = np.stack([np.interp(np.log(core), np.log(here), column) for column in rows.T], axis=1)
    weight = np.cos(lat)[None] * np.gradient(core)[:, None]
    return (abs(jets(u, config.latitudes) - jets(there, lat)),
            float(np.sqrt((weight * (ours - there)**2).sum() / weight.sum())))


@pytest.mark.skipif(not os.environ.get("CLIMT_FV_LONG_RUNS"), reason="takes hours: set CLIMT_FV_LONG_RUNS=1")
def test_held_suarez_climate():
    """240 days, the mean of the second half. Bar of the wind measured: 1.8 m/s; jets at 44 and 44 degrees against 46
    and 43. The step is that of the winds to come over the poles, not of air at rest."""
    case = cases.held_suarez(64, 20)
    config, planet = case[:2]
    u, _ = _days(case, 240, lambda state: jnp.mean(winds(state, config, planet)[0], axis=-1), dt=306.,
                 forcing=cases.held_suarez_forcing)
    jets, wind = climate_errors(u[120:].mean(0), config)
    print(f"jets off by {jets.round(1)} degrees, zonal-mean wind by {wind:.1f} m/s rms")
    assert (jets < 3).all() and wind < 3


# ------------------------------------------------------------------ the cyclone


def test_cyclone_runs_and_vapour_stays_positive():
    """At 2.8 degrees the vortex is as wide as a cell, so this tests the code and not the storm."""
    case = cases.tropical_cyclone(64)
    config, planet, column, state = case
    (p, q), end = _days(case, 2, lambda s: (jnp.min(_surface_pressure(case)(s)), jnp.min(s.water[0] / s.mass)),
                        forcing=simple_physics.forcing())
    first, last = [totals(s, config, planet, column) for s in (state, end)]
    print(f"lowest pressure {p[-1]:.1f} hPa, lowest vapour {1e3 * q.min():.0e} g/kg, mass "
          f"{float(last.mass / first.mass - 1):+.0e}, vapour {float(last.water[0] / first.water[0] - 1):+.0e}")
    assert q.min() >= 0 and abs(last.mass / first.mass - 1) < 1e-13


# ------------------------------------------------------------------ rain that takes mass


def _saturation(T, p, planet):
    """Vapour's share of the mass at saturation, over dry air; 1 where the air would boil."""
    e = 611.2 * np.exp(planet.latent_ref / planet.r_vap * (1 / 273.16 - 1 / T))
    ratio = planet.r_dry / planet.r_vap
    return np.where(e < p, ratio * e / np.maximum(p - (1 - ratio) * e, ratio * e), 1.)


def _wet_planet(p_ground, p_top, ground):
    """(case, processes): air at rest at 95 % of saturation over a wet ground whose temperature falls by 10 K from
    ``ground`` to the poles. Vapour above saturation condenses within 1800 s, by the mass that leaves the layer just
    saturated once it has warmed, and falls to the ground at once; the ground evaporates by a bulk formula."""
    planet = cases.PLANET
    config = SphereConfig(10, 32)
    column = SphereColumn(p_top, np.full((10, 1, 1), .1), 0.)
    T_ground = (ground - 10 * np.sin(config.latitudes)**2)[:, None] + np.zeros(config.shape[1:])
    mass = np.full(config.shape, .1 * (p_ground - p_top) / planet.g0)
    p = (p_top + (np.arange(10) + .5) * .1 * (p_ground - p_top))[:, None, None]
    T = np.maximum(T_ground * (p / p_ground)**.1, 200.) + .1 * np.random.default_rng(0).standard_normal(config.shape)
    vapour = .95 * _saturation(T, p, planet) * mass
    state = from_winds(mass, 0 * mass, np.zeros((10, 31, 64)), T, (vapour,), config, planet, column)

    def processes(state, t, config, planet, column):
        at, m, q = air(state, planet, column), state.mass, state.water[0] / state.mass
        wet, L = _saturation(at.T, at.p, planet), latent_heat(at.T, planet)
        warmer = wet * L / (planet.r_vap * at.T**2) * L / mixture(m, state.water, planet)[1]
        condensing = np.maximum(m * (q - wet) / (1 - q + warmer), 0.) / 1800.
        u, v = winds(state, config, planet)
        K = .25 * (u[-1]**2 + np.roll(u[-1], -1, -1)**2) + .25 * (np.pad(v[-1]**2, ((1, 0), (0, 0)))
                                                                  + np.pad(v[-1]**2, ((0, 1), (0, 0))))
        density = at.p[-1] / mixture(m, state.water, planet)[0][-1] / at.T[-1]
        dry = np.maximum(_saturation(T_ground, at.p_i[-1], planet) - q[-1], 0.)
        more = state, config, planet, column
        return sphere_sources.add(
            sphere_sources.raining_out(condensing, *more)[0],
            sphere_sources.from_ground(.0011 * density * np.sqrt(2 * K + 1.) * dry, T_ground, *more))

    return (config, planet, column, state), processes


@pytest.mark.parametrize("p_ground, p_top, ground, share, gap", ((1e5, 1e4, 300., .010, 2e-4),
                                                                 (4.2e3, 100., 283., .075, 8e-5)))
def test_two_days_of_rain_that_takes_mass(p_ground, p_top, ground, share, gap):
    """The second is 30 hPa of dry air with 12 hPa of vapour at the equator: a fifth of the mass near the ground there,
    ``share`` of all. Mass, waters and angular momentum follow what the sources bring to round-off, the energy to the
    order of the time step; bars of the energy measured, twice 1.0e-4 and 4.1e-5 W/m2."""
    (config, planet, column, state), processes = _wet_planet(p_ground, p_top, ground)
    dt = cases.DAY / np.ceil(cases.DAY / (.7 * max_stable_dt(state, config, planet, column)))
    area, gained, lowest = rows_of(config, planet).area, {}, []

    def noted(state, t, *more):
        sources = processes(state, t, *more)
        rain = np.minimum(sources.mass, 0.)
        gained[t] = sphere_sources.brought(sources, config, planet), -(rain * area).sum()
        lowest.append(state.water[0].min())
        return sources

    end = run(state, config, planet, column, dt, round(2 * cases.DAY / dt), processes=noted).state
    first, last = (totals(one, config, planet, column) for one in (state, end))
    got = [dt * sum(getattr(one, name) for one, _ in gained.values())
           for name in ("mass", "angular_momentum", "energy")]
    water = dt * sum(one.water[0] for one, _ in gained.values())
    globe = (area * np.ones(config.shape[1:])).sum()
    energy = (last.kinetic + last.rest - first.kinetic - first.rest - got[2]) / globe / (2 * cases.DAY)
    wind = max(abs(one).max() for one in winds(end, config, planet))
    rain = dt * sum(each for _, each in gained.values()) / globe / 2
    print(f"vapour {first.water[0] / first.mass:.3f} to {last.water[0] / last.mass:.3f} of the mass, at most "
          f"{(end.water[0] / end.mass).max():.2f}; rain {rain:.2f} mm/day; largest wind {wind:.0f} m/s; energy "
          f"{energy:+.1e} W/m2")
    assert first.water[0] / first.mass == pytest.approx(share, rel=.1) and rain > .3
    assert abs(energy) < gap
    assert abs(last.mass - first.mass - got[0]) < 1e-12 * first.mass
    assert abs(last.water[0] - first.water[0] - water) < 1e-12 * first.water[0]
    assert abs((last.mass - last.water[0]) / (first.mass - first.water[0]) - 1) < 1e-12
    turning = [one.wind + one.rotation for one in (first, last)]
    assert abs(turning[1] - turning[0] - got[1]) < 1e-12 * turning[0]
    assert min(lowest) >= -1e-13 * state.water[0].max()
