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

from climt_fv.dycore.cases import simple_physics  # noqa: E402
from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from climt_fv.dycore.sphere import max_stable_dt, run, totals, winds  # noqa: E402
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
