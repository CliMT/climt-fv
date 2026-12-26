"""Runs of the hydrostatic prototype behind the design's numbers. Each prints its scores.

    python runs.py steady 32 5 [option=value ...]     the balanced jets without a bump: departure from the exact state
    python runs.py wave 64 9 [...]                    the baroclinic wave; saves the surface pressure of every day
    python runs.py rest 32 5 [...]                    air at rest over a mountain: every wind is an error
    python runs.py climate 32 400 [...]               Held and Suarez, means over the second half
    python runs.py cyclone 64 5 [...]                 Reed and Jablonowski's cyclone with their simple physics

Options are fields of ``SphereConfig``, ``levels`` among them, and ``step``, the fraction of the longest stable step.
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import cases  # noqa: E402
import hydrostatic as h  # noqa: E402
import simple_physics  # noqa: E402

jax.config.update("jax_enable_x64", True)
RESULTS = Path(os.environ.get("HYDROSTATIC_RESULTS", Path(__file__).parent / "results"))
DAY = 86400.


def options_of(words):
    """(options of the configuration, fraction of the longest step)."""
    options = dict(word.split("=") for word in words)
    fraction = float(options.pop("step", .8))
    for key, value in options.items():
        for kind in (int, float):
            try:
                options[key] = kind(value)
                break
            except ValueError:
                pass
        if value == "None":
            options[key] = None
    return options, fraction


def setup(case, rows, words, levels=26, **arguments):
    options, fraction = options_of(words)
    config = h.SphereConfig(options.pop("levels", levels), int(rows), 2 * int(rows), **options)
    planet, column, state = case(config, **arguments)
    state = jax.tree.map(jnp.asarray, state)
    dt = float(h.max_stable_dt(state, config, planet, column, safety=fraction))
    return config, planet, column, state, dt


def surface_pressure(state, planet, column):
    return np.asarray(column.p_top + planet.g0 * state.mass.sum(0))


def norm(q, config):
    """Root mean square over the globe."""
    weight = np.cos(config.grid.lat)[:, None] * np.ones(config.columns)
    return float(np.sqrt((weight * np.asarray(q)**2).sum() / weight.sum() / (np.size(q) / weight.size)))


def daily(config, planet, column, state, dt, days, forcing=None):
    """Yields (day, state, report) with a step that divides the day."""
    steps = int(np.ceil(DAY / dt))
    for day in range(1, int(days) + 1):
        out = h.run(state, config, planet, column, DAY / steps, steps, forcing=forcing)
        state = out.state
        yield day, state, out.flux


def drift(first, last, config, planet, days):
    area = 4 * np.pi * planet.radius**2
    energy = (last.kinetic + last.rest - first.kinetic - first.rest) / area / days / DAY
    spin = (last.wind + last.rotation - first.wind - first.rotation) / (first.wind + first.rotation)
    return (f"energy {float(energy):+.1e} W/m2, angular momentum {float(spin):+.0e}, mass "
            f"{float(last.mass / first.mass - 1):+.0e}, kinetic energy {float(last.kinetic / area):.3e} J/m2")


def steady(rows, days, *words):
    config, planet, column, start, dt = setup(cases.baroclinic_wave, rows, words, bump=0.)
    u0, first = h.wind_u(start, config, planet), h.totals(start, config, planet, column)
    print("steady", rows, words, f"dt {dt:.0f}")
    for day, state, _ in daily(config, planet, column, start, dt, days):
        p = surface_pressure(state, planet, column) / 100 - 1000
        wave = p - p.mean(-1, keepdims=True)
        print(f"day {day}: ps rms {norm(p, config):.4f} hPa, largest {abs(p).max():.3f}, waves {abs(wave).max():.1e}; "
              f"u rms {norm(h.wind_u(state, config, planet) - u0, config):.4f} m/s; v largest {abs(state.v).max():.3f}")
    print(drift(first, h.totals(state, config, planet, column), config, planet, float(days)), flush=True)


def wave(rows, days, *words):
    config, planet, column, state, dt = setup(cases.baroclinic_wave, rows, words)
    first, clock, kept = h.totals(state, config, planet, column), time.time(), []
    print("wave", rows, words, f"dt {dt:.0f}")
    for day, state, report in daily(config, planet, column, state, dt, days):
        p = surface_pressure(state, planet, column) / 100
        kept.append(p)
        print(f"day {day}: ps {p.min():.2f} to {p.max():.2f} hPa, largest v {abs(state.v).max():.1f}, heat returned "
              f"{norm(report.heat.sum(0), config):.3f} W/m2 rms", flush=True)
        np.savez(RESULTS / ("wave_" + "_".join([rows, *words]).replace("=", "-") + ".npz"), lat=config.grid.lat,
                 lon=config.grid.lon, ps=np.array(kept))
    print(drift(first, h.totals(state, config, planet, column), config, planet, float(days)),
          f"{(time.time() - clock) / 60:.1f} min", flush=True)


def rest(rows, days, *words):
    def mountain(config):
        lon, lat = config.grid.lon[None, :], config.grid.lat[:, None]
        distance = np.arccos(np.clip(np.sin(np.pi / 4) * np.sin(lat)
                                     + np.cos(np.pi / 4) * np.cos(lat) * np.cos(lon - np.pi / 2), -1, 1))
        planet = cases.TEST_PLANET
        ground = 2000. * np.exp(-(distance / .25)**2)
        lapse, T0 = .0065, 288.                             # to 216 K at 11 km, isothermal above: at rest at any p
        power = planet.r_dry * lapse / planet.g0
        column, mass, p_i = cases._column_and_mass(config, planet, 1e5 * (1 - lapse * ground / T0)**(1 / power), ground)
        T = np.maximum(216.5, T0 * (.5 * (p_i[1:] + p_i[:-1]) / 1e5)**power)
        zero = np.zeros(config.shape)
        return planet, column, h.from_winds(mass, zero, zero[:, 1:], T, (), config, planet, column)

    config, planet, column, state, dt = setup(mountain, rows, words)
    first = h.totals(state, config, planet, column)
    print("rest", rows, words, f"dt {dt:.0f}")
    for day, state, _ in daily(config, planet, column, state, dt, days):
        u = h.wind_u(state, config, planet)
        print(f"day {day}: largest u {abs(u).max():.2f}, v {abs(state.v).max():.2f} m/s; rms {norm(u, config):.3f}")
    print(drift(first, h.totals(state, config, planet, column), config, planet, float(days)), flush=True)


def _zonal(state, config, planet, column):
    """Zonal means at the cell centres: u, T, and the eddies' v'T', u'v', T'T'."""
    T = np.asarray(h.air(state, planet, column).T)
    u = np.asarray(h.wind_u(state, config, planet))
    u = .5 * (u + np.roll(u, -1, -1))
    v = np.pad(np.asarray(state.v), ((0, 0), (1, 1), (0, 0)))
    v = .5 * (v[:, 1:] + v[:, :-1])
    du, dv, dT = (q - q.mean(-1, keepdims=True) for q in (u, v, T))
    return np.stack([u.mean(-1), T.mean(-1), (dv * dT).mean(-1), (du * dv).mean(-1), (dT * dT).mean(-1)])


def climate(rows, days, *words):
    config, planet, column, state, _ = setup(cases.held_suarez_start, rows, words)
    fraction, days, total, count, heat = options_of(words)[1], int(days), 0., 0, []
    dt = fraction * 1.25 * 700. * 32 / config.rows              # the jets to come leave less than air at rest does
    clock, name = time.time(), "climate_" + "_".join([rows, *words]).replace("=", "-")
    print("climate", rows, words, f"dt {dt:.0f}", flush=True)
    for day, state, report in daily(config, planet, column, state, dt, days, forcing=cases.held_suarez):
        if day > days // 2:
            total, count = total + _zonal(state, config, planet, column), count + 1
            heat.append([float(np.asarray(report.heat).sum(0).mean()), norm(report.heat.sum(0), config)])
        if day % 25 == 0 or day == days:
            u = np.asarray(h.wind_u(state, config, planet))
            limit = float(h.max_stable_dt(state, config, planet, column, safety=1.))
            print(f"day {day}: u {u.min():.1f} to {u.max():.1f} m/s, longest step {limit:.0f} s, "
                  f"{(time.time() - clock) / 60:.1f} min", flush=True)
        if count and (day % 25 == 0 or day == days):
            np.savez(RESULTS / f"{name}.npz", lat=config.grid.lat, means=total / count, days=[days // 2, day],
                     heat=np.array(heat))
    u, T = (total / count)[:2]
    k, j = np.unravel_index(np.argmax(u), u.shape)
    print(f"mean jet {u.max():.1f} m/s at {np.degrees(config.grid.lat[j]):.0f} degrees, level {k}; heat returned "
          f"mean {np.mean(heat, 0)[0]:.3f}, rms {np.mean(heat, 0)[1]:.3f} W/m2", flush=True)


def cyclone(rows, days, *words):
    planet = simple_physics.planet_of(cases.TEST_PLANET)
    config, planet, column, state, dt = setup(cases.tropical_cyclone, rows, words, planet=planet)
    physics, first, clock = simple_physics.forcing(), h.totals(state, config, planet, column), time.time()
    print("cyclone", rows, words, f"dt {dt:.0f}", flush=True)
    for day, state, _ in daily(config, planet, column, state, dt, days, forcing=physics):
        p, u = surface_pressure(state, planet, column) / 100, np.asarray(h.wind_u(state, config, planet))
        v, q = np.asarray(state.v), np.asarray(state.water[0] / state.mass)
        j, i = np.unravel_index(np.argmin(p), p.shape)
        print(f"day {day}: lowest ps {p.min():.1f} hPa at {np.degrees(config.grid.lat[j]):.1f} N "
              f"{np.degrees(config.grid.lon[i]):.1f} E; lowest-layer wind up to {max(abs(u[-1]).max(), abs(v[-1]).max()):.1f}"
              f" m/s; vapour {1e3 * q.min():.1e} to {1e3 * q.max():.1f} g/kg; {(time.time() - clock) / 60:.1f} min", flush=True)
    last = h.totals(state, config, planet, column)
    print(f"mass {float(last.mass / first.mass - 1):+.1e}, vapour {float(last.water[0] / first.water[0] - 1):+.1e}", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
