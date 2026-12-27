"""Does the repaired polar filter (repair.py) meet the bar for 1.4 degrees? Table of commands in README.md.

    nice python latlon.py budgets
    nice python latlon.py fastest ROWS WIND [dry]
    nice python latlon.py across ROWS WIND FORM DT DAYS EDDIES [NOISE]
    nice python latlon.py wave ROWS FORM DT DAYS [moist]
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import sys  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.dycore import sphere as core  # noqa: E402
from climt_fv.dycore.cases.sphere import baroclinic_wave  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from repair import FORMS, advance  # noqa: E402

DAY, OUT = 86400., Path(__file__).parent / "output"
EARTH = Planet.earth()
LAPSE, T0, T_TOP = .0065, 288., 210.


def temperature(p):
    """The same on every pressure surface, so that wind that does not change with height is balanced."""
    return np.maximum(T0 * (p / 1e5)**(EARTH.r_dry * LAPSE / EARTH.g0), T_TOP)


def surface_pressure(half_speed2):
    """Where the geopotential of the ground is -|wind|²/2 on the pressure surfaces of ``temperature``."""
    return 1e5 * (1 + LAPSE * half_speed2 / EARTH.g0 / T0)**(EARTH.g0 / EARTH.r_dry / LAPSE)


def points(lon, lat):
    lon, lat = np.broadcast_arrays(lon, lat)
    x = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    return x, east, np.cross(x, east)


def eddies(x, layer):
    """A smooth wind without divergence and with an rms near 1."""
    k, wind = np.random.default_rng(layer), 0.
    for _ in range(8):
        n, phase = k.standard_normal(3), k.uniform(0, 2 * np.pi)
        n *= 4 / np.linalg.norm(n)
        wind = wind - np.cross(x, n) * np.sin(x @ n + phase)[..., None]
    return wind / 6.5


def across_the_poles(rows, W, eddy=0., noise=0., levels=4, moist=True, **options):
    """Rigid rotation at W about an axis in the plane of the equator, on a planet that does not turn: exact and steady
    without ``eddy``. Vapour, if any, is uniform on pressure surfaces."""
    config, planet = core.SphereConfig(levels, rows, **options), EARTH._replace(omega=0.)
    edge = np.pi / config.columns
    lon, lat, lat_v = config.longitudes[None], config.latitudes[:, None], config.latitude_edges[:, None]
    (x, *_), (x_u, east, _), (x_v, _, north) = points(lon, lat), points(lon - edge, lat), points(lon, lat_v)
    axis = np.array([1., 0., 0.])

    def wind(x, k):
        return W * np.cross(axis, x) + eddy * eddies(x, k)

    u = np.stack([(wind(x_u, k) * east).sum(-1) for k in range(levels)])
    v = np.stack([(wind(x_v, k) * north).sum(-1) for k in range(levels)])
    p_s, b = surface_pressure(.5 * W**2 * (1 - x[..., 0]**2)), np.linspace(0, 1, levels + 1)[:, None, None]
    p_i = 1e4 + b * (p_s - 1e4)
    mass, p = np.diff(p_i, axis=0) / planet.g0, .5 * (p_i[1:] + p_i[:-1])
    column = core.SphereColumn(1e4, np.diff(b, axis=0), 0.)
    T = temperature(p) + noise * np.random.default_rng(7).standard_normal(p.shape)
    water = (mass * .015 * (p / 1e5)**3,) if moist else ()
    T = T / (1 + (planet.r_vap / planet.r_dry - 1) * water[0] / mass) if moist else T
    state = core.from_winds(mass, u, v, T, water, config, planet, column)
    return config, planet, column, jax.tree.map(jnp.asarray, state)


def energy(state, *where):
    t = core.totals(state, *where)
    return t.kinetic + t.rest


# ------------------------------------------------------------------


def budgets():
    """Rates of the totals of a rough state over rough ground, over the sum of the sizes of their parts."""
    k, planet = np.random.default_rng(3), EARTH
    config = core.SphereConfig(6, 16)
    shape = config.shape
    column = core.SphereColumn(5e3, np.full((6, 1, 1), 1 / 6), jnp.asarray(2000 * k.random(shape[1:])))
    mass = 9.5e4 / planet.g0 / 6 * (1 + .3 * k.random(shape))
    T = np.linspace(210, 290, 6)[:, None, None] * (1 + .05 * k.random(shape))
    water = (mass * .01 * k.random(shape), mass * 1e-3 * k.random(shape))
    state = jax.tree.map(jnp.asarray, core.from_winds(
        mass, 20 * k.standard_normal(shape), 20 * k.standard_normal((6, 15, 32)), T, water, config, planet, column))
    room = tuple(w / 600 for w in state.water)
    area = core.rows_of(config, planet).area
    for name, form in FORMS.items():
        for heat in ((True, False) if name == "wind" else (True,)):
            rate, report = form(state, config, planet, column, room=room,
                                **({} if heat else {"return_heat": False}))
            total = jax.jvp(lambda s: energy(s, config, planet, column), (state,), (rate,))[1]
            parts = jax.grad(lambda s: energy(s, config, planet, column))(state)
            size = sum(float(jnp.sum(abs(a * b))) for a, b in zip(jax.tree.leaves(parts), jax.tree.leaves(rate)))
            spun = rate.angular_momentum * area
            vapour = rate.water[0] * area
            print(f"  {name + ('' if heat else ', no heat'):34s} energy {float(total) / size:+.0e}   angular momentum "
                  f"{float((spun.sum() - report.torque) / abs(spun).sum()):+.0e}   vapour "
                  f"{float(vapour.sum() / abs(vapour).sum()):+.0e}")


def fastest(rows, W, moist="moist"):
    """The longest step at which RK3 holds the fastest waves of the model linearised about flow over the poles."""
    from scipy.sparse.linalg import LinearOperator, eigs

    rows, W = int(rows), float(W)
    config, planet, column, state = across_the_poles(rows, W, moist=moist == "moist")
    lever = planet.radius * np.cos(config.latitudes)[:, None]
    scale = core.SphereState(np.asarray(state.mass), np.asarray(state.mass) * lever * 300., np.full(state.v.shape, 300.),
                             np.asarray(state.mass) * 1004., tuple(np.asarray(w) for w in state.water))
    flat, tree = jax.tree.flatten(state)
    scales, cuts = jax.tree.leaves(scale), np.cumsum([q.size for q in flat])
    print(f"{rows} rows, {W:.0f} m/s, {moist}; crossing the first cell allows "
          f"{3**.5 * planet.radius * (np.pi / rows)**2 / 2 / max(W, 1e-9):.0f} s")
    for name, form in FORMS.items():
        linear = jax.jit(jax.linearize(lambda s: form(s, config, planet, column)[0], state)[1])

        def apply(x):
            parts = [jnp.asarray(q.reshape(s.shape) * s) for q, s in zip(np.split(x, cuts[:-1]), scales)]
            return np.concatenate([np.ravel(np.asarray(q) / s)
                                   for q, s in zip(jax.tree.leaves(linear(jax.tree.unflatten(tree, parts))), scales)])

        start = time.time()
        value = eigs(LinearOperator((cuts[-1],) * 2, apply, dtype=float), k=8, which="LM", tol=1e-3, ncv=48,
                     return_eigenvectors=False)
        dt = np.arange(1., 3000.)[:, None] * value
        held = (abs(1 + dt + dt**2 / 2 + dt**3 / 6) < 1 + 1e-3).all(1)
        print(f"  {name:34s} longest step {np.argmin(held):5d} s   (fastest {value[abs(value).argmax()]:.2e} per s; "
              f"{time.time() - start:.0f} s)", flush=True)


def across(rows, W, form, dt, days, eddy, noise=.01):
    """Time stepping over the poles. Entropy per unit mass is no longer uniform, so what is printed is the largest
    distance of the winds from their start (only noise and errors if ``eddy`` is 0), and the budgets."""
    rows, W, dt, days = int(rows), float(W), float(dt), float(days)
    where = across_the_poles(rows, W, float(eddy), float(noise))
    first, where = where[3], where[:3]
    n, parts = round(days * DAY / 10 / dt), 10
    go, state = jax.jit(partial(advance, form=form, config=where[0], planet=where[1], column=where[2], dt=dt, steps=n)), first
    u0 = core.winds(first, *where[:2])[0]
    line, area = f"{rows} rows, {W:.0f} m/s, eddies {eddy}, {form}, {dt:.0f} s, every {days * 2.4:g} h: ", 5.1e14
    for part in range(parts):
        state = go(state)
        if not bool(jnp.isfinite(state.entropy).all() & (state.mass > 0).all()):
            return print(line + f" FAILED before {(part + 1) * days * 2.4:g} h", flush=True)
        line += f" {float(abs(core.winds(state, *where[:2])[0] - u0).max()):.2f}"
    a, b = core.totals(first, *where), core.totals(state, *where)
    T = core.air(state, where[1], where[2]).T
    print(line + f"; energy {float(b.kinetic + b.rest - a.kinetic - a.rest) / area / days / DAY:+.1e} W/m2, "
          f"angular momentum {float((b.wind - a.wind) / jnp.sum(abs(first.angular_momentum) * core.rows_of(*where[:2]).area)):+.0e}, "
          f"vapour {float(b.water[0] / a.water[0] - 1):+.0e}, least {float(state.water[0].min()):+.0e} kg/m2, T {float(T.min()):.0f} to "
          f"{float(T.max()):.0f} K, max wind {float(abs(core.winds(state, *where[:2])[0]).max()):.0f}", flush=True)


def wave(rows, form, dt, days, moist="dry"):
    """The baroclinic wave on 26 levels: the least surface pressure each day, and the surface pressure for comparison."""
    rows, dt, days = int(rows), float(dt), int(days)
    config, planet, column, state = baroclinic_wave(rows, moist=moist == "moist")
    where, first = (config, planet, column), jax.tree.map(jnp.asarray, state)
    state, start, kept = first, time.time(), []
    go = jax.jit(partial(advance, form=form, config=config, planet=planet, column=column, dt=dt, steps=round(DAY / dt)))
    a = core.totals(first, *where)
    for day in range(1, days + 1):
        state = go(state)
        if not bool(jnp.isfinite(state.entropy).all() & (state.mass > 0).all()):
            return print(f"{rows} rows, {form}, {dt:.0f} s, {moist}: FAILED on day {day}", flush=True)
        kept.append(np.asarray(core.interface_pressure(state.mass, planet, column)[-1]))
        b = core.totals(state, *where)
        print(f"{rows} rows, {form}, {dt:.0f} s, {moist}, day {day}: least ps {kept[-1].min() / 100:.2f} hPa, energy "
              f"{float(b.kinetic + b.rest - a.kinetic - a.rest) / 5.1e14 / day / DAY:+.1e} W/m2, angular momentum "
              f"{float((b.wind + b.rotation - a.wind - a.rotation) / a.wind):+.0e} [{time.time() - start:.0f} s]", flush=True)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / f"wave_{rows}_{form.split(',')[0]}_{dt:.0f}_{moist}.npy", np.stack(kept).astype("f4"))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
