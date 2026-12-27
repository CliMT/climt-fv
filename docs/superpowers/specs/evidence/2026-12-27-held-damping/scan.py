"""Does damping that is held over a step with acoustic sub-steps make sound grow in the package's own boxes, how fast,
and what cures it, there and in sheared wind (issue 136)?

    PYTHONPATH=$PWD python .../scan.py CASE [HOW ...]

From the root of the repository. The model's whole step is differentiated about air that is the same in every column,
one cell and field at a time (JAX); a Fourier transform along x splits the result into one matrix per wave. Printed is
the fastest growth per step of waves that turn by more than a quarter turn per step, so convection is left out, at
shares of the limit of dycore.max_stable_dt (safety 1), with the time in which it grows by the factor e. After "beyond"
is the same for the waves alone whose horizontal sound turns by more than half a turn. From 0.9 on the shortest waves
turn so far that they look slow, and are left out. After "slow" is the growth of all waves that turn by less than a
quarter turn: gravity waves, and convection where the air is unstable. HOW is any of

    held        all processes once per step, as the package does
    stages      all at every Runge-Kutta stage
    uncentred   held, with off_centring=0
    damped=G    held, and the pressure that drives the wind at the end of a sub-step runs ahead by G times its change
                over the sub-step, as in other split-explicit models (not in the package)
"""

import sys
from dataclasses import replace

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv import dycore  # noqa: E402
from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.benard import cases  # noqa: E402
from climt_fv.benard.physics import physics  # noqa: E402
from climt_fv.dycore import acoustic, model  # noqa: E402
from climt_fv.dycore.cases import slice as slices  # noqa: E402
from climt_fv.dycore.thermo import sigma  # noqa: E402
from climt_fv.tridiagonal import solve  # noqa: E402

PLANET = dycore.Planet.earth()
SHARES = (.5, .6, .7, .8, .9)
COLUMNS = 48


def of_box(made, **changed):
    """(config, planet, column, air, what acts) of a dry ``cases`` box with 4 sub-steps; its slab stays as it is."""
    config, params, column, state = made
    params = params._replace(**changed)
    grid = replace(config.dycore, n_acoustic=4)

    def acting(air):
        slab = tree_map(jnp.asarray, tree_map(lambda a: a.mean() + 0 * a, state.slab))
        out, _ = physics(air, slab, 1., config.kind, config.surface, grid, params)
        return dycore.sources.add(*out.values())
    return grid, params.planet, column, state.air, acting


def sheared(top, bottom, layers=10, spacing=1000., act=None):
    """The case of issue 136: isothermal air in layers of equal mass, the wind linear in the layer."""
    config = dycore.DycoreConfig((layers, 1, COLUMNS), spacing, n_acoustic=4)
    edges = np.linspace(1e3, 1e5, layers + 1)[:, None, None]
    mass = np.diff(edges, axis=0) / PLANET.g0 + np.zeros(config.shape)
    entropy = mass * sigma(288., .5 * (edges[1:] + edges[:-1]), mass, (), PLANET)
    column = dycore.Column(1e3, np.full((layers, 1, 1), 1 / layers))
    u = np.linspace(top, bottom, layers)[:, None, None] + 0 * mass
    z = dycore.balanced_heights(mass, entropy, (), 0., PLANET, column)
    return config, PLANET, column, dycore.DycoreState((u,), mass, entropy, (), z, 0 * mass), act


def density_current():
    """Its air at rest without the cold bubble, 200 m, with the benchmark's 75 m2/s."""
    config, planet, column, state = slices.density_current(200.)
    config = replace(config, shape=(config.shape[0], 1, COLUMNS), n_acoustic=4)
    air = tree_map(lambda a: a[..., :1] + np.zeros(COLUMNS), state)
    diffuse = slices.diffusion(75.)
    return config, planet, column, air, lambda at: diffuse(at, 0., config, planet, column)


CASES = {
    "rest": lambda: sheared(0., 0.),
    "wind": lambda: sheared(20., 20.),
    "shear": lambda: sheared(60., -20.),
    "shear 500 m": lambda: sheared(60., -20., spacing=500.),
    "shear 2 km": lambda: sheared(60., -20., spacing=2000.),
    "box": lambda: of_box(cases.compressible_box("dry", (16, 1, COLUMNS), width=COLUMNS * 1e3)),
    "box 200 m": lambda: of_box(cases.compressible_box("dry", (40, 1, COLUMNS), depth=2e3, width=COLUMNS * 200.)),
    "pauluis held": lambda: of_box(cases.pauluis_held("dry", COLUMNS, 40, hydrostatic=False)),
    "radiation 6 h, 10 km": lambda: of_box(
        cases.compressible_box("dry", (20, 1, COLUMNS), depth=18e3, width=COLUMNS * 1e4), tau_rad=6 * 3600.),
    "density current": density_current,
    "box 50 m": lambda: of_box(cases.compressible_box("dry", (20, 1, COLUMNS), depth=1e3, width=COLUMNS * 50.)),
    "radiation 1 h, 1 km": lambda: of_box(
        cases.compressible_box("dry", (16, 1, COLUMNS), width=COLUMNS * 1e3), tau_rad=3600.),
}


def damped_sub_step(ahead):
    """``acoustic.sub_step`` with the pressure of the last push of the wind ``ahead`` changes further."""
    def sub_step(y, slow, frozen, dtau, config, planet, column):
        s = frozen.state

        def pushed(state, before=None):
            departure = tree_map(lambda a, b: a - b, state, s)
            p = acoustic._pressure_departure(frozen, departure)
            at = p if before is None else p + 2 * ahead * (p - before)      # twice: only this half has it
            pushes = acoustic.wind_departure(frozen, departure, at, config, planet, column)
            return tuple(u + .5 * dtau * (r + a) for u, r, a in zip(state.wind, slow.wind, pushes)), departure, p

        wind, old, p = pushed(y)
        departure = tuple(u - v for u, v in zip(wind, s.wind))
        (mass_rate, entropy_rate, water_rate, z_rate), across, heat = acoustic._moved_by(frozen, departure, config,
                                                                                         planet, column)
        mass = y.mass + dtau * (slow.mass + mass_rate)
        entropy = y.entropy + dtau * (slow.entropy + entropy_rate)
        water = tuple(q + dtau * (a + b) for q, a, b in zip(y.water, slow.water, water_rate, strict=True))
        new = .5 * (1 + config.off_centring)
        free = y.z + dtau * (slow.z + acoustic.with_ground(z_rate + (1 - new) * y.w - s.w))
        at_free = tree_map(lambda a, b: a - b, dycore.DycoreState(wind, mass, entropy, water, free, y.w), s)
        lift = ((1 - new) * acoustic._lift_departure(frozen, p, old.mass, planet)
                + new * acoustic._lift_departure(frozen, acoustic._pressure_departure(frozen, at_free), at_free.mass,
                                                 planet))
        stiff = acoustic.with_ends(-(dtau * new)**2 * frozen.pressure.depth)
        above, below, m = stiff[:-2], stiff[1:-1], acoustic.interface_mass(s.mass)
        w = solve(-above / m, 1 + (above + below) / m, -below / m, y.w + dtau * (slow.w - lift))
        state = dycore.DycoreState(wind, mass, entropy, water, free + dtau * new * acoustic.with_ground(w), w)
        state = state._replace(wind=pushed(state, p)[0])
        return state, acoustic.Moved(tuple(a + b for a, b in zip(frozen.parts.fluxes.across, across)),
                                     frozen.heat + heat)
    return sub_step


def scan(name, how):
    config, planet, column, air, acting = CASES[name]()
    if how == "uncentred":
        config = replace(config, off_centring=0.)
    base = tree_map(lambda a: jnp.asarray(np.mean(a, axis=-1, keepdims=True) + 0 * np.asarray(a)), air)
    model.sub_step = damped_sub_step(float(how.split("=")[1])) if how.startswith("damped") else acoustic.sub_step
    layers = config.shape[0]
    limit = float(dycore.max_stable_dt(base, config, planet, safety=1., column=column))
    mass, depth = np.asarray(base.mass)[:, 0, 0], np.asarray(base.z[:-1] - base.z[1:])[:, 0, 0]
    # disturbances of about the same energy: 1 m/s, and the share 1/347 of a layer's mass, entropy and depth
    units = jnp.asarray(np.concatenate([np.ones(layers), mass / 347, 700 * mass / 347, depth / 347, np.ones(layers)]))

    def advance(q, dt):
        u, m, entropy, z, w = q.reshape(5, *config.shape)
        s = dycore.DycoreState((u,), m, entropy, (), jnp.concatenate([z, base.z[-1:]]), w)
        if acting is None:
            new = dycore.step(s, config, planet, column, dt)[0]
        elif how == "stages":
            def forces(at):
                a = acting(at)
                return dycore.Forces(a.momentum, a.energy, a.force_w), None
            new = dycore.step_with_forces(s, config, planet, column, dt, forces)[0]
        else:
            new = dycore.step(s, config, planet, column, dt, acting(s))[0]
        return jnp.concatenate([new.wind[0], new.mass, new.entropy, new.z[:-1], new.w])

    start = jnp.concatenate([base.wind[0], base.mass, base.entropy, base.z[:-1], base.w])

    @jax.jit
    def responses(dt):
        def one(k):
            nudge = jnp.zeros(start.shape).at[k, 0, 0].set(units[k])
            return jax.jvp(lambda q: advance(q, dt), (start,), (nudge,))[1][:, 0] / units[:, None]
        return jax.lax.map(one, jnp.arange(5 * layers), batch_size=8)

    text = []
    for share in SHARES:
        dt = share * limit
        waves = np.moveaxis(np.fft.fft(np.asarray(responses(dt)), axis=-1), 0, 1)       # (out, in, wave)
        best, beyond, slow = (-np.inf, 0, 0.), -np.inf, -np.inf
        for k in range(1, COLUMNS // 2 + 1):
            values = np.linalg.eigvals(waves[:, :, k])
            quick = np.abs(np.angle(values)) > np.pi / 2
            fast, slow = values[quick], max(slow, np.log(np.abs(values[~quick]).max(initial=1e-300)))
            if fast.size:
                top = fast[np.argmax(np.abs(fast))]
                best = max(best, (np.log(np.abs(top)), k, abs(np.angle(top))))
                if 2 * 2.8 * share * np.sin(np.pi * k / COLUMNS) > np.pi:
                    beyond = max(beyond, np.log(np.abs(top)))
        time = f", e in {dt / best[0] / 3600:.2g} h" if best[0] > 1e-9 else ""
        text.append(f"{share:g}: {best[0]:+.1e} (wave {best[1]}, {best[2] / np.pi:.2f} pi{time})"
                    + (f" beyond {beyond:+.1e}" if beyond > -np.inf else "") + f" slow {slow:+.1e}")
    print(f"{name}, {how}, limit {limit:.3g} s: " + "; ".join(text), flush=True)


if __name__ == "__main__":
    for one in sys.argv[2:] or ("held", "stages", "damped=0.1"):
        scan(sys.argv[1], one)
