"""The split step on the box's benchmarks (tests/test_dycore_gates.py), beside the explicit step.

    python box.py CASE STEP SUB_STEPS OFFCENTRE DAMPING        STEP in s; 0 is the package's explicit step

CASE: wave10, wave20, wave40, hill, current400, current200, bubble, rain, moist.
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import acoustic as A
from climt_fv._xp import tree_map
from climt_fv.dycore.cases import slice as cases
from climt_fv.dycore.energy import total_energy
from climt_fv.dycore.model import max_stable_dt
from climt_fv.dycore.model import step as explicit
from climt_fv.dycore.sources import raining_out
from climt_fv.dycore.thermo import pressure_temperature

jax.config.update("jax_enable_x64", True)


def temperature(s, planet):
    return pressure_temperature(s.mass, s.entropy, s.water, s.z[:-1] - s.z[1:], planet)


def main(name, dt, n, offcentre, damping):
    processes, duration = None, {"w": 1200., "h": 10800., "c": 900., "b": 300., "r": 600., "m": 600.}[name[0]]
    if name.startswith("wave"):
        case = cases.wave(int(name[4:]))
    elif name == "hill":
        case = cases.hill(10)
    elif name.startswith("current"):
        case, mixing = cases.density_current(float(name[7:])), cases.diffusion(75.)

        def mixed(s):
            return mixing(s, 0., config, planet, column)
        processes = mixed
    else:
        case = cases.bubble(250., **({} if name == "bubble" else {"humidity": .01}))
    config, planet, column, state = case
    if name == "rain":
        height, x = .5 * (state.z[1:] + state.z[:-1]), (np.arange(config.shape[2]) + .5 - .5 * config.shape[2]) * 250.
        rate = jnp.asarray(np.where((height > 1000.) & (height < 3000.) & (np.abs(x) < 2000.), 1e-3, 0.))

        def rained(s):
            return raining_out(rate, s, config, planet)[0]
        processes = rained
    limit = float(max_stable_dt(state, config, planet))
    steps = int(np.ceil(duration / (dt or limit) - 1e-9))
    dt, label = duration / steps, "split" if dt else "explicit"
    s = start = tree_map(jnp.asarray, state)

    def body(carry, _):
        s, stated = carry
        sources = None if processes is None else processes(s)
        if sources is not None:
            stated = stated + dt * jnp.mean(jnp.sum(sources.energy, axis=0))
        new = (explicit(s, config, planet, column, dt, sources)[0] if label == "explicit"
               else A.step(s, config, planet, column, dt, n, offcentre, damping, sources))
        return (new, stated), (jnp.abs(new.wind[0]).max(), jnp.abs(new.w).max())
    advance = jax.jit(lambda s: jax.lax.scan(body, (s, 0.), None, length=steps))
    compiled = advance.lower(s).compile()
    t = time.time()
    (s, stated), (u, w) = jax.block_until_ready(compiled(s))
    took = time.time() - t
    before, after = (float(total_energy(q, config, planet, column)) for q in (start, s))
    out = [f"{name} {label} dt {dt:.3g} s ({dt / limit:.1f} x explicit)"
           + (f" n {n} off {offcentre} damp {damping}" if label == "split" else ""), f"{took:.1f} s of computing",
           f"energy not accounted for {after - before - float(stated):+.2e} J/m2",
           f"mass {float(s.mass.sum()) / state.mass.sum() - 1:+.0e}"]
    if name.startswith("wave"):
        from tests.reference import linear_waves as W
        nz, _, nx = config.shape
        z = np.linspace(planet.r_dry * 250. / planet.g0 * np.log(1e5 / column.p_top), 0, nz + 1)

        def exact(h):
            return W.solve(W.bubble, 1.6e5, 1200., h, nx, wind=20., n=32)
        T_r, u_r, _ = exact(.5 * (z[1:] + z[:-1]))
        pairs = ((np.asarray(temperature(s, planet)[1])[:, 0] - 250., T_r), (np.asarray(s.wind[0])[:, 0] - 20., u_r),
                 (np.asarray(s.w)[:, 0], exact(z[:-1])[2]))
        out.append("errors T u w " + " ".join(f"{np.sqrt(((a - r)**2).mean() / (r**2).mean()):.4f}" for a, r in pairs))
    elif name == "hill":
        out.append(f"largest |u| after 1 and 3 h {float(u[steps // 3 - 1]):.3f} {float(u[-1]):.3f} m/s")
    elif name.startswith("current"):
        p, T = temperature(s, planet)
        theta = np.asarray(T * (p / planet.p_ref)**(-planet.r_dry / planet.cp_dry)) - 300.
        out.append(f"front {cases.front(s, config, planet):.0f} m, lowest theta' {theta.min():.2f} K, "
                   f"asymmetry {np.abs(theta - theta[:, :, ::-1]).max():.0e} K")
    else:
        out.append(f"largest w at the end {float(s.w.max()):.4f} m/s")
    print(" | ".join(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
