"""Issue 46: the longest step with 4 acoustic sub-steps, in three dimensions, for other winds, schemes, water and hills.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-sound-in-shear/step_limit.py "KEY=VALUE ..." ...

From the root of the repository. The setting of tests/test_dycore_acoustic_jax.py: 10 layers of equal mass, lid at 10 hPa, 288 K, 12 x 12
cells of 1 km. Each argument is a case, words changed from
    wind=20,20  bottom=same  scheme=upwind3  momentum=scheme  limiter=None  q=0  hill=0  lattice=squares  steps=400  n=4 (sub-steps; 0: the explicit step)
wind, in m/s along x and y, is that of the top layer; from there it changes evenly to bottom at the ground. q is the vapour's mass fraction at the
ground, falling as the cube of the pressure; the pressure is that of its weight. hill is the height in m of one smooth hill.

Two runs start with different noise of 1e-6 m/s in the wind. Prints the largest difference between their winds at the end over that at the start,
with steps of 0.8 (the package's choice), 1 and 1.1 times the limit; the background is no part of it, steady or not."""
import sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.energy import balanced_heights
from climt_fv.dycore.model import max_stable_dt, step
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import sigma
from climt_fv.planet import Planet

PLANET, NZ, N = Planet.earth(), 10, 12


def setting(wind="20,20", bottom=None, scheme="upwind3", momentum=None, limiter=None, q="0", hill="0", lattice="squares", steps="400", n="4"):
    config = DycoreConfig((NZ, N, N), 1e3, lattice, n_acoustic=int(n) or None, scalar_scheme=scheme, momentum_scheme=momentum or scheme, limiter=limiter)
    x = np.arange(N) / N
    ground = float(hill) * np.sin(np.pi * x)**2 * np.sin(np.pi * x)[:, None]**2
    p_ground = 1e5 * np.exp(-PLANET.g0 * ground / (PLANET.r_dry * 288))
    level = np.linspace(0, 1, NZ + 1)[:, None, None]
    edges = 1e3 + level * (p_ground - 1e3)
    middle = .5 * (edges[1:] + edges[:-1])
    mass, zero = np.diff(edges, axis=0) / PLANET.g0, np.zeros((NZ, N, N))
    water = (mass * float(q) * (middle / 1e5)**3,) if float(q) else ()
    column = Column(1e3, np.full((NZ, 1, 1), 1 / NZ))
    entropy = mass * sigma(288., middle, mass, water, PLANET)
    z = balanced_heights(mass, entropy, water, ground, PLANET, column)
    top = [float(u) for u in wind.split(",")]
    low = [float(u) for u in bottom.split(",")] if bottom else top
    down = np.linspace(0, 1, NZ)[:, None, None]
    along_x, along_y = (zero + a + (b - a) * down for a, b in zip(top, low))
    winds = [a * along_x + b * along_y for a, b in config.geometry.normals]         # on hexagons three directions share it
    state = DycoreState(tuple(winds), mass, entropy, water, z, zero)
    limit = float(max_stable_dt(state, config, PLANET, safety=1., column=column))
    return config, state, column, limit, int(steps)


def growth(config, state, column, limit, steps):
    twins = []
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        twins.append(jax.tree.map(jnp.asarray, state._replace(wind=tuple(u + rng.uniform(-1e-6, 1e-6, u.shape) for u in state.wind))))
    pair = jax.tree.map(lambda *a: jnp.stack(a), *twins)

    @jax.jit
    def go(pair, dt):
        one = jax.vmap(lambda s: step(s, config, PLANET, column, dt)[0])
        return jax.lax.scan(lambda s, _: (one(s), None), pair, None, length=steps // 4)[0]

    def noise(pair):
        return max(float(jnp.abs(u[0] - u[1]).max()) for u in pair.wind)
    out = []
    for factor in (.8, 1., 1.1):
        now, sizes = pair, [noise(pair)]
        for _ in range(4):
            now = go(now, factor * limit)
            sizes.append(noise(now))
        out.append("blows up" if not np.isfinite(sizes[-1]) else f"{sizes[-1] / sizes[0]:.2g} (half way {sizes[2] / sizes[0]:.2g})")
    return out


for case in sys.argv[1:]:
    words = dict(word.split("=") for word in case.split())
    try:
        made = setting(**words)
        print(f"{case:60s} limit {made[3]:.3f} s, noise after {made[4]} steps of 0.8, 1, 1.1 x limit: " + " | ".join(growth(*made)), flush=True)
    except (ValueError, FloatingPointError) as error:
        print(f"{case:60s} {error}", flush=True)
