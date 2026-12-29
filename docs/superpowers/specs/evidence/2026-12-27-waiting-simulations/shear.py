"""Issue 46: noise that grows in wind with shear. Is it the sub-steps, the lattice or the air?

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/shear.py "KEY=VALUE ..." ...

From the root of the repository. The setting of step_limit.py, dry and over flat ground, with
    top=60 bottom=-20 (m/s)  along=x  rows=12  columns=12  nz=10  lattice=squares  scheme=upwind3  dx=1000  n=4 (0: the explicit step)  dt=3.96 (s)  time=3600 (s)
Prints the growth rate of the difference between a run with noise of 1e-6 m/s and one without, over the second half, per hour in e-foldings; the
wave (waves along x, along y in the box) that holds most of it at the end with its share; the layer where it is largest; and the lowest
Richardson number of the wind: a steady flow with more than 1/4 everywhere has no growing waves (Miles 1961, Howard 1961)."""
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

PLANET = Planet.earth()


def case(top="60", bottom="-20", along="x", rows="12", columns="12", nz="10", lattice="squares", scheme="upwind3", dx="1000", n="4", dt="3.96", time="3600"):
    shape = (int(nz), int(rows), int(columns)); dt = float(dt)
    config = DycoreConfig(shape, float(dx), lattice, n_acoustic=int(n) or None, scalar_scheme=scheme, momentum_scheme=scheme)
    edges = np.linspace(1e3, 1e5, shape[0] + 1)[:, None, None]
    middle, zero = .5 * (edges[1:] + edges[:-1]), np.zeros(shape)
    mass = np.diff(edges, axis=0) / PLANET.g0 + zero
    column = Column(1e3, np.full((shape[0], 1, 1), 1 / shape[0]))
    entropy = mass * sigma(288., middle, mass, (), PLANET)
    z = balanced_heights(mass, entropy, (), 0., PLANET, column)
    profile = np.linspace(float(top), float(bottom), shape[0])
    height = .5 * (z[1:] + z[:-1])[:, 0, 0]
    richardson = PLANET.g0**2 / (PLANET.cp_dry * 288) / (np.diff(profile) / np.diff(height))**2 if top != bottom else np.array([np.inf])
    winds = [zero + (profile[:, None, None] if axis == along else 0) for axis in ("x", "y", "third")[:len(config.geometry.shifts)]]
    if lattice == "hexagons":                       # the third direction is the second less the first; wind along the first
        winds[1], winds[2] = .5 * winds[0], -.5 * winds[0]
    state = DycoreState(tuple(winds), mass, entropy, (), z, zero)
    rng = np.random.default_rng(0)
    noisy = state._replace(wind=tuple(u + rng.uniform(-1e-6, 1e-6, shape) for u in winds))
    pair = jax.tree.map(lambda *a: jnp.stack(a), state, noisy)
    longest = float(max_stable_dt(state, config, PLANET, safety=1., column=column))
    steps = int(float(time) / dt / 4)

    @jax.jit
    def go(pair):
        one = jax.vmap(lambda s: step(s, config, PLANET, column, dt)[0])
        return jax.lax.scan(lambda s, _: (one(s), None), pair, None, length=steps)[0]

    sizes = []
    for _ in range(4):
        pair = go(pair)
        sizes.append(max(float(jnp.abs(u[1] - u[0]).max()) for u in pair.wind))
    w = np.asarray(pair.w[1] - pair.w[0])
    power = abs(np.fft.fft2(w))**2
    total = power.sum(0); ky, kx = divmod(int(total.argmax()), shape[2])
    ky, kx = (k - m if k > m // 2 else k for k, m in ((ky, shape[1]), (kx, shape[2])))
    share = total.max() * (2 if (2 * kx % shape[2], 2 * ky % shape[1]) != (0, 0) else 1) / total.sum()
    rate = np.log(sizes[3] / sizes[1]) / (2 * steps * dt) * 3600
    return (f"dt/limit {dt / longest:.2f}, Ri {richardson.min():.2f}: grows {rate:+7.2f} per hour, {sizes[3] / 1e-6:.1e} of the noise at the end; "
            f"wave ({kx}, {ky}) holds {100 * share:.0f} %, layer {int((w**2).mean((1, 2)).argmax())} of {shape[0]}")


for words in sys.argv[1:]:
    print(f"{words:52s} {case(**dict(word.split('=') for word in words.split()))}", flush=True)
