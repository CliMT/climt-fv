"""Issue 33: the depth around the rows next to the pole 1.7 hours after day 0.5. Arguments ROWS SEED UPWIND, else as strong.py."""

import sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-23-horizontal-grids")
import measure
from climt_fv.planet import Planet
from climt_fv.shallow_water.sphere import SphereConfig, SphereState, energy, from_winds, max_stable_dt, step, winds
n, seed, upwind = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
days = float(sys.argv[4]) if len(sys.argv) > 4 else 10.
name = measure.PLANETS["HD 209458b"]; a, omega, c = name[:3]
config = SphereConfig(n, upwind=upwind)
planet = Planet.earth()._replace(radius=a, omega=omega, g0=10.)
H = c**2 / planet.g0
lat, edges, lon = config.latitudes, config.latitude_edges, config.longitudes
x = measure.points(lat, lon)[0]
xu, east, _ = measure.points(lat, lon - np.pi / config.columns)
xv, _, north = measure.points(edges, lon)
h = H * measure.thickness(x, name, seed, .02, True)
state = from_winds(h, (measure.wind(xu, name, seed) * east).sum(-1), (measure.wind(xv, name, seed) * north).sum(-1), config, planet)
state = SphereState(*(jnp.asarray(q) for q in state))
dt = float(max_stable_dt(state, config, planet, safety=.35)); steps = int(np.ceil(6 * 3600 / dt)); dt = 6 * 3600 / steps

@jax.jit
def quarter(s):
    def one(carry, _):
        s, low, when, k = carry
        s = step(s, config, planet, dt)[0]
        m = jnp.min(s.h)
        return (s, jnp.where(jnp.isnan(m), low, jnp.minimum(low, m)), jnp.where((m <= 0) & (when < 0), k, when), k + 1), (m, jnp.argmin(s.h))
    (s, low, when, _), (m, where) = jax.lax.scan(one, (s, jnp.inf, -1, 0), None, length=steps)
    return s, low, when, m, where


quarter(state)
for k in range(2): state, low, when, m, where = quarter(state)

import functools
one = jax.jit(functools.partial(step, config=config, planet=planet, dt=dt))
for t in range(int(1.7*3600/dt)): state = one(state)[0]
u, v = (np.asarray(q) for q in winds(state, config, planet)); hh = np.asarray(state.h)/H
for r in (-1, -2, -3, -6):
    p = abs(np.fft.rfft(hh[r]))/config.columns*2
    print(f"lat {np.degrees(lat[r]):.1f}: h {hh[r].min():.3f} to {hh[r].max():.3f}, amplitude of waves 1-3 {np.round(p[1:4],3)}, 4-8 {np.round(p[4:9],3)}, largest beyond {p[9:].max():.3f} at {9+p[9:].argmax()}; u up to {abs(u[r]).max():.0f}")
print(np.round(hh[-1],2))
