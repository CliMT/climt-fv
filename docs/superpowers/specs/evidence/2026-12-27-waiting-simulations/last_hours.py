"""Issue 33: where the depth falls in the last hours before the runs of strong.py fail, every quarter hour from day 0.5.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/last_hours.py ROWS SEED UPWIND

From the root of the repository."""
import sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-23-horizontal-grids")
import measure
from climt_fv.planet import Planet
from climt_fv.shallow_water.sphere import SphereConfig, from_winds, max_stable_dt, step
n, seed, upwind = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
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
state = jax.tree.map(jnp.asarray, state)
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
state, low, when, m, where = quarter(state)
m, where = np.asarray(m)/H, np.asarray(where)
print(f"{n} rows, seed {seed}, upwind {upwind}, step {dt:.0f} s, from day 0.5")
for t in np.arange(0, 3.01, .25):
    k = min(int(t*3600/dt), steps-1); i, j = divmod(int(where[k]), config.columns)
    print(f"  +{t:4.2f} h lowest {m[k]:+.3f} at lat {np.degrees(lat[i]):+5.1f} lon {np.degrees(lon[j]):5.1f}")
