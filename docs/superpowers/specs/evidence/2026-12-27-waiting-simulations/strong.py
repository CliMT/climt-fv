"""Issue 33: eddies of 1500 m/s on HD 209458b, through the library. Every quarter day: lowest depth over the mean, where, winds.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/strong.py ROWS SEED UPWIND DAYS FILTER

From the root of the repository. FILTER h passes the depth through the polar filter after every step, none does not. A test of the cause and
no cure: it keeps the winds and not the angular momentum. FILTER twice or fluxes takes the tendency of pole_filters.py."""
import sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-23-horizontal-grids")
import measure
from climt_fv.planet import Planet
from climt_fv.shallow_water.sphere import SphereConfig, energy, from_winds, max_stable_dt, step, winds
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
state = jax.tree.map(jnp.asarray, state)
dt = float(max_stable_dt(state, config, planet, safety=.35)); steps = int(np.ceil(6 * 3600 / dt)); dt = 6 * 3600 / steps

from climt_fv.shallow_water import sphere as _sp
rows_ = _sp._rows(config, planet); FILTER = sys.argv[5] == 'h'
if sys.argv[5] in ("twice", "fluxes"):
    sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-27-waiting-simulations")
    import pole_filters
    pole_filters.use(sys.argv[5])

@jax.jit
def quarter(s):
    def one(carry, _):
        s, low, when, k = carry
        s = step(s, config, planet, dt)[0]
        if FILTER:
            u, v = winds(s, config, planet)
            s = from_winds(rows_.smooth(s.h), u, v, config, planet)
        m = jnp.min(s.h)
        return (s, jnp.where(jnp.isnan(m), low, jnp.minimum(low, m)), jnp.where((m <= 0) & (when < 0), k, when), k + 1), (m, jnp.argmin(s.h))
    (s, low, when, _), (m, where) = jax.lax.scan(one, (s, jnp.inf, -1, 0), None, length=steps)
    return s, low, when, m, where

e0 = energy(state, config, planet); day = 0.
print(f"{n} rows, seed {seed}, upwind {upwind}, step {dt:.0f} s, start: lowest {float(state.h.min())/H:.3f}")
while day < days:
    state, low, when, m, where = quarter(state); day += .25
    k = int(when) if int(when) >= 0 else int(np.nanargmin(np.asarray(m)))
    i, j = divmod(int(where[k]), config.columns)
    u, v = (np.asarray(q) for q in winds(state, config, planet))
    print(f"  day {day:5.2f} lowest {float(m[k])/H:+.4f} at lat {np.degrees(lat[i]):+5.1f} lon {np.degrees(lon[j]):5.1f}, largest wind {max(np.nanmax(abs(u)), np.nanmax(abs(v))):6.0f}", flush=True)
    if int(when) >= 0 or not np.isfinite(np.asarray(m)).all():
        print(f"  FAILED on day {day - .25 + (k + 1) * dt / 86400:.3f}"); break
else:
    e = energy(state, config, planet); print(f"  RAN, energy {float((sum(e) - sum(e0)) / e0[0]):+.2f} of the kinetic")
