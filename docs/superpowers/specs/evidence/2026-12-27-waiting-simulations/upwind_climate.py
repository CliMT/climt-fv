"""Issue 34: a climate of shallow water, for the share of the upwind part that such runs need.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/upwind_climate.py ROWS UPWIND DAYS OUT.npz [TAU]

From the root of the repository. The water is drawn towards Galewsky's jet (80 m/s at 45 N, in balance) with a time scale of TAU days (10):
after every step, state += dt / TAU (jet - state). The jet is unstable, so it feeds eddies for ever. The first 100 days are not counted.
Prints two averages, one for each half of the rest: their difference is the sampling error."""
import sys
import time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from climt_fv.shallow_water import cases
from climt_fv.shallow_water.sphere import SphereState, energy, max_stable_dt, step, winds

rows, upwind, days, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tau = (float(sys.argv[5]) if len(sys.argv) > 5 else 10.) * cases.DAY
SPIN = 100
config, planet, _, state = cases.jet(rows, upwind=upwind)
goal = SphereState(*(jnp.asarray(q) for q in cases.jet(rows, bump=0.).state))
state = SphereState(*(jnp.asarray(q) for q in state))
steps = int(np.ceil(cases.DAY / (.8 * max_stable_dt(state, config, planet)))); dt = cases.DAY / steps
lat = config.latitudes
area = jnp.asarray(planet.radius**2 * np.cos(lat)[:, None] * np.pi / rows * 2 * np.pi / config.columns)
band = (np.degrees(lat) > 25) & (np.degrees(lat) < 65)
edge = np.degrees(config.latitude_edges); vband = (edge > 25) & (edge < 65)


def waves(q, where):
    """Variance per zonal wavenumber, mean over the band, m2/s2."""
    p = 2 * jnp.abs(jnp.fft.rfft(q, axis=1) / config.columns)**2
    return (p * where[:, None]).sum(0) / where.sum()


def rough(q):
    """Share of the eddies' variance equatorward of 60 degrees that changes sign from cell to cell, along x and along y: 1 for such waves alone."""
    cut = q.shape[0] // 6
    e = (q - q.mean(1, keepdims=True))[cut:-cut]
    x = jnp.roll(e, 1, 1) - 2 * e + jnp.roll(e, -1, 1)
    y = e[2:] - 2 * e[1:-1] + e[:-2]
    return jnp.stack([(x**2).mean(), (y**2).mean()]) / 16 / (e**2).mean()


@jax.jit
def day(s):
    def one(s, _):
        new, flux = step(s, config, planet, dt)
        pulled = SphereState(*(q + dt / tau * (g - q) for q, g in zip(new, goal)))
        return pulled, (flux.removed.sum(), s.h.min())
    s, (lost, low) = jax.lax.scan(one, s, None, length=steps)
    u, v = winds(s, config, planet)
    vc = jnp.concatenate([v[:1] * 0, v]) / 2 + jnp.concatenate([v, v[:1] * 0]) / 2
    uc = (u + jnp.roll(u, -1, 1)) / 2
    eddy_u, eddy_v = uc - uc.mean(1, keepdims=True), vc - vc.mean(1, keepdims=True)
    ke = energy(s, config, planet)[0]
    return s, dict(u=u.mean(1), eke=.5 * (eddy_u**2 + eddy_v**2).mean(1), uv=(eddy_u * eddy_v).mean(1), spectrum=waves(u, band) + waves(v, vband),
                   rough_u=rough(u), rough_v=rough(v), lost=lost.mean(), ke=ke, low=low.min())


tic, kept = time.time(), []
for d in range(days):
    state, m = day(state)
    m = {k: np.asarray(q) for k, q in m.items()}
    if not np.isfinite(m["ke"]) or m["low"] <= 0:
        print(f"{rows} rows, upwind {upwind}: FAILED on day {d + 1}"); sys.exit()
    kept.append(m)
    if d == 1:
        begin = time.time()
series = {k: np.stack([m[k] for m in kept]) for k in kept[0]}
np.savez(out, lat=lat, **series)
print(f"{rows} rows, upwind {upwind}, step {dt:.0f} s, {days} days, {(time.time() - begin) / (days - 2):.2f} s a day")
w = np.cos(lat) / np.cos(lat).sum()
half = (days - SPIN) // 2
for a in (SPIN, SPIN + half) if half > 0 else ():
    m = {k: q[a:a + half].mean(0) for k, q in series.items()}
    print(f"  jet {m['u'].max():5.1f} m/s at {np.degrees(lat[m['u'].argmax()]):4.1f}; eddies {(w * m['eke']).sum():5.1f} m2/s2, kinetic energy {m['ke'] / 5.1e18:.1f}; "
          f"lost to upwinding {100 * m['lost'] * 86400 / m['ke']:.2f} % of it a day; sign changes u {m['rough_u'][0]:.1e} {m['rough_u'][1]:.1e} v {m['rough_v'][0]:.1e} {m['rough_v'][1]:.1e}")
