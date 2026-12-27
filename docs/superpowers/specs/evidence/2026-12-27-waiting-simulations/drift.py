"""Issue 21: why dilute and full air drift apart faster than the vapour grows at 9 K/km.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/drift.py LAPSE_K_PER_KM E_REF [TAU]

From the root of the repository; TAU is the condensation time (20 s). Follows, every 25 s, for the start of the gate test_dilute_differs_in_proportion_to_vapour:
  drift    rms difference in T between dilute and full air over the largest vapour share, K
  warmed   what a small warming does within dilute air alone: rms difference in T between two dilute runs, one of which starts warmer by
           0.001 K x vapour / largest vapour, over that difference at the start. No weight of vapour in it.
  lifted   what the lift of the vapour does within dilute air alone, K: rms difference in T between two dilute runs, one of which gets 1 % of
           the lift that light vapour has, g (Rv/Rd - 1) (share - its mean over the level), as a kick to w every second. Per unit of
           largest vapour share, so it can be compared with the drift.
  pattern  correlation of the two differences, drift and lifted
  w        largest wind upwards in full and in dilute air, m/s"""
import sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from climt_fv import dycore
from climt_fv.benard import box, cases
from climt_fv.benard.physics import air_planet
from tests.benard_box_helpers import diagnostics

lapse, e_ref = float(sys.argv[1]), float(sys.argv[2])
tau = float(sys.argv[3]) if len(sys.argv) > 3 else 20.
START = dict(cells=(12, 12, 12), width=8e3, t_ground=305., humidity=.9, exchange=.05, tau_rad=40 * 86400., slab_heat=1e6, slab_water=100.,
             e_ref=e_ref, tau=tau, lapse=lapse * 1e-3, entropy=False)
config, params, column, full = cases.compressible_box("full", **START)
diluted, *_, dilute = cases.compressible_box("dilute", **START)
air = full.air
_, p, T, _ = diagnostics(air, "full", params)
planet, vapour = air_planet("dilute", params.planet), air.water[:1]


def dilute_at(T):
    """Dilute air of the mass, vapour and pressure of the full air, at the temperature T."""
    entropy = air.mass * dycore.thermo.sigma(T, p, air.mass, vapour, planet)
    z = dycore.balanced_heights(air.mass, entropy, vapour, air.z[-1], planet, column)
    return dilute._replace(air=dilute.air._replace(mass=air.mass, entropy=entropy, water=vapour, z=z))


share = vapour[0] / air.mass
runs = [("full", config, full), ("dilute", diluted, dilute_at(T)), ("dilute", diluted, dilute_at(T + 1e-3 * share / share.max())),
        ("dilute", diluted, dilute_at(T))]
runs = [(kind, c, jax.tree.map(jnp.asarray, s)) for kind, c, s in runs]
LIFT, EVERY = .01 * params.planet.g0 * (params.planet.r_vap / params.planet.r_dry - 1), 1.


def rms(a, b):
    return float(jnp.sqrt(jnp.mean((a - b)**2)))


@jax.jit
def kick(state):
    q = state.air.water[0] / state.air.mass
    q = q - q.mean((1, 2), keepdims=True)
    return state._replace(air=state.air._replace(w=state.air.w.at[1:].add(EVERY * LIFT * .5 * (q[1:] + q[:-1]))))


def lifted(state, c, seconds):
    for _ in range(seconds):
        state = box.run(kick(state), c, params, column, .5, 2).state
    return state


temperatures = [diagnostics(s.air, kind, params)[2] for kind, _, s in runs]
first = rms(temperatures[1], temperatures[2])
print(f"lapse {lapse} K/km, saturation {e_ref:.0f} Pa, condensation time {tau:g} s, largest vapour share {float(share.max()):.5f}")
for time in range(25, 301, 25):
    runs = [(kind, c, box.run(s, c, params, column, .5, 50).state if i < 3 else lifted(s, c, 25)) for i, (kind, c, s) in enumerate(runs)]
    T = [diagnostics(s.air, kind, params)[2] for kind, _, s in runs]
    most = float((runs[0][2].air.water[0] / runs[0][2].air.mass).max())
    print(f"  {time:3d} s  drift {rms(T[0], T[1]) / most:7.3f}  lifted {100 * rms(T[3], T[1]) / most:7.3f}  warmed {rms(T[2], T[1]) / first:6.3f}  "
          f"pattern {float(jnp.corrcoef((T[0] - T[1]).ravel(), (T[3] - T[1]).ravel())[0, 1]):6.3f}  w {float(runs[0][2].air.w.max()):5.2f} {float(runs[1][2].air.w.max()):5.2f}", flush=True)
