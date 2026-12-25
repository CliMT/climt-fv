"""Noise in the wind on climt's 28 layers (isothermal, flat ground) under the split step.

    python long.py SPACING_KM HOURS STEP SUB_STEPS OFFCENTRE DAMPING SCHEME WIND NOISE

Prints the largest departure of the wind from its mean and the largest |w| at six times.
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import acoustic as A
import amplify as Q
from climt_fv._xp import tree_map
from climt_fv.dycore.energy import total_energy
from climt_fv.dycore.model import max_stable_dt

jax.config.update("jax_enable_x64", True)

if __name__ == "__main__":
    km, hours, dt, n, offcentre, damping, scheme, wind, noise = sys.argv[1:]
    km, hours, dt, n, wind = float(km), float(hours), float(dt), int(n), float(wind)
    config, column, s = Q.basic(Q.climt(), 1e3 * km, wind, scheme=scheme, columns=16)
    limit = float(max_stable_dt(s, config, Q.EARTH))
    s = s._replace(wind=(s.wind[0] + float(noise) * np.random.default_rng(0).standard_normal(config.shape),))
    s = first = tree_map(jnp.asarray, s)

    @jax.jit
    def sixth(s):
        def go(s, _):
            return A.step(s, config, Q.EARTH, column, dt, n, float(offcentre), float(damping)), None
        return jax.lax.scan(go, s, None, length=round(hours * 600 / dt))[0]
    t, u, w = time.time(), [], []
    for _ in range(6):
        s = sixth(s)
        u.append(float(jnp.abs(s.wind[0] - s.wind[0].mean()).max()))
        w.append(float(jnp.abs(s.w).max()))
    lost = float(total_energy(s, config, Q.EARTH, column) - total_energy(first, config, Q.EARTH, column))
    print(f"climt28 {km:g} km {hours:g} h, step {dt:g} s ({dt / limit:.0f} x explicit), n {n}, off {offcentre}, "
          f"damp {damping}, {scheme}, wind {wind:g}, noise {noise}: |u'| " + " ".join(f"{a:.1e}" for a in u)
          + " |w| " + " ".join(f"{a:.1e}" for a in w)
          + f" energy {lost / hours / 3600:+.1e} W/m2 ({time.time() - t:.0f} s)")
