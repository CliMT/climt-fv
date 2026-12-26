"""How long box_on_dycore.py takes to come to a balance: python box_steady.py strong|weak dry|dilute|full
full|hydrostatic HOURS. "strong": 12^3 cells, cooling over 6 hours, transfer velocity 0.1 m/s. "weak": the case of
Pauluis & Held (2002), 40 levels of 450 m, 128 columns 2 km apart, 40 days and 0.01 m/s."""

import sys
import time

import box_checks as K
import box_on_dycore as B
import jax.numpy as jnp

from climt_fv.dycore import Planet, max_stable_dt, tendency

which, kind, model, hours = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
hydro = model == "hydrostatic"
if which == "strong":
    c = B.Physics(Planet.earth(), exchange=.1, tau_rad=6 * 3600., slab_heat=1e8)
    config, column, box = B.start(kind, (12, 12, 12), 8e3 / 12, c, hydrostatic=hydro)
    block = 3600.
else:
    c = B.Physics(Planet.earth())
    config, column, box = B.start(kind, (40, 1, 128), 2e3, c, hydrostatic=hydro, depth=18e3, t_ground=298.15,
                                  lapse=9.7e-3 if kind == "dry" else 6.5e-3, humidity=.6, noise=.2)
    c = c._replace(slab_heat=1e10)
    box = box._replace(slab=B.slab_at(jnp.full((1, 128), 298.15), jnp.full((1, 128), 1e4), kind, c))
    block = 7200.
planet = B.air_planet(kind, c.planet)
dt = min(float(max_stable_dt(box.air, config, planet)) * .9, 4.)
print(which, kind, model, "| hour | W/m2: radiation, slab loses | rain, evaporation mm/day | air gains | returned heat "
      "| largest w, wind, T_s", flush=True)
t0 = time.time()
for i in range(round(hours * 3600 / block)):
    n = int(block / dt) + 1
    new = K.advance(box, kind, config, c, column, block / n, n)
    rate = [float(b - a) / block for a, b in zip(box.ledger, new.ledger)]
    slab = -float(jnp.mean(new.slab.energy) - jnp.mean(box.slab.energy)) / block
    _, heat = tendency(B.balanced(new.air, config, planet, column), config, planet, column)
    print(f"{(i + 1) * block / 3600:5.1f} {rate[0]:9.1f} {slab:9.1f} {rate[1] * 86400:8.1f} {rate[2] * 86400:8.1f} "
          f"{rate[0] + slab:8.1f} {float(jnp.mean(jnp.sum(heat, 0))):7.2f} {float(abs(new.air.w).max()):7.1f} "
          f"{float(abs(new.air.wind[0]).max()):6.1f} {float(jnp.mean(B.slab_temperature(new.slab, kind, c))):7.2f}"
          f"   {time.time() - t0:.0f} s", flush=True)
    box = new
