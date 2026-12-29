"""Issue 33: what the filters of pole_filters.py do where the flow is smooth or known.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/pole_accuracy.py KIND ROWS

From the root of the repository; KIND is none, twice or fluxes. Prints the errors (mean, rms, largest) of the depth after 5 days of Williamson's
steady flow over the poles, the change of the energy over the kinetic, and the energy that the rates of a rough state would bring, over the sum of
the sizes: 0 to rounding if the filter closes the budget."""
import os
import sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pole_filters
from climt_fv.shallow_water import cases, sphere

kind, rows = sys.argv[1], int(sys.argv[2])
if kind != "none":
    pole_filters.use(kind)
case = cases.steady_flow(rows, over_the_poles=True)
model = case.config, case.planet
steps = int(np.ceil(5 * cases.DAY / sphere.max_stable_dt(case.state, *model, safety=.7)))
end = sphere.run(jax.tree.map(jnp.asarray, case.state), *model, 5 * cases.DAY / steps, steps).state
(k0, p0), (k1, p1) = sphere.energy(case.state, *model), sphere.energy(end, *model)
errors = cases.height_error(np.asarray(end.h), case.state.h, case.config)
rough = cases.noise(16)
state = jax.tree.map(jnp.asarray, rough.state)
config = rough.config if rough.config.upwind == 0 else type(rough.config)(16, upwind=0.)


def total(s):
    return sum(sphere.energy(s, config, rough.planet, rough.ground))


rates = sphere.tendency(state, config, rough.planet, rough.ground)[0]
slopes = jax.grad(lambda h, a, v: total(state._replace(h=h, angular_momentum=a, v=v)), (0, 1, 2))(*state[:3])
parts = [s * r for s, r in zip(slopes, rates[:3])]
print(f"{kind}, {rows} rows: errors " + " ".join(f"{e:.2e}" for e in errors) + f", energy {float((k1 + p1 - k0 - p0) / k0):+.1e}; "
      f"rates bring {float(sum(p.sum() for p in parts) / sum(abs(p).sum() for p in parts)):+.1e}")
