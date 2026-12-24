"""Energy and momentum budgets in space with the damping of sound and the balanced exchange, on a rough state over hills.

    python damping_energy.py
"""

import jax
import jax.numpy as jnp
import numpy as np

import lattice_terrain as L

L.BULK, L.EXTRAPOLATE, L.BALANCED = .1, True, True
quiet = L.Physics(fall=0., tau=1e30, evaporation=0., exchange=0., tau_rad=1e30)
for name, make in (("squares", L.squares), ("hexagons", L.hexagons)):
    m = L.Setup(make(1000.), False, "upwind")
    s, p, b = L.start(m, L.Params(), quiet, (8, 6, 6), noise=2., rain=2e-3, wind=8., humid=.9)
    hills = jnp.asarray(200 * np.random.default_rng(3).random((1, 6, 6)))
    s = s._replace(z=s.z + hills)
    rate = L.tendencies(s, m, p, quiet, b)[0]
    names = ("M", "S", "Q", "P", "z", "u", "w")
    slopes = jax.grad(L.energy, argnums=tuple(range(7)))(*(getattr(s, n) for n in names), m, p)
    terms = [np.asarray(d * getattr(rate, n)) for d, n in zip(slopes, names)]
    heat = np.asarray(L.sound_damping(s, m, p)[2])
    print(name, f"energy {sum(t.sum() for t in terms) / sum(abs(t).sum() for t in terms):.1e} of its terms; heat of the damping {heat.min():.2e} to {heat.max():.2e} W/m2")
