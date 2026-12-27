"""Noise in uniform wind at 1 to 1.5 times the limit, with and without damping: python beyond.py DAMPING LATTICE"""
import sys
sys.path.insert(0, "tests")
import jax, numpy as np
from test_dycore_acoustic_jax import _noisy_wind, _noise, PLANET, step
damping, lattice = float(sys.argv[1]), sys.argv[2]
shape = (10, 1, 12) if lattice == "slice" else (10, 12, 12)
lat = "squares" if lattice == "slice" else lattice
jitted = jax.jit(step, static_argnums=1)
for factor in (1., 1.1, 1.2, 1.3, 1.4, 1.5):
    config, state, column, limit = _noisy_wind(shape, lat, sound_damping=damping)
    start, at = _noise(state), []
    for n in range(1, 401):
        state, _ = jitted(state, config, PLANET, column, factor * limit)
        if n % 50 == 0:
            at.append(_noise(state) / start)
    print(damping, lattice, factor, f"{limit:.3f} s", " ".join(f"{a:.2g}" for a in at), flush=True)
