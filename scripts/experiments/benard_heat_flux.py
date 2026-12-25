"""The heat flux of dry convection between plates in two dimensions, against the number of levels and the face values
next to the plates. docs/benard_hierarchy.md, section 4, has the results.

    PYTHONPATH=$PWD python scripts/experiments/benard_heat_flux.py 24 upwind3 --extrapolate b winds

Ra = 10⁶ and Pr = 1 in a box twice as long as deep, started from one wave and noise that is the same on every grid.
After 60 time units it prints the Nusselt numbers of the next 60: their means, and that of the lower plate in each
quarter. 24 levels take seconds and 96 some minutes on one thread.
"""

import argparse
import math
import os
from dataclasses import replace

os.environ.setdefault("JAX_PLATFORMS", "cpu")                    # no other backend here has float64

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from climt_fv.benard import budget, cases, max_stable_dt, run  # noqa: E402

SPIN_UP, QUARTER = 60, 15


def heat_flux(levels, scheme, extrapolate=()):
    """Nusselt numbers from the lower plate, the work of buoyancy and friction, one row for each quarter."""
    config, params, state = cases.rolls(1e6, wavenumber=np.pi, levels=levels, scheme=scheme)
    config = replace(config, extrapolate=extrapolate)
    columns = config.shape[2]
    noise = 0.01 * np.random.default_rng(0).standard_normal((24, 1, 48))
    noise = noise[np.arange(levels) * 24 // levels][:, :, np.arange(columns) * 48 // columns]
    state = jax.tree.map(jax.numpy.asarray, state._replace(b=state.b + noise))
    steps = math.ceil(1 / max_stable_dt(config, params))

    def advance(state, time):
        return run(state, config, params, 1 / steps, time * steps, check_every=steps).state

    state, rows = advance(state, SPIN_UP), []
    for _ in range(4):
        before, state = state, advance(state, QUARTER)
        terms = budget(before, state, config, params, QUARTER)
        rows.append([float(terms[f"nusselt_{name}"]) for name in ("lower", "work", "friction")])
    return np.array(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("levels", type=int)
    parser.add_argument("scheme", help="of climt_fv.reconstruct, for the winds and b")
    parser.add_argument("--extrapolate", nargs="+", choices=["b", "winds"], default=[])
    options = parser.parse_args()
    rows = heat_flux(options.levels, options.scheme, tuple(options.extrapolate))
    print("Nu lower {:.3f}, work {:.3f}, friction {:.3f};".format(*rows.mean(axis=0)),
          "lower, by quarter:", ", ".join(f"{row[0]:.2f}" for row in rows))
