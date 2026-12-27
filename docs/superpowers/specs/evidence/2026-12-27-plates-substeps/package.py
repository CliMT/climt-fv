"""The cure in the package against the explicit box: errors after 300 s and the time of a step, NumPy and JAX.

    PYTHONPATH=$PWD python .../package.py accuracy|cost

Ra 1e4, contrast 0.1. Errors are against explicit steps of a fifth of their limit, on the same grid.
"""

import sys
import time

import numpy as np

from climt_fv.benard import box
from tests.benard_plates_helpers import layer


def accuracy(seconds=300.):
    explicit, split = (layer(1e4, cells=24, n_acoustic=n) for n in (None, 4))

    def end(case, share):
        config, params, column, state = case
        limit = box.max_stable_dt(state, config, params, column, safety=1.)
        n = int(np.ceil(seconds / (share * limit)))
        now = box.run(state, config, params, column, seconds / n, n).state
        gaps = box.budget(state, now, config, params, column, seconds)
        return now.air.w, now.air.entropy / now.air.mass, float(now.ledger.lid_heat), gaps, seconds / n

    w, s, heat, _, _ = end(explicit, .2)
    size = np.abs(s - s.mean(axis=2, keepdims=True)).max()
    for label, case, share in (("explicit", explicit, .8), ("4 sub-steps", split, .3), ("4 sub-steps", split, .8)):
        a, b, lid, gaps, dt = end(case, share)
        print(f"{label}, dt {dt:.4f} s: error of w {np.abs(a - w).max() / np.abs(w).max():.1e}, of the entropy per "
              f"mass {np.abs(b - s).max() / size:.1e}, of the heat through the lid {abs(lid / heat - 1):.1e}; "
              f"energy not accounted for {gaps['energy']:+.1e} W/m2 of {heat / seconds:.0f} through the lid, "
              f"mass {gaps['mass']:+.0e} kg/m2", flush=True)


def cost(rounds=40):
    import jax
    jax.config.update("jax_enable_x64", True)
    from climt_fv._xp import tree_map

    for lattice, cells in (("slice", 24), ("squares", 24)):
        spent, dts = {}, {}
        steps = {}
        for label, n in (("explicit", None), ("4 sub-steps", 4)):
            config, params, column, state = layer(1e4, lattice, cells=cells, n_acoustic=n)
            dt = float(box.max_stable_dt(state, config, params, column))
            compiled = jax.jit(lambda s, config=config, dt=dt, params=params, column=column:
                               box.step(s, config, params, column, dt))
            on = tree_map(jax.numpy.asarray, state)
            jax.block_until_ready(compiled(on))
            steps["NumPy", label] = lambda s=state, c=config, p=params, col=column, dt=dt: box.step(s, c, p, col, dt)
            steps["JAX", label] = lambda s=on, f=compiled: jax.block_until_ready(f(s))
            dts[label] = dt
        for name in steps:
            spent[name] = []
        for _ in range(rounds):
            for name, step in steps.items():
                began = time.process_time()
                step()
                spent[name].append(time.process_time() - began)
        for (kind, label), t in spent.items():
            t = 1e3 * np.median(t)
            print(f"{lattice} of {cells}, {kind}, {label}: {t:.1f} ms a step, dt {dts[label]:.3f} s, "
                  f"{t / dts[label]:.0f} ms per second of the run", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
