"""Whole runs between plates with the pressure that runs ahead: does it stop the sound that made them fail
(../2026-12-27-plates-substeps/blowup.py), and what does it cost in accuracy?

    PYTHONPATH=$PWD:$PWD/docs/superpowers/specs/evidence/2026-12-27-plates-substeps python .../runs.py shear AHEAD SHARE
    ... python .../runs.py accuracy

"shear" is the run of blowup.py, Ra 1e6 with "upwind5", with 3 seeds. "accuracy" is the test of package.py: errors
after 300 s at Ra 1e4 against explicit steps of a fifth of their limit, for steps of 0.5 and 0.8 of the limit.
"""

import sys
from dataclasses import replace

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.benard import box  # noqa: E402
from climt_fv.dycore import acoustic, model  # noqa: E402
from scan import damped_sub_step  # noqa: E402
from sheared import longest, wide_layer  # noqa: E402
from tests.benard_plates_helpers import layer  # noqa: E402


def use(ahead):
    model.sub_step = damped_sub_step(ahead) if ahead else acoustic.sub_step


def shear(ahead, share, seconds=2400., pieces=240, seeds=3, scheme="upwind5"):
    use(float(ahead))
    case = config, params, column, state = wide_layer(1e6, .1, 24, 4, scheme)
    config = replace(config, dycore=replace(config.dycore, scalar_scheme=scheme, momentum_scheme=scheme))
    limit = longest(case)
    per = int(np.ceil(seconds / pieces / (float(share) * limit)))
    dt = seconds / pieces / per

    @jax.jit
    @jax.vmap
    def piece(state):
        def one(carry, _):
            state, before, _ = carry
            new = box.step(state, config, params, column, dt)
            return (new, state.air.w, new.air.w - 2 * state.air.w + before), None
        (state, _, flip), _ = jax.lax.scan(one, (state, state.air.w, 0 * state.air.w), None, length=per)
        return state, jnp.abs(flip).max() / 4, jnp.abs(state.air.w).max(), jnp.abs(state.air.wind[0]).max()

    many = jax.tree.map(lambda a: jnp.stack([jnp.asarray(a, float)] * seeds), state)
    noise = np.array([np.random.default_rng(s).standard_normal(state.air.mass.shape) for s in range(seeds)])
    many = many._replace(air=many.air._replace(wind=(many.air.wind[0] + 1e-3 * noise,)))
    history = []
    for _ in range(pieces):
        many, *seen = piece(many)
        history.append(np.array(seen))
    history = np.array(history)                                                     # (piece, quantity, seed)
    text = "; ".join(f"sign-changing at most {np.max(history[30:, 0, s]):.1e}, |u| {history[-1, 2, s]:.1f} and |w| "
                     f"{history[-1, 1, s]:.1f} m/s at the end" for s in range(seeds))
    print(f"ahead {ahead}, dt {dt:.4f} s ({dt / limit:.2f} of the limit): {text}", flush=True)


def accuracy(seconds=300.):
    def end(n_acoustic, share):
        config, params, column, state = layer(1e4, cells=24, n_acoustic=n_acoustic)
        n = int(np.ceil(seconds / (share * box.max_stable_dt(state, config, params, column, safety=1.))))
        now = box.run(state, config, params, column, seconds / n, n).state
        return now.air.w, float(now.ledger.lid_heat), box.budget(state, now, config, params, column, seconds)["energy"]

    w, heat, _ = end(None, .2)
    for ahead in (0., .05, .1, .2):
        use(ahead)
        for share in (.5, .8):
            a, lid, gap = end(4, share)
            print(f"ahead {ahead}, {share} of the limit: error of w {np.abs(a - w).max() / np.abs(w).max():.1e}, "
                  f"of the heat through the lid {abs(lid / heat - 1):.1e}; energy not accounted for {gap:+.1e} W/m2",
                  flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
