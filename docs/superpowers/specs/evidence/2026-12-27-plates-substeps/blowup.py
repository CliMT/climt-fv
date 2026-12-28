"""The run of sheared.py that blew up, Ra 1e6 with "upwind5" at 0.8 of the limit, again with box.step under JAX: which
steps and seeds of the noise fail, whether the explicit step does too, and what is there just before.

    PYTHONPATH=$PWD python .../blowup.py [SCHEME [SHARE ...]]

With shares of the limit it runs only those with sub-steps, and not the explicit step.
"""

import sys
from dataclasses import replace

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.benard import box  # noqa: E402
from sheared import longest, wide_layer  # noqa: E402

SECONDS, PIECES = 2400., 240


def main(scheme="upwind5", *only):
    everything = ((4, (.5, .6, .7, .75, .8, .85, .95)), (None, (.8,)))
    for n_acoustic, shares in ((4, tuple(map(float, only))),) if only else everything:
        case = config, params, column, state = wide_layer(1e6, .1, 24, n_acoustic, scheme)
        config = replace(config, dycore=replace(config.dycore, scalar_scheme=scheme, momentum_scheme=scheme))
        limit = longest(case)

        def piece(state, dt, per):
            def one(carry, _):
                state, before, _ = carry
                new = box.step(state, config, params, column, dt)
                return (new, state.air.w, new.air.w - 2 * state.air.w + before), None
            (state, _, flip), _ = jax.lax.scan(one, (state, state.air.w, 0 * state.air.w), None, length=per)
            return state, jnp.abs(flip).max() / 4, jnp.abs(state.air.w).max(), jnp.abs(state.air.wind[0]).max()
        piece = jax.jit(jax.vmap(piece, in_axes=(0, None, None)), static_argnums=2)
        for share in shares:
            per = int(np.ceil(SECONDS / PIECES / (share * limit)))
            dt, seeds = SECONDS / PIECES / per, 6
            noise = [np.random.default_rng(s).standard_normal(state.air.mass.shape) for s in range(seeds)]
            many = jax.tree.map(lambda a: jnp.stack([jnp.asarray(a, float)] * seeds), state)
            many = many._replace(air=many.air._replace(wind=(many.air.wind[0] + 1e-3 * np.array(noise),)))
            history = []
            for _ in range(PIECES):
                many, *seen = piece(many, dt, per)
                history.append(np.array(seen))
            history = np.array(history)                                             # (piece, quantity, seed)
            text = []
            for s in range(seeds):
                bad = np.flatnonzero(~(np.isfinite(history[:, :, s]).all(1) & (history[:, 1, s] < 200)))
                if bad.size:
                    last = history[max(0, bad[0] - 6):bad[0], :, s]
                    text.append(f"FAILS {10 * (bad[0] + 1)} s, before it sign-changing "
                                + " ".join(f"{x:.1e}" for x in last[:, 0]) + f", |u| {last[-1, 2]:.0f}")
                else:
                    text.append(f"runs, sign-changing at most {history[30:, 0, s].max():.1e}")
            print(f"{scheme}, {n_acoustic or 'no'} sub-steps, {share:g} of the limit, "
                  f"dt {dt:.4f} s ({dt / limit:.2f}): "
                  + "; ".join(text), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
