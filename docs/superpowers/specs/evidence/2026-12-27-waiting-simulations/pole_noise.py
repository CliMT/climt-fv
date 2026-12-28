"""Short waves (zonal wavenumbers above 20) of v on the row edges beside the poles, in saved states of the Held and
Suarez climate at 64 rows and 20 levels (issue 25): how large they are, how much of them the polar filter lets through
and what feeds them.

    PYTHONPATH=$PWD python .../pole_noise.py STATE.npz ...      each with the first four fields of SphereState
"""

import sys

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv import angular_momentum as am  # noqa: E402
from climt_fv.dycore import sphere  # noqa: E402
from climt_fv.dycore.cases import sphere as cases  # noqa: E402

PLACES = {"beside a pole": [0, -1], "the next": [1, -2], "the third": [2, -3], "at 30 degrees": [20, -21]}


def short(q):
    waves = np.fft.rfft(np.asarray(q), axis=-1)
    waves[..., :21] = 0
    return np.fft.irfft(waves, q.shape[-1], axis=-1)


def main(files):
    config, planet, column, _ = cases.held_suarez(64, 20)
    rows, seen = sphere.rows_of(config, planet), []
    smooth = type(rows).smooth

    def listening(self, q):
        seen.append((q.shape[-2], smooth(self, q)))
        return seen[-1][1]

    type(rows).smooth = listening
    sums = {name: [] for name in PLACES}
    for file in files:
        with np.load(file) as data:
            state = sphere.SphereState(*(jnp.asarray(data[name]) for name in sphere.SphereState._fields[:4]))
        seen.clear()
        rate = sphere.tendency(state, config, planet, column)[0].v
        push = [out for size, out in seen if size == config.rows - 1][-1]       # pressure and turning, filtered last
        forces = push / am.v_mass(state.mass * rows.area)
        for name, at in PLACES.items():
            fields = state.v, smooth(rows, state.v), forces, rate - forces
            v, held, force, rest = (short(q[:, np.array(at)]) for q in fields)
            sums[name].append([(v**2).mean(), (held**2).mean(), 2 * (v * force).mean(), 2 * (v * rest).mean(),
                               (force**2).mean(), (rest**2).mean(), np.abs(state.v[:, np.array(at)]).max()**2])
    for name, q in sums.items():
        v, held, by_forces, by_rest, force, rest, _ = np.mean(q, axis=0)
        print(f"{name}: rms {v**.5:.2f} m/s, after the filter {held**.5:.3f}; variance grows by "
              f"{86400 * by_forces / v:+.1f} a day by the forces and {86400 * by_rest / v:+.1f} by advection; "
              f"rms of the rates {3600 * force**.5:.2f} and {3600 * rest**.5:.2f} m/s per hour; "
              f"largest v {np.max(q, axis=0)[-1]**.5:.0f} m/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
