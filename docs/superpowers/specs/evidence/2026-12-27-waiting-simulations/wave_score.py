"""How far the waves written by ``wave.py`` are from climt's spectral core, and how much of that is a lag (issue 23).

    PYTHONPATH=$PWD python .../wave_score.py FOLDER ROWS [ROWS ...]

"lag" is the turn about the axis, in degrees of longitude, that brings ours nearest to the core; days not in FOLDER are
left out.
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from tests.test_dycore_sphere_gates import _on_grid, _reference, _rms, _surface_pressure  # noqa: E402


def turned(p, degrees):
    """The field ``p`` (rows by columns) moved east by ``degrees``."""
    wave = np.arange(p.shape[1] // 2 + 1)
    return np.fft.irfft(np.fft.rfft(p, axis=1) * np.exp(-1j * wave * np.radians(degrees)), p.shape[1], axis=1)


def main(folder, *rows):
    ref = _reference()
    for n in map(int, rows):
        case = config, *_, start = cases.baroclinic_wave(n)
        look, shape = _surface_pressure(case), jax.tree.structure(start)
        for day, there in zip(ref["wave_days"].astype(int), ref["wave_ps"]):
            file = Path(folder) / f"wave-{n}-day{day}.npz"
            if not file.exists():
                continue
            with np.load(file) as data:
                p = np.asarray(look(jax.tree.unflatten(shape, [jnp.asarray(data[k]) for k in sorted(data)])))
            there = _on_grid(there, ref["wave_lat"], ref["wave_lon"], config.latitudes, config.longitudes)
            lags = np.arange(-2, 15, .1)
            left = [float(_rms(turned(p, lag) - there, config.latitudes)) for lag in lags]
            best = int(np.argmin(left))
            print(f"{n} rows, day {day}: rms {float(_rms(p - there, config.latitudes)):.3f} hPa, lag {lags[best]:.1f} "
                  f"degrees and rms {left[best]:.3f} without it, lowest {p.min():.2f} against {there.min():.2f} on "
                  "the same grid", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
