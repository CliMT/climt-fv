"""The baroclinic wave of Jablonowski and Williamson at ROWS rows, 10 days, against climt's spectral core (issue 23), as
in ``test_baroclinic_wave`` of tests/test_dycore_sphere_gates.py. Every day is written to FOLDER, and a run that was
stopped goes on from the last one.

    PYTHONPATH=$PWD python .../wave.py ROWS FOLDER
"""

import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from climt_fv.dycore.sphere import max_stable_dt, run, totals  # noqa: E402
from tests.test_dycore_sphere_gates import _surface_pressure, wave_errors  # noqa: E402


def main(rows, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    case = config, planet, column, start = cases.baroclinic_wave(int(rows))
    steps = int(np.ceil(cases.DAY / float(max_stable_dt(start, config, planet, column))))
    look, state, p = _surface_pressure(case), jax.tree.map(jnp.asarray, start), []
    print(f"{rows} rows, dt {cases.DAY / steps:.1f} s, {steps} steps a day", flush=True)
    for day in range(1, 11):
        file, begin = folder / f"wave-{rows}-day{day}.npz", time.time()
        if file.exists():
            with np.load(file) as data:
                state = jax.tree.unflatten(jax.tree.structure(state), [jnp.asarray(data[k]) for k in sorted(data)])
        else:
            state = run(state, config, planet, column, cases.DAY / steps, steps).state
            np.savez(file.with_suffix(".tmp.npz"), **{f"{i:02d}": a for i, a in enumerate(jax.tree.leaves(state))})
            file.with_suffix(".tmp.npz").rename(file)
        p.append(np.asarray(look(state)))
        print(f"day {day}: lowest pressure {p[-1].min():.2f} hPa, {time.time() - begin:.0f} s", flush=True)
    print(f"days 5 to 10: rms {np.round(wave_errors(np.array(p), config), 3)} hPa against the spectral core")
    first, last = (totals(q, config, planet, column) for q in (start, state))
    drift = float(last.kinetic + last.rest - first.kinetic - first.rest)
    drift /= 4 * np.pi * planet.radius**2 * 10 * cases.DAY
    print(f"energy {drift:+.1e} W/m2, mass {float(last.mass / first.mass - 1):+.1e}")


if __name__ == "__main__":
    main(*sys.argv[1:])
