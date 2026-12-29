"""The cyclone of Reed and Jablonowski with their simple physics at ROWS rows and CAM's 26 levels, DAYS days (issue 24).

    PYTHONPATH=$PWD python .../cyclone.py ROWS FOLDER [DAYS]

Every 6 hours FOLDER gets a line in ROWS.jsonl, the fields at the surface and, for going on, the whole state; every day
it gets the state in single precision too. A run that was stopped goes on from the last 6 hours. The step is that of
``max_stable_dt`` at the start, and is shortened when the storm's winds take the limit within 10 % of it.
"""

import json
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.dycore.cases import simple_physics  # noqa: E402
from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from climt_fv.dycore.sphere import max_stable_dt, run, totals, winds  # noqa: E402

SPAN = 6 * 3600.


def save(path, state, **more):
    part = path.with_suffix(".tmp.npz")
    np.savez(part, **{f"{i:02d}": a for i, a in enumerate(jax.tree.leaves(state))}, **more)
    part.replace(path)


def load(path, like):
    with np.load(path) as data:
        leaves = [jnp.asarray(data[f"{i:02d}"]) for i in range(len(jax.tree.leaves(like)))]
        return jax.tree.unflatten(jax.tree.structure(like), leaves), int(data["spans"]), int(data["steps"])


def look(state, config, planet, column):
    """(pressure at the ground in hPa, u and v at the centres in every layer in m/s)."""
    u, v = winds(state, config, planet)
    edges = jnp.pad(v, ((0, 0), (1, 1), (0, 0)))
    return ((column.p_top + planet.g0 * state.mass.sum(0)) / 100, .5 * (u + jnp.roll(u, -1, -1)),
            .5 * (edges[:, 1:] + edges[:, :-1]))


def main(rows, folder, days=10):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config, planet, column, start = cases.tropical_cyclone(int(rows))
    state, forcing, latest = jax.tree.map(jnp.asarray, start), simple_physics.forcing(), folder / f"{rows}-latest.npz"
    done, steps = 0, int(np.ceil(SPAN / float(max_stable_dt(state, config, planet, column))))
    if latest.exists():
        state, done, steps = load(latest, state)
    first = totals(jax.tree.map(jnp.asarray, start), config, planet, column)
    for span in range(done + 1, int(float(days) * cases.DAY / SPAN) + 1):
        begin, limit = time.time(), float(max_stable_dt(state, config, planet, column, safety=1.))
        if SPAN / steps > .9 * limit:
            steps = int(np.ceil(SPAN / (.8 * limit)))
        state = run(state, config, planet, column, SPAN / steps, steps, forcing=forcing).state
        p, u, v = map(np.asarray, look(state, config, planet, column))
        speed, last = np.hypot(u, v), totals(state, config, planet, column)
        row, col = np.unravel_index(p.argmin(), p.shape)
        line = {"day": span * SPAN / cases.DAY, "lowest_hPa": float(p.min()),
                "lat": float(np.degrees(config.latitudes[row])), "lon": float(np.degrees(config.longitudes[col])),
                "wind_lowest_layer": float(speed[-1].max()), "wind_anywhere": float(speed.max()),
                "lowest_vapour": float((state.water[0] / state.mass).min()), "dt": SPAN / steps,
                "mass": float(last.mass / first.mass - 1), "vapour": float(last.water[0] / first.water[0] - 1)}
        np.savez_compressed(folder / f"{rows}-surface-{span:03d}.npz", p=p.astype("f4"), u=u[-1].astype("f4"),
                            v=v[-1].astype("f4"))
        if span % 4 == 0:
            save(folder / f"{rows}-day{span // 4:02d}.npz", jax.tree.map(lambda a: np.asarray(a, "f4"), state))
        line["seconds"] = round(time.time() - begin)
        with open(folder / f"{rows}.jsonl", "a") as out:
            out.write(json.dumps(line) + "\n")
        save(latest, state, spans=span, steps=steps)
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
