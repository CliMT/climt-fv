"""What the edge values and the limiters do in the dycore: one case, one scheme and one limiter per run.

    PYTHONPATH=$PWD python scripts/experiments/dycore_schemes.py --case CASE --scheme SCHEME [--limiter NAME[,NAME]]
    PYTHONPATH=$PWD python scripts/experiments/dycore_schemes.py --table FILE [FILE ...]

A run prints one line of JSON; ``--table`` turns files of such lines into tables. SCHEME serves the scalars and the
winds. The limiter acts on entropy and water, or two names separated by a comma on entropy and on water. All cases are
non-hydrostatic slices, from ``climt_fv.dycore.cases.slice`` but the last:

- wave: 20 layers, 1200 s. Rms errors of T', u and w over the rms of the linear solution.
- hill: air at rest over a hill, 20 layers, 3 h. Largest wind (m/s), which should be 0.
- front, front100: the density current with cells of 200 or 100 m, 900 s. Position of the front (m), lowest theta' (K)
  and largest difference of theta between neighbouring cells (K).
- bubble: warm and moist, cells of 125 m, 1000 s. Largest theta' (K), the same difference, the water (kg/kg) below and
  above the uniform 0.01 of the start, and the change of the energy (J/m2), which should be 0.
- noise: isothermal air at rest with random winds of 1e-3 m/s, 10 layers of equal mass, the lowest split into 4, a lid
  at 200 hPa and cells of 1 km, 12 h. Largest wind (m/s) at the end of each hour: does it grow?
"""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")       # jax-metal has no float64

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv import Transport  # noqa: E402
from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.dycore import balanced_heights  # noqa: E402
from climt_fv.dycore.cases.slice import bubble, density_current, diffusion, front, hill, wave  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import total_energy  # noqa: E402
from climt_fv.dycore.model import max_stable_dt, run  # noqa: E402
from climt_fv.dycore.state import Column, DycoreState  # noqa: E402
from climt_fv.dycore.thermo import pressure_temperature, sigma  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402

jax.config.update("jax_enable_x64", True)

HUMIDITY = .01


def _noise():
    planet, spacing, nx = Planet.earth(), 1e3, 32
    even = np.linspace(2e4, 1e5, 11)
    p = np.concatenate([even[:-1], even[-2] * (even[-1] / even[-2])**(np.arange(1, 5) / 4)])
    config = DycoreConfig((p.size - 1, 1, nx), spacing)
    column = Column(p[0], (np.diff(p) / (p[-1] - p[0]))[:, None, None])
    mass = np.diff(p)[:, None, None] / planet.g0 * np.ones(config.shape)
    entropy = mass * sigma(288., (.5 * (p[1:] + p[:-1]))[:, None, None], mass, (), planet)
    z = balanced_heights(mass, entropy, (), 0., planet, column)
    wind = np.random.default_rng(0).uniform(-1e-3, 1e-3, config.shape)
    return config, planet, column, DycoreState((wind,), mass, entropy, (), z, np.zeros(config.shape))


def _theta(state, planet):
    p, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], planet)
    return np.asarray(T * (p / planet.p_ref)**(-planet.r_dry / planet.cp_dry))


def _steepest(theta):
    return max(np.abs(np.diff(theta, axis=0)).max(), np.abs(theta - np.roll(theta, 1, -1)).max())


def _score_wave(states, start, config, planet, column, duration):
    from tests.reference import linear_waves as W

    state, (nz, _, nx) = states[-1], config.shape
    z = np.linspace(planet.r_dry * 250. / planet.g0 * np.log(1e5 / column.p_top), 0, nz + 1)

    def exact(heights):
        return W.solve(W.bubble, 1.6e5, duration, heights, nx, hydrostatic=False, wind=20., n=32)

    _, T = pressure_temperature(state.mass, state.entropy, (), state.z[:-1] - state.z[1:], planet)
    T_exact, u_exact, _ = exact(.5 * (z[1:] + z[:-1]))
    pairs = {"error_T": (np.asarray(T) - 250., T_exact), "error_u": (np.asarray(state.wind[0]) - 20., u_exact),
             "error_w": (np.asarray(state.w), exact(z[:-1])[2])}
    return {name: np.sqrt(((a[:, 0] - e)**2).mean() / (e**2).mean()) for name, (a, e) in pairs.items()}


def _largest_wind(state):
    return max(float(jnp.abs(c).max()) for c in (*state.wind, state.w))


def _score_hill(states, start, config, planet, column, duration):
    return {"wind": _largest_wind(states[-1])}


def _score_front(states, start, config, planet, column, duration):
    theta = _theta(states[-1], planet)
    return {"front": front(states[-1], config, planet), "coldest": theta.min() - 300., "steepest": _steepest(theta)}


def _score_bubble(states, start, config, planet, column, duration):
    theta, q = _theta(states[-1], planet), np.asarray(states[-1].water[0] / states[-1].mass)
    before, after = (total_energy(s, config, planet, column) for s in (start, states[-1]))
    return {"warmest": theta.max() - 300., "steepest": _steepest(theta), "water_below": q.min() - HUMIDITY,
            "water_above": q.max() - HUMIDITY, "energy_change": after - before}


def _score_noise(states, start, config, planet, column, duration):
    return {"wind_each_hour": [_largest_wind(state) for state in states]}


# case, seconds, number of states kept, processes, scores; then the case and seconds of a quick run
CASES = {
    "wave": (lambda: wave(20), 1200., 1, None, _score_wave, lambda: wave(5), 1200.),
    "hill": (lambda: hill(20), 10800., 1, None, _score_hill, lambda: hill(5), 600.),
    "front": (lambda: density_current(200.), 900., 1, 75., _score_front, lambda: density_current(800.), 900.),
    "front100": (lambda: density_current(100.), 900., 1, 75., _score_front, lambda: density_current(800.), 900.),
    "bubble": (lambda: bubble(125., humidity=HUMIDITY), 1000., 1, None, _score_bubble,
               lambda: bubble(500., humidity=HUMIDITY), 300.),
    "noise": (_noise, 43200., 12, None, _score_noise, _noise, 120.),
}


def score(case, scheme, limiter, quick=False):
    """One line of results: the settings, the ``scores`` of the case or why the run ``failed``, and what it took.

    ``quick`` runs coarse grids or a short time, for the tests: its scores mean nothing."""
    start_case, duration, kept, viscosity, scores, quick_case, quick_duration = CASES[case]
    if quick:
        start_case, duration = quick_case, quick_duration
    config, planet, column, state = start_case()
    pair = limiter if isinstance(limiter, (tuple, list)) else (limiter, limiter)
    config = replace(config, entropy=Transport(scheme, pair[0]), water=Transport(scheme, pair[1]),
                     momentum=Transport(scheme, None))
    each = int(np.ceil(duration / kept / max_stable_dt(state, config, planet)))
    steps = each * kept
    line = {"case": case, "scheme": scheme, "limiter": limiter, "quick": quick, "steps": steps, "dt": duration / steps}
    state = tree_map(jnp.asarray, state)
    began = time.perf_counter()
    try:
        saved = run(state, config, planet, column, duration / steps, steps, save_every=each,
                    processes=None if viscosity is None else diffusion(viscosity)).snapshots
        states = [tree_map(lambda c: c[i], saved) for i in range(kept)]
        found = scores(states, state, config, planet, column, duration)
        line["scores"] = {name: np.asarray(value).tolist() for name, value in found.items()}
    except (FloatingPointError, ValueError) as error:       # a wind that grows, or no front: a result as well
        line["failed"] = str(error)
    return {**line, "seconds": round(time.perf_counter() - began, 1)}


def _words(limiter):
    names = limiter if isinstance(limiter, (list, tuple)) else [limiter]
    return ", ".join(name or "none" for name in names)


def _number(value):
    return ", ".join(f"{v:.3g}" for v in value) if isinstance(value, list) else f"{value:.5g}"


def table(lines):
    """One markdown table per case, in the order of ``CASES``."""
    lines, out = list(lines), []
    for case in CASES:
        rows = [line for line in lines if line["case"] == case]
        names = next((list(line["scores"]) for line in rows if "scores" in line), ["result"])
        if rows:
            head = "| " + " | ".join(["scheme", "limiter", *names]) + " |"
            out += [f"**{case}**", "", head, "|---" * (2 + len(names)) + "|"]
        for line in rows:
            cells = [_number(line["scores"][n]) for n in names] if "scores" in line else (
                [f"failed: {line['failed']}"] + [""] * (len(names) - 1))
            out.append("| " + " | ".join([line["scheme"], _words(line["limiter"]), *cells]) + " |")
        out += [""] if rows else []
    return "\n".join(out)


def _limiter(text):
    names = tuple(None if name == "none" else name for name in text.split(","))
    return names[0] if len(names) == 1 else names


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--scheme", help="of climt_fv.reconstruct, for the scalars and the winds")
    parser.add_argument("--limiter", type=_limiter, help="NAME or NAME,NAME (entropy, water); none for no limiter")
    parser.add_argument("--quick", action="store_true", help="a coarse or short run, to see that it works")
    parser.add_argument("--table", nargs="+", type=Path, metavar="FILE", help="print the results and run nothing")
    options = parser.parse_args(arguments)
    if options.table:
        print(table(json.loads(line) for file in options.table for line in file.read_text().splitlines()))
        return
    if not (options.case and options.scheme):
        parser.error("give --case and --scheme, or --table")
    json.dump(score(options.case, options.scheme, options.limiter, options.quick), sys.stdout)
    print()


if __name__ == "__main__":
    main()
