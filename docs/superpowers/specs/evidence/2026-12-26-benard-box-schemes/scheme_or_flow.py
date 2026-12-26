"""Does the face scheme or the flow set the heat that the scheme returns? And how far does the mixing part of the
entropy budget depend on the floor under the vapour? Used in docs/benard_hierarchy.md, section 7. About 7 minutes.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-26-benard-box-schemes/scheme_or_flow.py

It needs results.jsonl and the spun-up states of scripts/experiments/benard_stress_test.py in debug_data/benard (it
makes missing states, each in minutes to an hour). README.md here has the output.

1. One state per case, that of 18 h with "upwind3": what each scheme would take from it, without a step.
2. Vapour with weight, hydrostatic: 1 h with each scheme from that state, and means over 6 snapshots of the last half
   hour.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "experiments")]

import benard_stress_test as stress  # noqa: E402  (first: it switches JAX to float64)
import jax  # noqa: E402

from climt_fv import dycore  # noqa: E402
from climt_fv.benard import box, entropy  # noqa: E402
from climt_fv.benard.physics import _balanced, air_planet  # noqa: E402

SCHEMES = (("centred2", None), ("upwind3", None), ("upwind3", "monotone"), ("upwind5", None), ("weno5z", None))
FLOORS = (1e-30, 1e-20, 1e-10, 1e-6)


def case(kind, scheme, limiter, hydrostatic):
    config, params, column, _ = stress.box_case(kind, scheme, limiter, hydrostatic, quick=False)
    return replace(config, entropy=False), params, column


def returned(air, config, params, column):
    """W/m2, at one state; no processes, so none of their effect on the motion."""
    planet = air_planet(config.kind, params.planet)
    heat = dycore.tendency(air, config.dycore, planet, column)[1]
    return float(np.mean(np.sum(np.asarray(heat), axis=0)))


def kinetic(air):
    """J/m2, of the horizontal winds."""
    return float(sum(.5 * np.mean(np.sum(air.mass * u**2, axis=0)) for u in air.wind))


def one_state():
    lines = map(json.loads, (stress.RESULTS / "results.jsonl").read_text().splitlines())
    runs = {(line["rung"], line["hydrostatic"], line["scheme"], line["limiter"]): line["returned_heat"][0]
            for line in lines}
    print("returned heat, W/m2: at the spun-up state, in the run")
    for rung, kind in stress.BOX_RUNGS.items():
        for hydrostatic in (False, True):
            state, _ = stress.spin_up(rung, hydrostatic, False, stress.RESULTS)
            row = []
            for scheme, limiter in SCHEMES:
                config, params, column = case(kind, scheme, limiter, hydrostatic)
                air = _balanced(state.air, config.dycore, air_planet(kind, params.planet), column)
                row.append(f"{scheme} {limiter or ''} {returned(air, config, params, column):.1f}, "
                           f"{runs[rung, hydrostatic, scheme, limiter]:.1f}")
            friction = ""
            if kind != "dilute":
                produced = entropy.terms(state, config, params, column, .5).production["friction"]
                friction = f"; drag of the ground {300 * produced:.1f}"
            print(f"{kind}, {'hydrostatic' if hydrostatic else 'full model'}: " + "; ".join(row)
                  + f"; kinetic energy of u and v {kinetic(air):.3g} J/m2" + friction, flush=True)


def own_flow():
    print("\nvapour with weight, hydrostatic, last half hour of 1 h with each scheme")
    start, _ = stress.spin_up("box-full", True, False, stress.RESULTS)
    for scheme, limiter in SCHEMES:
        config, params, column = case("full", scheme, limiter, True)
        state = start._replace(ledger=box.zero_ledger(config))
        steps = stress.box_steps(state, config, params, column, 300.) + 4
        saved = stress.box_advance(state, config, params, column, 300., 12, steps, save_every=steps).snapshots
        last = [jax.tree.map(lambda a: np.asarray(a)[i], saved) for i in range(6, 12)]
        energy = [kinetic(s.air) for s in last]
        mixing = []
        for floor in FLOORS:
            entropy._SHARE_FLOOR = floor            # not jitted, so it is read at every call
            mixing.append(300 * float(np.mean([entropy.terms(s, config, params, column, .5).production["scheme: mixing"]
                                               for s in last])))
        entropy._SHARE_FLOOR = 1e-20
        upwind3 = case("full", "upwind3", None, True)[0]
        print(f"{scheme} {limiter or ''}: kinetic energy of u and v {np.mean(energy) / 1e3:.0f} kJ/m2, growing by "
              f"{(energy[-1] - energy[0]) / 1500:.0f} W/m2; returned heat "
              f"{np.mean([returned(s.air, config, params, column) for s in last]):.0f} W/m2, 'upwind3' would return "
              f"{np.mean([returned(s.air, upwind3, params, column) for s in last]):.0f}; mixing x 300 K with a floor "
              "of " + ", ".join(f"{floor:.0e}: {value:.0f}" for floor, value in zip(FLOORS, mixing))
              + f" W/m2; cells without vapour {np.mean([(s.air.water[0] <= 0).mean() for s in last]):.1%}", flush=True)


if __name__ == "__main__":
    one_state()
    own_flow()
