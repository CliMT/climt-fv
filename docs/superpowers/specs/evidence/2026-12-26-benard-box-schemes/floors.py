"""How far do the mixing of the scheme, the evaporation of rain and the scheme's share of all entropy production depend
on the floor under the vapour? Used in docs/benard_hierarchy.md, section 7. About 10 minutes on efficiency cores.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-26-benard-box-schemes/floors.py

Vapour with weight: 1 h with a scheme from the spun-up state of scripts/experiments/benard_stress_test.py (in
debug_data/benard; made if missing), and means over 24 snapshots of the last 40 minutes. README.md has the output.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "experiments")]

import benard_stress_test as stress  # noqa: E402  (first: it switches JAX to float64)
import jax  # noqa: E402

from climt_fv.benard import box, entropy  # noqa: E402

CASES = (("upwind5", True, 54), ("upwind3", True, 54), ("upwind5", False, 142))      # and the steps per 100 s
FLOORS = (1e-30, 1e-20, 1e-10, 1e-6)


def main():
    for scheme, hydrostatic, steps in CASES:
        state, _ = stress.spin_up("box-full", hydrostatic, False, stress.RESULTS)
        config, params, column, _ = stress.box_case("full", scheme, None, hydrostatic, False)
        config = replace(config, entropy=False)
        state = jax.tree.map(jax.numpy.asarray, state._replace(ledger=box.zero_ledger(config)))
        saved = box.run(state, config, params, column, 100. / steps, 36 * steps, save_every=steps).snapshots
        last = [jax.tree.map(lambda a: np.asarray(a)[i], saved) for i in range(12, 36)]
        print(f"{scheme}, {'hydrostatic' if hydrostatic else 'full model'}: production x 300 K, W/m2")
        for floor in FLOORS:
            entropy._SHARE_FLOOR = floor            # not jitted, so it is read at every call
            made = [entropy.terms(one, config, params, column, .5).production for one in last]
            mixing, returned, rain = (300 * np.mean([float(m[name]) for m in made]) for name in
                                      ("scheme: mixing", "scheme: returned heat", "rain evaporating"))
            total = 300 * np.mean([sum(map(float, m.values())) for m in made])
            print(f"  floor {floor:.0e}: mixing {mixing:.0f}, returned heat {returned:.0f}, rain evaporating "
                  f"{rain:.0f}, share of the scheme {(mixing + returned) / total:.3f}", flush=True)
        entropy._SHARE_FLOOR = 1e-20


if __name__ == "__main__":
    main()
