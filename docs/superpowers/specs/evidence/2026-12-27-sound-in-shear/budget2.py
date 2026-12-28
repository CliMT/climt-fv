"""KIND STRENGTH: the energy that a step loses, W/m2, in the strong box after 50 s and in a calmer one after 900 s."""
import os, sys
sys.path.insert(0, os.environ["D"])
import damped
from dataclasses import replace
from tests.test_benard_box import *
for name, params, spin in (("strong", STRONG, 100), ("calm", PARAMS, 1800)):
    config, column, state = start("full", params=params, surface="slab", wind=5., rain=2e-3, humidity=1.)
    state = box.run(state, config, params, column, .5, spin).state
    split = replace(config, dycore=replace(config.dycore, n_acoustic=4))
    limit = max_stable_dt(state.air, split.dycore, air_planet("full", params.planet), safety=1., column=column)
    out = []
    for time, n in ((8 * limit, 10), (80 * limit, 100)):
        after = box.run(state, split, params, column, time / n, n).state
        out.append(box.budget(state, after, split, params, column, time)["energy"] / time)
    print(f"{damped.KIND} {damped.STRENGTH} {name}: largest w {abs(state.air.w).max():.2f} m/s; gap over 8 and 80 limits {out[0]:+.2f} {out[1]:+.2f} W/m2", flush=True)
