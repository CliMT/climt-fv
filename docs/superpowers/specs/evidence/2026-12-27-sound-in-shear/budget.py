import sys
from dataclasses import replace
import tests.test_benard_box as t
from tests.test_benard_box import *
kind = sys.argv[1]
config, column, state = developed(kind, STRONG)
split = replace(config, dycore=replace(config.dycore, n_acoustic=4))
limit = max_stable_dt(state.air, split.dycore, air_planet(kind, STRONG.planet), safety=1., column=column)
wind = max(abs(u).max() for u in state.air.wind); print(kind, "limit", limit, "wind", wind, "w", abs(state.air.w).max(), config.dycore.shape, config.dycore.spacing, flush=True)
for off, damp in ((.1, 0.), (0., .05), (.1, .02), (.1, .05), (.1, .1), (0., 0.)):
    split = replace(config, dycore=replace(config.dycore, n_acoustic=4, off_centring=off, sound_damping=damp))
    out = []
    for n in (10, 20):
        after = box.run(state, split, STRONG, column, 8 * limit / n, n).state
        out.append(box.budget(state, after, split, STRONG, column, 8 * limit)["energy"] / (8 * limit))
    print(f"{kind} off {off} damping {damp}: energy gap W/m2 with 10, 20 steps:", *(f"{g:+.2f}" for g in out), flush=True)
