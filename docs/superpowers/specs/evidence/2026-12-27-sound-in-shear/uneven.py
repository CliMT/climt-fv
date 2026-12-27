import numpy as np, sys
from tests.test_dycore_stability import EXTREME
from tests.dycore_modes import Modes
from tests.test_dycore_acoustic_stability import GRIDS
for d in (0., .05, .1):
    for dx in (250., 1e3, 1e4):
        for w in (0., 20.):
            print("extreme", d, dx, w, "%.2e per hour" % Modes(100. * np.array(EXTREME), dx, w, sound_damping=d).growth(6. * dx / 1e3, 4)[0], flush=True)
    print("climt", d, 250., 0., "%.2e per hour" % Modes(GRIDS["climt"], 250., 0., sound_damping=d).growth(1.5, 4)[0], flush=True)
