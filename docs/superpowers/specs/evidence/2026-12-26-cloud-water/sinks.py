"""How far below zero cloud falls when rain takes it away while the wind carries it: the bubble of in_box.py.

The dycore holds one condensate as yet, so what turns into rain leaves the air at once. Rain that sweeps is prescribed.

    python sinks.py none | rates | half       no rain; both rates under 10 g/kg of rain; half of the cloud each step"""

import sys

import numpy as np
from cloud import adjust
from in_box import PARAMS, PLANET, slice_of_air
from sweep import SWEEP, SWEEP_CONTENT
from climt_fv import dycore

config, column, air = slice_of_air(40, 200., lambda z: 299. - 7.5e-3 * z, .8, bubble=2., n_acoustic=4,
                                   limiter=(None, "monotone"))
dt, steps, which = .75, 480, sys.argv[1]
least, taken = 0., 0.
for _ in range(steps):
    held = np.maximum(air.water[1], 0.)
    density = air.mass / (air.z[:-1] - air.z[1:])
    rate = {"none": 0 * held, "half": .5 * held / dt,
            "rates": 1e-3 * np.maximum(held - 1e-3 * air.mass, 0.)
            + held * SWEEP * (.01 * density)**SWEEP_CONTENT * density**-.38}[which]
    rate = np.minimum(rate, held / dt)
    slope = dycore.energy.slopes(air, config, PLANET, column)
    sink = dycore.Sources(-rate, (0 * rate, -rate), dycore.sources.with_local_wind(-rate, air, config),
                          -rate * (slope.mass + slope.water[1]), 0 * rate)
    air, _ = dycore.step(air, config, PLANET, column, dt, sink)
    least = min(least, (air.water[1] / air.mass).min())
    air, _ = adjust(air, config, PARAMS, column)
    taken += dt * rate.sum(0).mean()
left = air.water[1].sum(0).mean()
print(f"{which:6} lowest cloud {1e3 * least:.1e} g/kg; taken {taken:.2f}, left {left:.2f} kg/m2", flush=True)
