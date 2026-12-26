"""Does the adjustment conserve, end at saturation, converge and make entropy? Random layers, both kinds of balance.

    PYTHONPATH=../../../../.. python parcels.py"""

import numpy as np
from cloud import condensed
from climt_fv.benard.entropy import _slopes
from climt_fv.benard.cases import compressible_box
from climt_fv.benard.physics import saturation_pressure
from climt_fv.dycore import DycoreState, thermo

params = compressible_box("full", cells=(4, 4, 4))[1]
planet = params.planet
k, n = np.random.default_rng(0), 20000


def entropy(mass, T, p, water):
    both = (water[0], sum(water[1:]))
    air = DycoreState((), mass, mass * thermo.sigma(T, p, mass, both, planet), both, None, None)
    by_mass, by_water = _slopes(air, params)
    return by_mass * mass + air.entropy + sum(a * b for a, b in zip(by_water, both))


for hydrostatic in (False, True):
    p, T, mass = k.uniform(2e4, 1e5, n), k.uniform(220, 310, n), k.uniform(50, 1000, n)
    full = np.minimum(.622 * saturation_pressure(T, "full", params) / p, .3)
    vapour = mass * full * k.uniform(0, 1.5, n)
    cloud, rain = mass * 5e-3 * np.maximum(k.uniform(-1, 1, (2, n)), 0)
    water = (vapour, cloud, rain)
    R = thermo.mixture(mass, (vapour, cloud + rain), planet)[0]
    depth = R * T * mass / p

    def energy(T, water, depth):
        dry = mass - sum(water)
        h = thermo.enthalpies(T, planet)
        gas = 0 if hydrostatic else (dry * planet.r_dry + water[0] * planet.r_vap) * T
        return dry * h[0] + water[0] * h[1] + (water[1] + water[2]) * h[2] - gas

    best, _ = condensed(mass, water, depth, p, T, hydrostatic, params, 40)
    print("hydrostatic" if hydrostatic else "fixed volume")
    for steps in (2, 3, 4, 5, 6, 8):
        x, _ = condensed(mass, water, depth, p, T, hydrostatic, params, steps)
        print(f"  {steps} iterations: largest error {abs((x - best) / mass).max() * 1e3:.1e} g/kg")
    x, warm = condensed(mass, water, depth, p, T, hydrostatic, params)
    new = (vapour - x, cloud + x, rain)
    gas = thermo.mixture(mass, (new[0], new[1] + rain), planet)[0]
    p_new = p if hydrostatic else gas * mass * warm / depth
    H = new[0] / mass * planet.r_vap / gas * p_new / saturation_pressure(warm, "full", params)
    cloudy = new[1] > 1e-12 * mass
    made = (entropy(mass, warm, p_new, new) - entropy(mass, T, p, water)) / mass
    print(f"  cloudy after it: {cloudy.mean():.2f}; |H - 1| there {abs(H - 1)[cloudy].max():.1e}; largest H elsewhere "
          f"{H[~cloudy].max():.6f}; lowest cloud {new[1].min():.1e}")
    print(f"  energy {abs((energy(warm, new, depth) - energy(T, water, depth)) / mass).max():.1e} J/kg; "
          f"entropy made {made.min():.1e} to {made.max():.1e} J/kg/K")
