"""Can power laws stand in for the drops of any condensible? Fall speed, evaporation and sweeping of cloud.

climt's scripts/experiments/rain_evaporation_physics.py balances weight and drag for single drops (Loftus and
Wordsworth 2021) and sums over a Marshall-Palmer spectrum. That needs a root per drop size, too slow for every cell and
step. Here the sums are fitted once per planet and condensible, as the box has it for Earth:

    y = A content^B density^C       y: fall speed, evaporation x (F_k + F_d), share of cloud swept up per second

Off Earth the number of drops N0 is not known; the script's scaling by the capillary length to the power -4 is used.

    CLIMT=/path/to/climt python drops.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ.get("CLIMT", os.path.expanduser("~/github/climt")), "scripts/experiments"))
import rain_evaporation_physics as drops                                                      # noqa: E402

FLUX = np.array([.1, .3, 1., 3., 10., 30., 100.]) / 3600                                       # kg/m2/s
EARTH = ((1000e2, 298.), (850e2, 288.), (700e2, 280.), (500e2, 265.), (300e2, 240.))
TITAN = ((1467e2, 93.7), (1200e2, 90.), (900e2, 86.), (600e2, 81.), (300e2, 75.))


def fit(y, *x):
    A = np.stack([np.ones_like(y)] + [np.log(f) for f in x], 1)
    c = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    return np.exp(c[0]), c[1], c[2], np.abs(np.exp(A @ c) / y - 1).max()


for constants, layers in ((drops.EARTH, EARTH), (drops.TITAN, TITAN)):
    scale = drops.derived(constants)["l_cap"] / drops.derived(drops.EARTH)["l_cap"]
    N0, rows = 8e6 / scale**4, []
    for p, T in layers:
        P = drops.derived(dict(constants, p=p, T=T))
        D = np.geomspace(20e-6, 2.2 * np.pi * P["l_cap"], 600)
        v = np.array([drops.v_terminal(d / 2, P) for d in D])
        for flux in FLUX:
            b = drops.bulk(P, N0, flux)
            sweep = np.trapezoid(np.pi / 4 * D**2 * v * N0 * np.exp(-b["lam"] * D), D)
            evaporation = b["K_phys"] * b["q_r"]**.5 * P["rho_a"] * (P["F_k"] + P["F_d"])
            rows.append((b["q_r"] * P["rho_a"], P["rho_a"], b["w"], evaporation, sweep))
    content, density, *values = np.array(rows).T
    print(f"{constants['name']}: air {density.min():.2f} to {density.max():.2f} kg/m3, "
          f"rain {1e3 * content.min():.2g} to {1e3 * content.max():.2g} g/m3, N0 {N0:.1e} 1/m4")
    for name, y in zip(("fall speed, m/s", "evaporation x (F_k + F_d)", "cloud swept up, 1/s"), values):
        A, B, C, worst = fit(y, content, density)
        print(f"  {name:26} {A:9.3g} content^{B:.3f} density^{C:+.3f}, within {100 * worst:.0f} %; from {y.min():.2g} "
              f"to {y.max():.2g}")
