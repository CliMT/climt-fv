"""Fall speed and evaporation of rain for the box, from climt's single-drop physics.

Evidence for the Rayleigh-Benard hierarchy; not model code. climt's scripts/experiments/rain_evaporation_physics.py has
the drag balance and evaporation of single drops (Loftus & Wordsworth 2021) averaged over a Marshall-Palmer spectrum.
Here its bulk values are tabulated from the ground to 300 hPa and fitted, so that the box can evaluate them.

    CLIMT=/path/to/climt python drops.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ.get("CLIMT", os.path.expanduser("~/github/climt")), "scripts/experiments"))
import rain_evaporation_physics as drops                                                      # noqa: E402

AIR = ((1000e2, 298.), (850e2, 288.), (700e2, 280.), (500e2, 265.), (300e2, 240.))
FLUX = np.array([.1, .3, 1., 3., 10., 30., 100.]) / 3600                                       # kg/m2/s


def table():
    """density of the air, rain content (kg/m3), fall speed, evaporation per volume and unit of 1 - H, F_k + F_d."""
    rows = []
    for p, T in AIR:
        P = drops.derived(dict(drops.EARTH, p=p, T=T))
        for flux in FLUX:
            b = drops.bulk(P, 8e6, flux)
            rows.append((p, P["rho_a"], b["q_r"] * P["rho_a"], b["w"], b["K_phys"] * b["q_r"]**.5 * P["rho_a"],
                         P["F_k"] + P["F_d"], P["F_k"], P["F_d"]))
    return np.array(rows).T


def fit(y, *x):
    A = np.stack([np.ones_like(y)] + [np.log(f) for f in x], 1)
    c = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    return np.exp(c[0]), c[1:], np.abs(np.exp(A @ c) / y - 1).max()


if __name__ == "__main__":
    p, rho, content, w, evap, F, F_k, F_d = table()
    a, (b, d), worst = fit(w, content, rho)
    print(f"fall speed = {a:.2f} (rain, kg/m3)^{b:.4f} (air, kg/m3)^{d:.3f} m/s, within {100 * worst:.0f} %")
    a, (b, d), worst = fit(evap * F, content, rho)
    print(f"evaporation = (1 - H) {a:.3g} (rain)^{b:.4f} (air)^{d:.3f} / (F_k + F_d) kg/m3/s, within {100 * worst:.0f} %")
    print("   p hPa  flux mm/h  rain g/kg  fall m/s  Klemp-W.  evaporation/(rain (1 - H)), 1/s  Klemp-Wilhelmson")
    for i in range(len(p)):
        T = dict(AIR)[p[i]]
        qs = drops.derived(dict(drops.EARTH, p=p[i], T=T))["qs"]
        c = content[i] * 1e-3                                                                  # g/cm3
        kw_w = 36.34 * c**.1364 * (rho[i] / 1.2)**-.5
        vent = 1.6 + 124.9 * c**.2046
        kw_e = vent * c**.525 / (5.4e5 + 2.55e6 / (p[i] / 100 * qs)) / (rho[i] * 1e-3) / (content[i] / rho[i])
        if i % len(FLUX) in (0, 2, 4, 6):
            print(f"{p[i] / 100:8.0f}{FLUX[i % len(FLUX)] * 3600:11.1f}{1e3 * content[i] / rho[i]:11.3f}{w[i]:10.2f}{kw_w:10.2f}"
                  f"{evap[i] / content[i]:16.2e}{kw_e:24.2e}")
