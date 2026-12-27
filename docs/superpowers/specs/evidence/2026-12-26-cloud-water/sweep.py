"""How fast falling rain sweeps up cloud, from the box's own drops instead of from Klemp and Wilhelmson (1978).

Drops of diameter D, N0 exp(-lambda D) of them per volume and size, fall at a D^b and take all cloud on their way:

    rain content              r = pi rho_w N0 / lambda^4
    fall speed of the mass    V = a Gamma(4 + b)/6 lambda^-b                         the box's fit, FALL_SPEED ...
    share of cloud per second     integral of pi/4 D^2 a D^b N0 exp(-lambda D) = pi/4 a N0 Gamma(3 + b) lambda^-(3 + b)

The fit V ~ r^FALL_CONTENT gives b and a, and these the sweep.   python sweep.py"""

from math import gamma, pi

from climt_fv.benard.physics import FALL_CONTENT, FALL_DENSITY, FALL_SPEED

N0, WATER = 8e6, 1000.      # 1/m4, kg/m3

b = 4 * FALL_CONTENT
a = FALL_SPEED * 6 / gamma(4 + b) * (pi * WATER * N0)**(b / 4)
SWEEP = pi / 4 * a * N0 * gamma(3 + b) * (pi * WATER * N0)**(-(3 + b) / 4)
SWEEP_CONTENT = (3 + b) / 4

if __name__ == "__main__":
    print(f"a drop falls at {a:.0f} D^{b:.3f} density^{FALL_DENSITY} m/s (D in m)")
    print(f"share of cloud swept up = {SWEEP:.2f} content^{SWEEP_CONTENT:.3f} density^{FALL_DENSITY} 1/s")
    for density in (1.15, .5):
        for ratio in (1e-4, 1e-3, 1e-2):
            here = SWEEP * (ratio * density)**SWEEP_CONTENT * density**FALL_DENSITY
            print(f"  air {density} kg/m3, rain {1e3 * ratio:4.1f} g/kg: {here:.2e} 1/s; Klemp and Wilhelmson "
                  f"{2.2 * ratio**.875:.2e}")
