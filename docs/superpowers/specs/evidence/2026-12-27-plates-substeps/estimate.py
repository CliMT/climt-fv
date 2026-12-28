"""The growth of one sound wave under damping held over a step, on paper; NumPy only.

A wave with the wind u and the scaled pressure p turns at the rate omega, z = u + i p. Damping of the wind at the rate
sigma, held over the step, is a constant push -sigma u(0). With turn = omega dt the exact step is

    z(dt) = exp(i turn) z(0) - sigma u(0) (exp(i turn) - 1)/(i omega),

a real 2 x 2 matrix with the determinant 1 - (sigma/omega) sin(turn). So it grows as soon as turn passes pi, whatever
sigma > 0 is, and by the trace already from pi - 2 arctan(sigma/omega) on, where an eigenvalue reaches -1.
At the stages the last stage takes the push from the wind at dt/2 instead, and the determinant is about
1 - 2 (sigma/omega) sin(turn/2) for weak damping: below 1 until turn reaches 2 pi.
"""

import numpy as np


def growth(turn, ratio, when="held"):
    """ln of the largest amplification by a step; ``ratio`` is sigma/omega."""
    def last(u, z):        # the step with the push of the wind u held
        return np.exp(1j * turn) * z - ratio * u * (np.exp(1j * turn) - 1) / 1j

    def part(share, u, z):
        return np.exp(1j * share * turn) * z - ratio * u * (np.exp(1j * share * turn) - 1) / 1j

    columns = []
    for z in (1. + 0j, 1j):
        u = z.real
        if when == "stages":
            u = part(1 / 2, part(1 / 3, u, z).real, z).real
        if when == "before":
            new = np.exp(1j * turn) * (z - ratio * turn * z.real)
        else:
            new = last(u, z)
        columns.append((new.real, new.imag))
    return float(np.log(np.abs(np.linalg.eigvals(np.array(columns).T)).max()))


def turn(share, wide=1., n=4, limit=2.8):
    """Radians per step of the shortest wave along and up at ``share`` of the dycore's limit, c dt = share limit dx, for
    cells ``wide`` times as wide as deep: n sub-steps, forward-backward along and centred implicit up. A sub-step d
    turns it by theta with cos(theta) = 1 - (X^2 + Z^2)/2/(1 + Z^2/4), X = 2 c d/dx and Z = 2 c d/dz."""
    x = 2 * share * limit / n
    z = x * wide
    return n * float(np.arccos(max(-1., 1 - (x * x + z * z) / 2 / (1 + z * z / 4))))


def longest(ratio, when="held"):
    """The smallest turn (radians) at which the wave grows, up to 2 pi; inf if none."""
    for turn in np.linspace(.01, 2 * np.pi, 1200):
        if growth(turn, ratio, when) > 1e-9:
            return float(turn)
    return np.inf


if __name__ == "__main__":
    for wide in (1., 4., 16.):
        print(f"cells {wide:g} x as wide as deep, turn of the shortest wave by share of the limit:",
              ", ".join(f"{s:g}: {turn(s, wide):.2f}" for s in (.1, .2, .3, .4, .45, .5, .6, .8, 1.)))
    shares = np.linspace(.001, 1, 5000)
    print("share at which it turns by pi:", {w: round(float(shares[np.argmax([turn(s, w) > np.pi for s in shares])]), 3)
                                             for w in (1., 4., 16.)})
    print("sigma/omega, smallest turn that grows: held, pi - 2 arctan(sigma/omega), stages, before")
    for ratio in (1e-3, .01, .05, .1, .2, .5):
        print(ratio, round(longest(ratio), 3), round(np.pi - 2 * np.arctan(ratio), 3),
              *(round(longest(ratio, w), 3) for w in ("stages", "before")))
    for when in ("held", "stages", "before"):
        print(when, "sigma/omega 0.05, ln amplification at turns 2, 2.5, 3, 3.5, 4, 5, 6:",
              *(f"{growth(t, .05, when):+.4f}" for t in (2, 2.5, 3, 3.5, 4, 5, 6)))
