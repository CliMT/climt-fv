"""How long may a split step be along the horizontal? Sound and upwind3 advection in one layer, no vertical.

    python sound_limit.py

Wicker-Skamarock RK3 with n forward-backward sub-steps, as amplification matrices of the waves exp(i(kx + ly)) on
squares, with wind U along x (1-D) or along both directions (2-D). Prints the largest c dt/dx that no wave outgrows.
``damping`` extrapolates the pressure that drives the wind, as in acoustic.py.
"""

import numpy as np

SOUND = 340.
WAVES = np.linspace(.05, np.pi, 22)


def growth(courant, wind, n, damping, directions):
    """Largest growth of any wave by one step, in e-foldings; ``courant`` is c dt/dx."""
    if directions == 2:
        k, m = [a.ravel() for a in np.meshgrid(WAVES, np.concatenate([-WAVES[::-1], WAVES]))]
    else:
        k, m = WAVES, 0 * WAVES
    moved = 0.
    for wave in (k, m)[:directions]:
        e = np.exp(-1j * wave)
        moved = moved - (wind / SOUND * courant * (1 - e) * (2 / e + 5 - e) / 6)[:, None]
    along, across = [(2j * np.sin(wave / 2) * courant)[:, None] for wave in (k, m)]
    one = np.broadcast_to(np.eye(3, dtype=complex), (k.size, 3, 3))
    at = one
    for count, fraction in ((1, 1 / 3), (n // 2, 1 / n), (n, 1 / n)):
        u, v, p = [one[:, i] for i in range(3)]
        before = p
        for _ in range(count):
            push, before = p + damping * (p - before), p
            u = u + fraction * (moved * at[:, 0] - along * push)
            v = v + fraction * (moved * at[:, 1] - across * push)
            p = p + fraction * (moved * at[:, 2] - along * u - across * v)
        at = np.stack([u, v, p], 1)
    return np.log(np.abs(np.linalg.eigvals(at)).max())


if __name__ == "__main__":
    print("largest c dt/dx without growth, for winds of 5, 20 and 60 m/s")
    for directions in (1, 2):
        for n in (4, 6, 8):
            for damping in (0., .1):
                longest = []
                for wind in (5., 20., 60.):
                    stable = 0.
                    for courant in np.arange(1., n / directions**.5 + .1, .2):
                        if growth(courant, wind, n, damping, directions) > 1e-6:
                            break
                        stable = courant
                    longest.append(f"{stable:.1f}")
                print(f"{directions}-D, {n} sub-steps, damping {damping}: " + " ".join(longest))
    print("growth per step in 1-D with 8 sub-steps at c dt/dx = 4: "
          + " ".join(f"{growth(4., wind, 8, 0., 1):.3f}" for wind in (5., 20., 60.)))
