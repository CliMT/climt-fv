"""Does a face scheme only take energy out? The sum of -q dq/dt over a periodic plane, for non-divergent winds.

Evidence for the Rayleigh-Benard hierarchy; not model code. With two-point mean faces the sum is 0 for any wind, so what
is left is the scheme's own loss, given as a fraction of the sum of |q dq/dt|. 40 random states of grid noise and 40 of
long waves on 24 x 24 cells. Run from the repository root: PYTHONPATH=$PWD python <this file>"""

import numpy as np

from climt_fv import CartesianGrid, mol_tendency

N = 24
GRID = CartesianGrid((N, N), (1 / N, 1 / N), (True, True))


def waves(z, x, a):
    return sum(a[i, j, 0] * np.sin(2 * np.pi * ((i + 1) * x + j * z) + a[i, j, 1]) for i in range(2) for j in range(3))


def state(kind, seed):
    """Streamfunction on corners, and the scalar at centres."""
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return rng.standard_normal((N, N)), rng.standard_normal((N, N))
    corner, centre = np.arange(N) / N, (np.arange(N) + .5) / N
    a, b = rng.uniform(-3, 3, (2, 2, 3, 2))
    return tuple(waves(*np.meshgrid(x, x, indexing="ij"), c) for x, c in ((corner, a), (centre, b)))


def loss(scheme, kind, seed):
    psi, q = state(kind, seed)
    u, w = N * (np.roll(psi, -1, 0) - psi), -N * (np.roll(psi, -1, 1) - psi)
    assert np.max(abs(np.roll(u, -1, 1) - u + np.roll(w, -1, 0) - w)) < 1e-12 * np.max(abs(u))
    power = -q * mol_tendency(q, 1., (w, u), GRID, axes=(-2, -1), scheme=scheme)[0]
    return np.sum(power) / np.sum(abs(power))


if __name__ == "__main__":
    print("energy taken out by the faces, over 40 states: smallest, largest, number negative")
    for name in ("upwind1", "centred2", "centred4", "upwind3", "upwind5", "weno5z"):
        for which in ("noise", "waves"):
            r = [loss(name, which, s) for s in range(40)]
            print(f"  {name:9s}{which:6s} {min(r):+.1e} {max(r):+.1e}  {sum(x < -1e-13 for x in r):2d}")
