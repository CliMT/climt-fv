"""The growth of all sound waves of the box on paper, with the sub-step as it is coded: a 4 x 4 matrix for each wave.

`estimate.py` lets one wave turn exactly. Here the wave takes the steps of the model: Wicker and Skamarock's three
stages, the wind half before and half after the pressure, the vertical implicit with the off-centring, and conduction as
well as viscosity. Left out: gravity, the background's gradients, motion, and the plates' own cells. For the wave with
the phases a along and b up (radians per cell), A = 2 sin(a/2)/dx, B = 2 sin(b/2)/dz and the unknowns (all as
velocities) u, w, r = c mass'/mass per volume, q = c entropy'/cp:

    du/dt = -A c (r + q) - nu (A^2 + B^2) u        dr/dt = A c u + B c w
    dw/dt = -B c (r + q) - nu (A^2 + B^2) w        dq/dt = -(nu/Pr) (A^2 + B^2) ((gamma - 1) r + gamma q)

r + q is the pressure and (gamma - 1) r + gamma q the temperature. The lid holds the pressure and the ground w, so b is
(j + 1/2) pi over the number of layers.

    PYTHONPATH=$PWD python .../waves.py        every box of modes.OTHERS: where growth begins, here and in the model
"""

import re
import sys
from pathlib import Path

import numpy as np

import plates as P
from modes import OTHERS

GAMMA = 1.4


def matrix(a, b, dt, nu, kappa, when, n=4, off=.1):
    """One step for the waves a = A c and b = B c (1/s, arrays) under the damping rates nu and kappa (1/s, arrays)."""
    new = .5 * (1 + off)

    def pushed(y):
        u, w, r, q = y
        return -nu * u, -nu * w, 0 * r, -kappa * ((GAMMA - 1) * r + GAMMA * q)

    def sub_step(y, s, d):
        u, w, r, q = y
        p = r + q
        u = u + .5 * d * (s[0] - a * p)
        r = r + d * (a * u + (1 - new) * b * w)
        q = q + d * s[3]
        w = (w + d * (s[1] - b * ((1 - new) * p + new * (r + q)))) / (1 + (d * new * b)**2)
        r = r + d * new * b * w
        return u + .5 * d * (s[0] - a * (r + q)), w, r, q

    start = tuple(np.eye(4)[i][:, None] + 0 * a for i in range(4))      # (unit vector, wave)
    if when == "before":
        start = tuple(y + dt * s for y, s in zip(start, pushed(start)))
    held, stage = pushed(start), start
    for count, d in ((1, dt / 3), (n // 2, dt / n), (n, dt / n)):
        s = {"held": held, "stages": pushed(stage), "before": tuple(0 * h for h in held)}[when]
        stage = start
        for _ in range(count):
            stage = sub_step(stage, s, d)
    return np.moveaxis(np.array(stage), 2, 0)


def growth(case, share, when, viscous=1., conductive=1.):
    """(ln of the largest amplification per step, cells per wave along) at ``share`` of the limit of ``case``."""
    config, params, _, state = case
    grid, air = config.dycore, state.air
    nz, _, nx = grid.shape
    depth = float((air.z[:-1] - air.z[1:]).mean())
    density = float((air.mass / (air.z[:-1] - air.z[1:])).mean())
    c = float((GAMMA * params.planet.r_dry * .5 * (params.t_ground + params.t_lid))**.5)
    along, up = np.meshgrid(2 * np.pi * np.arange(nx // 2 + 1) / nx, (np.arange(nz) + .5) * np.pi / nz)
    a, b = 2 * np.sin(along.ravel() / 2) / grid.spacing, 2 * np.sin(up.ravel() / 2) / depth
    nu = viscous * params.viscosity / density * (a * a + b * b)
    kappa = conductive * params.viscosity / density / params.prandtl * (a * a + b * b)
    out = matrix(c * a, c * b, share * P.limits(case)["sound"], nu, kappa, when, grid.n_acoustic, grid.off_centring)
    size = np.log(np.abs(np.linalg.eigvals(out)).max(axis=1))
    i = int(np.argmax(size))
    return float(size[i]), float(2 * np.pi / along.ravel()[i]) if along.ravel()[i] else np.inf


def in_model(name, when):
    """{share: ln amplification} that modes.py printed for a box."""
    part = f"modes_case_{when}_new" if name == "the case" else f"modes_other_{re.sub('[ ,.]', '_', name)}_{when}"
    text = (Path(__file__).parent / "output" / f"{part}.txt").read_text().rsplit(f"{when}: ", 1)[1]
    return {float(s): float(g) for s, g in re.findall(r"([\d.]+): ([+-][\d.]+)", text)}


def compare():
    """Growth on paper against that of modes.py at the same shares."""
    for when in ("held", "stages"):
        for name, how in {"the case": {}, **OTHERS}.items():
            case, model = P.thin_layer(**how), in_model(name, when)
            print(f"{when}, {name}: share: paper/model  "
                  + ", ".join(f"{s:g}: {growth(case, s, when)[0]:+.4f}/{g:+.4f}" for s, g in model.items()), flush=True)
    case = P.thin_layer()
    for label, how in (("viscosity alone", dict(conductive=0.)), ("conduction alone", dict(viscous=0.)),
                       ("a tenth of both", dict(viscous=.1, conductive=.1))):
        print(f"held, {label}, on paper:", ", ".join(f"{s:g}: {growth(case, s, 'held', **how)[0]:+.4f}"
                                                     for s in (.4, .5, .55, .6, .8, 1.)), flush=True)
    for off in (0., .1):
        case = P.thin_layer(off_centring=off, wide=4.)
        print(f"held, cells 4 x as wide, off-centring {off:g}, on paper:",
              ", ".join(f"{s:g}: {growth(case, s, 'held')[0]:+.4f}" for s in (.1, .2, .3, .4, .5, .6, .8, 1.)),
              flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1] if len(sys.argv) > 1 else "compare"]()
