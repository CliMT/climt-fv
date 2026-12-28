"""Growth of small disturbances to air at rest between the plates, from the matrix of one whole step of the model.

Unit disturbances of a single column go through the step side by side, by central differences, and a Fourier transform
along x then gives the matrix of every wave of the box. Air at rest between the plates is unstable to convection, slowly
and without oscillating, so eigenvalues that are real and positive are left out: what is left turns, as sound does.

    PYTHONPATH=$PWD python .../modes.py case held|stages|before [old|new]
    ... apart                       viscosity and conduction apart, and both weaker
    ... other NAME held|stages      another box of OTHERS
"""

import sys

import numpy as np

import plates as P

H = 1e-6
SHARES = (.3, .4, .45, .5, .55, .6, .7, .8, .9, 1.)


OTHERS = {"12 cells": dict(cells=12), "36 cells": dict(cells=36), "contrast 0.02, 307 m": dict(contrast=.02),
          "contrast 0.3, 4600 m": dict(contrast=.3), "4600 m": dict(adiabatic=1.5), "Ra 1000": dict(ra=1e3),
          "Ra 1e6": dict(ra=1e6), "cells 4 x as wide": dict(wide=4.), "cells 16 x as wide": dict(wide=16.)}


class Modes:
    def __init__(self, case, when, order="new"):
        self.case, self.when, self.order = case, when, order
        air = case[3].air
        self.still = P.tree_map(lambda a: a.mean(axis=2, keepdims=True) + 0 * a, air)
        self.nz, _, self.nx = case[0].dycore.shape
        self.limit = P.limits(case)["sound"]
        # units of about the same energy: 1 m/s, and the share 1/347 of a layer's mass, entropy and depth
        depth = (self.still.z[:-1] - self.still.z[1:])[:, :, :1]
        mass = self.still.mass[:, :, :1]
        self.units = (1., mass / 347., 700. * mass / 347., depth / 347., 1.)

    def _pack(self, s):
        return np.concatenate([a / u for a, u in zip((s.wind[0], s.mass, s.entropy, s.z[:-1], s.w), self.units)])

    def matrices(self, dt, viscous=1., conductive=1.):
        """(out, in, wave) of a step of ``dt`` seconds."""
        config, params, column, state = self.case
        params = params._replace(viscosity=viscous * params.viscosity, prandtl=params.prandtl * viscous / conductive)
        size, s, ends = 5 * self.nz, self.still, []
        for sign in (H, -H):
            v = np.zeros((size, size, self.nx))
            v[np.arange(size), np.arange(size), 0] = sign
            u, mass, entropy, z, w = [a * b for a, b in zip(np.split(v, 5), self.units)]
            air = s._replace(wind=(s.wind[0] + u,), mass=s.mass + mass, entropy=s.entropy + entropy, w=s.w + w,
                             z=s.z + np.concatenate([z, 0 * z[:1]]))
            ends.append(self._pack(P.step(air, state.slab, config, params, column, dt, self.when, self.order)))
        return np.fft.fft((ends[0] - ends[1]) / (2 * H), axis=2)

    def growth(self, share, **how):
        """(ln of the largest amplification by a step, cells per wave, radians per step) at ``share`` of the limit."""
        matrix, best = self.matrices(share * self.limit, **how), (-np.inf, 0, 0)
        for k in range(self.nx // 2 + 1):
            values = np.linalg.eigvals(matrix[:, :, k])
            values = values[~((np.abs(values.imag) < 1e-6) & (values.real > 0))]
            i = np.argmax(np.abs(values))
            cells, turn = self.nx / k if k else np.inf, abs(float(np.angle(values[i])))
            best = max(best, (float(np.log(np.abs(values[i]))), cells, turn))
        return best


def scan(label, modes, shares=SHARES, **how):
    """One line: for each share of the limit ln amplification per step and, where it grows, the wave's cells."""
    found = [(share, *modes.growth(share, **how)) for share in shares]
    print(f"{label}: " + ", ".join(
        f"{share:g}: {g:+.4f}" + (f" ({cells:.1f} cells, turn {turn:.2f})" if g > 1e-6 else "")
        for share, g, cells, turn in found), flush=True)


def case(how, order="new"):
    """The case of issue 113 by when the sources act."""
    scan(f"{order} sub-step, {how}", Modes(P.thin_layer(), how, order))


def apart():
    """Viscosity and conduction apart, and both weaker, held."""
    modes = Modes(P.thin_layer(), "held")
    shares = (.4, .5, .55, .6, .8, 1.)
    scan("viscosity alone", modes, shares, conductive=1e-9)
    scan("conduction alone", modes, shares, viscous=1e-9)
    scan("a tenth of both", modes, shares, viscous=.1, conductive=.1)
    scan("a hundredth of both", modes, shares, viscous=.01, conductive=.01)
    scan("neither", modes, shares, viscous=1e-9, conductive=1e-9)


def other(name, how):
    box = P.thin_layer(**OTHERS[name])
    modes, limits = Modes(box, how), P.limits(box)
    scan(f"{name}, viscosity's limit {limits['viscosity'] / limits['sound']:.2f} of sound's, {how}", modes,
         (.2, .3, .4, .5, .6, .8, 1.) if how == "held" else (.4, .6, .8, 1.))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
