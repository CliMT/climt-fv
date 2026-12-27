"""Checks of what the other scripts leave open. PYTHONPATH=$PWD python .../controls.py PART. The parts:

    real        modes.py leaves out real positive eigenvalues, taken for convection. Convection grows by the same rate
                per second whatever the step; sound that turns by 2 pi in a step would not
    apart       the runs with conduction alone or viscosity alone with the sources at the stages, and explicit
    sweep       on paper, over many boxes and numbers of sub-steps: where growth begins, as a share of the smaller of
                the limits of sound and viscosity
    substeps    the model's growth with 2, 6 and 8 sub-steps, sources at the stages
"""

import sys

import numpy as np

import plates as P
import waves
from modes import OTHERS, Modes, scan


def real():
    for name in ("the case", "contrast 0.3, 4600 m", "Ra 1000", "Ra 1e6", "cells 4 x as wide"):
        modes, out = Modes(P.thin_layer(**OTHERS.get(name, {})), "stages"), []
        for share in (.05, .2, .4, .6, .8, 1.):
            matrix, largest = modes.matrices(share * modes.limit), 0.
            for k in range(modes.nx // 2 + 1):
                values = np.linalg.eigvals(matrix[:, :, k])
                values = values[(np.abs(values.imag) < 1e-6) & (values.real > 0)].real
                largest = max(largest, values.max(initial=0.))
            out.append(f"{share:g}: {np.log(largest) / (share * modes.limit):+.5f}")
        print(f"{name}, stages, largest real positive eigenvalue, growth per second by share of the limit:",
              ", ".join(out), flush=True)


def apart(seconds=600.):
    for label, viscous, conductive in (("viscosity alone", 1., 1e-9), ("conduction alone", 1e-9, 1.)):
        for kind, n, when, shares in (("sub-steps", 4, "stages", (.4, .6, .8)), ("explicit", None, "held", (.8,))):
            case = P.thin_layer(n_acoustic=n)
            dts = [s * P.limits(case)["sound"] for s in shares]
            for s, dt, (failed, w) in zip(shares, dts, P.survive(case, dts, seconds, when, "new", viscous, conductive)):
                print(f"{label}, {kind}, {when}, {s:g} of the limit, dt {dt:.4f} s: "
                      + (f"fails at {failed:.0f} s" if failed else f"runs {seconds:.0f} s, largest |w| {w:.3f} m/s"),
                      flush=True)


def sweep():
    shares = np.arange(.05, 1.001, .05)
    for when in ("held", "stages"):
        for n in (2, 4, 6, 8):
            begins, boxes = [], 0
            for ra in (1e3, 1e4, 1e5, 1e6):
                for contrast in (.02, .1, .3):
                    for cells in (12, 24, 48):
                        for wide in (.5, 1., 2., 4., 8., 16.):
                            case = P.thin_layer(ra, contrast, cells, n_acoustic=n, wide=wide)
                            limits = P.limits(case)
                            least = min(limits.values()) / limits["sound"]
                            sizes = [waves.growth(case, s * least, when)[0] for s in shares]
                            grows = [s for s, g in zip(shares, sizes) if g > 1e-4]
                            boxes += 1
                            if grows:
                                begins.append((round(float(grows[0]), 2), max(sizes), ra, contrast, cells, wide))
            begins.sort()
            print(f"{when}, {n} sub-steps: {len(begins)} of {boxes} boxes grow within the limits"
                  + (f"; first at the share {begins[0][0]} (Ra {begins[0][2]:g}, contrast {begins[0][3]}, "
                     f"{begins[0][4]} cells, {begins[0][5]:g} x as wide); "
                     f"largest ln amplification {max(b[1] for b in begins):.4f}"
                     if begins else ""), flush=True)


def substeps():
    for n in (2, 6, 8):
        for name in ("the case", "cells 4 x as wide"):
            box = P.thin_layer(n_acoustic=n, **OTHERS.get(name, {}))
            scan(f"{name}, {n} sub-steps, stages", Modes(box, "stages"), (.4, .6, .8, 1.))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
