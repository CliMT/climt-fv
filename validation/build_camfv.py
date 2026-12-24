"""Build the rows of ``camfv.csv`` from CAM-FV's published files (spec 2026-12-13 §5.3).

``python -m validation.build_camfv`` rewrites the file. A test checks that
the committed file is what this module gives, so that no number is typed by hand.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from validation.camfv_files import LZ_DIR, read_all_txt, read_rough_file
from validation.reference import COLUMNS, REFERENCE_DIR

TAU_MAX = 0.8  # spec §5.3, 1c
CYLINDER_RANGE = (0.1, 1.0)  # LSPT2012 eq. (12)
ALL_TXT_ROW = {0.2: 10, 1.2: 13}  # CAM-FV-CN0.2 and CAM-FV-CN1.2


def _row(test, quantity, resolution, cn, time, value, better, source, tolerance="rel:1e-3"):
    return dict(zip(COLUMNS, ("1", test, quantity, f"{resolution:g}", f"{cn:g}", "sp", time,
                              repr(float(value)), better, tolerance, source)))


def _convergence():
    for cn in (0.2, 0.8, 1.2):
        name = f"conv/data/conv-CAM-FV-sp-gs-cfl{cn:g}.dat"
        for dl, l2, linf in np.loadtxt(LZ_DIR / name, ndmin=2):
            yield _row("1a", "l2", dl, cn, "T", l2, "lower", f"{name} col 2")
            yield _row("1a", "linf", dl, cn, "T", linf, "lower", f"{name} col 3")


def _minimal_resolution():
    for cn, dl in ((0.2, 0.5), (1.2, 0.75)):
        yield _row("1b", "l2", dl, cn, "T", 0.033, "threshold",
                   "LSPT2012 Sect. 3.2 threshold at CAM-FV's resolution, "
                   f"histogram/all.txt row {ALL_TXT_ROW[cn]} col 4")


def _filaments():
    for dl in (1.5, 0.75):
        for cn in (0.2, 1.2):
            name = f"lf/data/lf-camfv-dx{dl:g}-sp-cfl{cn:g}.dat"
            for tau, lf in np.loadtxt(LZ_DIR / name, ndmin=2):
                if tau <= TAU_MAX + 1e-9 and lf > 0:
                    yield _row("1c", f"lf_{tau:.2f}", dl, cn, "T/2", lf, "toward100", f"{name} col 2")


def _cylinder_bounds():
    lo, hi = CYLINDER_RANGE
    for dl in (1.5, 0.75):
        for cn in (0.2, 1.2):
            name = f"contour/data/rough-CAM-FV-dx{dl:g}-sp-CFL{cn:g}.nc"
            q = read_rough_file(LZ_DIR / name)[2]
            for quantity, value in (("phi_min", (q.min() - lo) / (hi - lo)), ("phi_max", (q.max() - hi) / (hi - lo))):
                yield _row("1d", quantity, dl, cn, "T/2", value, "magnitude",
                           f"{name} data, min and max against [0.1, 1]")


def _mixing_and_divergent():
    rows = read_all_txt()

    def value(cn, col):
        return float(rows[ALL_TXT_ROW[cn]][col - 1]), f"histogram/all.txt row {ALL_TXT_ROW[cn]} col {col}"

    for dl, first in ((1.5, 29), (0.75, 52)):
        for cn in (0.2, 1.2):
            for i, quantity in enumerate(("lr", "lu", "lo")):
                x, source = value(cn, first + i)
                yield _row("1e", quantity, dl, cn, "T/2", x, "zero" if x == 0 else "lower",
                           f"{source} (mix-histogram.gp)")
    # div.gp labels columns 24 and 25 φmin and φmax. LSPT2012's φmax is (max q − max q0)/Δq0, negative when the peak is
    # lost, and a shape-preserving scheme has φmin ≈ 0. The columns hold −0.130 and 0 at CN 0.2, so they are φmax, φmin.
    for cn in (0.2, 1.2):
        for col, quantity, better in ((22, "l2", "lower"), (23, "linf", "lower"),
                                      (24, "phi_max", "magnitude"), (25, "phi_min", "magnitude")):
            x, source = value(cn, col)
            note = " (div.gp's labels of cols 24, 25 are swapped)" if col > 23 else " (div.gp)"
            yield _row("1f", quantity, 1.5, cn, "T", x, "zero" if x == 0 else better, source + note)


def suite1_rows() -> list[dict]:
    """Rows for the 2-D suite of Lauritzen et al. (2014), shape-preserving CAM-FV."""
    return [row for part in (_convergence, _minimal_resolution, _filaments, _cylinder_bounds, _mixing_and_divergent)
            for row in part()]


def write(path: Path = REFERENCE_DIR / "camfv.csv") -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(suite1_rows())


if __name__ == "__main__":
    write()
