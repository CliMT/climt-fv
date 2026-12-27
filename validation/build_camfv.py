"""Build the rows of ``camfv.csv`` from CAM-FV's published files and one published figure (spec 2026-12-13 §5.3).

``python -m validation.build_camfv`` rewrites the file. A test checks that the committed file is what this module gives.
CAM-FV's numbers for suite 1 come from its files, those for suite 2 from the tables of Kent et al. (2014), copied here
(``KENT_*``); those for suite 3 exist only as curves, read by pixel (``FIG7``).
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
    """The files hold float32, in which 0.1 is 0.1 + 1.5e-9: a run without any undershoot has a ``phi_min`` of 1.7e-9.
    That is as much as such a file can say, and the bar keeps it instead of claiming an exact 0."""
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


# Kent et al. (2014), CAM-FV's rows. Table 3: test 1-1, 1° L60, 12 days. Table 4: the same at 6 days, on the five levels
# around 4900 m. Table 6: test 1-2, 24 hours, at 2° L30, 1° L60 and ½° L120.
KENT_3 = {"q1": (0.1210, 0.0998, 0.1923), "q2": (0.0005, 0.0056, 0.1967), "q3": (0.0236, 0.2519, 0.8589),
          "q4": (0.0011, 0.0130, 0.3990), "sum": (0.0001, 0.0010, 0.0403)}
KENT_4 = {"lr": 1.04e-3, "lu": 2.86e-4, "lo": 0.0}
KENT_6 = {"l1": (0.1810, 0.0411, 0.0124), "l2": (0.2047, 0.0536, 0.0159), "linf": (0.4705, 0.1575, 0.0473)}


def suite2_rows() -> list[dict]:
    """Rows for tests 1-1 (2a) and 1-2 (2b) of DCMIP 2012."""
    def row(test, quantity, dl, time, value, table):
        return dict(zip(COLUMNS, ("2", test, quantity, f"{dl:g}", "", "sp", time, repr(value),
                                  "zero" if value == 0 else "lower", "rel:1e-3", f"Kent et al. 2014 Table {table}")))

    rows = [row("2a", f"{tracer}_{norm}", 1.0, "12 d", value, f"3, {norm}, {tracer}")
            for tracer, values in KENT_3.items() for norm, value in zip(("l1", "l2", "linf"), values)]
    rows += [row("2a", name, 1.0, "6 d", value, f"4, {name}") for name, value in KENT_4.items()]
    return rows + [row("2b", f"q1_{norm}", dl, "24 h", value, f"6, {norm}, {dl:g}°")
                   for norm, values in KENT_6.items() for dl, value in zip((2.0, 1.0, 0.5), values)]


# LCLVT2015 Fig. 7, the 2259 × 2487 image embedded in PDF page 9. The axis lines for 10⁰ and 10⁻⁴ are centred on rows
# 181.5 and 2128.5, those for days 0 and 12 on columns 255.5 and 2198.5. The numbers are the rows of the two CAM-FV
# curves' centres in the column of each day. The dashed ℓ∞ curve is interpolated across its gap at day 9 and, like ℓ₂,
# extrapolated over the last 10 columns, which the frame hides, at day 12. At day 6 it swings between rows 799 and 829.
FIG7_AXIS = (181.5, 2128.5)
FIG7 = {"l2": {3: 1477.5, 6: 1524.5, 9: 1564.5, 12: 1571.5}, "linf": {3: 699.5, 6: 815.0, 9: 920.5, 12: 899.5}}


def suite3_rows() -> list[dict]:
    """Rows for the terminator chemistry test of Lauritzen et al. (2015)."""
    top, bottom = FIG7_AXIS
    return [dict(zip(COLUMNS, ("3", "3", quantity, "1.25", "", "sp", f"{day} d",
                               f"{10 ** (-4 * (y - top) / (bottom - top)):.3g}", "lower", "factor:1.25",
                               f"Lauritzen et al. 2015 Fig. 7, read-off from the published PDF, log axis, row {y:g}")))
            for quantity, rows in FIG7.items() for day, y in rows.items()]


def write(path: Path = REFERENCE_DIR / "camfv.csv") -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(suite1_rows() + suite2_rows() + suite3_rows())


if __name__ == "__main__":
    write()
