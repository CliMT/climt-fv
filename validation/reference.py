"""Published CAM-FV reference bars and the rule that judges our numbers against them.

Every CAM-FV number used by the validation suite is a row of
``validation/reference/camfv.csv`` (spec 2026-12-13, §5.5). The pass rule:

* ``rel:1e-3`` — published numbers, relative tolerance 1e-3.
* ``factor:f`` (f > 1) — figure read-offs; between value/f and value·f is
  ``"inconclusive"``, which the suite counts as a failure.
* ``better="zero"`` — exact-zero bars need ours ≤ 1e-14.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent / "reference"

COLUMNS = ("suite", "test", "quantity", "resolution_deg", "cn", "variant", "time",
           "value", "better", "tolerance", "source")
BETTER = ("lower", "magnitude", "zero", "toward100", "threshold")
VARIANTS = ("sp", "un")
ZERO_TOL = 1e-14


@dataclass(frozen=True)
class Bar:
    suite: str
    test: str
    quantity: str
    resolution_deg: float
    cn: float | None
    variant: str
    time: str
    value: float
    better: str
    tolerance: str
    source: str


def _parse_tolerance(tol: str) -> tuple[str, float]:
    kind, _, num = tol.partition(":")
    try:
        x = float(num)
    except ValueError:
        raise ValueError(f"bad tolerance {tol!r}") from None
    if kind == "rel" and math.isfinite(x) and x >= 0:
        return kind, x
    if kind == "factor" and math.isfinite(x) and x > 1:
        return kind, x
    raise ValueError(f"bad tolerance {tol!r}: need rel:<r≥0> or factor:<f>1>")


def _finite(s: str, what: str) -> float:
    x = float(s)
    if not math.isfinite(x):
        raise ValueError(f"{what} must be finite, got {s!r}")
    return x


def _validate(bar: Bar) -> None:
    if bar.better not in BETTER:
        raise ValueError(f"unknown better={bar.better!r}")
    if bar.variant not in VARIANTS:
        raise ValueError(f"unknown variant={bar.variant!r}")
    _parse_tolerance(bar.tolerance)
    if not math.isfinite(bar.value):
        raise ValueError(f"value must be finite, got {bar.value!r}")
    for name in ("suite", "test", "quantity", "time", "source"):
        if not getattr(bar, name).strip():
            raise ValueError(f"empty {name}")


def load_bars(path: Path | None = None, *, suite: str | None = None) -> list[Bar]:
    """Read and validate bars from ``path`` (default ``camfv.csv``); raise ValueError on any bad row."""
    path = REFERENCE_DIR / "camfv.csv" if path is None else Path(path)
    bars = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames} != {list(COLUMNS)}")
        for lineno, row in enumerate(reader, start=2):
            try:
                if any(row[c] is None for c in COLUMNS) or None in row:
                    raise ValueError("wrong number of fields")
                cn = row["cn"].strip()
                bar = Bar(
                    suite=row["suite"].strip(), test=row["test"].strip(),
                    quantity=row["quantity"].strip(),
                    resolution_deg=_finite(row["resolution_deg"], "resolution_deg"),
                    cn=_finite(cn, "cn") if cn else None,
                    variant=row["variant"].strip(), time=row["time"].strip(),
                    value=_finite(row["value"], "value"),
                    better=row["better"].strip(), tolerance=row["tolerance"].strip(),
                    source=row["source"].strip())
                _validate(bar)
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: {e}") from None
            if suite is None or bar.suite == suite:
                bars.append(bar)
    return bars


def judge(ours: float, bar: Bar) -> str:
    """Return ``"pass"``, ``"fail"`` or ``"inconclusive"`` for our number against ``bar``."""
    _validate(bar)
    if not math.isfinite(ours):
        return "fail"
    kind, x = _parse_tolerance(bar.tolerance)
    if bar.better == "zero":
        return "pass" if abs(ours) <= ZERO_TOL else "fail"
    if bar.better == "threshold":
        return "pass" if ours <= bar.value else "fail"
    # Reduce to "smaller error is better": e = our error, e_ref = CAM-FV's error.
    if bar.better == "lower":
        e, e_ref = ours, bar.value
    elif bar.better == "magnitude":
        e, e_ref = abs(ours), abs(bar.value)
    else:  # toward100, from either side: CAM-FV's own values exceed 100 at most thresholds (spec §5.5)
        e, e_ref = abs(100.0 - ours), abs(100.0 - bar.value) + 100.0 * ZERO_TOL     # a bar of 100 leaves no room else
    if kind == "rel":
        return "pass" if e <= e_ref + x * abs(e_ref) else "fail"
    if e < e_ref / x:
        return "pass"
    if e > e_ref * x:
        return "fail"
    return "inconclusive"
