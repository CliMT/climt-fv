"""A markdown report, with figures, from one or more results files (spec 2026-12-13 §5.6).

    python -m validation.report validation/results/<sha>.json [more ...] [--limiter NAME] [--scheme NAME]

writes ``<sha>.md`` and its figures beside the first file, for the runs with ``centred4`` and the monotone limiter, or
``<sha>-<limiter>-<scheme>.md`` for those of another setting. Settings are never mixed. Bars without a result are
listed, not left out.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from validation.diagnostics import convergence_rate
from validation.reference import load_bars

TITLES = {
    "1a": "Convergence: Gaussian hills, one period",
    "1b": "Resolution at which the error of the cosine bells reaches 0.033",
    "1c": "Filaments: area above each threshold at half a period, % of the initial area",
    "1d": "Slotted cylinders: overshoots at half a period",
    "1e": "Mixing between correlated tracers at half a period",
    "1f": "Divergent flow: cosine bells, one period",
    "2a": "3-D deformational flow (DCMIP 2012 test 1-1)",
    "2b": "Overturning circulation (DCMIP 2012 test 1-2)",
    "3": "Terminator chemistry: error of the total X + 2 X₂",
}


DEFAULT = {"scheme": "centred4", "limiter": "monotone"}  # also that of records without the two names, the older ones
LIMITER_WORDS = {"monotone": "the monotone limiter", "none": "no limiter"}


def of_setting(records, scheme, limiter) -> list:
    """The records of one setting; ``ValueError`` if there are none."""
    asked = {"scheme": scheme, "limiter": limiter}
    kept = [r for r in records if {**DEFAULT, **{k: r[k] for k in DEFAULT if k in r}} == asked]
    if not kept:
        raise ValueError(f"no result with scheme {scheme!r} and limiter {limiter!r}")
    return kept


def _key(bar):
    return bar["test"], bar["quantity"], float(bar["resolution_deg"]), bar["cn"], bar["variant"], bar["time"]


def _line(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _latest(records):
    """The last record of each bar: a repeated run replaces the earlier one."""
    return {_key(r["bar"]): r for r in records}


def summary(records) -> dict[str, Counter]:
    """Verdicts per test."""
    counts = {}
    for r in _latest(records).values():
        counts.setdefault(r["bar"]["test"], Counter())[r["verdict"]] += 1
    return counts


def _rates(records):
    series = {}
    for r in _latest(records).values():
        b = r["bar"]
        if b["test"] == "1a":
            series.setdefault((b["cn"], b["quantity"]), []).append((b["resolution_deg"], r["ours"], b["value"]))
    for (cn, quantity), points in sorted(series.items()):
        if len(points) > 1:
            dl, ours, theirs = zip(*sorted(points))
            yield cn, quantity, len(points), convergence_rate(dl, ours), convergence_rate(dl, theirs)


def build_report(records, name="", scheme="centred4", limiter="monotone") -> str:
    """The report as markdown, from the records of one setting."""
    records = of_setting(records, scheme, limiter)
    limited = LIMITER_WORDS.get(limiter, f"the limiter `{limiter}`")
    latest, counts = _latest(records), summary(records)
    out = [f"# Comparison with CAM-FV {name}".rstrip(), "",
           "Tests 1a to 1f are those of Lauritzen et al. (2014), 2a and 2b those of Kent et al. (2014) and test "
           "3 that of Lauritzen et al. (2015), against CAM-FV's shape-preserving runs. Ours: "
           f"`{scheme}` with {limited}, "
           "Gauss–Legendre grid of the nearest spacing, same number of steps where it is "
           "published (not for 2a and 2b). A pass is at least as good as CAM-FV's published number to 1 part in "
           "1000. For test 3, whose numbers are read from a figure, it is better by a factor of 1.25; within "
           "that factor is inconclusive.", "",
           _line("test", "pass", "fail", "inconclusive"), _line(*["---"] * 4)]
    for test in sorted(counts):
        verdicts = (counts[test][v] for v in ("pass", "fail", "inconclusive"))
        out.append(_line(f"{test} {TITLES.get(test, '')}", *verdicts))
    total = sum(counts.values(), Counter())
    out.append(_line("**all**", *(total[v] for v in ("pass", "fail", "inconclusive"))))
    for test in sorted(counts):
        out += ["", f"## {test} {TITLES.get(test, '')}", "",
                _line("quantity", "time", "Δλ (°)", "CN", "ours", "CAM-FV", "verdict",
                      "max zonal, meridional (and vertical) Courant number"),
                _line(*["---"] * 8)]
        for key in sorted(k for k in latest if k[0] == test):
            r = latest[key]
            b, c = r["bar"], r["cmax"]
            courant = ", ".join(f"{c[axis]:.2f}" for axis in "xyz" if axis in c)
            out.append(_line(b["quantity"], b["time"], f"{b['resolution_deg']:g}", "–" if b["cn"] is None else b["cn"],
                             f"{r['ours']:.4g}", f"{b['value']:.4g}", r["verdict"], courant))
    rates = list(_rates(records))
    if rates:
        out += ["", "## Convergence rates (reported, not judged)", "",
                "Least squares over the grids run, the same ones for both.", "",
                _line("CN", "error", "grids", "ours", "CAM-FV"), _line(*["---"] * 5)]
        out += [_line(cn, q, n, f"{a:.2f}", f"{b:.2f}") for cn, q, n, a, b in rates]
    missing = sorted({(b.test, b.resolution_deg, b.cn) for b in load_bars() if _key(asdict(b)) not in latest})
    if missing:
        out += ["", "## Not run", ""] + [f"- {t} at {dl:g}°" + ("" if cn is None else f", CN {cn:g}")
                                         for t, dl, cn in missing]
    return "\n".join(out) + "\n"


def figures(records, stem: Path) -> list[Path]:
    """Convergence and filament curves, ours over CAM-FV's; the paths written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latest, paths = _latest(records), []
    colours = {0.2: "tab:blue", 0.8: "tab:green", 1.2: "tab:red"}
    for test, panels, xlabel in (("1a", ("l2", "linf"), "Δλ (°)"), ("1c", (1.5, 0.75), "threshold")):
        rows = [r for r in latest.values() if r["bar"]["test"] == test]
        if not rows:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, panel in zip(axes, panels):
            field = "quantity" if test == "1a" else "resolution_deg"
            for cn, colour in colours.items():
                points = sorted((r["bar"]["resolution_deg"] if test == "1a" else float(r["bar"]["quantity"][3:]),
                                 r["ours"], r["bar"]["value"])
                                for r in rows if r["bar"][field] == panel and r["bar"]["cn"] == cn)
                if points:
                    x, ours, theirs = zip(*points)
                    ax.plot(x, ours, "o-", color=colour, label=f"ours, CN {cn:g}")
                    ax.plot(x, theirs, "x--", color=colour, label=f"CAM-FV, CN {cn:g}")
            if test == "1a":
                ax.set(xscale="log", yscale="log", title={"l2": "ℓ₂ error", "linf": "ℓ∞ error"}[panel])
                spacings = sorted({r["bar"]["resolution_deg"] for r in rows})
                ax.set_xticks(spacings, [f"{dl:g}" for dl in spacings])
                ax.minorticks_off()
            else:
                ax.axhline(100, color="grey", lw=0.8)
                ax.set(title=f"filament area, {panel:g}°", ylabel="% of the initial area")
            ax.set_xlabel(xlabel)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        paths.append(stem.with_name(f"{stem.name}-{'convergence' if test == '1a' else 'filaments'}.png"))
        fig.savefig(paths[-1], dpi=130)
        plt.close(fig)
    return paths


def main(argv) -> Path:
    parser = argparse.ArgumentParser(prog="python -m validation.report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--limiter", default=DEFAULT["limiter"])
    parser.add_argument("--scheme", default=DEFAULT["scheme"])
    args = parser.parse_args([str(a) for a in argv])
    asked = {"scheme": args.scheme, "limiter": args.limiter}
    records = of_setting([r for f in args.files for r in json.loads(f.read_text())], **asked)
    first = args.files[0]
    stem = first.with_name(first.stem + ("" if asked == DEFAULT else f"-{args.limiter}-{args.scheme}"))
    images = "".join(f"\n![{p.stem}]({p.name})\n" for p in figures(records, stem))
    out = stem.with_name(f"{stem.name}.md")
    out.write_text(build_report(records, first.stem, **asked) + images)
    return out


if __name__ == "__main__":
    print(main(sys.argv[1:]))
