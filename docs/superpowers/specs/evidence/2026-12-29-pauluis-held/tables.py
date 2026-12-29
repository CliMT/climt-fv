"""The tables of docs/pauluis_held.md from the lines of the six runs, one per 6 hours of model time, as
scripts/experiments/benard_equilibrium.py wrote them.

    python docs/superpowers/specs/evidence/2026-12-29-pauluis-held/tables.py
"""

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RUNS = ("full", "full-hydrostatic", "full-imposed-wind", "full-hydrostatic-imposed-wind", "dry", "dry-hydrostatic")
BLOCKS = 4                                      # per day
MOISTENING = ("evaporation", "rain evaporating", "condensation", "scheme: mixing")


def read(name):
    with gzip.open(HERE / f"{name}.jsonl.gz", "rt") as lines:
        return [json.loads(line) for line in lines]


def terms(blocks, temperature):
    """Every term of the tables, W/m2, one value per block."""
    out = {name: np.array([b[key] for b in blocks]) for name, key in
           (("sensible heat", "sensible_heat"), ("latent heat", "latent_heat"), ("radiation", "radiation"))}
    out["ground minus radiation"] = sum(out.values())
    parts = {k: temperature * np.array([b["production"][k] for b in blocks]) for k in blocks[0]["production"]}
    out.update({f"production, {name}": value for name, value in parts.items()})
    if "evaporation" in parts:
        out["production, moistening"] = sum(parts[name] for name in MOISTENING)
    out["production, returned heat and friction"] = parts["scheme: returned heat"] + parts["friction"]
    out["production, total"] = sum(parts.values())
    return out


def five_days(values, first, last):
    return values[first * BLOCKS:last * BLOCKS].reshape(-1, 5 * BLOCKS).mean(1)


def compare(one, other, first, last, paired):
    """Means over days ``first`` to ``last`` and the standard error of their difference, from 5-day means: of matching
    ones if ``paired``, which removes a drift that both runs share, otherwise of all as independent."""
    print(f"\n{'days %d to %d, W/m2' % (first, last):42s}{'non-hydrostatic':>16s}{'hydrostatic':>13s}{'difference':>12s}"
          f"{'+-':>8s}")
    for name in one:
        a, b = five_days(one[name], first, last), five_days(other[name], first, last)
        spread = np.var(a - b, ddof=1) if paired else np.var(a, ddof=1) + np.var(b, ddof=1)
        print(f"{name:42s}{a.mean():16.3f}{b.mean():13.3f}{a.mean() - b.mean():12.3f}{np.sqrt(spread / len(a)):8.3f}")


if __name__ == "__main__":
    lines = {name: read(name) for name in RUNS}
    runs = {name: terms(blocks, 298.15 if name.startswith("dry") else 281.3) for name, blocks in lines.items()}
    np.set_printoptions(precision=1, suppress=True, linewidth=120)
    print("ground minus radiation, 5-day means, W/m2")
    for name in RUNS:
        print(f"{name:32s}", five_days(runs[name]["ground minus radiation"], 0, len(lines[name]) // BLOCKS))
    for name, blocks in lines.items():
        T = 298.15 if name.startswith("dry") else 281.3
        after = blocks[20 * BLOCKS:]
        print(f"\n{name}: {len(blocks) // BLOCKS} days, commit {blocks[-1]['commit']}, "
              f"{sum(b['seconds'] for b in blocks) / 60:.0f} min, restarts {sum(b['restarts'] for b in blocks)}, "
              f"last step {blocks[-1]['dt']:.2f} s")
        print(f"  largest gaps: energy {max(abs(b['energy_gap']) for b in blocks):.1e} W/m2, entropy "
              f"{T * max(abs(b['entropy_gap']) for b in blocks):.1e} W/m2, "
              f"mass {max(abs(b['mass_gap']) for b in blocks):.0e} kg/m2")
        print(f"  after day 20: largest horizontal wind {np.mean([b['largest_wind'] for b in after]):.1f} m/s on average"
              + ("" if after[0]["largest_w"] is None else f", largest w {np.mean([b['largest_w'] for b in after]):.1f} "
                 f"on average, {max(b['largest_w'] for b in after):.1f} at most"))
        for key in ("min_vapour", "min_rain"):
            if blocks[0].get(key) is not None:
                print(f"  {key} {min(b[key] for b in blocks):.0e}")
    held, free = ("full-imposed-wind", "full-hydrostatic-imposed-wind"), ("full", "full-hydrostatic")
    for title, pair, first, last, paired in (("moist, mean wind free", free, 40, 60, False),
                                             ("moist, mean wind held", held, 40, 60, False),
                                             ("moist, mean wind held", held, 20, 60, False),
                                             ("dry", ("dry", "dry-hydrostatic"), 20, 40, True)):
        print(f"\n== {title}", end="")
        compare(runs[pair[0]], runs[pair[1]], first, last, paired)
