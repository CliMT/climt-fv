"""Tables from the lines that compare.py printed: python table.py FILE..."""
import json
import sys
from collections import Counter

runs = [json.loads(open(f).read()) for f in sys.argv[1:] if f != "--all"]
order = ["none", "monotone", "lin", "huynh", "colella_sekora", "huynh_both"]
names = [n for n in order if any(r["limiter"] == n for r in runs)]
got, passed, theirs = {}, {n: Counter() for n in names}, {}
for r in runs:
    for test, quantity, ours, camfv, verdict in r["rows"]:
        key = (test, quantity, r["resolution"], r["cn"], r["time"])
        got[key, r["limiter"]], theirs[key] = (ours, verdict), camfv
        passed[r["limiter"]][test] += verdict == "pass"
print("| test | quantity | grid | CN | CAM-FV |", " | ".join(names), "|")
print("|" + " --- |" * (5 + len(names)))
for key in sorted(theirs):
    if key[0] == "1c" and "--all" not in sys.argv:
        continue
    cells = [got.get((key, n)) for n in names]
    print(f"| {key[0]} | {key[1]} | {key[2]}° | {key[3]} | {theirs[key]:.4g} |",
          " | ".join("" if c is None else f"{c[0]:.4g}{' ✓' if c[1] == 'pass' else ''}" for c in cells), "|")
print("\n| passed |", " | ".join(names), "|\n|" + " --- |" * (1 + len(names)))
total = Counter(k[0] for k in theirs)
for test in sorted(total):
    print(f"| {test} of {total[test]} |", " | ".join(str(passed[n][test]) for n in names), "|")
print(f"| all of {sum(total.values())} |", " | ".join(str(sum(passed[n].values())) for n in names), "|")
print("\n| lowest / highest value beyond the initial range |", " | ".join(names), "|\n|" + " --- |" * (1 + len(names)))
seen = {(t, r["resolution"], r["cn"], r["time"]) for r in runs for t in r["extremes"]}
for key in sorted(seen):
    cells = {r["limiter"]: r["extremes"][key[0]] for r in runs
             if key[0] in r["extremes"] and (r["resolution"], r["cn"], r["time"]) == key[1:]}
    print(f"| {key[0]} {key[1]}° CN {key[2]} {key[3]} |",
          " | ".join("{:+.4f} / {:+.4f}".format(*cells[n]) if n in cells else "" for n in names), "|")
