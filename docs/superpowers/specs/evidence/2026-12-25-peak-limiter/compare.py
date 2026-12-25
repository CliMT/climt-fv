"""One limiter against CAM-FV's numbers at one resolution, Courant number and end time.

python compare.py LIMITER RESOLUTION CN TIME(T or T/2), from the repository top with PYTHONPATH=.
It prints one line of JSON.
"""
import json
import sys

from limiters_tried import use

from validation import lauritzen2014 as suite
from validation.reference import judge, load_bars

name, resolution, cn, time = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
use(name)
bars = [b for b in load_bars(suite="1") if (b.resolution_deg, b.cn, b.time) == (resolution, cn, time)]
rows, extremes, wall = [], {}, {}
for bar in bars:
    out = suite.run(suite.config(bar))
    rows.append([bar.test, bar.quantity, suite.ours(bar, out), bar.value, judge(suite.ours(bar, out), bar)])
    for t, q in out["fields"].items():
        q0 = out["initial"][t]
        extremes[t] = [float(q.min() - q0.min()), float(q.max() - q0.max())]
    wall[bar.test] = round(out["wall_s"])
print(json.dumps(dict(limiter=name, resolution=resolution, cn=cn, time=time, wall=wall, extremes=extremes, rows=rows)))
