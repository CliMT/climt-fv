"""Terminator chemistry (12 days, 1.25°) and DCMIP test 1-2 (24 h, 2°, 30 levels) with one limiter.

python other_suites.py LIMITER {terminator|overturning}, from the repository top with PYTHONPATH=.
"""
import sys

from limiters_tried import use

from validation.diagnostics import normalised_norms

name, which = sys.argv[1:]
use(name)
if which == "terminator":
    from validation.cases.terminator import XT, run_terminator

    out = run_terminator()
    x, x2 = out["fields"]["X"] / XT, out["fields"]["X2"] / XT
    print(name, "terminator, day 12: error of X + 2 X2, l2 %.2e linf %.2e;" % out["lt"][-1][1:],
          "largest linf over the run %.2e;" % max(row[2] for row in out["lt"]),
          f"X / total {x.min():.3g} to {x.max():.3g}, 2 X2 / total {2 * x2.min():.3g} to {2 * x2.max():.3g};",
          f"{out['wall_s']:.0f} s")
else:
    from validation.run3d import Run3D, run_3d

    out = run_3d(Run3D("1-2", 2.0, 30))
    q = out["fields"][1.0]["q1"]
    norms = normalised_norms(q, out["initial"]["q1"], out["volume"])
    print(name, "test 1-2:", out["status"], " ".join(f"{k} {v:.4f}" for k, v in norms.items()),
          f"range {q.min():.4f} to {q.max():.4f}; {out['wall_s']:.0f} s")
