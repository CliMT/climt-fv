"""End layers whose slope is kept in smooth profiles and dropped at sharp edges, against constant and extrapolated ones.

    PYTHONPATH=<root of the repository> python tapered_ends.py rough|smooth|sphere        (run from that root, with its tests/ on the path too)

The slope beyond an end layer is extrapolated from the step between it and the next layer. "tapered THETA" multiplies the
deviation of the end layer's edges from its mean by
    min(1, max(0, THETA * (step of the next pair of layers) / (step of the end pair)))
so that it is full where the profile goes on in the same direction at a similar rate, and 0 where it turns or is flat.
It uses the two cells above the end layer only. rough and smooth are those of ends.py, sphere that of sphere_ends.py."""
import re, sys
from pathlib import Path
import numpy as np
from climt_fv.dycore import config as C
HERE = Path("docs/superpowers/specs/evidence/2026-12-26-tracers")


def tapered(theta):
    def level(c, flux, scheme, limiter=None, **_):
        free = C.level_value(c, flux, scheme, limiter)
        if limiter is None:
            return free
        def share(end, near, far):
            d1, d2 = end - near, near - far
            flat = d1 == 0
            return np.where(flat, 0., np.clip(theta * d2 / np.where(flat, 1., d1), 0., 1.))
        v = np.array(free)
        v[0] = np.where(flux[0] > 0, c[0] + share(c[0], c[1], c[2]) * (v[0] - c[0]), v[0])
        v[-1] = np.where(flux[-1] > 0, v[-1], c[-1] + share(c[-1], c[-2], c[-3]) * (v[-1] - c[-1]))
        return v
    return level


CHOICES = {"extrapolated": C.level_value, "tapered 1": tapered(1.), "tapered 2": tapered(2.), "constant": C.tracer_levels}
what, rest = sys.argv[1], sys.argv[2:]
if what == "sphere":
    source = (HERE / "sphere_ends.py").read_text()
    loop = source.index('    for name, limiter, ends in ('); stop = source.index("):\n", loop) + 3
    source = source[:loop] + "    for name, limiter, ends in [(None, None, constant)] + [(n, 'monotone', f) for n, f in CHOICES.items()]:\n" + source[stop:]
    sys.argv = ["sphere_ends.py", *(rest or ["10"])]
    exec(source)
else:
    text = (HERE / "ends.py").read_text()
    text = text.replace("level_value = ends_level", "ends_level = lambda c, flux, scheme, limiter=None, **k: CHOICES[MODE](c, flux, scheme, limiter)\nlevel_value = ends_level")
    text = text.replace('("extrapolated", "positive", "constant")', "tuple(CHOICES)").replace("for cut in (False, True)", "for cut in (False,)")
    text = re.sub(r"for lim, mode in \(.*\):\n", "for lim, mode in [(None, 'extrapolated')] + [('monotone', m) for m in CHOICES]:\n", text)
    sys.argv = ["x", what, *rest]
    exec(text)
