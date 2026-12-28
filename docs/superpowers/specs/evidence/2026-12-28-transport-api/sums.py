"""Which limiters keep sums of tracers? Edges of random fields from 0 to 1: a and 1 - a; a, b and a + b."""
import numpy as np
from cures2 import huynh
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import edge_pairs
r = np.random.default_rng(0); a = r.random((400, 40)); b = (1-a)*r.random(a.shape)
def edges(q, lim):
    L, R = edge_pairs(q, "centred6"); return np.stack(huynh(q, L, R, -1, lim == "lin+") if lim in ("lin", "lin+") else apply_limiter(q, L, R, lim))
for lim in (None, "monotone", "colella_sekora", "lin", "lin+"):
    print("%-15s a and 1 - a: %.1e   a + b against their sum: %.1e   range %.3f to %.3f" % (lim, abs(edges(a, lim)+edges(1-a, lim)-1).max(), abs(edges(a, lim)+edges(b, lim)-edges(a+b, lim)).max(), edges(a, lim).min(), edges(a, lim).max()))
