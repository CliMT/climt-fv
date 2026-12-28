"""Cures: patches of the limiter used only by this script. SEL = a limiter only where the means are not smooth."""
import numpy as np, sys, time
import climt_fv.limiters as LM, climt_fv.transport as TR
import t12
from climt_fv.reconstruct import HALO
_apply = TR.apply_limiter
GAMMA = 20.
def huynh(q, qL, qR, axis, pos):
    """Lin (2004), eqs. B1, B5, B6: the quasi-monotonic constraint of CAM-FV's vertical remapping of tracers."""
    m = np.moveaxis(q, axis, -1); n = m.shape[-1]-2*HALO
    a, b, c = m[..., :-2], m[..., 1:-1], m[..., 2:]
    d = .25*(c-a); hi = np.maximum(np.maximum(a, b), c)-b; lo = b-np.minimum(np.minimum(a, b), c)
    d = np.copysign(np.minimum(np.minimum(abs(d), hi), lo), d)          # d[k] belongs to cell k+1 of m
    D = lambda j: d[..., HALO-1+j:HALO-1+j+n]
    qc = m[..., HALO:HALO+n]; L, R = np.moveaxis(qL, axis, -1), np.moveaxis(qR, axis, -1)
    def cut(f, mp, lc): return np.clip(f, np.minimum(np.minimum(qc, mp), lc), np.maximum(np.maximum(qc, mp), lc))
    L = cut(L, qc-2*D(0), qc+1.5*(D(2)-D(0))-D(0)); R = cut(R, qc+2*D(0), qc+1.5*(D(0)-D(-2))+D(0))
    if pos: L, R = LM.positive_parabola(np.maximum(qc, 0), L, R)
    return np.moveaxis(L, -1, axis), np.moveaxis(R, -1, axis)
def selective(q, qL, qR, limiter, *, axis=-1):
    """Blossey & Durran (2008), after WENO5's smoothness: limit a cell with colella_sekora/monotone only where the largest
    smoothness measure of its three stencils is more than GAMMA times the smallest; then keep the parabola above 0."""
    if isinstance(limiter, tuple):
        out = [selective(q[i], qL[i], qR[i], l, axis=axis) for i, l in enumerate(limiter)]
        return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
    if limiter in ("huynh", "huynh_pos"): return huynh(q, qL, qR, axis, limiter.endswith("pos"))
    if limiter not in ("sel_cs", "sel_mono"): return _apply(q, qL, qR, limiter, axis=axis)
    a, b = _apply(q, qL, qR, {"sel_cs": "colella_sekora", "sel_mono": "monotone"}[limiter], axis=axis)
    m = np.moveaxis(q, axis, -1); n = m.shape[-1]-2*HALO
    c = lambda j: m[..., HALO+j:HALO+j+n]
    beta = [((c(j+1)-c(j-1))**2*.25 + (c(j+1)-2*c(j)+c(j-1))**2) for j in (-1, 0, 1)]
    eps = 1e-8*np.max(np.abs(q))**2
    rough = np.moveaxis((np.maximum.reduce(beta)+eps) > GAMMA*(np.minimum.reduce(beta)+eps), -1, axis)
    qc = np.moveaxis(c(0), -1, axis)
    L, R = np.where(rough, a, qL), np.where(rough, b, qR)
    return LM.positive_parabola(np.maximum(qc, 0), L, R)
TR.apply_limiter = selective
def go(s):
    global GAMMA
    kw = eval("dict(%s)" % s); LM.COLELLA_SEKORA_C = kw.pop("C", 1.25); GAMMA = kw.pop("G", 20.); t0 = time.time()
    try:
        e, a, b, lo, hi = t12.run(**kw)
        print("%-60s %.4f %.4f %.4f  cz %.2f  min %.4f max %.4f %3.0fs" % (s, e["l1"], e["l2"], e["linf"], b, lo, hi, time.time()-t0), flush=True)
    except ValueError as err: print(s, "ValueError", str(err)[:120], flush=True)
if __name__ == "__main__":
    for s in sys.argv[1:]: go(s)
