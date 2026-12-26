"""Three treatments of the end layers by the limiter "monotone", for tracers in the box:
  extrapolated  the values beyond lid and ground are extrapolated, so the limiter sees no extreme there (water without
                positive_ends);  positive  the same with positive_ends (water now);  constant  the end layers are taken as
                constant, as the limiter does with any extreme.
python ends.py rough slice|squares|hexagons   60 steps of the prototype: extremes, tag + rest
python ends.py sums     30 steps on squares: does a tag equal the sum of its two parts?
python ends.py smooth                         a smooth tracer turned over in a slice, against a run on 4 x finer cells"""
import sys, re
from pathlib import Path
E = Path("docs/superpowers/specs/evidence/2026-12-26-tracers/tracers.py")
args, sys.argv = sys.argv[1:], ["x", "none"]
exec(E.read_text().split("what = sys.argv[1]")[0])
from climt_fv.dycore import config as C
MODE = "extrapolated"
def ends_level(c, flux, scheme, limiter=None, *, positive_ends=False):
    v = C.level_value(c, flux, scheme, limiter, positive_ends=MODE == "positive" and limiter is not None)
    if MODE == "constant" and limiter is not None:      # what leaves an end layer has its mean
        v = np.array(v)
        v[0] = np.where(flux[0] > 0, c[0], v[0]); v[-1] = np.where(flux[-1] > 0, v[-1], c[-1])
    return v
level_value = ends_level
def rough(name):
    global MODE
    lattice, shape = {"slice": ("squares", (10, 1, 16)), "squares": ("squares", (10, 12, 12)), "hexagons": ("hexagons", (10, 12, 12))}[name]
    cfg = DycoreConfig(shape, 2e3, lattice=lattice, n_acoustic=4); s, col = rough_state(cfg, PL, 2)
    dt = .8 * float(max_stable_dt(s, cfg, PL, column=col, safety=1.))
    noise = (np.random.default_rng(1).random(shape) > .8) * 1.; spot = np.zeros(shape); spot[4:6, :, 3:6] = 1.
    for cut in (False, True):
        for MODE in ("extrapolated", "positive", "constant"):
            a, t = s, (s.mass * noise, s.mass * (1 - noise), s.mass * spot); lo, hi, off = 0., 1., 0.
            for _ in range(60):
                a, t = full_step(a, t, cfg, col, dt, "monotone", cut); c = [x / a.mass for x in t]
                lo, hi = min(lo, *(x.min() for x in c)), max(hi, *(x.max() for x in c)); off = max(off, abs(c[0] + c[1] - 1).max())
            print(f"{name:9s} cut {cut!s:5s} ends {MODE:12s}: min {lo:9.1e}  max-1 {hi-1:8.1e}  tag+rest-1 {off:8.1e}", flush=True)
def smooth():
    global MODE
    def run(nz, nx, limiter, mode):
        global MODE; MODE = mode
        cfg = DycoreConfig((nz, 1, nx), 64e3 / nx); lat = cfg.geometry; m = np.full((nz, 1, nx), 8000. / nz)
        x = (np.arange(nx) / nx)[None, None]; xc = x + .5 / nx; zi = np.linspace(0, 1, nz + 1)[:, None, None]; zc = .5 * (zi[1:] + zi[:-1])
        psi = 8000. * 5. / np.pi * np.sin(np.pi * zi) * np.sin(2 * np.pi * x)       # largest wind 5 m/s
        F = (psi[1:] - psi[:-1],); lost = motion.divergence(F, lat)
        D = with_ends(-np.cumsum(lost, axis=0)[:-1])
        ends = {"exp(-3 depth) from the ground": np.exp(-3 * (1 - zc)) + 0 * xc, "wave in x and z": .5 + .25 * np.cos(np.pi * zc) * np.cos(2 * np.pi * xc) + .25 * zc}
        n = int(np.ceil(4 * 3600. / (40. * 64 / nx * (1 if nz <= 40 else .5)))); dt = 4 * 3600. / n; out = []
        for c in ends.values():
            q0 = m * c
            for _ in range(n):
                y = q0
                for f in (1 / 3, .5, 1.): y = one(q0, y, m, m, F, D, f * dt, cfg, limiter, False)
                q0 = y
            out.append(q0 / m)
        return out, list(ends)
    def coarse(c, k): return c.reshape(c.shape[0] // k, k, 1, -1, k).mean((1, 4))
    fine, names = run(80, 256, None, "extrapolated")
    for lim, mode in ((None, "extrapolated"), ("monotone", "extrapolated"), ("monotone", "positive"), ("monotone", "constant")):
        got, _ = run(20, 64, lim, mode)
        for name, g, f in zip(names, got, fine):
            e = g - coarse(f, 4); r = coarse(f, 4)
            print(f"{name:30s} limiter {lim!s:9s} ends {mode:12s}: rms error all {np.sqrt((e**2).mean()):.2e}, lowest layer {np.sqrt((e[-1]**2).mean()):.2e}, top {np.sqrt((e[0]**2).mean()):.2e}; range of the field {np.ptp(r):.2f}", flush=True)
def sums():
    global MODE
    MODE = "constant"; cfg = DycoreConfig((10, 12, 12), 2e3, n_acoustic=4); s, col = rough_state(cfg, PL, 2)
    dt = .8 * float(max_stable_dt(s, cfg, PL, column=col, safety=1.))
    tag = (np.random.default_rng(1).random(cfg.shape) > .5) * 1.; part = np.random.default_rng(2).random(cfg.shape) > .5
    for limiter, cut in ((None, False), ("monotone", False), (None, True), ("monotone", True)):
        a, t = s, tuple(s.mass * x for x in (tag, 1 - tag, tag * part, tag * ~part))
        for _ in range(30): a, t = full_step(a, t, cfg, col, dt, limiter, cut)
        c = [x / a.mass for x in t]
        print(f"limiter {limiter!s:8s} cut {cut!s:5s}: tag + rest - 1 {abs(c[0] + c[1] - 1).max():.1e}, parts - tag {abs(c[2] + c[3] - c[0]).max():.1e}")
{"smooth": smooth, "sums": sums}.get(args[0], lambda: rough(args[1]))()
