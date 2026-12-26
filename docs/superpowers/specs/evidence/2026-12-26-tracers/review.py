import sys
part = sys.argv[1]; sys.argv = [sys.argv[0], "none"]
exec(open("tracers.py").read().split("what = sys.argv[1]")[0])
from climt_fv.dycore import motion as mo
cfg = DycoreConfig((10, 12, 12), 2e3, n_acoustic=4)
def blob():
    x = np.zeros(cfg.shape); x[4:6, :, 3:6] = 1.; return x
if part == "where":      # where does the ratio pass 1?
    for name, start in (("block in the middle", blob()), ("random 0/1", (np.random.default_rng(1).random(cfg.shape) > .8) * 1.)):
        a, col = rough_state(cfg, PL, 2); dt = float(max_stable_dt(a, cfg, PL, column=col)); t = (a.mass * start,); top = np.zeros(10)
        for _ in range(60):
            a, t = full_step(a, t, cfg, col, dt, "monotone", True); top = np.maximum(top, (t[0] / a.mass).max(axis=(1, 2)))
        print(name, "largest - 1 per layer, lid to ground:", " ".join(f"{x - 1:+.0e}" for x in top))
if part == "twin":       # explicit box: a tracer equal to the vapour, with and without the end layers' positive parabola
    for limiter in (None, "monotone"):
        c = replace(cfg, n_acoustic=None, limiter=limiter); s, col = rough_state(c, PL, 2); q = s.water[0] / s.mass
        q = np.where(np.random.default_rng(3).random(q.shape) > .5, q, 0.); s = s._replace(water=(s.mass * q, s.water[1]))
        fl, _ = mo._mass_fluxes(s, 0 * s.mass, c.geometry, col)
        r = [mo._transport(s.water[0], s.mass, fl, c, limiter, positive_ends=e).rate for e in (limiter is not None, False)]
        d = np.abs(r[0] - r[1]).max(axis=(1, 2)) / np.abs(r[0]).max(); print("limiter", limiter, "rate of vapour against a tracer without positive_ends, per layer:", " ".join(f"{x:.0e}" for x in d))
    # an anomaly of either sign with positive_ends: error of the face values between layers 0 and 1, smooth profile
    z = (np.arange(40) + .5) / 40; f = lambda s: (s * (.3 + z))[:, None, None] + 0 * np.ones((40, 1, 1))
    flux = np.ones((39, 1, 1))
    for sgn in (1., -1.): 
        v = level_value(f(sgn), flux, "upwind3", "monotone", positive_ends=True)[:, 0, 0]; print("linear profile, sign", sgn, "error at the first and last interface", abs(v[0] - sgn * (.3 + 1/40)), abs(v[-1] - sgn * (.3 + 39/40)))
if part == "sum":        # complementary tags, 30 steps with sub-steps
    s0, col = rough_state(cfg, PL, 2); dt = float(max_stable_dt(s0, cfg, PL, column=col)); b = (np.random.default_rng(1).random(cfg.shape) > .5) * 1.
    third = np.random.default_rng(2).random(cfg.shape) > .5
    for limiter, cut in ((None, False), ("monotone", False), ("monotone", True)):
        a, t = s0, tuple(s0.mass * x for x in (b, 1 - b, b * third, b * ~third))
        for _ in range(30): a, t = full_step(a, t, cfg, col, dt, limiter, cut)
        r = [x / a.mass for x in t]; print(f"limiter {limiter}, cut {cut}: two tags, |sum - 1| {np.abs(r[0] + r[1] - 1).max():.1e}; a tag split in two, |sum - tag| {np.abs(r[2] + r[3] - r[0]).max():.1e}")
if part == "jax":        # gradient at zeros, and no tracers
    c = replace(cfg, shape=(6, 6, 6)); s, col = rough_state(c, PL, 2); F = tuple(s.mass * u for u in s.wind); lost = motion.divergence(F, c.geometry)
    D = with_ends(-np.cumsum(lost - col.shares * lost.sum(axis=0), axis=0)[:-1]); F, D, m = jax.tree_util.tree_map(jnp.asarray, (F, D, s.mass))
    for name, x in (("zeros", 0 * m), ("block", m.at[:3].set(0.)), ("tiny", m * 1e-300)):
        for h in (5., 200.):
            g = jax.jit(jax.grad(lambda q: jnp.sum(one(q, q, m, m, F, D, h, c, "monotone", True)**2)))(x); print("gradient at", name, "h", h, "finite", bool(jnp.isfinite(g).all()))
    for shape in ((0, 6, 6, 6), (0,)):
        try: print("vmap over no tracers", shape, "->", jax.vmap(lambda q: one(q, q, m, m, F, D, 5., c, "monotone", True))(jnp.zeros(shape)).shape)
        except Exception as e: print("vmap over no tracers", shape, "fails:", type(e).__name__, str(e)[:110])
    try: jax.lax.scan(lambda t, _: (jnp.zeros((0,)), None), (), None, 3); print("scan () -> array ok")
    except Exception as e: print("scan with () in and an empty array out fails:", type(e).__name__)
