"""Compile time of one stage's tracer transport alone (limiter and cut), tuple against stacked array.

    python compile_time.py 1 5 10 20 1s 50s g5 g5s      s: stacked, g: gradient. Run next to tracers.py, whose top it uses."""
import sys, time
sys.argv, args = [sys.argv[0], "none"], sys.argv[1:]
src = open("tracers.py").read().split("what = sys.argv[1]")[0]; exec(src)
cfg = DycoreConfig((10, 8, 8), 2e3, n_acoustic=4); s, col = rough_state(cfg, PL, 2); rng = np.random.default_rng(0)
F = tuple(jnp.asarray(s.mass * u) for u in s.wind); lost = motion.divergence(F, cfg.geometry)
D = with_ends(-jnp.cumsum(lost - col.shares * jnp.sum(lost, axis=0), axis=0)[:-1]); m = jnp.asarray(s.mass)
start = time.perf_counter()
for a in args:
    grad, stacked, n = "g" in a, "s" in a, int(a.strip("gs"))
    if time.perf_counter() - start > 45: print(a, "not started: time is up"); continue
    t = tuple(m * rng.random(cfg.shape) for _ in range(n)); t = jnp.stack(t) if stacked else t
    go = lambda F, D, q: one(q, q, m, m, F, D, 5., cfg, "monotone", True)
    f = (lambda F, D, t: jax.vmap(lambda q: go(F, D, q))(t)) if stacked else (lambda F, D, t: tuple(go(F, D, q) for q in t))
    if grad: f = jax.grad(lambda F, D, t, f=f: sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(f(F, D, t))))
    t0 = time.perf_counter(); c = jax.jit(f).lower(F, D, t).compile(); t1 = time.perf_counter()
    runs = []
    for _ in range(20): b = time.perf_counter(); out = jax.block_until_ready(c(F, D, t)); runs.append(time.perf_counter() - b)
    ok = all(bool(jnp.isfinite(x).all()) for x in jax.tree_util.tree_leaves(out))
    print(f"{'grad ' if grad else ''}{n:3d} {'stacked' if stacked else 'tuple'}: compile {t1-t0:5.1f} s, run {1e3*min(runs):6.2f} ms, finite {ok}", flush=True)
