"""Prototype, not model code: passive tracers moved once per stage by the summed mass flux of the acoustic sub-steps.

    python tracers.py exact slice|squares|hexagons   the summed flux against the mass; 60 steps with limiter and cut
    python tracers.py compile 1 10s                  whole step under JAX with 1 tracer in a tuple, 10 stacked (slow)

The root of the repository and its tests/ must be on PYTHONPATH."""
import sys, time
from dataclasses import replace
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt, step
from climt_fv.dycore import motion, model
from climt_fv.dycore.acoustic import frozen, sub_step
from climt_fv.dycore.config import ahead, behind, face_value, level_value, with_ends
from climt_fv.dycore.energy import slopes
from climt_fv._xp import namespace, tree_map
from climt_fv.integrate import ws_rk3_substeps
from dycore_helpers import rough_state
PL = Planet.earth()

def cut_flows(room, across, down, lat):
    """No cell loses more than ``room`` (kg/m2/s); any lattice."""
    xp = namespace(room, down)
    out = xp.maximum(down[1:], 0) - xp.minimum(down[:-1], 0)
    for f, s in zip(across, lat.shifts):
        out = out + lat.per_area * (xp.maximum(ahead(f, s), 0) - xp.minimum(f, 0))
    room = xp.maximum(room, 0); short = out > room
    share = xp.where(short, (1 - 1e-14) * room / xp.where(short, out, 1.), 1.)
    new = [f * xp.where(f > 0, behind(share, s), share) for f, s in zip(across, lat.shifts)]
    d = down[1:-1]
    return new, with_ends(d * xp.where(d > 0, share[:-1], share[1:]))

def one(q0, qs, m0, ms, F, D, dt, config, limiter, cut):
    """Amount after dt from q0; faces from the stage's ratio, upwinded by the flux that moved the mass."""
    lat, c = config.geometry, qs / ms
    across = [f * face_value(c, f, s, "upwind3", limiter) for f, s in zip(F, lat.shifts)]
    down = with_ends(D[1:-1] * level_value(c, D[1:-1], "upwind3", limiter, positive_ends=limiter is not None))
    if cut:
        across, down = cut_flows(q0 / dt, across, down, lat)
    return q0 - dt * (motion.divergence(across, lat) + down[1:] - down[:-1])

def full_step(state, tracers, config, column, dt, limiter=None, cut=False, stacked=False, report=False):
    stage, tr, lat = state, tracers, config.geometry
    worst = 0.
    for count, fraction in ws_rk3_substeps(config.n_acoustic):
        slope = slopes(stage, config, PL, column)
        rates, heat, parts = motion.motion_and_parts(stage, slope, 0 * stage.mass, config, PL, column)
        fro, y, total = frozen(stage, parts, heat, slope, PL), state, None
        for _ in range(count):
            y, moved = sub_step(y, rates, fro, fraction * dt, config, PL, column)
            total = moved.across if total is None else tuple(a + b for a, b in zip(total, moved.across))
        F, h = tuple(a / count for a in total), count * fraction * dt
        xp = namespace(y.mass)
        lost = motion.divergence(F, lat)
        D = with_ends(-xp.cumsum(lost - column.shares * xp.sum(lost, axis=0), axis=0)[:-1])
        if report:
            worst = max(worst, float(np.max(np.abs(state.mass - h * (lost + D[1:] - D[:-1]) - y.mass) / y.mass)))
        move = lambda a, b: one(a, b, state.mass, stage.mass, F, D, h, config, limiter, cut)
        tr = jax.vmap(move)(tracers, tr) if stacked else tuple(move(a, b) for a, b in zip(tracers, tr))
        stage = y
    return (stage, tr, worst) if report else (stage, tr)

what = sys.argv[1]
if what == "exact":
    boxes = {"slice": ("squares", (10, 1, 16)), "squares": ("squares", (10, 12, 12)), "hexagons": ("hexagons", (10, 12, 12))}
    for lattice, shape in [boxes[a] for a in sys.argv[2:]]:
        cfg = DycoreConfig(shape, 2e3, lattice=lattice, n_acoustic=4)
        s, col = rough_state(cfg, PL, 2)
        dt = float(max_stable_dt(s, cfg, PL, column=col))
        plain, _ = step(s, cfg, PL, col, dt)
        spot = np.zeros(shape); spot[4:6, :, 3:6] = 1.
        noise = (np.random.default_rng(1).random(shape) > .8) * 1.
        base = (s.mass * 1., s.mass * spot, s.mass * noise)
        new, tr, worst = full_step(s, base, cfg, col, dt, report=True)
        same = all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(plain), jax.tree_util.tree_leaves(new)))
        # the same tracer moved in each sub-step, as water is: upwind side from the stage's flux
        print(lattice, shape, f"dt {dt:.2f} s: mass from the summed flux, rel. error {worst:.1e}; uniform tracer {np.abs(tr[0]/new.mass-1).max():.1e}; air as step(): {same}")
        for limiter, cut in ((None, False), ("monotone", False), (None, True), ("monotone", True)):
            a, t, least, most = s, base, 0., 0.
            for _ in range(60):
                a, t = full_step(a, t, cfg, col, dt, limiter, cut)
                c = [x / a.mass for x in t]; least = min(least, *(x.min() for x in c[1:])); most = max(most, *(x.max() for x in c[1:]))
            err = max(abs(x.sum() / y.sum() - 1) for x, y in zip(t, base))
            print(f"   limiter {limiter}, cut {cut}: 60 steps, smallest ratio {least:.1e}, largest {most:.4f}, uniform off by {np.abs(c[0]-1).max():.1e}, total off by {err:.1e}, finite {np.isfinite(a.mass).all()}")
else:
    cfg = DycoreConfig((20, 16, 16), 2e3, n_acoustic=4); s, col = rough_state(cfg, PL, 2)
    dt = .5 * float(max_stable_dt(s, cfg, PL, column=col)); s, col = tree_map(jnp.asarray, (s, col))
    rng = np.random.default_rng(0); air = {}
    cases = [(int(a.strip('s')), a.endswith('s')) for a in sys.argv[2:]]
    for n, stacked in ([(0, False)] + cases if what == 'compile' else []):
        t = tuple(s.mass * rng.random(cfg.shape) for _ in range(n)); t = jnp.stack(t) if stacked else t
        f = jax.jit(lambda s, t: full_step(s, t, cfg, col, dt, "monotone", True, stacked))
        t0 = time.perf_counter(); c = f.lower(s, t).compile(); t1 = time.perf_counter()
        jax.block_until_ready(c(s, t)); runs = []
        for _ in range(7): a = time.perf_counter(); out = c(s, t); jax.block_until_ready(out); runs.append(time.perf_counter() - a)
        air[(n, stacked)] = out[0]
        diff = max(float(jnp.max(jnp.abs(x - y)) / (jnp.max(jnp.abs(y)) + 1e-300)) for x, y in zip(jax.tree_util.tree_leaves(out[0]), jax.tree_util.tree_leaves(air[(0, False)])))
        print(f"{n:3d} tracers {'stacked' if stacked else 'tuple  '}: compile {t1-t0:6.1f} s, step {1e3*min(runs):6.1f} ms, air differs from that without tracers by {diff:.1e}", flush=True)
    for n, stacked in (cases if what == 'grad' else []):
        t = tuple(s.mass * rng.random(cfg.shape) for _ in range(n)); t = jnp.stack(t) if stacked else t
        g = jax.jit(jax.grad(lambda s, t: sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(full_step(s, t, cfg, col, dt, "monotone", True, stacked))), argnums=0))
        t0 = time.perf_counter(); c = g.lower(s, t).compile(); print(f"grad of one step, {n} {'stacked' if stacked else 'tuple'}: compile {time.perf_counter()-t0:.1f} s, finite {all(bool(jnp.isfinite(x).all()) for x in jax.tree_util.tree_leaves(c(s, t)))}", flush=True)
