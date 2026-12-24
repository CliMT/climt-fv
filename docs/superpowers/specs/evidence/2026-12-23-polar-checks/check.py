"""An independent check of two claims in docs/sphere_gate.md (branch design/sphere-gate), sections 2 and 3:

A. weights by edge length for v^2 leave a false heating next to the poles, and a sum around the pole does not;
B. a polar filter on the velocity limits the time step to about sqrt(3) a dphi dlam / 2W, one on the mass flux does not.

README.md has the verdict and the numbers.

The 3-D scheme is read from git at the commit below, so that this file does not depend on a working copy.

    python check.py heating 32 30              A  rate of false heating: rows, wind over the poles in m/s
    python check.py warming 32 30 wind+edge 450   the temperature error it leaves: rows, wind, form, time step
    python check.py fastest 48 60 wind flux    B  largest stable RK3 step of the linearised 3-D model: rows, wind, forms
    python check.py growth 48 60 flux 240      B  growth of a disturbance in the linear model: rows, wind, form, step
    python check.py run 48 60 wind 480 1 10    B  the 3-D model in time: rows, wind, form, time step, days, eddies
    python check.py budgets                    B  energy and angular momentum with every form

A form is a filter, "none", "wind" (it acts on the velocity) or "flux" (on the mass flux), and any of these, joined
by "+":
    edge      weights by edge length for v^2 instead of the sum around the pole
    entropy   the entropy flux is filtered too, S(M u S(sigma)) in place of S(M u) sigma
    row       the work that the filter withholds is returned as heat to its row, not to the two cells beside each edge
    upwind    first-order upwind faces for entropy and for angular momentum in the horizontal
    uniform   entropy per unit mass is held uniform: removes its transport and nothing else. Energy leaks
    noheat    no returned heat at all. Energy leaks"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import subprocess  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv.filters import polar_filter  # noqa: E402
from climt_fv.grids.latlon import LatLonGrid  # noqa: E402

DAY = 86400.


def scheme_at(commit):
    path = "docs/superpowers/specs/evidence/2026-12-23-discrete-budgets/scheme.py"
    source = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=Path(__file__).parent, check=True,
                            capture_output=True, text=True).stdout
    module = types.ModuleType(f"scheme_{commit}")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{commit}/scheme.py", "exec"), module.__dict__)
    return module


s = scheme_at("01da64c")


def grid_filter(g):
    ny, nx = g.shape[1:]
    return partial(polar_filter, grid=LatLonGrid(g.phi, np.linspace(-np.pi / 2, np.pi / 2, ny + 1), nx, 1., 1))


def tendencies(form, A, B, M, S, z, w, g, p, b, **options):
    name, *extra = form.split("+")
    smooth, seen, T = grid_filter(g), [], s.thermo(M, S, z, g, p)[1]

    def polar(q):                                                    # called on F, G and the two forces, in that order
        seen.append(q)
        return smooth(q)

    if "upwind" in extra:
        options.update(tracer="upwind", momentum="upwind")
    filters = {"none": {}, "wind": dict(smooth=smooth), "flux": dict(polar=polar)}[name]
    t = s.tendencies(A, B, M, S, z, w, g, p, b, repairs="12" if "edge" in extra else "123", **filters, **options)

    def add(change, heat):
        t["S"], t["heat"] = t["S"] + change + heat / T, t["heat"] + heat

    def beside(x, y):                                                # half of an edge's value to each cell beside it
        y = s.with_poles(y)
        return .5 * (x + s.west(x)) + .5 * (y[:, 1:] + y[:, :-1])

    if "row" in extra:
        F, G, force_A, force_B = seen
        M_u, M_v = .5 * (M + s.east(M)), .5 * (M[:, 1:] + M[:, :-1])
        lost_x = (F * smooth(force_A) - smooth(F) * force_A) * g.dlam / M_u
        lost_y = (G * smooth(force_B) - smooth(G) * force_B)[:, 1:-1] * g.dphi / M_v
        local = -beside(lost_x, lost_y)
        add(0, M * jnp.sum(local, -1, keepdims=True) / jnp.sum(M, -1, keepdims=True) - local)
    if "entropy" in extra:
        # Both fluxes are sigma S(M u) if sigma is uniform. The work that the new one fails to do against the
        # temperature is returned as heat, like the other remainders.
        def fluxes(F, G, q):
            if options.get("tracer") == "upwind":
                q_y = jnp.where(G[:, 1:-1] > 0, q[:, :-1], q[:, 1:])
                return F * jnp.where(F > 0, q, s.east(q)), G * s.with_poles(q_y)
            return F * .5 * (q + s.east(q)), G * s.with_poles(.5 * (q[:, 1:] + q[:, :-1]))

        F, G, sigma = *seen[:2], S / M
        now = fluxes(smooth(F), smooth(G), sigma)
        dF, dG = [smooth(new) - old for new, old in zip(fluxes(F, G, smooth(sigma)), now)]
        lost = beside(dF * (s.east(T) - T), dG[:, 1:-1] * (T[:, 1:] - T[:, :-1]))
        add(-(dF - s.west(dF)) - (dG[:, 1:] - dG[:, :-1]), -lost)
    if "noheat" in extra:
        add(0, -t["heat"])
    if "uniform" in extra:
        t["S"] = jnp.sum(S) / jnp.sum(M) * t["M"]
    return t


# ------------------------------------------------------------------ flows


def points(phi, lam):
    phi, lam = np.asarray(phi)[:, None], np.asarray(lam)[None, :]
    x = np.stack(np.broadcast_arrays(np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)), -1)
    east = np.stack(np.broadcast_arrays(-np.sin(lam), np.cos(lam), 0 * phi), -1)
    return x, east, np.cross(x, east)


def eddies(x, layer, seed=0):
    """A smooth non-divergent wind with an rms near 1, x cross the gradient of a sum of plane waves."""
    k, wind = np.random.default_rng(1000 * seed + layer), 0.
    for _ in range(8):
        n, phase = k.standard_normal(3), k.uniform(0, 2 * np.pi)
        n *= 4 / np.linalg.norm(n)
        wind = wind - np.cross(x, n) * np.sin(x @ n + phase)[..., None]
    return wind / 6.5


def flow(rows, nz, W, form, eddy=0., noise=0., spin=0.):
    """Flow at speed W straight over both poles, no planetary rotation, shallow, of uniform entropy, in exact balance;
    plus eddies of the given size. Whatever the wind does, the exact entropy stays uniform. ``noise`` is a random
    temperature in K, cell by cell. With ``spin``, Earth's rotation, the flow is not in balance."""
    p, g = s.EARTH._replace(Omega=spin * s.EARTH.Omega, deep=False), s.Grid(2 * rows, rows, nz, "edge" in form)
    kappa, axis = p.Rg / p.cp, np.array([1., 0., 0.])
    T_ground = s.T0
    (x, *_), (x_u, east, _) = points(g.phi, g.lam), points(g.phi, g.lam + .5 * g.dlam)
    x_v, _, north = points(.5 * (g.phi[1:] + g.phi[:-1]), g.lam)

    def wind(x, layer):
        return W * np.cross(axis, x) + eddy * eddies(x, layer)

    u = np.stack([(wind(x_u, k) * east).sum(-1) for k in range(nz)])
    v = np.stack([(wind(x_v, k) * north).sum(-1) for k in range(nz)])
    speed2 = W**2 * (1 - x[..., 0]**2)
    p_ground = s.P0 * (1 + .5 * speed2 / (p.cp * T_ground))**(1 / kappa)
    dp = (p_ground - p.p_top) / nz
    T = T_ground * ((p.p_top + (np.arange(nz)[:, None, None] + .5) * dp) / s.P0)**kappa
    T = T + noise * np.random.default_rng(7).standard_normal(T.shape)
    return p, g, s.state(u, v, T, p_ground, np.zeros(g.shape[1:]), g, p)


# ------------------------------------------------------------------ A: heating


def heating(rows, W):
    """The entropy tendency at uniform entropy, not the scheme's own ``heat``."""
    rows, W = int(rows), float(W)
    formula = W**3 / (s.EARTH.a * np.pi / rows * s.EARTH.cp) * 2 / 27**.5 * DAY
    print(f"{rows} rows, {W:.0f} m/s over the poles: T/cp d(sigma)/dt in K/day, exact 0. Predicted for edge weights: "
          f"{formula:.2f}")
    for eddy in (0., W / 3):
        for form in ("none+edge", "wind+edge", "none", "wind", "flux", "flux+row"):
            p, g, (A, B, M, S, z, b) = flow(rows, 12, W, form, eddy)
            t = tendencies(form, A, B, M, S, z, None, g, p, b)
            rate = np.asarray((t["S"] - S / M * t["M"]) / M * s.thermo(M, S, z, g, p)[1]) / p.cp * DAY
            polar_row, rest = rate[:, [0, -1]], rate[:, 1:-1]
            weights = np.broadcast_to(g.cos, rate.shape)
            print(f"  eddies {eddy:2.0f} m/s, {form:10s} polar rows {abs(polar_row).max():8.4f}  elsewhere "
                  f"{abs(rest).max():7.4f}  mean of the polar rows {polar_row.mean():+.4f}  "
                  f"global rms {np.sqrt(np.average(rate**2, weights=weights)):.4f}")


def unpack(y):
    return (y[0] / (.5 * (y[2] + s.east(y[2]))),) + tuple(y[1:])


def rates(call, y, z, g, p, b, iterations=2):
    z = s.hydrostatic_heights(*unpack(y), z, g, p, iterations)
    t = call(*unpack(y), z, None, g, p, b)
    return (t["MA"], t["B"], t["M"], t["S"]), z


def integrate(call, y, z, g, p, b, dt, steps):
    def one(carry, _):
        y, z = carry
        k, z = rates(call, y, z, g, p, b)
        for divisor in (3., 2.):
            k, z = rates(call, jax.tree.map(lambda q, d: q + dt / divisor * d, y, k), z, g, p, b)
        return (jax.tree.map(lambda q, d: q + dt * d, y, k), z), None

    return jax.lax.scan(one, (y, z), None, length=steps)[0]


def warming(rows, W, form, dt):
    """Steady flow in time. A parcel crosses the polar cells in a time ~ a dphi / W, so the temperature error it picks
    up is predicted to be at most W^2 / 4 cp whatever the resolution."""
    rows, W, dt = int(rows), float(W), float(dt)
    p, g, (A, B, M, S, z, b) = flow(rows, 3, W, form)
    call, crossing = partial(tendencies, form), p.a * g.dphi / W
    y, s0 = (.5 * (M + s.east(M)) * A, B, M, S), float(S[0, 0, 0] / M[0, 0, 0])
    line = (f"{rows} rows, {W:.0f} m/s, {form}, step {dt:.0f} s, polar cells crossed in {crossing / 3600:.1f} h; "
            f"W^2/4cp = {W**2 / 4 / p.cp:.3f} K. Largest temperature error, polar rows and elsewhere, after 2, 4, "
            "... crossings:")
    advance = jax.jit(lambda y, z: integrate(call, y, z, g, p, b, dt, max(1, int(round(2 * crossing / dt)))))
    for _ in range(5):
        y, z = advance(y, z)
        error = np.asarray((y[3] / y[2] - s0) / p.cp * s.thermo(y[2], y[3], z, g, p)[1])
        line += f"  {abs(error[:, [0, -1]]).max():.3f} {abs(error[:, 1:-1]).max():.3f}"
    print(line)


# ------------------------------------------------------------------ B: the time step


def fastest(rows, W, *forms):
    """Largest stable RK3 step from the fastest eigenvalue of the linearised hydrostatic model, 3 layers, and what moves
    in that eigenvector: the change of mass, or of entropy at fixed mass, each as a share of the mass or of cp."""
    from scipy.sparse.linalg import LinearOperator, eigs

    rows, W = int(rows), float(W)
    estimate = 3**.5 * s.EARTH.a * (np.pi / rows)**2 / 2 / max(W, 1e-9)
    print(f"{rows} rows, {W:.0f} m/s over the poles; sqrt(3) a dphi dlam / 2W = {estimate:.0f} s")
    for form in forms:
        p, g, (A, B, M, S, z, b) = flow(rows, 3, W, form)
        y = (.5 * (M + s.east(M)) * A, B, M, S)
        call = partial(tendencies, form)
        linear = jax.jit(jax.linearize(lambda y: rates(call, y, z, g, p, b)[0], y)[1])
        c, mean = 300., np.broadcast_to(np.asarray(jnp.mean(M, -1, keepdims=True)), M.shape)
        lever = mean * p.a * np.broadcast_to(g.cos, M.shape)
        scale = [lever * c, np.full(B.shape, p.a * c), mean, mean * p.cp]
        cuts = np.cumsum([q.size for q in y])

        def split(x):
            return [q.reshape(like.shape) for q, like in zip(np.split(x, cuts[:-1]), y)]

        def apply(x):
            out = linear(tuple(jnp.asarray(q * k) for q, k in zip(split(x), scale)))
            return np.concatenate([np.ravel(np.asarray(q) / k) for q, k in zip(out, scale)])

        operator = LinearOperator((cuts[-1],) * 2, apply, dtype=float)
        value, vector = eigs(operator, k=2, which="LM", tol=1e-3, ncv=40)
        top = np.argmax(abs(value))
        parts = split(vector[:, top])
        mass, entropy = abs(parts[2]), abs(parts[3] - np.asarray(S / M) / p.cp * parts[2])
        row = np.unravel_index(np.argmax(np.maximum(mass, entropy)), mass.shape)[1]
        print(f"  {form:18s} largest step {3**.5 / abs(value[top]):6.0f} s   growth/frequency "
              f"{value[top].real / abs(value[top]):+.0e}   mass {mass.max():.1e}, entropy {entropy.max():.1e}, "
              f"largest in row {min(row, rows - 1 - row)} from the pole", flush=True)


def growth(rows, W, form, dt):
    """Growth of a random disturbance in the linearised model, rate per day over the last of four periods of 6 h."""
    rows, W, dt, steps = int(rows), float(W), float(dt), int(round(DAY / 4 / float(dt)))
    p, g, (A, B, M, S, z, b) = flow(rows, 3, W, form)
    y = (.5 * (M + s.east(M)) * A, B, M, S)
    call, k = partial(tendencies, form), np.random.default_rng(0)
    linear = jax.linearize(lambda y: rates(call, y, z, g, p, b)[0], y)[1]
    size_of = (abs(y[0]).max(), abs(y[1]).max(), M, M * p.cp)
    x = tuple(1e-6 * q * jnp.asarray(k.standard_normal(like.shape)) for q, like in zip(size_of, y))

    def one(x, _):
        d = linear(x)
        for divisor in (3., 2.):
            d = linear(jax.tree.map(lambda q, e: q + dt / divisor * e, x, d))
        return jax.tree.map(lambda q, e: q + dt * e, x, d), None

    def size(x):
        return float(jnp.sqrt(jnp.sum((x[3] / M - S / M**2 * x[2])**2 * M) / jnp.sum(M)))

    advance = jax.jit(lambda x: jax.lax.scan(one, x, None, length=steps)[0])
    sizes = [size(x)]
    for _ in range(4):
        x = advance(x)
        sizes.append(size(x))
    print(f"{rows} rows, {W:.0f} m/s, {form}, step {dt:.0f} s: rms entropy every 6 h over the first, "
          + " ".join(f"{q / sizes[0]:.2g}" for q in sizes[1:]) + f""
          f"; rate {4 * np.log(sizes[4] / sizes[3]):+.1f} per day")


def run(rows, W, form, dt, days, eddy=10., spin=0.):
    """The nonlinear model from flow over the poles with eddies and a random 0.01 K in every cell. No damping but
    the filter. The exact entropy stays uniform to 0.01 K, so the temperature error needs no reference run."""
    rows, W, dt, days = int(rows), float(W), float(dt), float(days)
    p, g, (A, B, M, S, z, b) = flow(rows, 3, W, form, float(eddy), .01, float(spin))
    call, y = partial(tendencies, form), (.5 * (M + s.east(M)) * A, B, M, S)
    area, steps = float(jnp.sum(g.area)) * 2 * rows, int(round(days * DAY / 8 / dt))
    mean, start = float(jnp.sum(S) / jnp.sum(M)), y

    def total(y, z):
        return float(s.energy(*unpack(y), s.hydrostatic_heights(*unpack(y), z, g, p, 5), None, g, p))

    first = total(y, z)
    advance = jax.jit(lambda y, z: integrate(call, y, z, g, p, b, dt, steps))
    line = (f"{rows} rows, {W:.0f} m/s, {form}, eddies {eddy}, spin {spin}, step {dt:.0f} s: largest temperature "
            f"error in K, polar rows and elsewhere, every {days * 3:g} h:")
    for part in range(8):
        y, z = advance(y, z)
        if not bool(jnp.all(jnp.isfinite(y[3]))):
            return print(line + f"  FAILED before {(part + 1) * days * 3:g} h")
        error = np.asarray((y[3] / y[2] - mean) / p.cp * s.thermo(y[2], y[3], z, g, p)[1])
        line += f"  {abs(error[:, [0, -1]]).max():.2f} {abs(error[:, 1:-1]).max():.2f}"
    drift = (total(y, z) - first) / area / days / DAY
    change = float(jnp.sum(y[0] - start[0])) / float(jnp.sum(abs(start[0])))
    print(line + f"; energy {drift:+.0e} W/m2, angular momentum {change:+.0e}, "
          f"largest v {float(abs(y[1]).max()) / p.a:.0f} m/s")


def budgets():
    print("rough states over terrain, largest of 16 cases (Earth, Titan; deep, shallow; hydrostatic or not; centred, "
          "upwind):")
    print("dE/dt by differentiating the energy along the tendencies, dL/dt minus the mountain torque; over their parts")
    for form in ("none+edge", "wind+edge", "none", "wind", "flux", "flux+row", "flux+entropy", "flux+entropy+row"):
        worst = np.zeros(2)
        for planet in (s.EARTH, s.TITAN):
            for deep in (True, False):
                g, p, k = s.Grid(12, 8, 5, "edge" in form), planet._replace(deep=deep), np.random.default_rng(11)
                A, B, M, S, z, b = s.rough_state(g, p, 5)
                w, dz = [jnp.asarray(q * k.standard_normal(g.shape)) for q in (5, 50)]
                for heights, wind in ((z, None), (z.at[:-1].add(dz), w)):
                    for face in ("centred", "upwind"):
                        t = tendencies(form, A, B, M, S, heights, wind, g, p, b, tracer=face, momentum=face)
                        state = (A, B, M, S, heights) + (() if wind is None else (wind,))
                        z_t = jnp.zeros_like(heights) if wind is None else jnp.concatenate([t["z"], 0 * heights[-1:]])
                        rate = (t["A"], t["B"], t["M"], t["S"], z_t) + (() if wind is None else (t["w"],))

                        def total(*q):
                            return s.energy(*q[:5], q[5] if len(q) > 5 else None, g, p)

                        whole = jax.jvp(total, state, rate)[1]
                        parts = [jnp.sum(abs(d * q)) for d, q in zip(jax.grad(total, range(len(state)))(*state), rate)]
                        torque = (jnp.sum(t["MA"]) - t["mountain_torque"]) / jnp.sum(abs(t["MA"]))
                        worst = np.maximum(worst, [abs(float(whole / sum(parts))), abs(float(torque))])
        print(f"  {form:18s} energy {worst[0]:.0e}   angular momentum {worst[1]:.0e}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
