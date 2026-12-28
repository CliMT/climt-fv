"""Issue 136 between the plates: with acoustic sub-steps sound grows in wind that changes with height. Does it here,
with conduction and viscosity at the stages, in winds of the size that the convection reaches? 4 sub-steps, NumPy;
shares of the limit of box.max_stable_dt at the start (safety 1).

    PYTHONPATH=$PWD python .../sheared.py PART. The parts:

    check                       plates.step at the stages is box.step
    runs RA CONTRAST CELLS      whole runs of 2400 s, slices twice as wide as deep, at several shares side by side, with
                                noise at the start: the winds they reach, and at two times the part of w that changes
                                sign from step to step, |w(n+1) - 2 w(n) + w(n-1)|/4, which sound has that turns by half
                                a turn; what the flow itself has of it goes with dt squared
    scan RA CONTRAST CELLS WIND modes of air whose wind goes from WIND m/s at the lid to -WIND at the ground, in such a
                                slice: the growth of waves that turn by more than a quarter turn per step, and of the
                                others per second, where convection and shear are at work, with the explicit step's
    explicit RA CONTRAST CELLS WIND
                                the same modes with the explicit step at 0.8 of its limit: the growth of sound, which
                                here is what turns by more than 0.4 per step; wind alone turns nothing by more than 0.2
    package LATTICE RA CONTRAST CELLS WIDTH WIND   the fast waves again, with box.step itself, on "slice", "squares" or
                                "hexagons" of WIDTH cells, at finer shares; the wind goes along x
"""

import sys
from dataclasses import replace

import numpy as np

import plates as P
from modes import Modes

SHARES = (.3, .4, .5, .6, .7, .8, .9, 1.)


def wide_layer(ra, contrast, cells, n_acoustic=4, scheme="centred2"):
    """plates.thin_layer of twice the width, as two of its rolls."""
    config, params, column, state = P.thin_layer(ra, contrast, cells, n_acoustic=n_acoustic, scheme=scheme)
    grid = replace(config.dycore, shape=(cells, 1, 2 * cells))
    state = P.tree_map(lambda a: np.concatenate([a, a], axis=-1) if np.ndim(a) else a, state)
    return replace(config, dycore=grid), params, column, state


def longest(case):
    return min(P.limits(case).values())


def check():
    config, params, column, state = case = wide_layer(1e4, .1, 24)
    dt = .8 * longest(case)
    now, mine = state, state.air
    for _ in range(5):
        now = P.box.step(now, config, params, column, dt)
        mine = P.step(mine, state.slab, config, params, column, dt, "stages")
    print("largest difference of w after 5 steps", np.abs(now.air.w - mine.w).max(), "of", np.abs(mine.w).max())


def runs(ra, contrast, cells, scheme="centred2", seconds=2400.):
    case = config, params, column, state = wide_layer(float(ra), float(contrast), int(cells), scheme=scheme)
    limit = longest(case)
    shares = np.array([.3, .5, .6, .7, .8, .95])
    dt = (shares * limit)[None, :, None]
    rng = np.random.default_rng(0)
    air = state.air
    air = air._replace(wind=(air.wind[0] + 1e-3 * rng.standard_normal(air.wind[0].shape),))
    air = P.tree_map(lambda a: np.repeat(a, shares.size, axis=1), air)
    ws, flips, top_u, top_w = [air.w], np.zeros((2, shares.size)), np.zeros(shares.size), np.zeros(shares.size)
    ends = np.ceil(seconds / dt[0, :, 0]).astype(int)
    failed, out = np.full(shares.size, np.nan), {}
    with np.errstate(all="ignore"):
        for n in range(1, ends.max() + 1):
            air = P.step(air, state.slab, config, params, column, dt, "stages")
            ws = [*ws[-2:], air.w]
            u, w = (np.abs(f).max(axis=(0, 2)) for f in (air.wind[0], air.w))
            bad = ~(np.isfinite(w) & (w < 200) & (u < 200)) & np.isnan(failed) & (n <= ends)
            failed[bad] = n * dt[0, bad, 0]
            live = np.isnan(failed) & (n <= ends)
            top_u[live], top_w[live] = np.maximum(top_u, u)[live], np.maximum(top_w, w)[live]
            if len(ws) == 3:
                flip = np.abs(ws[2] - 2 * ws[1] + ws[0]).max(axis=(0, 2)) / 4
                for half, inside in enumerate((n > .45 * ends, n > .9 * ends)):
                    until = n < (.55 * ends if half == 0 else ends + 1)
                    here = live & inside & until
                    flips[half, here] = np.maximum(flips[half], flip)[here]
            stopped = ~np.isnan(failed)
            if stopped.any():       # a failed row goes on as the still start, so that it costs no warnings
                air = P.tree_map(lambda a, b: np.where(stopped[None, :, None], b, a), air, P.tree_map(
                    lambda a: np.repeat(a, shares.size, axis=1), state.air))
            for i in np.flatnonzero(n == ends):
                out[i] = True
    for i, share in enumerate(shares):
        print(f"Ra {float(ra):g}, contrast {contrast}, {cells} levels, {scheme}, {share:g} of the limit, dt "
              f"{dt[0, i, 0]:.3f} s: "
              + (f"fails at {failed[i]:.0f} s" if np.isfinite(failed[i]) else
                 f"runs {seconds:.0f} s, largest |u| {top_u[i]:.1f}, |w| {top_w[i]:.1f} m/s, changing sign each step "
                 f"{flips[0, i]:.1e} in the middle, {flips[1, i]:.1e} m/s at the end"), flush=True)


def scan(ra, contrast, cells, wind, scheme="centred2"):
    found = {}
    for n in (4, None):
        case = wide_layer(float(ra), float(contrast), int(cells), n, scheme)
        modes = Modes(case, "stages" if n else "held")
        nz = modes.nz
        profile = np.linspace(1., -1., nz)[:, None, None] * float(wind)
        modes.still = modes.still._replace(wind=(0 * modes.still.wind[0] + profile,))
        limit = P.limits((*case[:3], case[3]._replace(air=modes.still)))
        limit = min(limit.values())
        for share in SHARES if n else (.8,):
            dt = share * limit
            matrix, fast, slow = modes.matrices(dt), (-np.inf, 0), -np.inf
            for k in range(modes.nx // 2 + 1):
                values = np.linalg.eigvals(matrix[:, :, k])
                size, turn = np.log(np.abs(values)), np.abs(np.angle(values))
                quick = turn > np.pi / 2
                if quick.any():
                    fast = max(fast, (size[quick].max(), modes.nx / k if k else np.inf))
                slow = max(slow, size[~quick].max(initial=-np.inf) / dt)
            found[n, share] = (*fast, slow, dt)
    text = ", ".join(f"{s:g}: {g:+.4f} ({cells:.1f} cells) {slow:+.4f}/s"
                     for (n, s), (g, cells, slow, _) in found.items() if n)
    shear = 2 * float(wind) / (modes.nz * case[0].dycore.spacing)
    print(f"Ra {float(ra):g}, contrast {contrast}, {cells} levels, {scheme}, wind +-{wind} m/s, shear x step at 0.8 "
          f"{shear * found[4, .8][3]:.4f}: ln growth per step of fast waves (others per second) by share: {text}; "
          f"explicit {found[None, .8][2]:+.4f}/s", flush=True)


def explicit(ra, contrast, cells, wind, scheme="centred2"):
    case = wide_layer(float(ra), float(contrast), int(cells), None, scheme)
    modes = Modes(case, "held")
    profile = np.linspace(1., -1., modes.nz)[:, None, None] * float(wind)
    modes.still = modes.still._replace(wind=(0 * modes.still.wind[0] + profile,))
    dt = .8 * min(P.limits((*case[:3], case[3]._replace(air=modes.still))).values())
    matrix, sound, rest, count = modes.matrices(dt), -np.inf, -np.inf, 0
    for k in range(modes.nx // 2 + 1):
        values = np.linalg.eigvals(matrix[:, :, k])
        size, quick = np.log(np.abs(values)), np.abs(np.angle(values)) > .4
        sound, rest = max(sound, size[quick].max(initial=-np.inf)), max(rest, size[~quick].max(initial=-np.inf))
        count += quick.sum()
    print(f"Ra {float(ra):g}, contrast {contrast}, {cells} levels, {scheme}, wind +-{wind} m/s, explicit, "
          f"dt {dt:.4f} s: ln growth per step of sound {sound:+.5f} ({count} modes), of the rest {rest:+.5f}; wind "
          f"turns {np.pi * float(wind) * dt / case[0].dycore.spacing:.2f}", flush=True)


def package(lattice, ra, contrast, cells, width, wind):
    """One column is disturbed at a time, by central differences; the Fourier transform is over x and y."""
    from climt_fv.dycore import DycoreConfig
    from tests.benard_plates_helpers import LATTICES
    assert lattice in LATTICES
    nz, nx, wind = int(cells), int(width), float(wind)
    ny = 1 if lattice == "slice" else nx
    config, params, column, state = P.thin_layer(float(ra), float(contrast), nz, n_acoustic=4, scheme="centred2")
    config = replace(config, dycore=DycoreConfig(
        (nz, ny, nx), config.dycore.spacing, lattice="squares" if ny == 1 else lattice, scalar_scheme="centred2",
        momentum_scheme="centred2", limiter=None, n_acoustic=4))
    flat = P.tree_map(lambda a: np.broadcast_to(np.mean(a, axis=(-2, -1), keepdims=True), (*a.shape[:-2], ny, nx)) + 0,
                      (state.air._replace(wind=()), state.slab))
    u = np.linspace(wind, -wind, nz)[:, None, None] + 0 * flat[0].mass
    # On hexagons the directions lie 60 degrees apart, and the third is the second less the first.
    winds = {"slice": (u,), "squares": (u, 0 * u), "hexagons": (u, .5 * u, -.5 * u)}[lattice]
    winds = (*winds, 0 * u) if len(winds) < len(config.dycore.geometry.shifts) else winds
    air = flat[0]._replace(wind=winds)
    state = state._replace(air=air, slab=flat[1])
    mass, depth = air.mass[:, :1, :1], (air.z[:-1] - air.z[1:])[:, :1, :1]
    units = (*(1. for _ in winds), mass / 347., 700. * mass / 347., depth / 347., 1.)
    size, h = len(units) * nz, 1e-4

    def moved(n, amount, dt):
        v = np.zeros((size, ny, nx))
        v[n, 0, 0] = amount
        *du, m, entropy, z, w = (a * b for a, b in zip(np.split(v, len(units)), units))
        s = air._replace(wind=tuple(a + b for a, b in zip(winds, du)), mass=air.mass + m, entropy=air.entropy + entropy,
                         w=air.w + w, z=air.z + np.concatenate([z, 0 * z[:1]]))
        s = P.box.step(state._replace(air=s), config, params, column, dt).air
        return np.concatenate([a / b for a, b in zip((*s.wind, s.mass, s.entropy, s.z[:-1], s.w), units)])

    limit, text = P.box.max_stable_dt(state, config, params, column, safety=1.), []
    for share in (.5, .54, .58, .6, .62, .64, .66, .68, .7, .75, .8):
        dt = share * limit
        out = np.array([(moved(n, h, dt) - moved(n, -h, dt)) / (2 * h) for n in range(size)])
        values = np.linalg.eigvals(np.fft.fft2(out, axes=(2, 3)).transpose(2, 3, 1, 0)[:, :nx // 2 + 1])
        fast = np.where(np.abs(np.angle(values)) > np.pi / 2, np.abs(values), 0.).max(axis=-1)
        ky, kx = np.unravel_index(fast.argmax(), fast.shape)
        text.append(f"{share:g}: {np.log(fast.max()):+.4f} ({kx}, {ky if ky <= ny // 2 else ky - ny})")
    print(f"{lattice}, Ra {float(ra):g}, contrast {contrast}, {nz} levels, {nx} cells wide, wind +-{wind:g} m/s, limit "
          f"{limit:.3f} s: ln growth per step of fast waves (waves along x, y) by share: {', '.join(text)}", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
