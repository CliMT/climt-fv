"""Whole runs. PYTHONPATH=$PWD python .../runs.py PART, from the root of the repository. The parts:

    check                   plates.step with "held" is box.step to round-off, and rows side by side are single runs
    repeat old|new          the case of issue 113 with the old or the new sub-step
    when stages|before      the same with the new sub-step, by when the sources act
    apart                   viscosity and conduction apart, held; and a hundredth of both
    other NAME held|stages  another box of modes.OTHERS
    accuracy                the state after 300 s against short explicit steps
    cost                    processor time of a step, and per second of the run
"""

import sys
import time

import numpy as np

import plates as P

SECONDS = 1200.


def table(label, case, shares, when, order="new", seconds=SECONDS, viscous=1., conductive=1.):
    """One run for each of ``shares`` of the dycore's limit for sub-steps."""
    limit = P.limits(case)["sound"]
    dts = [share * limit for share in shares]
    for share, dt, (failed, w) in zip(shares, dts, P.survive(case, dts, seconds, when, order, viscous, conductive)):
        print(f"{label}, {when}, {share:.2f} of the limit, dt {dt:.4f} s: "
              + (f"fails at {failed:.0f} s" if failed else f"runs {seconds:.0f} s, largest |w| {w:.3f} m/s"),
              flush=True)


def _apart(a, b):
    pairs = zip((*a.wind, a.mass, a.entropy, a.z, a.w), (*b.wind, b.mass, b.entropy, b.z, b.w))
    return max(np.abs(x - y).max() / max(np.abs(x).max(), 1e-3) for x, y in pairs)


def check():
    for n in (None, 4):
        config, params, column, state = P.thin_layer(n_acoustic=n)
        whole, mine = state, state.air
        for _ in range(5):
            whole = P.box.step(whole, config, params, column, .1)
            mine = P.step(mine, state.slab, config, params, column, .1, "held")
        print(f"n_acoustic {n}: 5 steps, held against box.step", _apart(whole.air, mine))
    dts = np.array([.05, .1])[None, :, None]
    two = P.tree_map(lambda a: np.repeat(a, 2, axis=1), state.air)
    both = P.step(two, state.slab, config, params, column, dts, "stages")
    one = P.step(state.air, state.slab, config, params, column, .1, "stages")
    print("a row against a single run", _apart(one, P.tree_map(lambda a: a[:, 1:], both)))


def repeat(order):
    case = P.thin_layer()
    print("limits (s):", {k: round(v, 4) for k, v in P.limits(case).items()})
    table(f"{order} sub-step", case, (.3, .4, .5, .6, .7, .8), "held", order)


def when(how):
    table("new sub-step", P.thin_layer(), (.5, .6, .8, 1.), how, seconds=600.)


def apart():
    for label, viscous, conductive in (("viscosity alone", 1., 1e-9), ("conduction alone", 1e-9, 1.),
                                       ("a hundredth", .01, .01)):
        table(label, P.thin_layer(), (.4, .5, .6, .8), "held", seconds=600.,
              viscous=viscous, conductive=conductive)


def other(name, how):
    from modes import OTHERS
    table(name, P.thin_layer(**OTHERS[name]), (.4, .6, .8), how, seconds=600.)


def accuracy(seconds=300.):
    """Largest errors of w and T-like entropy per mass, over the largest w and the largest departure from the mean."""
    config, params, column, state = case = P.thin_layer()
    explicit = P.thin_layer(n_acoustic=None)
    limit, short = P.limits(case)["sound"], P.limits(explicit)["sound"]

    def end(case, dt, how):
        n = int(np.ceil(seconds / dt))
        air = state.air
        for _ in range(n):
            air = P.step(air, state.slab, *case[:3], seconds / n, how)
        return air.w, air.entropy / air.mass

    w, s = end(explicit, .2 * short, "stages")
    size = np.abs(s - s.mean(axis=2, keepdims=True)).max()
    for label, box, dt, how in (("explicit", explicit, .8 * short, "held"),
                                ("explicit", explicit, .8 * short, "stages"),
                                ("sub-steps", case, .3 * limit, "held"), ("sub-steps", case, .3 * limit, "stages"),
                                ("sub-steps", case, .8 * limit, "stages"), ("sub-steps", case, .8 * limit, "before")):
        a, b = end(box, dt, how)
        print(f"{label}, dt {dt:.4f} s, {how}: w {np.abs(a - w).max() / np.abs(w).max():.2e}, "
              f"entropy {np.abs(b - s).max() / size:.2e}", flush=True)


def cost(rounds=60):
    kinds = {}
    for label, n, how, share in (("explicit, held", None, "held", .8), ("sub-steps, held", 4, "held", .3),
                                 ("sub-steps, stages", 4, "stages", .8), ("sub-steps, before", 4, "before", .8)):
        case = P.thin_layer(n_acoustic=n)
        kinds[label] = (case, share * P.limits(case)["sound"], how)
    spent = {label: [] for label in kinds}
    for _ in range(rounds):
        for label, ((config, params, column, state), dt, how) in kinds.items():
            began = time.process_time()
            P.step(state.air, state.slab, config, params, column, dt, how)
            spent[label].append(time.process_time() - began)
    for label, (_, dt, _) in kinds.items():
        t = np.median(spent[label])
        print(f"{label}: {1e3 * t:.1f} ms a step (fastest {1e3 * min(spent[label]):.1f}), dt {dt:.3f} s, "
              f"{1e3 * t / dt:.0f} ms per second of the run")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
