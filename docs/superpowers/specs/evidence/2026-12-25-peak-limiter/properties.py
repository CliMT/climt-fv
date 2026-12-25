"""Properties of the limiters tried on random and smooth rows, without a flow. python properties.py"""
import numpy as np
from limiters_tried import TRIED, use

import climt_fv.transport as transport
from climt_fv.limiters import parabola_minimum
from climt_fv.reconstruct import HALO, edge_pairs

rng = np.random.default_rng(1)
rows = {"noise": rng.random((4000, 64)), "steps": np.repeat(rng.random((4000, 16)), 4, axis=-1)}
rows["steps, some 0"] = rows["steps"] * (np.repeat(rng.random((4000, 16)), 4, axis=-1) > 0.5)


def edges(q, name):
    use(name)
    p = np.concatenate([q[..., -HALO:], q, q[..., :HALO]], axis=-1)
    return transport.apply_limiter(p, *edge_pairs(p, "centred4"), "monotone")


def sweep(q, name, c):
    """One step of a uniform wind, Courant number c in [0, 1]."""
    L, R = edges(q, name)
    q6 = 6 * (q - 0.5 * (L + R))
    f = c * (R - 0.5 * c * (R - L - q6 * (1 - 2 * c / 3)))
    return q - f + np.roll(f, 1, axis=-1)


if __name__ == "__main__":
    for name in ["none", "monotone", *TRIED]:
        print(name)
        for label, q in rows.items():
            L, R = edges(q, name)
            L2, R2 = edges(3 - 2 * q, name)
            linear = max(np.abs(L2 - (3 - 2 * L)).max(), np.abs(R2 - (3 - 2 * R)).max())
            out = [sweep(q, name, c) for c in (0.1, 0.5, 0.9)]
            near = np.minimum(q, np.roll(q, 1, axis=-1)), np.maximum(q, np.roll(q, 1, axis=-1))
            under = max((near[0] - x).max() for x in out)
            over = max((x - near[1]).max() for x in out)
            print(f"  {label:14s} edges of 3 - 2q less 3 - 2(edges of q) {linear:.1e}; one step leaves the range of "
                  f"the two upwind cells by {under:.3f} below, {over:.3f} above; "
                  f"lowest parabola {parabola_minimum(q, L, R).min():.3f}")
        # accuracy at a smooth peak: error of sin after one turn
        errors = []
        for n in (32, 64, 128):
            x = np.arange(n + 1) / n * 2 * np.pi
            q0 = -np.diff(np.cos(x)) / np.diff(x)
            q = q0
            for _ in range(2 * n):
                q = sweep(q, name, 0.5)
            errors.append(np.abs(q - q0).max())
        print("  sine, one turn at Courant number 0.5: largest error", *(f"{e:.2e}" for e in errors),
              "order %.2f %.2f" % tuple(np.log2(np.divide(errors[:-1], errors[1:]))))
