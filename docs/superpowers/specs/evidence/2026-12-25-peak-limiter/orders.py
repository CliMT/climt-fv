"""Does a higher order sharpen a front? One dimension, 120 cells, once and three times around. python orders.py

"swept" is the sweep of the CAM-FV comparison: a parabola in each cell through the edges of a scheme. "lines" is the
method of lines of the box dycore: the edge itself, with SSP-RK3. The same three starts for all: a front of height 1
(steepest step between neighbours; lowest value), a filament 8 cells wide (its peak, 1 is exact) and a sine of 8 cells
(what is left of its amplitude)."""
import sys

import numpy as np
from limiters_tried import use

import climt_fv.transport as transport
from climt_fv.reconstruct import HALO, edge_pairs

x = np.arange(120)
front = np.where((x >= 40) & (x < 70), 1.0, 0.0)
filament = np.where(abs(x - 50) < 4, 0.5 + 0.5 * np.cos(np.pi * (x - 50) / 4), 0)
wave = np.sin(2 * np.pi * x / 8)
START = np.stack([front, filament, wave])


def edges(q, scheme):
    p = np.concatenate([q[..., -HALO:], q, q[..., :HALO]], axis=-1)
    return transport.apply_limiter(p, *edge_pairs(p, scheme), "monotone")


def swept(q, scheme, c):
    L, R = edges(q, scheme)
    q6 = 6 * (q - 0.5 * (L + R))
    f = c * (R - 0.5 * c * (R - L - q6 * (1 - 2 * c / 3)))
    return q - f + np.roll(f, 1, axis=-1)


def lines(q, scheme, c):
    def step(s):
        f = c * edges(s, scheme)[1]
        return s - f + np.roll(f, 1, axis=-1)

    a = step(q)
    b = 0.75 * q + 0.25 * step(a)
    return q / 3 + 2 / 3 * step(b)


CASES = [(swept, s, c) for c in (0.2, 0.8) for s in ("centred4", "centred6", "upwind5", "weno5z")]
CASES += [(lines, s, 0.2) for s in ("upwind3", "upwind5", "weno5z")]
for limiter in sys.argv[1:] or ("none", "monotone", "colella_sekora"):
    use(limiter)
    for method, scheme, c in CASES:
        q, line = START, f"{limiter:15s}{method.__name__:6s} {scheme:9s} c {c}"
        for turns in (1, 2):  # 1 turn, then 2 more
            for _ in range(round(120 * turns / c)):
                q = method(q, scheme, c)
            line += (f" | after {2 * turns - 1}: steepest {np.abs(np.diff(q[0])).max():.2f} lowest {q[0].min():+.3f} "
                     f"filament {q[1].max():.2f} wave {np.abs(np.fft.rfft(q[2])[15]) / 60:.2f}")
        print(line)
