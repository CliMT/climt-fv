"""Does an edge value jump when the data change by a little? python jumps.py

Rows q(s) = a + s (b - a), s from 0 to 1, between random rows a and b. The largest change of an edge between
neighbouring s, over that of the data, stays the same as the steps in s shrink if the limiter is continuous, and
grows like 1/step at a jump."""
import numpy as np
from limiters_tried import TRIED
from properties import edges

rng = np.random.default_rng(2)
a, b = rng.random((2, 300, 16))
for name in ["none", "monotone", *TRIED]:
    ratios = []
    for n in (100, 1000, 10000):
        s = np.linspace(0, 1, n + 1)[:, None]
        worst = 0.0
        for x, y in zip(a, b):
            L, R = edges(x + s * (y - x), name)
            worst = max(worst, np.abs(np.diff(L, axis=0)).max() * n, np.abs(np.diff(R, axis=0)).max() * n)
        ratios.append(worst)
    print(f"{name:15s} largest |d edge / d s| with 100, 1000, 10000 steps:", *(f"{r:.3g}" for r in ratios))
