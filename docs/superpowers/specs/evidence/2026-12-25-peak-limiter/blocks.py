"""Overshoot, in one dimension, of a block and of a cosine bell carried once around 120 cells. python blocks.py"""
import numpy as np
from limiters_tried import TRIED
from properties import sweep

x = np.arange(120)
block = np.where((x >= 40) & (x < 60), 1.0, 0.1)
bell = 0.1 + 0.9 * np.where(abs(x - 50) < 12, 0.5 + 0.5 * np.cos(np.pi * (x - 50) / 12), 0)
for name in ["none", "monotone", *TRIED]:
    line = f"{name:15s}"
    for c in (0.05, 0.2, 0.8):
        a, b = block, bell
        for _ in range(round(120 / c)):
            a, b = sweep(a, name, c), sweep(b, name, c)
        line += (f" | c {c}: block {(0.1 - a.min()) / 0.9:6.1%} below {(a.max() - 1) / 0.9:6.1%} above, bell error "
                 f"{np.sqrt(np.mean((b - bell) ** 2)):.4f} lowest {b.min() - 0.1:+.4f}")
    print(line)
