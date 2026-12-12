"""Shared pytest configuration for climt-fv.

JAX tests run on the CPU backend: experimental accelerator plugins (e.g.
jax-metal on Apple silicon) do not support float64, which climt-fv requires.
Set before any test module imports jax; an explicit JAX_PLATFORMS wins.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
