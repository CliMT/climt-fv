"""Shared pytest configuration for climt-fv.

JAX tests run on the CPU backend: experimental accelerator plugins (e.g.
jax-metal on Apple silicon) do not support float64, which climt-fv requires.
Set before any test module imports jax; an explicit JAX_PLATFORMS wins.
"""

import os

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def pytest_addoption(parser):
    group = parser.getgroup("comparison with CAM-FV")
    group.addoption("--ours-limiter", metavar="NAME", help="limiter of our runs, or none (default: monotone)")
    group.addoption("--ours-scheme", metavar="NAME", help="reconstruction of our runs (default: centred4)")


def pytest_configure(config):
    chosen = {"scheme": config.getoption("--ours-scheme"), "limiter": config.getoption("--ours-limiter")}
    if any(chosen.values()):
        from validation.run import choose
        try:
            choose(**chosen)
        except ValueError as error:
            raise pytest.UsageError(str(error))
