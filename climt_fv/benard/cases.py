"""Initial states of the Boussinesq box, and the values to compare its runs with.

Every case returns (configuration, parameters, state): NumPy arrays, at rest, with b on the straight line between the
plates plus a disturbance that vanishes on them.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv.benard.boussinesq import BoussinesqLedger, BoussinesqParams, BoussinesqState
from climt_fv.benard.config import BoussinesqConfig


class Reference(NamedTuple):
    """A value from outside the model, or a dict of them keyed by Rayleigh number, and where it comes from."""

    value: Any
    source: str


_PROTOTYPES = "docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/"
_LINEAR = "linear theory, Chebyshev collocation in z (" + _PROTOTYPES + "onset.py)"
_SPECTRAL = "steady rolls by Newton's method on a spectral expansion (" + _PROTOTYPES + "steady.py)"

REFERENCES = {
    "growth_full": Reference(
        0.33756, "growth rate at Ra 1e4, Pr 1, wavenumber 2 pi, no-slip plates; " + _LINEAR),
    "growth_hydrostatic": Reference(
        1.18668, "the same in the hydrostatic model; " + _LINEAR),
    "nusselt_air": Reference(
        {5e3: 2.110260, 1e4: 2.652502, 5e4: 4.1577}, "Pr 0.71, wavenumber 3.117, no-slip plates; " + _SPECTRAL),
    "nusselt_full": Reference(
        2.265632, "Ra 1e4, Pr 1, wavenumber 2 pi, no-slip plates; " + _SPECTRAL),
    "nusselt_hydrostatic": Reference(
        1.612376, "Ra 2e3, Pr 1, wavenumber 2 pi, no-slip plates, hydrostatic model; " + _SPECTRAL),
    "critical_cube_full": Reference(
        3784.341, "critical Rayleigh number at wavenumber 2 pi, one wave across a cube, no-slip plates; " + _LINEAR),
    "critical_cube_hydrostatic": Reference(
        1236.496, "the same in the hydrostatic model; " + _LINEAR),
}


def _at_rest(config, params, disturbance):
    """The conducting state plus ``disturbance`` sin(pi z) in b."""
    nz, ny, nx = config.shape
    z = ((np.arange(nz) + 0.5) / nz)[:, None, None]
    b = params.b_lower + (params.b_upper - params.b_lower) * z + disturbance * np.sin(np.pi * z)
    u, v, q = np.zeros((3,) + config.shape)
    ledger = BoussinesqLedger(*np.zeros(len(BoussinesqLedger._fields)))
    return BoussinesqState(u, v, np.zeros((nz + 1, ny, nx)), b, q, ledger)


def rolls(ra, pr=1.0, wavenumber=2 * np.pi, levels=32, hydrostatic=False, scheme="centred2"):
    """Two-dimensional rolls in the x-z plane between no-slip plates: a box as long as one wave, in cells as close to
    square as their number allows, started from that wave in b with amplitude 0.1. ``scheme`` is that of all fields."""
    length = 2 * np.pi / wavenumber
    nx = round(levels * length)
    config = BoussinesqConfig((levels, 1, nx), size=(length, 1.0), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    params = BoussinesqParams(ra=ra, pr=pr)
    return config, params, _at_rest(config, params, 0.1 * np.cos(2 * np.pi * (np.arange(nx) + 0.5) / nx))


def box(ra, pr=1.0, cells=24, aspect=2, hydrostatic=False, scheme="upwind3", seed=0):
    """Three-dimensional convection between no-slip plates, ``aspect`` times as long and wide as deep: ``cells`` levels
    and ``aspect`` × ``cells`` columns each way, started from normal noise of standard deviation 0.05 in b, drawn with
    ``seed``. ``scheme`` is that of all fields."""
    shape = (cells, aspect * cells, aspect * cells)
    config = BoussinesqConfig(shape, size=(aspect, aspect), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    params = BoussinesqParams(ra=ra, pr=pr)
    return config, params, _at_rest(config, params, 0.05 * np.random.default_rng(seed).standard_normal(shape))
