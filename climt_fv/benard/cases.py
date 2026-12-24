"""Initial states of the Boussinesq box, and the values to compare its runs with.

Every case returns (configuration, parameters, state): NumPy arrays, at rest, with b on the straight line between the
plates plus a disturbance that vanishes on them. In moist air q is on its own line, or at saturation where that is less.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv.benard.boussinesq import BoussinesqLedger, BoussinesqParams, BoussinesqState, saturation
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
    "moist_critical_ra": Reference(
        1.56e4, "critical Rayleigh number of saturated air at rest at Pr 1, wavenumber 2.68, alpha 3, beta 1.1, gamma "
                "0.19, tau 1e-3, lower plate no-slip, upper free-slip; Oishi and Brown (2025, J. Fluid Mech. 1007, "
                "A60), section 4.1"),
}


def _at_rest(config, params, disturbance):
    """The lines between the plates plus ``disturbance`` sin(pi z) in b, and q at most at saturation for the line of b.
    """
    nz, ny, nx = config.shape
    z = ((np.arange(nz) + 0.5) / nz)[:, None, None]
    u, v, still = np.zeros((3,) + config.shape)
    b = params.b_lower + (params.b_upper - params.b_lower) * z + still
    q = params.q_lower + (params.q_upper - params.q_lower) * z + still
    if config.moist:
        q = np.minimum(q, saturation(b, config, params))
    ledger = BoussinesqLedger(*np.zeros(len(BoussinesqLedger._fields)))
    return BoussinesqState(u, v, np.zeros((nz + 1, ny, nx)), b + disturbance * np.sin(np.pi * z), q, ledger)


def _one_wave(nx):
    return np.cos(2 * np.pi * (np.arange(nx) + 0.5) / nx)


def rolls(ra, pr=1.0, wavenumber=2 * np.pi, levels=32, hydrostatic=False, scheme="centred2"):
    """Two-dimensional rolls in the x-z plane between no-slip plates: a box as long as one wave, in cells as close to
    square as their number allows, started from that wave in b with amplitude 0.1. ``scheme`` is that of all fields."""
    length = 2 * np.pi / wavenumber
    nx = round(levels * length)
    config = BoussinesqConfig((levels, 1, nx), size=(length, 1.0), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    params = BoussinesqParams(ra=ra, pr=pr)
    return config, params, _at_rest(config, params, 0.1 * _one_wave(nx))


def box(ra, pr=1.0, cells=24, aspect=2, hydrostatic=False, scheme="upwind3", seed=0):
    """Three-dimensional convection between no-slip plates, ``aspect`` times as long and wide as deep: ``cells`` levels
    and ``aspect`` × ``cells`` columns each way, rounded, started from normal noise of standard deviation 0.05 in b,
    drawn with ``seed``. ``scheme`` is that of all fields."""
    columns = round(aspect * cells)
    shape = (cells, columns, columns)
    config = BoussinesqConfig(shape, size=(aspect, aspect), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    params = BoussinesqParams(ra=ra, pr=pr)
    return config, params, _at_rest(config, params, 0.05 * np.random.default_rng(seed).standard_normal(shape))


def rainy(ra, gamma, beta=1.2, alpha=3.0, tau=0.05, levels=24, aspect=4, slip=(False, False), lower="plate",
          scheme="upwind3", wavenumber=None, hydrostatic=False, seed=0):
    """Two-dimensional moist convection in the x-z plane, the Rainy-Benard model of Vallis, Parker and Tobias (2019), at
    Pr = 1: saturated plates with b = 0 and q = 1 below, b = ``beta`` - 1 and q = exp(-``alpha``) above.

    The box is ``aspect`` times as long as deep, in cells as close to square as their number allows, and starts from
    normal noise of standard deviation 0.3 in b, drawn with ``seed``. With ``wavenumber`` it is as long as one wave
    instead, and starts from that wave with amplitude 0.1; ``aspect`` and ``seed`` are not used. ``lower="bulk"`` sets
    the transfer velocity ``exchange`` to 0.02. ``scheme`` is that of all fields.

    From plate to plate b + gamma q falls only for gamma > (beta - 1)/(1 - exp(-alpha)), 0.21 at the defaults. With
    gamma = 0.19, the value printed in that paper, the motion dies out at Ra 2e6 and beta 1.2."""
    length = aspect if wavenumber is None else 2 * np.pi / wavenumber
    shape = (levels, 1, round(levels * length))
    config = BoussinesqConfig(shape, size=(length, 1.0), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme, moist=True, lower=lower, slip=slip)
    params = BoussinesqParams(ra=ra, b_lower=0.0, b_upper=beta - 1, q_lower=1.0, q_upper=np.exp(-alpha), gamma=gamma,
                              alpha=alpha, beta=beta, tau=tau, exchange=0.02 if lower == "bulk" else 0.0)
    if wavenumber is None:
        disturbance = 0.3 * np.random.default_rng(seed).standard_normal(shape)
    else:
        disturbance = 0.1 * _one_wave(shape[-1])
    return config, params, _at_rest(config, params, disturbance)
