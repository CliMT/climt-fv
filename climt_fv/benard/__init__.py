"""Rayleigh-Bénard convection in a doubly periodic box: a Boussinesq model and a compressible one.

The Boussinesq model is between plates, on a C grid: arrays end in (z, y, x), level 0 at the bottom, and the depth
between the plates is 1. u and v sit on the western and southern faces, shape (nz, ny, nx); w sits on the nz + 1
levels between cells, both plates included, and is 0 on them.

The compressible box of ``box``, with ``BoxParams``, is on the dycore, with level 0 at the top; ``entropy`` has its
entropy budget. How its rain falls and evaporates is an argument, a ``Cloud``; ``earth_rain`` has that of Earth.
"""

from climt_fv.benard import box, cases, earth_rain, entropy
from climt_fv.benard.boussinesq import (
    BoussinesqLedger,
    BoussinesqParams,
    BoussinesqState,
    budget,
    kinetic_energy,
    max_stable_dt,
    potential_energy,
    run,
    saturation,
    step,
    tendency,
)
from climt_fv.benard.config import BoussinesqConfig
from climt_fv.benard.physics import BoxParams, Cloud
from climt_fv.benard.pressure import divergence, project

__all__ = [
    "BoussinesqConfig",
    "BoussinesqLedger",
    "BoussinesqParams",
    "BoussinesqState",
    "BoxParams",
    "Cloud",
    "box",
    "budget",
    "cases",
    "divergence",
    "earth_rain",
    "entropy",
    "kinetic_energy",
    "max_stable_dt",
    "potential_energy",
    "project",
    "run",
    "saturation",
    "step",
    "tendency",
]
