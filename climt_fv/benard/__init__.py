"""Boussinesq convection between plates in a doubly periodic box, on a C grid.

Arrays end in (z, y, x), level 0 at the bottom, and the depth between the plates is 1. u and v sit on the western and
southern faces, shape (nz, ny, nx); w sits on the nz + 1 levels between cells, both plates included, and is 0 on them.
"""

from climt_fv.benard import cases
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
from climt_fv.benard.pressure import divergence, project

__all__ = [
    "BoussinesqConfig",
    "BoussinesqLedger",
    "BoussinesqParams",
    "BoussinesqState",
    "budget",
    "cases",
    "divergence",
    "kinetic_energy",
    "max_stable_dt",
    "potential_energy",
    "project",
    "run",
    "saturation",
    "step",
    "tendency",
]
