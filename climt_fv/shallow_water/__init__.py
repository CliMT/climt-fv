"""Rotating shallow-water core on an Arakawa C grid."""

from climt_fv.shallow_water.diagnostics import (
    analytic_widths,
    boundary_current_width,
    energy,
    potential_enstrophy,
    resolution_warnings,
    sverdrup_transport,
    total_mass,
    transport_streamfunction,
)
from climt_fv.shallow_water.model import RunResult, max_stable_dt, run, step, tendency
from climt_fv.shallow_water.params import SWGeometry, SWParams, SWPhys, SWState, geometry, rest_state

__all__ = [
    "RunResult",
    "SWGeometry",
    "SWParams",
    "SWPhys",
    "SWState",
    "analytic_widths",
    "boundary_current_width",
    "energy",
    "geometry",
    "max_stable_dt",
    "potential_enstrophy",
    "resolution_warnings",
    "rest_state",
    "run",
    "step",
    "sverdrup_transport",
    "tendency",
    "total_mass",
    "transport_streamfunction",
]
