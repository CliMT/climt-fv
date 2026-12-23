"""Rotating shallow-water core on an Arakawa C grid."""

from climt_fv.driver import RunResult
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
from climt_fv.shallow_water.model import max_stable_dt, run, step, tendency
from climt_fv.shallow_water.params import (
    SpongeSpec,
    SWGeometry,
    SWParams,
    SWPhys,
    SWState,
    WindSpec,
    geometry,
    rest_state,
    wind_profile,
)

__all__ = [
    "RunResult",
    "SWGeometry",
    "SWParams",
    "SWPhys",
    "SWState",
    "SpongeSpec",
    "WindSpec",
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
    "wind_profile",
]
