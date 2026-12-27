"""climt-fv: finite-volume transport and time stepping (NumPy, optional JAX).

Importing this package loads NumPy only; it never imports jax, scipy or numba.
"""

__version__ = "0.3.0"

from climt_fv._xp import JaxPrecisionError
from climt_fv.diffusion import column_diffusion
from climt_fv.flux import check_courant, check_mass_flux, upwind_value
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.grids.latlon import LatLonGrid
from climt_fv.integrate import ssp_rk3, ws_rk3
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import HALO, edge_pairs
from climt_fv.transport import (face_value, ffsl_sweep, mol_step, mol_tendency, split_sweeps,
                                two_field_update, vertical_ffsl)

__all__ = ["edge_pairs", "HALO", "apply_limiter", "split_sweeps", "ffsl_sweep", "vertical_ffsl",
           "two_field_update", "check_courant", "check_mass_flux", "mol_step", "mol_tendency",
           "face_value", "upwind_value",
           "ssp_rk3", "ws_rk3", "column_diffusion", "JaxPrecisionError", "CartesianGrid", "LatLonGrid"]
