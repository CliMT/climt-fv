"""climt-fv: finite-volume transport and time stepping (NumPy, optional JAX).

Importing this package loads NumPy only, never jax, scipy or numba. The first call that numba
can speed up loads it, if it is installed.
"""

__version__ = "0.6.0"

from climt_fv._xp import JaxPrecisionError, is_jax_array, namespace, tree_map
from climt_fv.air_column import AirColumn, Mixed, Mixing, SurfaceEnd, air_column, air_response, mix_column
from climt_fv.diffusion import column_diffusion
from climt_fv.flux import check_courant, check_mass_flux, upwind_value
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.grids.latlon import LatLonGrid
from climt_fv.integrate import adams_bashforth, ssp_rk3, ws_rk3
from climt_fv.layers import LayeredTransport, horizontal_diffusion, layered_transport
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import HALO, edge_pairs, stable_jump
from climt_fv.settling import Settled, settle_column
from climt_fv.transport import (BOUNDED, SMOOTH, UNLIMITED, Transport, face_value, ffsl_sweep, mol_step,
                                mol_tendency, split_sweeps, two_field_update, vertical_ffsl)

__all__ = ["Transport", "BOUNDED", "SMOOTH", "UNLIMITED",
           "edge_pairs", "stable_jump", "HALO", "apply_limiter", "split_sweeps", "ffsl_sweep", "vertical_ffsl",
           "two_field_update", "check_courant", "check_mass_flux", "mol_step", "mol_tendency",
           "face_value", "upwind_value",
           "adams_bashforth", "ssp_rk3", "ws_rk3", "column_diffusion",
           "air_column", "mix_column", "air_response", "AirColumn", "Mixing", "SurfaceEnd", "Mixed",
           "layered_transport", "LayeredTransport", "horizontal_diffusion",
           "settle_column", "Settled",
           "namespace", "tree_map", "is_jax_array",
           "JaxPrecisionError", "CartesianGrid", "LatLonGrid"]
