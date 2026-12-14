# climt-fv

climt-fv is a pure-Python finite-volume transport and time-stepping library for
climt and its GFS dynamical core. One implementation runs on NumPy or, optionally,
JAX (with 64-bit precision), so every operator can be jitted, vmapped and
differentiated. It provides edge-pair reconstructions, limiters, flux-form
semi-Lagrangian and method-of-lines fluxes, split-sweep transport on
latitude-longitude grids, and SSP-RK3 and Wicker–Skamarock RK3 integrators. See
the [design spec](docs/superpowers/specs/2026-12-12-climt-fv-design.md).

## Installation

From GitHub, pinned to a release tag (valid once the repository is public):

```bash
pip install "git+https://github.com/CliMT/climt-fv@v0.1.0"
```

Or from a clone (a PyPI release comes later):

```bash
pip install -e ".[jax]"   # or: pip install -e .   for NumPy only
```

## Usage

Advect a Gaussian hill eastward round a Gauss-Legendre grid for one day:

```python
import numpy as np
from climt_fv import LatLonGrid, split_sweeps

grid = LatLonGrid.from_sampling("gl", 32)
lat, lon = np.meshgrid(grid.lat, grid.lon, indexing="ij")
q = np.exp(-5 * ((lon - np.pi) ** 2 + lat**2))      # tracer mixing ratio
m = grid.cell_measure * np.ones_like(q)             # air mass (δp ≡ 1)
u0 = 2 * np.pi * grid.radius / (12 * 86400.0)       # one revolution in 12 days
u_x, v_y = grid.faces_from_centres(u0 * np.cos(lat), 0 * lat, order=4)
dt = 1800.0
cx, cy = grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)
for n in range(48):
    m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=bool(n % 2))
print(np.sum(m * q))                                # conserved to round-off
```

Complete examples, with `--L`, `--days` and `--plot` options:
`examples/solid_body_rotation.py` (Williamson et al. 1992, test 1) and
`examples/deformational_flow.py` (Nair–Lauritzen non-divergent flow, Lauritzen
et al. 2012).

## Status

Milestone 1 ([plan](docs/superpowers/plans/2026-12-12-climt-fv-milestone-1.md)).
On the sphere, with Δt ∝ Δx, convergence in non-uniform flow (e.g. solid-body
rotation over the poles) is only about first order, because the face-wind Courant
numbers are first order in time; a fix is pending.

## Validated

The rotating shallow-water core (version 0.1.0) passes these tests:

- Waves: inertia-gravity dispersion (discrete and converging to continuous), Kelvin
  wave speed and decay, Rossby channel frequency, geostrophic balance drift
  (`tests/test_sw_waves.py`).
- Gyres: Stommel convergence, Sverdrup interior and transport, Munk boundary layer
  (no-slip and free-slip convergence, overshoot, counter-current), streamfunction
  closure (`tests/test_sw_gyres.py`).
- Nonlinear equations: manufactured-solution convergence, mass conserved to
  round-off, energy conserved to time-stepping error (`tests/test_sw_nonlinear.py`).
- JAX: parity with NumPy for tendencies and runs, finite gradients through a run
  (`tests/test_sw_model_jax.py`).

Not yet validated: transport against CAM-FV (validation suite pending); Rossby
adjustment, enstrophy conservation and the Fofonoff gyre (planned).
