# climt-fv

climt-fv is a pure-Python finite-volume transport and time-stepping library for
climt and its GFS dynamical core. One implementation runs on NumPy or, optionally,
JAX (with 64-bit precision), so every operator can be jitted, vmapped and
differentiated. It provides edge-pair reconstructions, limiters, flux-form
semi-Lagrangian and method-of-lines fluxes, split-sweep transport on
latitude-longitude grids, and SSP-RK3 and Wicker–Skamarock RK3 integrators. See
the [design spec](docs/superpowers/specs/2026-12-12-climt-fv-design.md).

## Layout

Imports point down only: apps use models and core, models use core.

- **Core** (`import climt_fv`): reconstruction, limiters, fluxes, split-sweep transport, grids and time integrators,
  including RK3 with acoustic sub-steps.
- **Models** (imported by module): `climt_fv.driver`, the run loop; `climt_fv.cgrid`, C-grid operators for Cartesian
  grids, with walls or any coastline, and latitude-longitude grids; `climt_fv.angular_momentum`, advection on the sphere with exact angular momentum;
  `climt_fv.filters`, the polar Fourier filter; `climt_fv.planet`, the constants of a planet.
- **Apps**: `climt_fv.shallow_water`, rotating shallow water with any number of passive tracers, and `climt_fv.lcs`,
  built on it.
  `climt_fv.shallow_water.sphere` is shallow water on the whole sphere ([its page](docs/shallow_water_sphere.md)).
  `climt_fv.benard` is
  Boussinesq convection between two plates and, in its module `box`, compressible convection over a slab, whose vapour and
  rain may have weight. Both run dry or with rain, hydrostatic or not, with closed budgets of water and energy;
  [its page](docs/benard_hierarchy.md) reports what each face scheme dissipates and how to run the box, and
  [another](docs/cloudy_box.md) how to run it with clouds, for which you give the cloud physics. [A third](docs/pauluis_held.md)
  runs the box to radiative-convective equilibrium, the case of Pauluis and Held (2002). `climt_fv.dycore` (experimental)
  solves the compressible equations for moist air in a box without rotation, hydrostatic or not, with explicit steps or
  with acoustic sub-steps; [its page](docs/dycore_box.md) says how to use it. `climt_fv.dycore.sphere` is a hydrostatic
  dynamical core on the sphere ([its page](docs/dycore_sphere.md)). The non-hydrostatic sphere is
  [designed](docs/superpowers/specs/2026-12-23-compressible-dycore-design.md) but not written yet; the
  [equations](docs/dycore_equations.md) are derived and checked with sympy.

[AGENTS.md](AGENTS.md) has the rules for adding to each layer.

## Installation

From GitHub, pinned to a release tag (valid once the repository is public):

```bash
pip install "git+https://github.com/CliMT/climt-fv@v0.6.0"
```

Or from a clone (a PyPI release comes later):

```bash
pip install -e ".[jax]"   # or: pip install -e .   for NumPy only; the extra "numba" compiles the mixing of columns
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

### Wrong numbers from JAX on a CPU

With jaxlib 0.10.1 and 0.11.0 (probably 0.10.2 too, not tested) some time loops are compiled for the CPU (seen on arm64)
into programs that give wrong numbers, without an error. The simplest cure is to upgrade to jaxlib 0.12.2 or later: with
0.12.2 none was seen to be wrong. That does not show that the error is fixed in XLA.

If you stay on 0.10.1 to 0.11.0: none was seen to be wrong without XLA's "fusion emitters". The run loop,
`climt_fv.driver.run`, through which every model here runs, leaves them out by itself in a plain call and under
`jax.vmap` and `jax.jvp`. It cannot do so under `jax.grad`, `jax.value_and_grad`, `jax.checkpoint` or your own
`jax.jit`, nor for anything you call outside `run`. Set this before Python starts, and all of them are compiled without:

```bash
export XLA_FLAGS=--xla_cpu_use_fusion_emitters=false      # remove it when you upgrade: from 0.11.1 on it stops Python
```

Your own outermost `jax.jit` can take `compiler_options={"xla_cpu_use_fusion_emitters": False}` instead.

From jaxlib 0.11.1 on XLA does not have this option. There `run` compiles as JAX does by default, the variable stops
Python, and the `jax.jit` with the option raises. A loop that 0.10.1 and 0.11.0 get wrong is right with jaxlib 0.5.3,
0.9.2 and 0.12.2. Not tested: 0.10.2, and 0.11.1 to 0.12.1.

## LCS layer

`climt_fv.lcs` sets up the linear continuously stratified (LCS) model of
McCreary & Shetye's North Indian Ocean book: each vertical mode is a linear
1½-layer shallow-water run on a lat-lon `Domain`, with open sides closed by
sponges (`BOOK_SPONGE` or `SMOOTH_SPONGE`). `run_modes` steps several modes to
common frame times, and `climt_fv.lcs.waves` builds the free-wave initial
states (Kelvin waves, Rossby and Yanai packets). An equatorial Kelvin wave of
the first baroclinic mode:

```python
from climt_fv.lcs import MODE1, Domain, equatorial_kelvin, run_mode

dom = Domain(0.0, 80.0, -20.0, 20.0, 0.25, "equatorial")      # 0–80°E, 20°S–20°N, 0.25°
res = run_mode(dom, MODE1, equatorial_kelvin(dom, MODE1, 20.0, 20.0),
               frame_interval=86400.0, n_frames=20, backend="numpy")
print(res.frames[0]["d"].shape)      # (20, 160, 320): daily sea level (m)
```

The shallow-water core also gained general wind stress (`WindSpec`), damping
of h, a free Coriolis reference latitude and sponges.

## Status

Milestone 1 ([plan](docs/superpowers/plans/2026-12-12-climt-fv-milestone-1.md)).
On the sphere, with Δt ∝ Δx, transport converges at second order or better in flow
that stays away from the poles (2.3 from L = 64 to 128 in solid-body rotation
along the equator and in deformational flow). Over the poles the order is only about
1.5 (1.2 for a path 0.05 rad off the pole), because of the error made in the polar
cap; this is open (`tests/test_sphere_transport.py`).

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

The LCS layer (version 0.2.0) passes these gates:

- Damping: h damping γ_h and u damping r decay as the RK3 amplification factor
  predicts (`tests/test_sw_damping.py`).
- Ekman drift and inertial oscillation under uniform stress, to RK3's amplitude
  loss (`tests/test_sw_wind.py`).
- Sponge reflection (at 0.25°): the smooth sponge reflects 1.2% of the 45-day
  Rossby packet at an open west side and 3.0% of the equatorial Kelvin wave at an
  open east side; the book sponge reflects 8.4% and 0.01%, above the 5% target
  for the 45-day Rossby packet only (`regime_warnings` says so)
  (`tests/test_lcs_wave_gates.py`).
- Kelvin waves: coastal and equatorial speed and offshore e-folding scale, within
  0.6% at 0.25° (`tests/test_lcs_wave_gates.py`).
- Group velocity: j = 1 Rossby (−2.8%, the packet's own spread of wavenumbers;
  −0.07% for a broad envelope) and Yanai (+0.3%) packets at 0.25°
  (`tests/test_lcs_wave_gates.py`).

- Transport against CAM-FV's published numbers, 2-D, 3-D and chemistry
  ([validation](validation/README.md)).

Not yet validated: Rossby adjustment, enstrophy conservation and the Fofonoff gyre (planned).
