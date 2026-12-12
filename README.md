# climt-fv

climt-fv is a pure-Python finite-volume transport and time-stepping library for
climt and its GFS dynamical core. One implementation runs on NumPy or, optionally,
JAX (with 64-bit precision), so every operator can be jitted, vmapped and
differentiated. It provides edge-pair reconstructions, limiters, flux-form
semi-Lagrangian and method-of-lines fluxes, split-sweep transport on
latitude-longitude grids, and SSP Runge-Kutta integrators. See the
[design spec](docs/superpowers/specs/2026-12-12-climt-fv-design.md).
