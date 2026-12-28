# Sources on the hydrostatic sphere, tried

Prototype behind `../../2026-12-28-sphere-sources-design.md`, for commit c74c912. No library code is changed. To run it, apply
`sources.patch` to a copy of the repository and call, from the top of that copy with `PYTHONPATH=.:<this folder>`:

- `rates.py`: random sources on random states over random ground. Do energy, angular momentum, mass and water change by what the
  sources bring? And does physics that gives dT/dt and dq/dt get its dT/dt? A second.
- `hour.py FILTER VAPOUR`: an hour with rain and evaporation at 16 rows, with `FILTER` winds or fluxes and `VAPOUR` the vapour's share
  of the mass (.01 or .9). How far is the energy from what the sources brought, less the same run without rain? 15 seconds.
- `more.py waters|drain|box|jax`: physics with two waters; sources that take all vapour of a cell; a column at rest against the box;
  JAX against NumPy and a gradient. A few seconds each.

`results/` holds what they printed. The patch computes the sources' heat at every stage, or once with `each_stage=False`.
