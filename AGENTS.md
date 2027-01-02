# AGENTS.md

Rules for anyone, person or agent, who adds to climt-fv. The design behind them is §6 of
`docs/superpowers/specs/2026-12-23-compressible-dycore-design.md`. Of the apps only `lcs` has the
`estimate` named here; the rule says where the code of the others goes when it is written. The climt adapter follows
[climt's AGENTS.md](https://github.com/CliMT/climt/blob/develop/AGENTS.md).

## Layers and imports

```
apps:     shallow_water   lcs (on shallow_water's public API)   benard   dycore
models:   driver (the run loop)   cgrid (metric-aware C-grid operators)   momentum (carried with a layer, Cartesian)   elliptic (solve with coasts, Cartesian)   angular_momentum (the sphere)   filters (polar)   planet
core:     _xp   _compiled   _air_column_numba   _layers_numba   reconstruct   limiters   flux   transport   _transport_options   integrate   grids   stencil   positivity   latlon_transport   tridiagonal   diffusion   air_column   layers   settling   tracers
```

- Imports point down only: core never imports a models module or an app; a models module never imports an app.
- An app builds on another app only through its public `__init__`.
- `climt_fv/__init__.py` imports core only, and `import climt_fv` loads NumPy only. Models and apps are imported by
  module. The wheel stays pure Python. climt-fv never imports climt or sympl.
- "Models" holds code that two or more apps need and that is not transport numerics.

## One of each

| Thing | The one place |
|---|---|
| Run loop (stop points, chunked masked scan, guards, snapshots) | `climt_fv.driver` |
| C-grid operators, taking metric arrays from the grid, with walls, poles and coasts | `climt_fv.cgrid` |
| Velocities carried by the volume fluxes of a layer that may run dry, Cartesian | `climt_fv.momentum` |
| Advection of mass and momentum on the sphere with exact angular momentum | `climt_fv.angular_momentum` |
| How a field is carried: scheme, limiter, whether it stays at or above 0 | `climt_fv.transport.Transport` |
| Faces of a scalar across the poles, and the bound on what leaves a cell there | `climt_fv.latlon_transport` |
| Polar filter | `climt_fv.filters` |
| Tridiagonal solve | `climt_fv.tridiagonal` |
| Elliptic solve over the whole domain (free surface, rigid lid), with coasts | `climt_fv.elliptic` |
| Implicit mixing of a column, with the fluxes that did it | `climt_fv.diffusion` |
| Mixing of a column of air: its geometry, heat variable, surface exchange and friction heat | `climt_fv.air_column` |
| Tracers in stacked layers of fixed mass (an ocean's), and horizontal diffusion, both with coasts as closed faces | `climt_fv.layers` |
| Implicit fall of rain through a column, with what it gains and loses on the way as an argument | `climt_fv.settling` |
| Finding the numba kernels, and what they accept | `climt_fv._compiled` |
| Passive tracers: the stacked array, its checks, one function over all of them | `climt_fv.tracers` |
| What a model with tracers promises, as tests | `tests/tracer_promises.py` |
| Planet constants, passed in, never imported as literals | `climt_fv.planet` |
| The hydrostatic column on the sphere: exchange between layers, heat that closes the energy | `climt_fv.dycore.sphere` |
| The dycore's energy; its pressure force, balance and budgets are taken from it | `climt_fv.dycore.energy` |
| The rule from what a process brings to heat | `climt_fv.dycore.sources.heat_left`, for the box (`source_rates`) and the sphere |
| What evaporation, rain and physics bring | `climt_fv.dycore.sources` for the box, `climt_fv.dycore.sphere_sources` for the sphere; a column of rain for both is `sources.rain_column` |
| Cloud and rain physics, tunable or for one condensible | not here: an argument that returns amounts and speeds (`climt_fv.benard.physics.Cloud`); climt is to provide it |
| What condensing does to temperature and entropy, whatever the amount | `climt_fv.dycore.sources.condensed` |
| Each test case (initial state, parameters, reference values) | the app's `cases` module |
| Equation set | one tendency and one fast step (`climt_fv.dycore.acoustic`), with switches |

## Compiled kernels

- An operator is defined by its array code, one source for NumPy and JAX. It may also have a numba kernel, here and not
  in climt, for the same arithmetic on NumPy arrays. Callers cannot tell which ran, and everything works without numba.
- `import climt_fv` does not load numba; the first call that can use it does.
- A test runs every kernel against the array code, on 1 column and on more than the threads start from.
- All the work on a block of columns is in one plain `@njit` function that a serial and a parallel driver call, under
  different names. Never assign to a slice inside `prange` (`climt_fv/_air_column_numba.py` says why).

## Configuration, parameters and state

| Kind | Type | jit |
|---|---|---|
| Configuration (shapes, switches, scheme choices) | frozen hashable dataclass | static |
| Physical constants | NamedTuple of float64 scalars | traced |
| Differentiable algorithmic parameters | NamedTuple of float64 scalars | traced |
| State | NamedTuple of arrays | traced |
| Forcing and physics | pytree of tendencies passed to `step` | traced |

- No physical-constant literals in kernels, and no Earth default inside a kernel.
- The configuration names the grid; it does not hold one. The planet's radius has one value.
- An algorithmic parameter is never a planet field or a module constant.

## What an app exposes

`Config`/`Params` and `State` types; `cases.<name>(...) -> (config, params, state)` (the dycore's: `(config, planet, column, state)`); `tendency`, `step`,
`max_stable_dt`; `run`, a thin call into the shared run loop; budget and error diagnostics; `estimate` of cost and
memory. Errors say what failed, where, and what to change.

## Tests

| Tier | Checks | Marker |
|---|---|---|
| Unit | one operator against an analytic or sympy result | none |
| Parity | NumPy and JAX agree (rtol 1e-12) | `jax` |
| Reduction | a switch reduces to a known model; a refactor matches its golden fixture | none |
| Conservation | mass to round-off; energy, momentum and sinks within stated bounds | none, or `slow` |
| Convergence | error falls at the designed order | `slow` |
| Gate | a published benchmark, with the source of its bar | `slow`, `gate` |
| Negative control | an inconsistent model fails the test the consistent one passes | `slow` |

- Anything that changes mass or energy has a conservation test, and a docstring that says what does not conserve.
- New behaviour is opt-in and has a reduction test.

## Refactors

A refactor does not move results. Before the first edit, save the outputs of the base commit for a fixed input as
`.npz` golden fixtures under `tests/golden/` (float64, unbalanced state), and check them to 1e-12 of each
field's maximum (1e-10 when kernels are reordered). Never regenerate a fixture to make a refactor pass. Keep no
test-only twin of the old code.

## Checkouts, studies and climt

The rules across the repositories are in [climt-research's AGENTS.md](https://github.com/CliMT/climt-research/blob/main/AGENTS.md) (private). The ones that matter here:

- A checkout lives as long as its pull request, in `.worktrees/` inside this repository. Whoever merges removes the checkout and the branch in the same step. The main folder stays on `main`.
- `git worktree remove` deletes ignored files such as `debug_data/` without a word. Look at `git status --porcelain --ignored` first, and never use `--force`.
- New studies, with their runs and findings, go to climt-research. The test and the number that guards the result stay here.
- What climt takes from here goes to climt's branch `post-v1`, not to its `develop`, until Joy merges the two (climt v1 was released on 30 December 2026).

## Working rules

- Experiment scripts go in `scripts/experiments/`, their figures in `debug_data/`.
- Vertical profiles are plotted on a log-pressure axis.
- Issues, pull requests and commit messages name phases and tasks in words, not by number or code.
- Never push to `main` directly; work goes through a pull request.
- Every added, renamed or removed public name goes in `HISTORY.rst`.

The test suite runs on CI, in one process (no `pytest -n`). CI runs the fast suite on every push to a
pull request, and the slow tests nightly or on request. On the shared laptop run only the test files that
belong to the change, also in one process: each parallel worker grows to 4 to 5 GB.

```bash
PYTHONPATH=$PWD conda run -n climt-dev python -m pytest -q tests/test_<module>.py     # local: the files of the change
gh workflow run tests.yml --ref <branch>                                              # CI: everything, slow tests too
conda run -n climt-dev python -m flake8 climt_fv validation tests examples scripts    # lint
```
