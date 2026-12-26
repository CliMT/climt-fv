# Tracers, the shared part: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** what every model needs to carry any number of tracers, and the tests that hold each model to the same promises.

**Architecture:** a core module `climt_fv.tracers` for the stacked array and its options; constant end layers as an option of
the dycore's `level_value`; the promises as functions that take a model. No model carries tracers yet: that is the work of
the three parts that follow, each on its own branch.

**Tech stack:** Python, NumPy, optional JAX in float64, pytest.

**Spec:** `docs/superpowers/specs/2026-12-26-tracers-design.md`

## Global constraints

- Core never imports a model or an app; `import climt_fv` loads NumPy only. Tests that use JAX carry the marker `jax`.
- Nothing that exists changes its results: `level_value` without the new option gives the same bits.
- NumPy and JAX agree to rtol 1e-12. Every public name goes into `HISTORY.rst`.

## Review focus

- A NumPy tracer beside JAX fluxes (`each`): the result is a JAX array, also under `jax.grad` by the flux.
- "No tracers" as `()`, `np.zeros((0,))` and `jnp.zeros((0,))`: all accepted, and `prepared` gives `()` for each.
- One tracer handed over without its first axis: refused, with a message that shows the shape wanted.
- Integer or float32 NumPy tracers from the caller: float64 after `prepared`. (float32 JAX arrays are refused, as elsewhere.)
- A NaN in one of many tracers: `finite` says so; `prepared` does not take it for a negative value.

## Task 1: the stacked array and its options

**Files:** create `climt_fv/tracers.py`, `tests/test_tracers.py`, `tests/test_tracers_jax.py`; modify `tests/test_layers.py`
(the module is core), `tests/test_import_hygiene.py`.

**Produces:**
- `none(tracers) -> bool`: True for anything of length 0.
- `prepared(tracers, shape, *, positive=False)`: float64 array `(n, *shape)`, or `()`; ValueError for another shape and, if
  `positive`, for a value below 0. Under `jax.vmap`, where values are not known, the sign is not checked.
- `each(function, tracers, *more)`: `function(tracer, *one of each of more)`, which returns one array, for every tracer,
  stacked; `jax.vmap` for a JAX array, a loop for NumPy. Without tracers it returns `tracers` as given.
- `finite(tracers)`: whether every value is finite; True without tracers.
- `check_options(limiter, positive, limiters)`: ValueError that names `tracer_limiter` or `tracer_positive`.

- [ ] Tests for each line above and for the review focus; see them fail; write the module; see them pass; commit.

## Task 2: constant end layers

**Files:** modify `climt_fv/dycore/config.py`, `climt_fv/dycore/state.py`; tests in `tests/test_dycore_lattice.py`,
`tests/test_dycore_lattice_jax.py`, `tests/test_dycore_model.py`.

**Produces:**
- `level_value(..., constant_ends=False)`: with True, what leaves the top or the lowest layer has the mean of that layer.
- `tracer_levels(c, flux, scheme, limiter)`: `level_value` with constant ends exactly if `limiter == "monotone"`.
- `per_dry_air(state)`: tracers over (mass less all waters); `state.tracers` as given if there are none. Not exported yet:
  the box exports it with its field.

- [ ] Tests: the value at an end interface is the mean of the end layer when the flux leaves it and unchanged when the flux
  enters it; all others are unchanged; a field and its negative are treated alike; without the option the bits are those of
  before. See them fail, implement, see them pass, commit.

## Added while building: the gradient of the core's cut

`positivity.renormalise_outflow`, which part 3 uses, gave gradients that are not finite where a short cell loses less than
about 1e-154. Nothing leaves such a cell now below 1e-150; all other results keep their bits.

## Task 3: the promises

**Files:** create `tests/tracer_promises.py`, `tests/test_tracer_promises.py`, `tests/test_tracer_promises_jax.py`.

**Produces:** `Model(state, air, area, step)`, with `step(state, limiter, positive) -> state`, and one function per promise:
`uniform`, `conserved`, `air_unchanged`, `alone`, `never_negative`, `limited`, `numpy_is_jax`, `gradient`. Bars and numbers
of steps are those of the design.

- [ ] A toy model, a periodic row of cells with a wind and tracers moved by `mol_tendency` in RK3, keeps every promise.
- [ ] Negative controls: for each promise a broken toy model that fails it (a forgotten tracer, a wrong face mass, a tracer
  that pushes the air, a tracer that sees its neighbour, no cut, no limiter).
- [ ] `HISTORY.rst`, `AGENTS.md` ("one of each"); the fast suite and flake8; commit.
