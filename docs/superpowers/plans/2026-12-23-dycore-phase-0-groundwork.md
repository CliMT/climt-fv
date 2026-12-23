# Compressible dycore, phase 0: groundwork — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give climt-fv the engineering foundation (rules, CI, layer test, golden fixtures, one run loop, one set of
metric-aware C-grid operators) and the three numerics hooks the dycore inherits (WS-RK3 acoustic sub-steps, deep
metrics on the lat-lon grid, a polar filter), without moving any existing result.

**Architecture:** A new "models" layer between climt-fv's transport core and its apps: `climt_fv/driver.py` (the
run loop now inside `shallow_water.model`), `climt_fv/cgrid.py` (the C-grid operators now inside
`shallow_water.operators`, taking metrics from the grid) and `climt_fv/filters.py`. `shallow_water` and `lcs` are
rewired onto them and checked against golden outputs saved before the first refactor. `integrate.ws_rk3` gains an
optional `fast_step`; `LatLonGrid` gains interface areas for per-level radii.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, flake8, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md` (§6 and §10, phase 0). The library
design `docs/superpowers/specs/2026-12-12-climt-fv-design.md` §5.8 (the `fast_step` design) and §5.9 (grids)
travel with it.

## Global Constraints

- `import climt_fv` loads NumPy only: never jax, scipy or numba (`tests/test_import_hygiene.py`).
- The wheel stays pure Python (`py3-none-any`).
- One implementation over `xp` (`climt_fv._xp.namespace`); no in-place writes in kernels; JAX paths call
  `require_x64` and use float64 only.
- A refactor does not move results: after each refactor task the golden fixtures match to rtol 1e-12 (exact
  where the arithmetic is unchanged).
- flake8 with `max-line-length = 120`, `extend-ignore = E203`.
- Imports point down: core → nothing above; models → core; apps → core, models, and other apps' public
  `__init__` only (spec §6.2).
- No physical constant as a literal in a new kernel (spec §6.4).
- Run tests with `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest …` from the repo root. The fast suite
  (`-m "not slow"`) takes about 2.5 minutes and had 650 passing tests on `a3add6a` (once `tests/` is a package).
- Work on branch `design/compressible-dycore` (worktree `~/github/climt-fv-dycore`), or a branch cut from it.
  Commit per task; do not push without the maintainer's OK.

## Review Focus

- **Odd `nlon` in the polar filter.** GL and MW grids have nlon = 2L − 1 (odd); `rfft`/`irfft` must be called with
  `n=nlon` or the last column is lost. Test in Task 9.
- **Rows on the poles.** `mwss` has rows on both poles (cos φ = 0): the filter must zero every m > 0 there and keep
  the row mean; `cgrid` must give finite vorticity at pole corners. Tests in Tasks 6 and 9.
- **`jax.grad` through `run` after the driver extraction.** The guards are skipped under tracing today; the
  extraction must keep that. Test in Task 5.
- **`save_every` that does not divide `check_every`, and `nsteps = 0`.** Stop points and the empty snapshot stack
  must behave as before. Tests in Task 5.
- **An invalid sub-step count** (`n_substeps` odd or < 2) must raise `ValueError` naming the rule, not run a
  wrong scheme. Test in Task 7.

---

### Task 1: Repository hygiene and rules

**Files:**
- Create: `tests/__init__.py` (empty), `setup.cfg` (flake8 section only), `AGENTS.md`, `HISTORY.rst`
- Modify: the files flake8 reports (41 findings on `a3add6a`: E741, E731, E501, E127, E128, W391), and
  `docs/superpowers/specs/2026-12-12-climt-fv-design.md` §2 (the "No dynamical core" non-goal)

**Interfaces:**
- Produces: `tests` is a regular package (later tasks write `from tests.helpers import …` freely); a lint
  command for CI.

- [ ] **Step 1: Show the shadowing failure.** Run
  `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest -q -m "not slow" tests/test_ffsl_mass.py`.
  Expected: `ModuleNotFoundError: No module named 'tests.helpers'` (gfs_dynamical_core's `tests` package wins).
- [ ] **Step 2: Add `tests/__init__.py`** and rerun the fast suite. Expected: 650 passed, 26 deselected.
- [ ] **Step 3: Add `setup.cfg`** with `[flake8] max-line-length = 120`, `extend-ignore = E203`,
  `exclude = build,.git,*.egg-info`. Run `conda run -n climt-dev python -m flake8 climt_fv tests examples scripts`.
  Fix every finding (rename `l` to a word, lambdas to `def`, wrap long lines). Expected: no output.
- [ ] **Step 4: Write `AGENTS.md`** (about one page): the layers and import rule (spec §6.2), the "one of each"
  table (§6.3), the configuration/parameters/state split (§6.4), the app verbs (§6.5), the testing tiers (§6.6),
  the refactor rule (golden fixtures, rtol 1e-12), the test command above, and "never push to `main` directly;
  work goes through a pull request". Add the climt rules it adopts (spec §6.9): experiment scripts in
  `scripts/experiments/` and figures in `debug_data/` (git-ignored); vertical profiles on a log-pressure axis;
  phases and tasks named in words in issues and pull requests; no physical-constant literals in kernels; a
  conservation test for anything that changes mass or energy. Link climt's `AGENTS.md` as the rules for the
  climt adapter.
- [ ] **Step 5: Write `HISTORY.rst`** with a `## Unreleased` section (entries added by each later task) and the two
  past releases (0.1.0, 0.2.0) as one line each from their tags' messages.
- [ ] **Step 6: Amend the library design's non-goal** to: "No dynamical core in the transport core. Dynamical cores
  live in app subpackages (`shallow_water`, and `dycore` per `2026-12-23-compressible-dycore-design.md`) on top of
  it." Add one line under it pointing to the dycore design.
- [ ] **Step 7: Run the fast suite and flake8.** Expected: 650 passed; flake8 silent.
- [ ] **Step 8: Commit** `chore: tests package, flake8 config, AGENTS.md and HISTORY.rst`.

### Task 2: Continuous integration

**Files:**
- Create: `.github/workflows/tests.yml`

**Interfaces:**
- Consumes: the lint command and `tests/__init__.py` from Task 1.

- [ ] **Step 1: Write the workflow.** Triggers: `pull_request`, `push` to `main`, `schedule` (daily), and
  `workflow_dispatch`. Jobs, all on `ubuntu-latest`:
  - `lint`: Python 3.12, `pip install flake8`, the Task 1 flake8 command.
  - `test-numpy`: Python 3.10 and 3.12, `pip install -e ".[test]"` (no JAX), `pytest -q -m "not slow"`. The
    `*_jax.py` modules skip themselves through `pytest.importorskip("jax")`.
  - `test-jax`: Python 3.12, `pip install -e ".[test,jax]"`, `pytest -q -m "not slow"`.
  - `slow`: only on `schedule` and `workflow_dispatch`; Python 3.12 with JAX; `pytest -q -m slow`.
- [ ] **Step 2: Check it locally as far as possible.** Run the `test-numpy` job's commands in a fresh venv without
  JAX (`python -m venv /tmp/cfv && /tmp/cfv/bin/pip install -e ".[test]" && /tmp/cfv/bin/pytest -q -m "not slow"`,
  in the session scratch directory). Expected: passes, JAX modules reported as skipped. If any non-JAX module
  imports JAX unconditionally, mark it with `importorskip` and note it in the commit.
- [ ] **Step 3: Commit** `ci: lint, NumPy and JAX test jobs on pull requests; slow tests on schedule`.
  The workflow first runs when the branch is pushed and a pull request opened (maintainer's step).

### Task 3: Golden fixtures

Saved before any refactor, from the unchanged code.

**Files:**
- Create: `scripts/make_golden.py`, `tests/golden/shallow_water.npz`, `tests/golden/lcs.npz`,
  `tests/test_golden.py`

**Interfaces:**
- Produces: `tests/test_golden.py::test_sw_tendency_golden`, `::test_sw_run_golden`, `::test_lcs_golden`, run after
  Tasks 4–6 to show results did not move. The case table lives once, in `scripts/make_golden.py` as
  `SW_CASES: dict[str, SWParams]`, and the test imports it (`scripts` is loaded by path, as `test_examples` loads
  examples).

- [ ] **Step 1: Define `SW_CASES`** with `nx = ny = 24` and otherwise defaults, varied one field at a time:
  `linear_noslip` (defaults), `linear_freeslip` (`walls="free-slip"` or the free-slip value in `params._WALLS`),
  `channel` (`periodic_x=True`), `nonlinear_energy` (`nonlinear=True`), `nonlinear_enstrophy`
  (`nonlinear=True, pv_scheme` = the enstrophy value in `params._PV_SCHEMES`), `sponge_winds` (one `SpongeSpec` on
  the east side and one `WindSpec` with `time="sin"`, `wind="none"`). For each: a non-trivial state (rest state
  plus a smooth h bump of 1 m and the geostrophic u, v of the bump; any deterministic recipe, written once in the
  script).
- [ ] **Step 2: Save, per case:** the three tendency arrays and the two mass fluxes of `tendency(state, p, t=0.0)`;
  the final state and step flux of `run(state, p, dt=max_stable_dt(p), nsteps=50, save_every=25)` and its two
  snapshots. For LCS: `run_modes` on a small domain with `MODE1`, 2 frames, NumPy; save every array in the result.
  Store the commit hash in the `.npz` as `commit`.
- [ ] **Step 3: Write `tests/test_golden.py`** recomputing each quantity and asserting
  `np.testing.assert_allclose(new, old, rtol=1e-12, atol=0)` (use `atol` = 1e-12 × max |old| for fields that pass
  through zero). Run it. Expected: all pass (same code).
- [ ] **Step 4: Commit** `test: golden shallow-water and LCS outputs for the phase-0 refactors`.

### Task 4: Layer test and public imports in `lcs`

**Files:**
- Create: `tests/test_layers.py`
- Modify: `climt_fv/lcs/domain.py:20`, `climt_fv/lcs/waves.py:44`, `climt_fv/lcs/driver.py:27-28`

**Interfaces:**
- Produces: `LAYERS` in `tests/test_layers.py`, a dict from top-level module or subpackage name to layer:
  core = `_xp, reconstruct, limiters, flux, transport, integrate, grids, stencil, positivity`;
  models = `driver, cgrid, filters, planet, tridiagonal`; apps = `shallow_water, lcs, dycore`. Later tasks add
  their module to the table if it is not already there.

- [ ] **Step 1: Write the test.** Parse every `climt_fv/**/*.py` with `ast`, collect `import climt_fv.X…` and
  `from climt_fv.X… import`, including imports inside functions. Assert:
  - `test_core_imports_only_core`, `test_models_import_no_apps`;
  - `test_apps_import_other_apps_publicly`: an app may import `climt_fv.<other_app>` only as exactly that module
    path, never `climt_fv.<other_app>.<private>`;
  - `test_every_module_has_a_layer`: an unknown top-level name fails with a message saying to add it to `LAYERS`;
  - `test_package_init_imports_no_apps`: `climt_fv/__init__.py` imports core and models only.
- [ ] **Step 2: Run it.** Expected: FAIL on the four `lcs` imports from `climt_fv.shallow_water.params` and
  `.model`.
- [ ] **Step 3: Change those imports** to `from climt_fv.shallow_water import …` (every name is already exported).
- [ ] **Step 4: Run the layer, golden and LCS tests.** Expected: pass.
- [ ] **Step 5: Commit** `test: enforce the import layers; lcs uses shallow_water's public API`.

### Task 5: One run loop, `climt_fv.driver`

**Files:**
- Create: `climt_fv/driver.py`, `tests/test_driver.py`, `tests/test_driver_jax.py`
- Modify: `climt_fv/shallow_water/model.py:160-379` (the run section), `climt_fv/__init__.py` (export `driver`
  names), `HISTORY.rst`

**Interfaces:**
- Produces:
  - `RunResult(NamedTuple)`: `state, snapshots, flux, t`. Moved here; `shallow_water` re-exports it under the same
    name (its public API does not change).
  - `run(step, state, dt, nsteps, *, health, guard, traced=(), static=(), save_every=None, check_every=200,
    snapshot=None) -> RunResult`, where
    - `step(state, t, dt, traced, static) -> (state, flux)` is a module-level function (hashable, stable identity);
    - `traced` is a pytree of arrays/scalars passed traced under JAX; `static` is a hashable tuple passed as a
      static jit argument;
    - `health(xp, state) -> tuple` of scalars, computed inside the jitted chunk;
    - `guard(n, dt, *health_values) -> None` raises `FloatingPointError` on the host.
  - `stop_points(nsteps, save_every, check_every) -> list[int]` (the current `_stop_points`).
  - The JAX path: the current chunked, masked `lax.scan` (masking with `where`, one compiled chunk length, guards
    skipped when the health values are tracers). The initial flux carry comes from `jax.eval_shape` of one step,
    so callers no longer pass it.
- `shallow_water.run` keeps its signature, docstring, argument checks and error messages; its body becomes the
  checks plus one `driver.run` call with `static=(p, forcing)` and `traced=(wind_scale, phys)`.

- [ ] **Step 1: Write the driver tests** on a toy model defined in the test (exponential decay
  `y' = −k y`, `k` traced, a state of two arrays):
  - `test_numpy_matches_hand_loop`: equals a hand-written loop of the same step, bit for bit.
  - `test_stop_points_match_shallow_water`: `stop_points(10, 4, 3) == [3, 4, 6, 8, 9, 10]` and
    `stop_points(0, None, 200) == []`.
  - `test_nsteps_zero`: returns the input state, `flux is None`, `t == 0`, and an empty snapshot stack of leading
    length 0 when `save_every` is set.
  - `test_guard_names_step`: a `health` that turns false after step 7 with `check_every=5` raises
    `FloatingPointError` whose message starts `"step 10:"`.
  - In `test_driver_jax.py`: `test_jax_matches_numpy` (rtol 1e-13); `test_grad_through_run` (`jax.grad` of the
    final state's sum with respect to `k` matches the analytic derivative, rtol 1e-8, and no guard error is raised
    under tracing); `test_traced_change_does_not_recompile` (two runs with different `k` hit one compiled chunk:
    check the cache size of the jitted chunk function, or count traces with a Python side effect in `step`).
- [ ] **Step 2: Run them.** Expected: FAIL, `climt_fv.driver` does not exist.
- [ ] **Step 3: Implement `climt_fv/driver.py`** by moving the generic parts of `shallow_water.model`'s run
  section (stop points, `_stack`, the NumPy loop, the jitted chunk and the JAX loop). Keep `np.errstate` around the
  NumPy loop.
- [ ] **Step 4: Rewire `shallow_water.run`** onto `driver.run`. Its `_health` and `_guard` stay in the shallow-water
  model (they know about h) and are passed in.
- [ ] **Step 5: Run the driver, golden, shallow-water and LCS tests** (`tests/test_driver*.py tests/test_golden.py
  tests/test_sw_*.py tests/test_lcs_*.py`). Expected: pass; the golden run outputs match exactly.
- [ ] **Step 6: Run the fast suite and flake8.** Expected: pass.
- [ ] **Step 7: Commit** `refactor: move the run loop to climt_fv.driver; shallow_water uses it`.

### Task 6: Metric-aware C-grid operators, `climt_fv.cgrid`

**Files:**
- Create: `climt_fv/cgrid.py`, `tests/test_cgrid.py`, `tests/test_cgrid_jax.py`
- Modify: `climt_fv/shallow_water/operators.py`, `climt_fv/shallow_water/params.py` (`SWGeometry` gains a
  `metrics: CGridMetrics` field), `climt_fv/shallow_water/diagnostics.py` if it uses the moved helpers,
  `HISTORY.rst`

**Interfaces:**
- Produces:
  - `CGridMetrics(NamedTuple)` for an orthogonal 2-D C-grid with centres (ny, nx), x-faces (ny, nxu), y-faces
    (nyv, nx), corners (nyv, nxu): `periodic_x: bool, periodic_y: bool`, `area` (centres), `len_u` (length of each
    x-face, across which u flows), `len_v` (y-faces), `dist_u` (distance between the centres either side of each
    x-face), `dist_v`, `corner_area`, and the wall masks `wall_u`, `wall_v`. Arrays broadcast (Cartesian metrics
    may be 0-d or 1-d).
  - `CGridMetrics.cartesian(nx, ny, dx, dy, periodic_x, periodic_y)` and `CGridMetrics.latlon(grid: LatLonGrid)`
    (x periodic; y bounded by the poles, where `len_v = 0`).
  - `to_faces(c, axis, m, existing=False)`, `to_centres(f, axis, m)`, `grad_to_faces(c, axis, m)` (zero on wall
    faces), `divergence(U, V, m)` (U, V velocities times face length summed over the cell's faces, divided by
    `area`), `corner_vorticity(u, v, m, *, ghost="odd")` (circulation around the corner divided by
    `corner_area`, with the odd ghost of the current no-slip rule at walls), `laplacian_vector(u, v, m, A)` (the
    current `viscous`), `pv_flux(q, U, V, m, scheme)` (energy and enstrophy forms, as now), and `mask_walls(a, axis,
    m)`. All `xp`-generic.
  - At a pole, the corner vorticity is the circulation of the adjacent row's u around the polar cap divided by the
    cap area, the same value at every corner of that pole.
- The shallow-water operators become thin wrappers that build their arguments from `SWGeometry.metrics`; their
  signatures and names do not change.

- [ ] **Step 1: Write the Cartesian tests:** each `cgrid` operator on `CGridMetrics.cartesian` matches the current
  `shallow_water.operators` helper on random fields for periodic and walled axes (rtol 1e-13). Write them before
  moving any code, against the current helpers.
- [ ] **Step 2: Write the sphere tests** on `LatLonGrid.from_sampling("gl", 32)` and `("mwss", 32)`:
  - `test_divergence_theorem`: Σ area·divergence = 0 to 1e-12 relative for random face fields with the pole faces
    at 0.
  - `test_solid_body_vorticity`: u = U cos φ on x-faces, v = 0 gives corner vorticity 2U sin φ / a at the corners
    to second order (error ratio ≥ 3.5 between L = 32 and 64, away from the poles; finite at the poles).
  - `test_gradient_of_zonal_mean_is_meridional`: a field that depends only on φ has zero x-face gradient.
  - `test_pole_corners_finite_and_equal` for both samplings.
- [ ] **Step 3: Run them.** Expected: FAIL, `climt_fv.cgrid` does not exist.
- [ ] **Step 4: Implement `climt_fv/cgrid.py`** by moving the helpers out of `shallow_water/operators.py` and
  replacing scalar `dx, dy` with the metric arrays. Keep the old order of operations where the Cartesian metric
  reduces to it (for example divide by `dist_u` rather than multiply by its inverse), so the shallow-water results
  move by round-off at most.
- [ ] **Step 5: Rewire `shallow_water`** onto `cgrid`.
- [ ] **Step 6: Run the cgrid, golden, shallow-water and LCS tests.** Expected: pass, golden within rtol 1e-12.
  If a golden comparison fails beyond that, match the old order of operations; do not regenerate the fixtures.
- [ ] **Step 7: Add `test_cgrid_jax.py`** (parity with NumPy on the sphere, rtol 1e-13; `jax.grad` of
  Σ divergence² finite). Run it, the fast suite and flake8. Expected: pass.
- [ ] **Step 8: Commit** `refactor: metric-aware C-grid operators in climt_fv.cgrid; shallow_water uses them`.

### Task 7: Acoustic sub-steps in WS-RK3

**Files:**
- Modify: `climt_fv/integrate.py`, `HISTORY.rst`
- Create: `tests/test_fast_step.py`, `tests/test_fast_step_jax.py`

**Interfaces:**
- Produces:
  - `ws_rk3(state, rhs, dt, *, fast_step=None, n_substeps=None)`. Without `fast_step`, unchanged (bit for bit).
    With it, `rhs(state) -> (slow_tendency, _)` is evaluated once per stage at that stage's state; the stage
    advances from uⁿ by calling `fast_step(y, slow_tendency, dtau) -> (y, flux)` repeatedly; the returned step flux
    is the mean of the `flux` values over the substeps of the final stage.
  - `ws_rk3_substeps(n_substeps) -> tuple[tuple[int, float], ...]`: for each stage, the number of substeps and
    dτ as a fraction of dt. Default rule (to confirm against Wicker & Skamarock 2002 and the WRF-ARW technical
    note, Skamarock et al., §3): stage 1 takes 1 substep of dt/3, stage 2 takes n_s/2 substeps of dt/n_s, stage 3
    takes n_s substeps of dt/n_s. If the sources give a different rule, use theirs, cite the section in the
    docstring and update the test. `n_substeps` must be an even integer ≥ 2; otherwise `ValueError` naming the
    rule.
- Consumed later by the dycore (phase 2) and by tracer transport on the time-mean mass flux.

- [ ] **Step 1: Write the tests.** The test problem is 1-D linear advection–acoustics on a periodic grid of 64
  cells: state (u, p), slow tendency = −U·(centred ∂x) of both fields, fast step = forward–backward acoustics
  (u ← u − dτ·c·∂x p + dτ·slow_u, then p ← p − dτ·c·∂x u_new + dτ·slow_p) with centred differences, `flux` =
  c·u_new at faces, U = 10 m s⁻¹, c = 300 m s⁻¹, Δx = 1 km.
  - `test_without_fast_step_unchanged`: `ws_rk3(s, rhs, dt)` equals the current implementation bit for bit (copy
    the current function into the test as the reference).
  - `test_trivial_fast_step_reduces_to_ws_rk3`: `fast_step(y, L, dτ) = (y + dτ L, 0)` gives the plain WS-RK3
    result to rtol 1e-13.
  - `test_substep_rule`: for n_s in (2, 4, 6, 12), the substep counts times dτ sum to (1/3, 1/2, 1) of dt.
  - `test_invalid_substeps_raise`: n_s = 3 and n_s = 0 raise `ValueError`.
  - `test_time_mean_flux_is_mass_consistent`: p after the step equals pⁿ − dt·(∂x of the returned mean flux) −
    dt·(slow p-tendency of the final stage) to rtol 1e-13.
  - `test_semidiscrete_dispersion_second_order`: the centred operator's eigenvalues are i·(U ± c)·sin(kΔx)/Δx, so
    the semi-discrete solution of a single Fourier mode is known exactly. With n_s fixed at 6 and sound Courant
    number c·dτ/Δx ≤ 0.5, the error after 200 s of model time against that exact solution falls by ≥ 3.5 when dt is
    halved from 4 s to 2 s (second order), for wavenumbers k = 2π·{2, 8}/(64 Δx). If it falls only by about 2
    (first order), stop and report: that is a finding about the sub-step rule, not a bar to loosen.
- [ ] **Step 2: Run them.** Expected: the new-behaviour tests FAIL (`fast_step` unknown).
- [ ] **Step 3: Implement** `ws_rk3_substeps` and the `fast_step` path in `climt_fv/integrate.py`, `xp`-generic
  via `tree_map`.
- [ ] **Step 4: Run them, plus `tests/test_mol*.py` and the golden tests.** Expected: pass.
- [ ] **Step 5: Add `test_fast_step_jax.py`** (NumPy/JAX parity rtol 1e-13; the step under `jax.jit` with
  `fast_step` static). Run it and flake8. Expected: pass.
- [ ] **Step 6: Commit** `feat(integrate): WS-RK3 acoustic sub-steps with a time-mean step flux`.

### Task 8: Deep metrics on `LatLonGrid`

**Files:**
- Modify: `climt_fv/grids/latlon.py`, `HISTORY.rst`
- Test: `tests/test_grid_latlon_deep.py`

**Interfaces:**
- Produces: `LatLonGrid.interface_measure(r_interfaces) -> ndarray` of shape (nlev + 1, nlat, 1):
  r²_{k+½}·Δλ·|Δ sin φ| (the area of the cell's top and bottom faces). `r_interfaces` has shape (nlev + 1,) or
  (nlev + 1, 1, 1); it must be increasing or decreasing monotonically, else `ValueError`. The existing per-level
  `radius` (shape (nlev, 1, 1)) remains the layer-centre radius used by `cell_measure`, `len_x` and `len_y`.

- [ ] **Step 1: Write the tests:**
  - `test_interface_measure_sums_to_sphere`: at every interface, Σ over cells = 4π r² (rtol 1e-13), for `gl` and
    `mwss`.
  - `test_constant_radius_matches_cell_measure`: with all radii equal to a, each interface level equals
    `cell_measure`.
  - `test_deep_cell_measure_per_level`: with radius r_k varying by level, Σ `cell_measure[k]` = 4π r_k².
  - `test_split_sweeps_deep_conserves_mass`: `split_sweeps` on a grid with three levels at a, 1.1a and 1.2a (a
    Titan-like 20% depth), solid-body rotation with u ∝ r: total tracer mass per level conserved to 1e-13 relative
    over 10 steps, and a uniform q stays uniform to 1e-13.
  - `test_interface_measure_rejects_non_monotone`.
- [ ] **Step 2: Run them.** Expected: FAIL (`interface_measure` missing). If the split-sweep test also fails, find
  which metric ignores the per-level radius and fix it in the same task.
- [ ] **Step 3: Implement `interface_measure`.**
- [ ] **Step 4: Run the deep tests, `tests/test_grid_latlon*.py` and `tests/test_split_sweeps*.py`.** Expected:
  pass.
- [ ] **Step 5: Commit** `feat(grids): interface areas for deep lat-lon geometry; deep transport tests`.

### Task 9: Polar filter, `climt_fv.filters`

**Files:**
- Create: `climt_fv/filters.py`, `tests/test_filters.py`, `tests/test_filters_jax.py`
- Modify: `climt_fv/__init__.py` (export `polar_filter`), `HISTORY.rst`

**Interfaces:**
- Produces: `polar_filter(q, grid: LatLonGrid, *, lat_cut=np.deg2rad(45.0), lon_axis=-1, lat_axis=-2)`. In each row
  poleward of `lat_cut`, zonal Fourier coefficient m is multiplied by
  σ_m(φ) = min(1, cos φ / (cos φ_c · |sin(m Δλ / 2)|)), with σ_0 = 1. This caps the eigenvalue of the zonal
  centred gradient, 2|sin(mΔλ/2)|/(a cos φ Δλ), at its largest value at φ_c, so explicit zonal wave speeds in
  every row are limited as at φ_c. Rows equatorward of `lat_cut` are returned unchanged, bit for bit. Uses
  `xp.fft.rfft`/`irfft` with `n=nlon`. Applied by callers to tendencies or increments (phase 3 and the dycore
  decide where).
- `lat_cut` is an algorithmic parameter of the caller's configuration; its default is a starting value, not a
  tuned one.

- [ ] **Step 1: Write the tests** on `gl` (odd nlon) and `mwss` (rows on the poles, even nlon):
  - `test_rows_equatorward_unchanged` (bit for bit).
  - `test_row_mean_conserved` (each row's zonal mean, hence the row's mass, to 1e-14 relative).
  - `test_response_matches_sigma`: a single cosine of wavenumber m in one polar row comes back scaled by σ_m(φ)
    (rtol 1e-12), for m = 1, nlon//4, and the largest m.
  - `test_pole_rows_keep_only_the_mean` (mwss).
  - `test_odd_nlon_roundtrip`: with `lat_cut = π/2` (no row filtered) the output equals the input bit for bit.
  - `test_eigenvalue_cap`: for every row and m, σ_m(φ)·2|sin(mΔλ/2)|/(cos φ) ≤ 2/cos φ_c (1 + 1e-12).
- [ ] **Step 2: Run them.** Expected: FAIL (`climt_fv.filters` missing).
- [ ] **Step 3: Implement `polar_filter`.** Precompute σ on the host with NumPy from the grid; apply with `xp`.
- [ ] **Step 4: Run them; add `test_filters_jax.py`** (parity rtol 1e-13; `jax.grad` through the filter finite).
  Add `filters` to `LAYERS` if missing. Run flake8 and the layer test. Expected: pass.
- [ ] **Step 5: Commit** `feat(filters): polar Fourier filter for lat-lon grids`.

### Task 10: Phase-0 gate and record

**Files:**
- Modify: `README.md` (a short "Layout" section: core, models, apps, with one line each), `HISTORY.rst`,
  `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md` (§10 phase 0: what was built, what was
  measured, what was decided differently)

- [ ] **Step 1: Run the whole suite, slow tests included:**
  `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest -q tests`. Expected: everything passes; compare the
  count with 650 fast tests on `a3add6a` plus the new ones, and list any new failure in the record.
- [ ] **Step 2: Run flake8 and the layer and import-hygiene tests.** Expected: pass.
- [ ] **Step 3: Check the gate items one by one** (spec §10, phase 0): golden fixtures match; the dispersion test of
  Task 7 passes; the polar-filter tests pass; CI is green once a pull request is opened (maintainer's step: note
  it as pending if no pull request exists yet).
- [ ] **Step 4: Update the README, HISTORY and the spec's phase-0 record.** In the spec, record the sub-step rule
  actually used (Task 7) and its source, and any metric that had ignored the per-level radius (Task 8).
- [ ] **Step 5: Commit** `docs: phase-0 record, layout section, history`.
