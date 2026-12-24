# Compressible dycore groundwork, refactor track — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give climt-fv its engineering rules, golden fixtures, an enforced import layering, one run loop and one set of
metric-aware C-grid operators, without moving any existing result.

**Architecture:** A new "models" layer between climt-fv's transport core and its apps: `climt_fv/driver.py` (the run loop
now inside `shallow_water.model`) and `climt_fv/cgrid.py` (the C-grid operators now inside `shallow_water.operators`,
taking metrics from the grid). `shallow_water` and `lcs` are rewired onto them and checked against golden outputs saved
before the first refactor.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, flake8.

**Spec:** `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md` (§6, §8 "Horizontal", §10 phase 0). climt's
rules: `~/github/climt/AGENTS.md` (the working copy, not `develop`'s shorter version).

## The two tracks

This is one of two plans for phase 0. The other is `2026-12-23-dycore-phase-0-numerics-hooks.md` (CI, acoustic
sub-steps, deep metrics, polar filter).

```
this plan:   Task 1 hygiene → Task 2 golden ─┬─ Task 3 layers → Task 4 driver → Task 5 cgrid ─┬─ Task 6 join and gate
hooks plan:                                  └─ CI │ sub-steps │ deep metrics │ polar filter ─┘
```

- The hooks plan starts from this plan's Task 2 commit, in its own worktree and branch. Neither track waits for the
  other until Task 6, which merges the hooks branch into this one.
- **Files this track owns:** `climt_fv/shallow_water/*`, `climt_fv/lcs/*`, `climt_fv/driver.py`, `climt_fv/cgrid.py`,
  `tests/test_layers.py`, `tests/golden/*`, `AGENTS.md`, `README.md`, the design's phase-0 record.
- **Files the hooks track owns:** `.github/*`, `climt_fv/integrate.py`, `climt_fv/grids/latlon.py`,
  `climt_fv/filters.py`. After Task 2 this track does not edit them.
- Both append to `HISTORY.rst`; Task 1 sets git's union merge for it. Neither edits `climt_fv/__init__.py`: models are
  imported by module (spec §6.2).

## Global Constraints

- `import climt_fv` loads NumPy only: never jax, scipy or numba (`tests/test_import_hygiene.py`).
- The wheel stays pure Python (`py3-none-any`).
- One implementation over `xp` (`climt_fv._xp.namespace`); no in-place writes in kernels; JAX paths call `require_x64`
  and use float64 only.
- A refactor does not move results: after each refactor task the golden fixtures match to 1e-12 of each field's
  maximum. If one doesn't, match the old order of operations; never regenerate a fixture.
- No copy of pre-refactor code is kept in the tests (climt `AGENTS.md`: test-only twins go, golden fixtures stay).
- flake8 with `max-line-length = 120`, `extend-ignore = E203`.
- Imports point down: core → nothing above; models → core; apps → core, models, and other apps' public `__init__` only.
- No physical constant as a literal in a new kernel.
- Every public name added, renamed or removed gets a line in `HISTORY.rst` in the same commit.
- Commit messages say what changed in words, never "phase 0" or a task number.
- Run tests with `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest …` from the repo root.
- Work on branch `design/compressible-dycore` (worktree `~/github/climt-fv-dycore`). Commit per task; do not push without
  the maintainer's OK.

## Review Focus

- **`jax.grad` through `run` after the driver extraction.** Guards after a chunk are skipped under tracing today; the
  extraction must keep that. Test in Task 4.
- **`save_every` that does not divide `check_every`, and `nsteps = 0`.** Stop points and the empty snapshot stack must
  behave as before. Tests in Task 4.
- **A north-first grid.** climt's rows run north to south. An operator that forgets the row-order sign still looks
  plausible, with the sign of divergence or vorticity wrong. Test in Task 5.
- **A grid with a row on the pole (`mw`, `mwss`).** Zonal spacing there is 0. It must raise `ValueError` naming the
  samplings that work, not return inf. Test in Task 5.
- **Gradients at the polar faces.** Dividing by the zero-length polar face and masking afterwards gives the right value
  and a NaN gradient. Test in Task 5.

---

### Task 1: Repository hygiene and rules

**Files:**
- Create: `tests/__init__.py` (empty), `setup.cfg` (flake8 section only), `.gitattributes`, `AGENTS.md`, `HISTORY.rst`
- Modify: the files flake8 reports, `.gitignore`, and `docs/superpowers/specs/2026-12-12-climt-fv-design.md` §2 (the
  "No dynamical core" non-goal)

**Interfaces:**
- Produces: `tests` is a regular package (`from tests.helpers import …` works beside other packages that ship `tests`);
  the lint command `python -m flake8 climt_fv tests examples scripts`.

- [ ] **Step 1: Show the shadowing failure.** Run
  `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest -q -m "not slow"`.
  Expected: `ModuleNotFoundError: No module named 'tests.helpers'`, 26 collection errors (gfs_dynamical_core's `tests`
  package wins).
- [ ] **Step 2: Add `tests/__init__.py`** and rerun. Expected: no collection errors and no failures. Write the counts of
  passed and deselected tests in the commit message; they are the baseline for both tracks (about 650 passed).
- [ ] **Step 3: Add `setup.cfg`** with `[flake8]`: `max-line-length = 120`, `extend-ignore = E203`,
  `exclude = build,.git,*.egg-info`. Run the lint command. Expected: 25 findings (E741, E731, E501, E127, E128, W391).
  Fix them all (rename `l` to a word, lambdas to `def`, wrap long lines). Expected after: no output.
- [ ] **Step 4: Add `debug_data/` to `.gitignore`, and `.gitattributes`** with the one line `HISTORY.rst merge=union`.
- [ ] **Step 5: Write `AGENTS.md`** (about one page): the layers and import rule (spec §6.2), the "one of each" table
  (§6.3), the configuration/parameters/state split (§6.4), the app verbs (§6.5), the testing tiers (§6.6), the refactor
  rule (golden fixtures, never regenerated, no test-only twins), the test and lint commands, and "never push to `main`
  directly; work goes through a pull request". Add the climt rules it adopts: experiment scripts in
  `scripts/experiments/`, figures in `debug_data/`; vertical profiles on a log-pressure axis; phases and tasks named in
  words in issues, pull requests and commit messages; no physical-constant literals in kernels; a conservation test for
  anything that changes mass or energy, and a docstring that says what does not conserve; new behaviour is opt-in and
  has a reduction test. Link climt's `AGENTS.md` as the rules for the climt adapter.
- [ ] **Step 6: Write `HISTORY.rst`** in climt's format: the title `History` between two rows of `=`, then a section
  `Unreleased` underlined with `-`, holding one bullet per change that starts `* **Added** —`, `* **Changed** —` or
  `* **Removed** —`; then sections `0.2.0` and `0.1.0` with one line each from their tags' messages.
- [ ] **Step 7: Amend the library design's non-goal** to: "No dynamical core in the transport core. Dynamical cores live
  in app subpackages (`shallow_water`, and `dycore` per `2026-12-23-compressible-dycore-design.md`) on top of it."
- [ ] **Step 8: Run the fast suite and the lint command.** Expected: the Step 2 counts; lint silent.
- [ ] **Step 9: Commit** `chore: tests package, flake8 config, AGENTS.md and HISTORY.rst`.

### Task 2: Golden fixtures

Saved before any refactor, from the unchanged code. **The hooks plan forks from this task's commit.**

**Files:**
- Create: `tests/golden/__init__.py` (empty), `tests/golden/make_golden.py`, `tests/golden/{shallow_water,operators,lcs,integrators}.npz`,
  `tests/test_golden.py`

**Interfaces:**
- Produces, in `tests/golden/make_golden.py`:
  - `SW_CASES: dict[str, SWParams]` and `unbalanced_state(p) -> SWState`;
  - `shallow_water() -> dict`, `operators() -> dict`, `lcs() -> dict`, `integrators() -> dict`: each recomputes its
    fixture's arrays, keyed as stored;
  - `python -m tests.golden.make_golden` writes the four files, each with the commit hash under `commit`, and refuses to
    overwrite an existing file.
- `operators.npz` also stores each operator's inputs, so Task 5 can test `climt_fv.cgrid` directly against it. The module
  calls only `shallow_water.operators`' public functions (`h_at_u`, `h_at_v`, `h_at_q`, `divergence`,
  `corner_vorticity`, `pv_flux`, `viscous`), whose names and signatures no task changes.

- [ ] **Step 1: Write `unbalanced_state(p)`**: u, v and h from products of cosines in x and y with different
  wavenumbers and phase offsets, amplitudes 0.1 m s⁻¹ for u and v and 0.1·H about H for h, and u, v = 0 on wall faces.
  Do not use a geostrophically balanced state: its tendencies are small residuals of large terms, and one unit in the
  last place of the input then moves dv/dt by 2×10⁻¹¹ (relative), above the bar.
- [ ] **Step 2: Define `SW_CASES`** with `nx = ny = 24` and otherwise defaults, varied one field at a time:
  `linear_noslip` (defaults), `linear_freeslip` (`walls="free-slip"`), `channel` (`periodic_x=True`),
  `nonlinear_energy` (`nonlinear=True`), `nonlinear_enstrophy` (`nonlinear=True, pv_scheme="enstrophy"`), `sponge_winds`
  (`wind="none"`, one east-side `SpongeSpec`, one `WindSpec` with `time="sin"` and a period of 10 days). Per case store
  the three tendencies and two mass fluxes of `tendency(state, p, t=0.0)`, and the final state, step flux and two
  snapshots of `run(state, p, dt=max_stable_dt(p), nsteps=50, save_every=25)`.
- [ ] **Step 3: Operators.** On `SWParams(nx=12, ny=9, Lx=1.2e6, Ly=1.35e6, …)` (dx ≠ dy) for a closed basin, a channel
  and a doubly periodic domain (`beta=0`), with seeded random inputs: every operator listed above, `corner_vorticity` and
  `viscous` for both wall rules, `pv_flux` for both schemes.
- [ ] **Step 4: LCS and integrators.** LCS: `run_modes` on `Domain(0.0, 10.0, -5.0, 5.0, 0.5, "beta")` with `[MODE1]`,
  an initial state with a 0.5 m² s⁻² pressure bump, `frame_interval=86400.0`, `n_frames=2`, `backend="numpy"`, and
  `snapshot` returning the whole state (the default `book_frame` returns float32, which a bar of 1e-12 cannot test).
  Integrators: one step of `ssp_rk3` and of `ws_rk3`, new state and step flux, on `y' = (−k y₁y₂, sin y₁)` for a seeded
  state of two 16-element arrays; flux = `y₁y₂`.
- [ ] **Step 5: Write `tests/test_golden.py`**: `test_sw_golden` (parametrised over `SW_CASES`), `test_operators_golden`,
  `test_lcs_golden`, `test_integrators_golden`. Each recomputes with the module's function and asserts
  `np.testing.assert_allclose(new, old, rtol=0, atol=1e-12 * np.max(np.abs(old)))` per array. Also
  `test_fixtures_are_float64`.
- [ ] **Step 6: Run them.** Expected: all pass. Then multiply every input by 1 ± 2.2e-16 at random (seeded, in a scratch
  script, not committed) and check that no array moves by more than 1e-13 of its maximum (a prototype with such a
  state gave at most 6e-14). If one does, change its state, not the bar.
- [ ] **Step 7: Commit** `test: golden shallow-water, C-grid operator, LCS and integrator outputs`.

### Task 3: Layer test and public imports in `lcs`

**Files:**
- Create: `tests/test_layers.py`
- Modify: `climt_fv/lcs/domain.py:20`, `climt_fv/lcs/waves.py:44`, `climt_fv/lcs/driver.py:27-28`

**Interfaces:**
- Produces: `LAYERS` in `tests/test_layers.py`, a dict from top-level module or subpackage name to layer:
  core = `_xp, reconstruct, limiters, flux, transport, integrate, grids, stencil, positivity`;
  models = `driver, cgrid, filters, planet, tridiagonal`; apps = `shallow_water, lcs, dycore`. Names that don't exist yet
  are listed now, so that neither track edits this file later.

- [ ] **Step 1: Write the test.** `_imports(path)` parses a file with `ast` and returns the absolute `climt_fv.…` module
  paths it imports, including imports inside functions, relative imports, and the names in `from climt_fv import X`
  where X is a module. Assert:
  - `test_core_imports_only_core`, `test_models_import_no_apps`;
  - `test_apps_import_other_apps_publicly`: an app imports another app only as `climt_fv.<other_app>`, never a module
    inside it;
  - `test_every_module_has_a_layer`: an unknown top-level name fails with a message saying to add it to `LAYERS`;
  - `test_package_init_imports_core_only`;
  - `test_import_parser`: on a temporary file with one import of each form, `_imports` returns all of them.
- [ ] **Step 2: Run it.** Expected: FAIL on the four `lcs` imports from `climt_fv.shallow_water.params` and `.model`.
- [ ] **Step 3: Change those imports** to `from climt_fv.shallow_water import …` (every name is already exported).
- [ ] **Step 4: Run the layer, golden and LCS tests.** Expected: pass.
- [ ] **Step 5: Commit** `test: enforce the import layers; lcs uses shallow_water's public API`.

### Task 4: One run loop, `climt_fv.driver`

Dispatch to the escalated implementer: it moves traced, stateful code.

**Files:**
- Create: `climt_fv/driver.py`, `tests/test_driver.py`, `tests/test_driver_jax.py`
- Modify: `climt_fv/shallow_water/model.py` (the run section), `tests/test_layers.py` (one test), `HISTORY.rst`, and the
  import of `_jax_chunk` in `tests/test_sw_phys_jax.py:15` and `tests/test_lcs_driver_jax.py:19`

**Interfaces:**
- Produces, in `climt_fv/driver.py`:
  - `RunResult(NamedTuple)`: `state, snapshots, flux, t`. `shallow_water` re-exports it under the same name.
  - `run(step, state, dt, nsteps, *, health, guard, traced=(), static=(), save_every=None, check_every=200,
    snapshot=None) -> RunResult`, where
    - `step(state, t, dt, traced, static) -> (state, flux)` and `health(xp, state) -> tuple of scalars` are module-level
      functions: both are static jit arguments, so a lambda or closure made per call would recompile each run;
    - `flux` is a pytree of arrays; a model without one returns `()`, not `None` (`tree_map` treats None as a leaf);
    - `traced` is a pytree of float scalars or arrays, converted to float64 and traced under JAX; `static` is a hashable
      tuple;
    - `guard(n, dt, *health_values) -> None` raises `FloatingPointError` on the host. It is called at step 0 and at every
      stop point. After a chunk it is skipped when the health values are tracers; at step 0 it is not, so `grad` with
      respect to the initial state raises a concretization error, as today.
  - `check_schedule(nsteps, save_every, check_every) -> None`: the integer checks now in `shallow_water._check_args`, same
    messages. `run` calls it, and `shallow_water._check_args` calls it in the same place, so that errors keep their order.
  - `stop_points(nsteps, save_every, check_every) -> list[int]` (the current `_stop_points`).
  - `_jax_chunk()`: the one cached jitted chunk, `step`, `health`, `static` and `length` static. The initial flux carry is
    zeros shaped by `jax.eval_shape` of one step.
- `shallow_water.run` keeps its signature, docstring, checks and error messages; its body becomes the checks plus one
  `driver.run` call with a module-level step, `static=(p, forcing)` and `traced=(wind_scale, phys)`. `_health` and
  `_guard` stay in the shallow-water model (they know about h).

- [ ] **Step 1: Write the driver tests** on a toy model defined in the test (exponential decay `y' = −k y`, `k` traced, a
  state of two arrays, forward-Euler step, flux `()`):
  - `test_numpy_matches_hand_loop`: equals a hand-written loop of the same step, bit for bit.
  - `test_stop_points`: `stop_points(10, 4, 3) == [3, 4, 6, 8, 9, 10]` and `stop_points(0, None, 200) == []`.
  - `test_nsteps_zero`: returns the input state, `flux is None`, `t == 0`, and an empty snapshot stack of leading length 0
    when `save_every` is set.
  - `test_guard_names_step`: a `health` that turns false after step 7, with `check_every=5`, raises `FloatingPointError`
    whose message starts `"step 10:"`.
  - `test_check_schedule`: `nsteps=-1`, `nsteps=2.0`, `check_every=0` and `save_every=0` each raise `ValueError` naming
    the argument.
  - In `test_driver_jax.py`: `test_jax_matches_numpy` (rtol 1e-13, `save_every=4`, `check_every=3`, 10 steps);
    `test_grad_through_run` (`jax.grad` of the final state's sum with respect to `k` equals
    −n·dt·(1 − k·dt)ⁿ⁻¹·Σy₀, rtol 1e-12, and no guard error under tracing); `test_traced_change_does_not_recompile` (two
    runs with different `k` add one entry to `_jax_chunk()._cache_size()`).
- [ ] **Step 2: Run them.** Expected: FAIL, `climt_fv.driver` does not exist.
- [ ] **Step 3: Implement `climt_fv/driver.py`** by moving the generic parts of the run section (stop points, `_stack`,
  the NumPy loop with its `np.errstate`, the jitted chunk with its `where` masking, the JAX loop).
- [ ] **Step 4: Rewire `shallow_water.run`**, and change the two tests' imports to `from climt_fv.driver import _jax_chunk`.
- [ ] **Step 5: Add `test_one_run_loop` to `tests/test_layers.py`**: in the syntax trees of `climt_fv/**/*.py`, an attribute
  or name `scan` appears only in `climt_fv/driver.py`.
- [ ] **Step 6: Run the driver, layer, golden, shallow-water and LCS tests.** Expected: pass.
- [ ] **Step 7: Run the fast suite and flake8.** Expected: pass.
- [ ] **Step 8: Commit** `refactor: move the run loop to climt_fv.driver; shallow_water uses it`.

### Task 5: Metric-aware C-grid operators, `climt_fv.cgrid`

Dispatch to the escalated implementer: the sphere forms need care with signs and poles.

**Files:**
- Create: `climt_fv/cgrid.py`, `tests/test_cgrid.py`, `tests/test_cgrid_jax.py`
- Modify: `climt_fv/shallow_water/operators.py`, `climt_fv/shallow_water/model.py` (it imports the helper
  `_diff_to_faces`), `climt_fv/shallow_water/params.py` (`SWGeometry` gains a last field `metrics: CGridMetrics`),
  `HISTORY.rst`

**Interfaces:**
- Produces, in `climt_fv/cgrid.py`, for centres (…, ny, nx), x-faces (…, ny, nxu), y-faces (…, nyv, nx) and corners
  (…, nyv, nxu):
  - `CGridMetrics(NamedTuple)`:

    | Field | Meaning | Cartesian | Lat-lon |
    |---|---|---|---|
    | `periodic_x`, `periodic_y` | topology | given | True, False |
    | `poles` | the ends of y are poles, not walls | False | True |
    | `sign_y` | +1 if rows run northward, −1 if they run north-first | 1.0 | `−1.0 if grid.north_first else 1.0` |
    | `area` | cell area | dx·dy | `grid.cell_measure` |
    | `len_u`, `len_v` | length of the x-face, of the y-face | dy, dx | `grid.len_x`, `grid.len_y` (0 at the poles) |
    | `dist_u`, `dist_v` | distance between the centres either side of the face | dx, dy | r cos φ Δλ, r·abs(Δφ of centres) (0 at the poles) |
    | `corner_area` | area the corner's circulation encloses | dx·dy | r²Δλ·abs(Δ sin φ of centres); at a pole r²Δλ(1 − abs(sin φ)) of the adjacent row |

    Arrays broadcast; with a per-level `grid.radius` they carry its leading level axis.
  - `CGridMetrics.cartesian(dx, dy, periodic_x, periodic_y)` and `CGridMetrics.latlon(grid)`. `latlon` raises `ValueError`
    if a row of centres lies on a pole (`mw`, `mwss`): the zonal spacing is 0 there; the message names `gl` and `dh` as
    the samplings that work (spec §8).
  - Velocities are physical: u eastward, v northward (Cartesian: toward increasing index). Every y-difference is
    multiplied by `sign_y`.
  - `to_faces(c, axis, m, existing=False)`, `to_centres(f, axis, m)`: the current plain averages.
  - `grad_to_faces(c, axis, m)`: difference over `dist_u` or `dist_v`; 0 on wall and polar faces.
  - `divergence(U, V, m)`: (δ_x(U·len_u) + sign_y·δ_y(V·len_v))/area.
  - `corner_vorticity(u, v, m, *, walls="no-slip")`: circulation of (u·dist_u, v·dist_v) around the corner over
    `corner_area`. `walls` is `"no-slip"` or `"free-slip"` with the current wall rules, which don't apply at poles. At
    a pole: the circulation of the adjacent row's u·dist_u around the cap over the cap's area, one value for every corner
    of that pole, positive for eastward flow at the north pole and negative at the south.
  - `kinetic_energy(u, v, m)`: ½[avg_x(u²·len_u·dist_u) + avg_y(v²·len_v·dist_v)]/area at centres.
  - `pv_flux(q, U, V, m, scheme)`: the current two forms with U → U·len_u and V → V·len_v inside the averages, C_u divided
    by `dist_u` and C_v by `dist_v`; 0 on wall and polar faces.
  - `laplacian_vector(u, v, m, A, *, walls="no-slip")`: the current `viscous`, with ∂D/∂x, ∂D/∂y over `dist_u`, `dist_v`
    and ∂ζ/∂y, ∂ζ/∂x over `len_u`, `len_v`.
  - `mask_walls(a, axis, m)`: zeroes the ends of a bounded axis, poles included.
  - Where a metric is 0 (`len_v`, `dist_v` at the poles) the operator divides by 1 instead, before masking, so that
    gradients stay finite.
- The shallow-water operators (`divergence`, `corner_vorticity`, `pv_flux`, `viscous`, `bernoulli`, `h_at_*`) become thin
  wrappers with unchanged names and signatures.

- [ ] **Step 1: Write the Cartesian tests** against `tests/golden/operators.npz` for its three domains, to 1e-13 of each
  array's maximum: `to_faces(…, existing=True)` against `h_at_u`, `h_at_v`; `divergence`; `corner_vorticity` for both wall
  rules; `pv_flux` for both schemes; `laplacian_vector` against `viscous`. Also
  `test_grad_to_faces_of_linear_field`: exact slope inside, 0 on walls.
- [ ] **Step 2: Write the sphere tests** on `gl` and `dh` with L = 32:
  - `test_divergence_theorem`: Σ area·divergence = 0 to 1e-12 of Σ area·abs(divergence), random U and V with V = 0 on the
    polar faces.
  - `test_solid_body_vorticity`: u = U cos φ, v = 0 gives 2U sin φ/r at corners. The largest error at abs(φ) < 60°
    falls by ≥ 3.5 from L = 32 to 64 (a prototype gave 3.8 and 4.0), and the pole corners are within 2e-3 of 2U/r, with
    opposite signs at the two poles.
  - `test_shallow_water_energy_conserved`: with random u, v, h, q (v = 0 on polar faces) and
    B = g h + `kinetic_energy`, the tendencies du = C_u − ∂B/∂x, dv = C_v − ∂B/∂y, dh = −divergence give
    Σ area·g·h·dh + Σ len_u·dist_u·(h_u u du + ½u² avg_x(dh)) + Σ len_v·dist_v·(h_v v dv + ½v² avg_y(dh)) = 0 to 1e-13 of
    the sum of the absolute terms, with scheme `"energy"`, h_u and h_v from `to_faces`. (Plain Cartesian forms of `pv_flux`
    or `kinetic_energy` give about 1e-4, so this fails if a metric is missing.)
  - `test_row_order`: each operator on `north_first=True` equals the row-flipped result on `north_first=False` (rtol 1e-13).
  - `test_rows_on_poles_refused`: `latlon` on `mw` and `mwss` raises `ValueError` matching `"gl"`.
  - `test_levels`: metrics of a grid with radii a, 1.1a, 1.2a equal the single-radius metrics level by level.
- [ ] **Step 3: Run them.** Expected: FAIL, `climt_fv.cgrid` does not exist.
- [ ] **Step 4: Implement `climt_fv/cgrid.py`** by moving the helpers out of `shallow_water/operators.py` and replacing
  scalar dx, dy with the metric arrays.
- [ ] **Step 5: Rewire `shallow_water`** onto `cgrid`, `model.tendency` included, and delete the moved helpers.
- [ ] **Step 6: Run the cgrid, layer, golden, shallow-water and LCS tests.** Expected: pass.
- [ ] **Step 7: Add `test_cgrid_jax.py`**: parity with NumPy on `gl` (1e-13 of the maximum); `jax.grad` of
  Σ divergence² + Σ `laplacian_vector`² with respect to u and v is finite everywhere, polar faces included. Run it, the
  fast suite and flake8. Expected: pass.
- [ ] **Step 8: Commit** `refactor: metric-aware C-grid operators in climt_fv.cgrid; shallow_water uses them`.

### Task 6: Join the tracks, gate and record

Needs the hooks plan finished. If it is not, stop here and say so.

**Files:**
- Modify: `README.md` (a short "Layout" section: core, models, apps, one line each), `HISTORY.rst`,
  `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md` (§10 phase 0: what was built, measured and decided
  differently)

- [ ] **Step 1: Merge** `feature/dycore-numerics-hooks` into `design/compressible-dycore` with `git merge --no-ff`.
  Expected conflicts: none outside `HISTORY.rst`, which merges by union. Read the merged `HISTORY.rst` and put its bullets in
  order. A conflict elsewhere means a track left its files; resolve it with both plans open and record it.
- [ ] **Step 2: Run the whole suite, slow tests included:** `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest -q tests`,
  in the background. Expected: everything passes. Compare the count with Task 1's baseline plus the new tests.
- [ ] **Step 3: Run flake8.** Expected: silent.
- [ ] **Step 4: Check the gate items one by one** (spec §10, phase 0): golden fixtures match; energy conservation on the
  sphere; the dispersion test; the polar-filter tests; CI green on a pull request (the maintainer opens it: record it as
  pending until then).
- [ ] **Step 5: Update the README, `HISTORY.rst` and the design's record**, with the sub-step rule used and its source, from
  the hooks track's report.
- [ ] **Step 6: Commit** `docs: record of the compressible-dycore groundwork, layout section, history`.
