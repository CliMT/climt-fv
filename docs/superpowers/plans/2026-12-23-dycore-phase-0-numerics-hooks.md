# Compressible dycore groundwork, numerics hooks and CI — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give climt-fv continuous integration and the three numerics hooks the dycore inherits: acoustic sub-steps in
WS-RK3, interface areas for deep lat-lon geometry, and a polar filter.

**Architecture:** Additions only. `integrate.ws_rk3` gains an optional `fast_step`; `LatLonGrid` gains one method;
`climt_fv/filters.py` is new. Existing behaviour is unchanged when the new inputs are absent.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, flake8, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md` (§6.7, §8, §10 phase 0), and
`docs/superpowers/specs/2026-12-12-climt-fv-design.md` §5.8 (`fast_step`) and §5.9 (grids).

## The two tracks

This plan runs in parallel with `2026-12-23-dycore-phase-0-groundwork.md` (the refactor track), which holds the diagram.

- **Start:** when the refactor track has committed its Task 2 (golden fixtures). Fork from that commit, not from an earlier
  one: this track needs `tests/__init__.py`, the flake8 configuration, `HISTORY.rst` and `tests/test_golden.py`. From
  `~/github/climt-fv-dycore`:
  `git worktree add ../climt-fv-dycore-hooks -b feature/dycore-numerics-hooks <that commit>`.
- **Files this track owns:** `.github/*`, `climt_fv/integrate.py`, `climt_fv/grids/latlon.py`, `climt_fv/filters.py`, and the
  new test files named below. It appends to `HISTORY.rst` (git merges it by union). It edits nothing else; in particular
  not `climt_fv/__init__.py`, `climt_fv/shallow_water/`, `climt_fv/lcs/` or `tests/test_layers.py`.
- **End:** the refactor track's Task 6 merges this branch. This track does not merge or push.
- The four tasks do not depend on each other. Within this worktree they still run one at a time.

## Global Constraints

- `import climt_fv` loads NumPy only: never jax, scipy or numba (`tests/test_import_hygiene.py`).
- The wheel stays pure Python (`py3-none-any`).
- One implementation over `xp` (`climt_fv._xp.namespace`); no in-place writes in kernels; JAX paths call `require_x64` and
  use float64 only.
- New behaviour is opt-in, and with the new inputs absent or neutral the old results are unchanged: `tests/test_golden.py`
  passes after every task.
- No copy of the old code is kept in the tests (climt `AGENTS.md`: test-only twins go).
- flake8 with `max-line-length = 120`, `extend-ignore = E203`.
- `integrate` and `grids` are core and import only core; `filters` is a model and imports only core. It is imported by
  module (`from climt_fv.filters import polar_filter`).
- No physical constant as a literal in a new kernel.
- Every public name added gets a line in `HISTORY.rst` in the same commit.
- Commit messages say what changed in words, never "phase 0" or a task number.
- Run tests with `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest …` from this worktree's root.

## Review Focus

- **Odd `nlon` in the polar filter.** GL grids have nlon = 2L − 1; `irfft` must be called with `n=nlon` or the last column is
  lost. Test in Task 4.
- **v rows in the polar filter.** On a C-grid v has nlat + 1 rows, at the cell edges; filtering it with the row-centre
  latitudes shifts the response by half a row. Test in Task 4.
- **Rows on the poles** (`mwss`): cos φ evaluates to 6e-17, not 0. The filter must zero every m > 0 there and keep the
  mean. Test in Task 4.
- **An invalid sub-step count** (odd, < 2, or given without `fast_step`) must raise `ValueError` naming the rule, not run a
  wrong scheme. Test in Task 2.
- **Equal radii at every interface** (the shallow case) must be accepted, not refused as "not monotone". Test in Task 3.

---

### Task 1: Continuous integration

**Files:**
- Create: `.github/workflows/tests.yml`
- Modify: test modules that need JAX but don't skip without it, if Step 2 finds any

**Interfaces:**
- Consumes: the lint command `python -m flake8 climt_fv tests examples scripts` and its `setup.cfg`.

- [ ] **Step 1: Write the workflow.** Triggers: `pull_request`, `push` to `main`, `schedule` (daily) and `workflow_dispatch`.
  `permissions: contents: read`. Jobs, all on `ubuntu-latest`:
  - `lint`: Python 3.12, `pip install flake8`, the lint command.
  - `test-numpy`: Python 3.10 and 3.12, `pip install "setuptools>=77"`, `pip install -e ".[test]"` (no JAX),
    `pytest -q -m "not slow"`.
  - `test-jax`: Python 3.12, the same with `".[test,jax]"`.
  - `slow`: only on `schedule` and `workflow_dispatch`; Python 3.12 with JAX; `pytest -q -m slow`; `timeout-minutes: 330`.

  The setuptools line is needed: `test_wheel_is_pure_python` builds with `--no-build-isolation`, Python 3.12 environments
  ship no setuptools, and 3.10's is older than the 77 that `pyproject.toml` requires.
- [ ] **Step 2: Check `test-numpy` locally** in a fresh virtual environment in the session's scratch directory, with the same
  commands. Expected: passes, `*_jax.py` modules skipped. If another module needs JAX, give the tests that use it
  `pytest.importorskip("jax")` and say so in the commit; don't skip a whole module whose other tests run on NumPy.
- [ ] **Step 3: Commit** `ci: lint, NumPy and JAX test jobs on pull requests; slow tests on schedule`. The workflow first
  runs when the maintainer opens a pull request.

### Task 2: Acoustic sub-steps in WS-RK3

Dispatch to the escalated implementer: the scheme has to be checked against its sources.

**Files:**
- Modify: `climt_fv/integrate.py`, `HISTORY.rst`
- Create: `tests/test_fast_step.py`, `tests/test_fast_step_jax.py`

**Interfaces:**
- Produces:
  - `ws_rk3(state, rhs, dt, *, fast_step=None, n_substeps=None) -> (state, step flux)`. Without `fast_step`, unchanged. With
    it, `rhs(state) -> (slow, aux)` is evaluated once per stage at that stage's state, and the stage advances from uⁿ by
    repeated calls `fast_step(y, slow, aux, dtau) -> (y, flux)`. `aux` is whatever the caller's acoustic step needs from
    the stage's state (linearisation coefficients, the stage state itself). The returned step flux is the mean of `flux`
    over the substeps of the final stage.
  - `ws_rk3_substeps(n_substeps) -> tuple[tuple[int, float], ...]`: per stage, the number of substeps and dτ as a fraction
    of dt: `((1, 1/3), (n/2, 1/n), (n, 1/n))`. Confirm this against Wicker & Skamarock (2002) and the WRF-ARW technical
    note (Skamarock et al., the section on the time-split integration) and cite the section in the docstring. If they
    give another rule, use theirs and update `test_substep_rule`.
  - `ValueError` naming the rule if `n_substeps` is not an even integer ≥ 2, if `fast_step` is given without it, or if it is
    given without `fast_step`.

- [ ] **Step 1: Write the tests.** The problem is 1-D linear advection–acoustics on 64 periodic cells: state (u, p),
  slow = −U·∂x of both fields, fast step = forward–backward, u ← u + dτ(slow_u − c ∂x p), then p ← p + dτ(slow_p − c ∂x u_new),
  ∂x centred, `flux` = c times u_new averaged to faces (whose divergence is c ∂x u_new), U = 10 m s⁻¹, c = 300 m s⁻¹,
  Δx = 1 km, n_s = 6.
  - `test_trivial_fast_step_reduces_to_ws_rk3`: `fast_step(y, slow, aux, dτ) = (y + dτ·slow, 0)` gives the plain result to
    rtol 1e-13.
  - `test_substep_rule`: for n_s in (2, 4, 6, 12), counts times dτ are (1/3, 1/2, 1) of dt.
  - `test_invalid_substeps_raise`: n_s = 3, 0 and 2.0, each argument without the other.
  - `test_aux_is_the_stage_value`: `rhs` returns its state as `aux`; the three distinct values `fast_step` receives are uⁿ, u*
    and u**.
  - `test_time_mean_flux_is_mass_consistent`: pⁿ⁺¹ = pⁿ − dt·∂x(returned flux) + dt·slow_p, with slow_p evaluated at u**
    (recorded through `aux`), rtol 1e-13.
  - `test_matches_discrete_dispersion_relation`: for wavenumbers k = 2π·{2, 8}/(64Δx), with κ = sin(kΔx)/Δx, one step
    applied to (e^{ikx}, 0) and (0, e^{ikx}) gives the 2×2 amplification matrix G. It equals, to 1e-12, the one composed by
    hand from the substep matrices F(dτ) = [[1, −iκc dτ], [−iκc dτ, 1 − (κc dτ)²]] and
    S(dτ) = [[dτ, 0], [−iκc dτ², dτ]] acting on slow = −iUκ·(stage value).
  - `test_wave_speeds_second_order`: the largest distance of G's eigenvalues from exp(−i(U ± c)κ dt), divided by dt, falls by
    ≥ 3.5 from dt = 4 s to 2 s (a prototype gave 4.0), and no eigenvalue exceeds 1 in size by more than 1e-12.

  Do not test the pointwise error of a run against the exact solution for second order. Forward–backward substeps leave u
  and p offset by half a substep, so that error falls only by 2 on a correct scheme (spec §8).
- [ ] **Step 2: Run them.** Expected: FAIL (`fast_step` unknown).
- [ ] **Step 3: Implement** `ws_rk3_substeps` and the `fast_step` path, `xp`-generic via `tree_map`.
- [ ] **Step 4: Run them, `tests/test_mol*.py` and `tests/test_golden.py`.** Expected: pass (`test_integrators_golden` covers
  the unchanged path).
- [ ] **Step 5: Add `test_fast_step_jax.py`**: NumPy/JAX parity (rtol 1e-13) with the step under `jax.jit`, and `jax.grad` of
  Σp² with respect to the initial state finite. Run it and flake8. Expected: pass.
- [ ] **Step 6: Commit** `feat(integrate): WS-RK3 acoustic sub-steps with a time-mean step flux`.

### Task 3: Interface areas for deep lat-lon geometry

**Files:**
- Modify: `climt_fv/grids/latlon.py` (one new method after `mass_from_dp`), `HISTORY.rst`
- Create: `tests/test_grid_latlon_deep.py`

Don't touch `faces_from_centres`, `courant_x`, `courant_y` or `__init__`: `feature/validation-suite` has uncommitted
rewrites of them.

**Interfaces:**
- Produces: `LatLonGrid.interface_measure(r_interfaces) -> array`: r²·Δλ·|Δ sin φ|, the area of each cell's bottom and top
  faces. `r_interfaces` has shape (nlev + 1,) or (nlev + 1, 1, 1): one radius per interface, the fixed profile of spec §5.
  The result has shape (nlev + 1, nlat, 1). `xp`-generic. `ValueError` for any other shape, or a length other than
  nlev + 1 when the grid has `nlev`; for NumPy input also if r is not positive or not monotone (ties allowed). JAX values
  are not checked, since they may be traced.
- The per-level `radius` (shape (nlev, 1, 1)) stays the layer-centre radius used by `cell_measure`, `len_x` and `len_y`.

- [ ] **Step 1: Write the tests**, for `gl` and `mwss`:
  - `test_interface_measure_sums_to_sphere`: at every interface, Σ over cells = 4πr² (rtol 1e-13).
  - `test_equal_radii_match_cell_measure`: with every radius equal to a, each interface equals `cell_measure`.
  - `test_interface_measure_shapes`: (nlev + 1,) and (nlev + 1, 1, 1) give the same result.
  - `test_interface_measure_rejects`: a non-monotone, a negative, a wrong-length and a horizontally varying r each raise
    `ValueError`.
  - `test_deep_cell_measure_per_level`: Σ `cell_measure[k]` = 4πr_k² for radii a, 1.1a, 1.2a.
  - `test_split_sweeps_deep_conserves_mass`: on that grid, solid-body rotation tilted by 0.4 rad with u, v ∝ r, 10 steps of
    1800 s at L = 24: tracer mass per level conserved to 1e-13 relative, and a uniform q uniform to 1e-13.
- [ ] **Step 2: Run them.** Expected: the `interface_measure` tests FAIL. The last two pass already (a prototype gave
  1e-15): they pin behaviour nothing tested before. If one fails, stop and report instead of editing the Courant code.
- [ ] **Step 3: Implement `interface_measure`.**
- [ ] **Step 4: Run the deep tests, `tests/test_grid_latlon*.py`, `tests/test_split_sweeps*.py` and flake8.** Expected: pass.
- [ ] **Step 5: Commit** `feat(grids): interface areas for deep lat-lon geometry; deep transport tests`.

### Task 4: Polar filter, `climt_fv.filters`

**Files:**
- Create: `climt_fv/filters.py`, `tests/test_filters.py`, `tests/test_filters_jax.py`
- Modify: `HISTORY.rst`

**Interfaces:**
- Produces: `polar_filter(q, grid, *, lat_cut=np.deg2rad(45.0))` for `q` of shape (…, nrow, nlon). With nrow = nlat the rows are
  at `grid.lat`; with nrow = nlat + 1 (v on a C-grid) they are at `grid.lat_edges`; anything else raises `ValueError`. In
  each row with |φ| > `lat_cut`, zonal wavenumber m is multiplied by
  σ_m(φ) = min(1, cos φ / (cos φ_c·|sin(mΔλ/2)|)), with σ_0 = 1, and σ_m = 0 for m > 0 on a row at a pole
  (|φ| within 1e-12 of π/2). Other rows are returned bit for bit.
  - Why this σ: the zonal centred gradient has eigenvalues 2|sin(mΔλ/2)|/(a cos φ Δλ); the filter caps them at their largest
    value at φ_c, so explicit zonal wave speeds in every row are limited as at φ_c.
  - `lat_cut` must lie in (0, π/2], else `ValueError`. It is an algorithmic parameter of the caller's configuration; the
    default is a starting value, not a tuned one.
  - The docstring says what it conserves (each row's mean, so the row's mass when applied to a mass tendency) and what it
    does not (energy: it only removes variance).
  - σ is computed on the host with NumPy and cached on (grid, `lat_cut`, nrow); `xp.fft.rfft`/`irfft` with `n=nlon`.

- [ ] **Step 1: Write the tests** on `gl` (odd nlon) and `mwss` (rows on the poles, even nlon), L = 32, for nrow = nlat and
  nlat + 1:
  - `test_rows_equatorward_unchanged` (bit for bit).
  - `test_row_mean_conserved`: to 1e-14 of the row's largest |q|.
  - `test_never_amplifies`: Σ q² of each row does not grow (to 1e-14 relative).
  - `test_response_matches_sigma`: cos(mλ) in one filtered row comes back scaled by σ_m(φ) (error ≤ 1e-12), for m = 1,
    nlon//4 and nlon//2, σ from the formula above with that row's latitude.
  - `test_pole_rows_keep_only_the_mean`: exact to 1e-14 of the row's largest |q|.
  - `test_no_row_filtered`: with `lat_cut = π/2` the output equals the input bit for bit.
  - `test_eigenvalue_cap`: for every m and every row off the poles, σ_m(φ)·|sin(mΔλ/2)|/cos φ ≤ (1 + 1e-12)/cos φ_c.
  - `test_rejects`: nrow = nlat + 2, `lat_cut` = 0 and `lat_cut` = 2 raise `ValueError`.
- [ ] **Step 2: Run them.** Expected: FAIL (`climt_fv.filters` missing).
- [ ] **Step 3: Implement `polar_filter`.**
- [ ] **Step 4: Run them; add `test_filters_jax.py`** (parity to 1e-13 of the maximum under `jax.jit`; `jax.grad` through the
  filter finite). Run the fast suite and flake8. Expected: pass.
- [ ] **Step 5: Commit** `feat(filters): polar Fourier filter for lat-lon grids`. Then report the branch as ready to join, with
  the sub-step rule's source (Task 2) for the design's record.
