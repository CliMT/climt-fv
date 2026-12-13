# climt-fv Validation Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A validation tier that runs the Lauritzen et al. (2014) 2-D suite, the DCMIP 2012 tracer tests and the terminator test at CAM-FV's published settings, checks its own diagnostics on CAM-FV's published fields, and asserts that climt-fv matches or beats CAM-FV on every published number.

**Architecture:** A `validation/` package at the repo root (not in the `climt_fv` wheel) holds the cases, the diagnostics, the CAM-FV reference bars and a runner. Tests in `tests/validation/` run the cases fresh behind a `validation` pytest marker that the default run deselects, and each run writes a results JSON from which `python -m validation.report` builds a markdown report.

**Tech Stack:** Python 3.10, NumPy 2.2, netCDF4 1.7 and matplotlib 3.10 (validation only), pytest. Conda env `climt`. Optional: gfortran (`/opt/homebrew/bin/gfortran`) for the terminator cross-check.

**Spec:** `docs/superpowers/specs/2026-12-13-climt-fv-validation-design.md` (approved 2026-12-13). Read it before any task; section numbers below are its own.

## Global Constraints

- Branch `feature/validation-suite` from `main` (63cd9ca). Commit after every task; never commit to `main`.
- `import climt_fv` must not import `validation`, `netCDF4`, `matplotlib`, `jax`, `scipy` or `numba`. `validation` may import `netCDF4` and `matplotlib`, never `scipy`.
- Float64 throughout. NumPy only (no JAX) in `validation/`.
- "Ours" is one fixed configuration (spec §5.2): `scheme="centred4"`, `limiter="monotone"` against CAM-FV "sp", `limiter="positive"` against CAM-FV "un". No per-test scheme choice.
- Winds evaluated analytically at t = (n + ½)Δt; sweep order alternates (`reverse = bool(n % 2)`).
- Resolution map (spec §5.2): CAM-FV Δλ → Gauss–Legendre L: 2.0→90, 1.5→120, 1.25→144, 1.0→180, 0.75→240, 0.5→360, 0.25→720, 0.125→1440.
- Pass rule (spec §5.5): relative tolerance 1e-3 on published numbers; exact-zero bars need ours ≤ 1e-14 (normalised); figure read-offs use factor 1.25 and can come out "inconclusive", which fails. Never `xfail` a comparison.
- Every CAM-FV number lives in `validation/reference/camfv.csv` with a `source` naming file+column, table+cell, or figure+read-off.
- Each case and diagnostic docstring cites the source paper's equation numbers.
- Paper texts for this execution (not in the repo; re-fetch from the URLs in spec §8 if missing): `/private/tmp/claude-501/s/303419028026/scratchpad/lauritzen2014/{gmdd.txt,kent2014.txt,terminator.txt}`. Unpacked supplements: `…/scratchpad/lauritzen2014/supp/suppl/` and `…/scratchpad/terminator_dl/x/`. LSPT2012 (GMD 5, 887–901) is open access at https://gmd.copernicus.org/articles/5/887/2012/; its flows and initial conditions are already coded, with equation numbers, in `tests/test_sphere_transport.py`.

## Review Focus

1. A configuration whose Courant numbers fail `check_courant` (meridional |c| ≥ 1, crossed departure points): the run must record `status="not runnable"` with the `ValueError` text and the test must fail with that message, not crash the session or skip. Test in Task 4.
2. Orientation of CAM-FV's files (row order, longitude origin, pole rows, which column is χ and which ξ): a transposed read still yields plausible numbers. Test in Task 3 pins a known asymmetric feature.
3. Degenerate normalisations: φmin/φmax when max q0 = min q0, norms when the exact field is identically zero. Must raise `ValueError`, not return inf/NaN. Test in Task 2.
4. A results file written from an uncommitted tree must not be attributed to a clean commit: the file name carries `-dirty`. Test in Task 4.
5. A malformed bar (read-off factor ≤ 1, unknown `better`, NaN value) must raise in `load_bars`, not pass everything. Test in Task 1.

---

### Task 1: Package scaffold, pytest tier, vendored reference data, bar loader and judge

**Files:**
- Create: `validation/__init__.py`, `validation/reference.py`, `validation/reference/camfv.csv` (header only for now), `validation/reference/lauritzen2014/` (vendored files + `README.md`), `validation/reference/terminator2015/chemistry.F90` + `README.md`
- Create: `tests/validation/__init__.py`, `tests/validation/test_reference.py`
- Modify: `pyproject.toml` (`[tool.pytest.ini_options]`), `tests/test_import_hygiene.py`

**Interfaces:**
- Produces:
  - `validation.reference.REFERENCE_DIR: pathlib.Path`
  - `@dataclass(frozen=True) class Bar` with fields `suite: str, test: str, quantity: str, resolution_deg: float, cn: float | None, variant: str ("sp"|"un"), time: str, value: float, better: str, tolerance: str, source: str`
  - `load_bars(path: Path | None = None, *, suite: str | None = None) -> list[Bar]`
  - `judge(ours: float, bar: Bar) -> str` returning `"pass" | "fail" | "inconclusive"`
  - CSV columns, in order: `suite,test,quantity,resolution_deg,cn,variant,time,value,better,tolerance,source`
  - `better` ∈ {`lower`, `magnitude` (closer to 0), `zero` (ours ≤ 1e-14), `toward100`, `threshold` (ours ≤ value)}; `tolerance` ∈ {`rel:1e-3`, `factor:<f>` with f > 1}

- [ ] **Step 1: Licence check and vendoring.** Read the GMD licence statement for both supplements (gmd-7-105-2014 and gmd-8-1299-2015; GMD articles and supplements are CC BY). If it does not permit redistribution, stop and report BLOCKED. Otherwise copy into `validation/reference/lauritzen2014/`: `conv/data/conv-CAM-FV-*.dat`, `lf/data/lf-camfv-*.dat`, `scatter/data/mix-CAM-FV-*.dat`, `contour/data/rough-CAM-FV-*.nc`, `histogram/all.txt` and the five `histogram/*.gp` scripts, keeping the supplement's sub-paths. Copy `chemistry.F90` into `terminator2015/`. Each `README.md` states the paper, DOI, supplement file name, download date 2026-12-13, licence, and that the files are unmodified.

- [ ] **Step 2: Write the failing tests** in `tests/validation/test_reference.py`:
  - `test_vendored_files_present`: the 3 conv, 9 lf, 4 mix, 8 rough files and `all.txt` exist; total size < 10 MB.
  - `test_load_bars_parses_row` (tmp CSV with one row `1,1a,l2,1.0,1.2,sp,T,2.659e-2,lower,rel:1e-3,conv-CAM-FV-sp-gs-cfl1.2.dat col2`) → one `Bar` with `value == 2.659e-2`, `cn == 1.2`.
  - `test_load_bars_rejects_malformed`: `pytest.raises(ValueError)` for `better=sideways`, `tolerance=factor:1.0`, `value=nan`, a missing `source`.
  - `test_judge_rules`: with `rel:1e-3`, `lower`, value 1.0 → ours 1.0005 pass, 1.002 fail; `magnitude`, value −0.13 → ours 0.12 pass, −0.14 fail; `zero` → 1e-15 pass, 1e-13 fail; `toward100`, value 89.46 → 95 pass, 80 fail, 110 fail; `threshold`, value 0.033 → 0.033 pass, 0.0331 fail; `factor:1.25`, `lower`, value 1e-3 → 7.9e-4 pass, 1.1e-3 inconclusive, 1.3e-3 fail.

- [ ] **Step 3: Run** `conda run -n climt python -m pytest tests/validation/test_reference.py -v` → FAIL (module not found).

- [ ] **Step 4: Implement `validation/reference.py`** (`Bar`, `load_bars`, `judge`). For `factor:f` with `lower`: pass if ours < value/f, fail if ours > value·f, else inconclusive.

- [ ] **Step 5: pytest tier.** In `pyproject.toml` add markers `"validation: full validation against published CAM-FV results (spec 2026-12-13)"` and `"validation_quick: coarsest-resolution subset of validation"`, and `addopts = "-m 'not validation and not validation_quick'"`. `tests/validation/test_reference.py` itself carries no marker (it is fast and runs by default).

- [ ] **Step 6: Import hygiene.** Extend the subprocess check in `tests/test_import_hygiene.py` so the tuple of forbidden modules is `('jax','scipy','numba','validation','netCDF4','matplotlib')`.

- [ ] **Step 7: Run** `conda run -n climt python -m pytest -q` → all pass, 0 validation tests selected; `conda run -n climt python -m pytest tests/validation/test_reference.py -v` → PASS.

- [ ] **Step 8: Commit** `feat(validation): scaffold, vendored CAM-FV reference files, bar loader and judge`.

---

### Task 2: Field diagnostics (norms, φ, filaments, rates, minimal resolution)

**Files:**
- Create: `validation/diagnostics.py`, `tests/validation/test_diagnostics.py`

**Interfaces:**
- Produces (all NumPy, `area` = cell areas broadcastable to the field):
  - `normalised_norms(q, q_exact, area) -> dict[str, float]` keys `l1, l2, linf` (LSPT2012's normalised norms; cite its equation numbers)
  - `phi_extrema(q, q0) -> tuple[float, float]` returning `(phi_min, phi_max)` with φmin = (min q − min q0)/(max q0 − min q0), φmax = (max q − max q0)/(max q0 − min q0) (confirm against LSPT2012 and cite)
  - `filament_lf(q, q0, area, taus) -> np.ndarray` ℓ_f(τ) = 100·A(τ, q)/A(τ, q0), A(τ, f) = Σ area where f ≥ τ (LSPT2012; cite; A(τ, q0) = 0 → NaN for that τ)
  - `convergence_rate(dlambda_deg, err) -> float` least-squares slope of log err on log Δλ over all points given
  - `minimal_resolution(dlambda_deg, l2, threshold=0.033) -> float` log–log linear interpolation of Δλ at which l2 crosses `threshold`; NaN if it never does

- [ ] **Step 1: Write the failing tests:**
  - `test_norms_zero_for_exact`: q = q0 → all three 0.
  - `test_norms_scaled_field`: q = 1.1·q0 → l1 = l2 = linf = 0.1 (rtol 1e-12).
  - `test_norms_area_weighting`: two-cell field, areas (1, 3), q0 = (1, 1), q = (2, 1) → l1 = 0.25.
  - `test_phi_extrema_signs`: q0 ∈ [0.1, 1.0]; q = q0 with max lowered to 0.9 and min unchanged → (0.0, −1/9).
  - `test_phi_rejects_constant_q0`: `pytest.raises(ValueError)`.
  - `test_norms_reject_zero_exact`: q_exact ≡ 0 → `ValueError`.
  - `test_filament_exact_is_100`: q = q0 (cosine bells on L = 32 GL grid) → 100 for every τ in 0.1…0.9.
  - `test_filament_scaled`: q = 0.1 + 0.5·(q0 − 0.1) → ℓ_f(τ) computed by hand from A(τ) on the same grid (rtol 1e-12).
  - `test_rate_recovers_power_law`: err = 3·Δλ² at Δλ = 2, 1, 0.5 → 2.0.
  - `test_rate_on_camfv_files_reported`: reading `conv-CAM-FV-sp-gs-cfl0.2.dat` (columns Δλ, l2, linf) → l2 rate 1.58 ± 0.01 and linf 1.23 ± 0.01 (the builder review's values; this pins the fit rule, it is not a gate on CAM-FV's published 1.6/1.2).
  - `test_minimal_resolution_interpolates`: l2 = 0.066 at 2°, 0.0165 at 1° → 1.414° (rtol 1e-3).

- [ ] **Step 2: Run** `conda run -n climt python -m pytest tests/validation/test_diagnostics.py -v` → FAIL.

- [ ] **Step 3: Implement** the five functions in `validation/diagnostics.py`, plus `read_conv_file(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]` (Δλ, l2, linf).

- [ ] **Step 4: Run** the same command → PASS.

- [ ] **Step 5: Commit** `feat(validation): field diagnostics with analytic checks`.

---

### Task 3: Mixing diagnostics and slotted-cylinder bounds, checked on CAM-FV's own fields

**Files:**
- Create: `validation/mixing.py`, `validation/camfv_files.py`, `tests/validation/test_mixing.py`

**Interfaces:**
- Consumes: `REFERENCE_DIR`, `load_bars` (Task 1).
- Produces:
  - `mixing_diagnostics(chi, xi, area) -> tuple[float, float, float]` returning `(lr, lu, lo)` per Lauritzen & Thuburn (2012) as restated in Kent et al. (2014) Appendix C (`kent2014.txt` line ≈ 950); the correlation is ξ = −0.8χ² + 0.9 for χ ∈ [0.1, 1] (confirm the constants from LSPT2012 and cite)
  - `read_mix_file(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning `(chi, xi, area)`; the file holds (χ, ξ) pairs on CAM-FV's regular grid, longitude varying fastest, pole rows as half cells; reconstruct `area` from the row count
  - `read_rough_file(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning `(lat, lon, q)` from the netCDF, rows south-to-north after reading

- [ ] **Step 1: Write the failing tests:**
  - `test_mixing_zero_on_curve`: points exactly on ξ = −0.8χ² + 0.9 → (0, 0, 0).
  - `test_mixing_overshoot_only`: one point outside the range box, rest on the curve → lr = lu = 0, lo > 0 equal to the hand-computed value.
  - `test_mix_file_orientation`: `read_mix_file(mix-CAM-FV-dx1.5-sp-CFL1.2.dat)` gives 29040 points, all χ in [0.1 − 1e-6, 1 + 1e-6], and `area` summing to 1 (normalised) within 1e-12.
  - `test_mixing_reproduces_camfv` (parametrised over dx ∈ {1.5, 0.75}, CN ∈ {0.2, 1.2}): ours equals `all.txt` (row 10 for CN 0.2, row 13 for CN 1.2; columns 29–31 at 1.5°, 52–54 at 0.75°) to 3 significant figures. Where it does not, recompute with χ, ξ perturbed by ±½ of their last printed digit (two seeded draws plus the two extremes) and assert the published value lies in [min, max] of those recomputations; the test records which path it took.
  - `test_rough_file_bounds`: for each `rough-CAM-FV-*.nc`, min ≥ 0.1 − 0.05 and max ≤ 1.0 + 0.05 (sanity of orientation and units), and the field's slot (a known zero-gradient strip, LSPT2012 eq. 12) lies on the expected side of the cylinder centre.

- [ ] **Step 2: Run** `conda run -n climt python -m pytest tests/validation/test_mixing.py -v` → FAIL.

- [ ] **Step 3: Implement** `validation/mixing.py` and `validation/camfv_files.py`.

- [ ] **Step 4: Run** → PASS. If `test_mixing_reproduces_camfv` cannot pass by either path, stop and report DONE_WITH_CONCERNS with the numbers: per spec §5.4 that blocks every mixing comparison.

- [ ] **Step 5: Commit** `feat(validation): mixing diagnostics reproduced on CAM-FV's published fields`.

---

### Task 4: Runner, results file and 2-D case library

**Files:**
- Create: `validation/cases/__init__.py`, `validation/cases/lauritzen2012.py`, `validation/run.py`, `validation/results/.gitkeep`, `tests/validation/test_run.py`

**Interfaces:**
- Consumes: `climt_fv.LatLonGrid`, `climt_fv.split_sweeps`; diagnostics (Tasks 2–3).
- Produces:
  - `lauritzen2012.PERIOD = 12 * 86400.0`
  - `nondivergent_winds(lon, lat, t, R)`, `divergent_winds(lon, lat, t, R)` → `(u, v)` (LSPT2012 eqs. 18–19, 21–22; move from `tests/test_sphere_transport.py` and import them back there so there is one copy)
  - `gaussian_hills`, `cosine_bells`, `slotted_cylinders`, `correlated_cosine_bells(psi)` (same move; add the correlated tracer, cite its equation)
  - `GL_L: dict[float, int]` the resolution map of Global Constraints
  - `steps_per_period(dlambda_deg: float, cn: float) -> int`: published values `{(1.5, 0.2): 2400, (1.5, 1.2): 480, (0.75, 0.2): 7200, (0.75, 1.2): 960}` win; otherwise `round(N15[cn] * 1.5 / dlambda_deg)` with `N15 = {0.2: 2400, 0.8: 720, 1.2: 480}` (spec §5.2; 720 holds CN 0.8 at the CN 1.2 step's implied Courant number scaled by 1.2/0.8)
  - `@dataclass class Run2D: case: str, flow: str ("nondivergent"|"divergent"), dlambda_deg: float, cn: float, variant: str, until: float (fraction of PERIOD), tracers: tuple[str, ...], steps: int | None = None` (`steps` overrides `steps_per_period`, for tests)
  - `run_2d(cfg: Run2D) -> dict` returning `{"status": "ok"|"not runnable", "reason": str, "fields": {name: q}, "initial": {name: q0}, "grid": LatLonGrid, "cmax": {"x": float, "y": float}, "wall_s": float}`; catches `ValueError` from the library's Courant checks into `status="not runnable"`
  - `results_path(root: Path) -> Path` = `validation/results/<short-sha>[-dirty].json`; `append_result(record: dict, path: Path) -> None`

- [ ] **Step 1: Write the failing tests:**
  - `test_steps_rule`: `steps_per_period(1.5, 0.2) == 2400`, `(0.75, 0.2) == 7200`, `(1.0, 1.2) == 720`, `(0.25, 0.8) == 4320`.
  - `test_moved_cases_unchanged`: the moved functions give the same arrays as before the move on an L = 16 grid (compare against values saved in the test from the current `tests/test_sphere_transport.py` functions before editing it).
  - `test_correlated_bells_on_curve`: correlated field satisfies ξ = −0.8χ² + 0.9 pointwise.
  - `test_run_2d_returns_initial_after_zero_time`: `until=0` → fields equal initial.
  - `test_run_2d_not_runnable`: a config forced to meridional |c| > 1 (e.g. `Run2D(..., dlambda_deg=0.125, cn=1.2, steps=10)`) → `status == "not runnable"` and `"Courant"` or `"departure"` in `reason`.
  - `test_results_path_dirty`: in a tmp git repo with an uncommitted file, the name ends `-dirty.json`.
  - `test_monotone_keeps_bounds_small`: cosine bells, L = 32, `variant="sp"`, one period → min ≥ 0.1 − 1e-14·0.9 and max ≤ 1.0 + 1e-14·0.9.

- [ ] **Step 2: Run** `conda run -n climt python -m pytest tests/validation/test_run.py tests/test_sphere_transport.py -v` → new tests FAIL, old ones still PASS.

- [ ] **Step 3: Implement**, moving the case functions and pointing `tests/test_sphere_transport.py` at them. Winds go to faces with `grid.faces_from_centres(..., order=4)` and to Courant numbers with `grid.courant_x/courant_y` (spec §6, my suggestion adopted: interpolated face winds). Air mass is `grid.cell_measure` (δp ≡ 1).

- [ ] **Step 4: Run** the same command → PASS; then `conda run -n climt python -m pytest -q` → PASS.

- [ ] **Step 5: Commit** `feat(validation): 2-D cases, time-step rule and runner`.

---

### Task 5: Suite 1 — Lauritzen et al. (2014) bars and tests

**Files:**
- Create: `validation/reference/build_camfv.py`, `tests/validation/test_lauritzen2014.py`
- Modify: `validation/reference/camfv.csv`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `build_camfv.suite1_rows() -> list[dict]` (CSV rows from the vendored files); `camfv.csv` rows with `suite="1"` and `test` ∈ {`1a`, `1b`, `1c`, `1d`, `1e`, `1f`}.

Bars (spec §5.3, with the `all.txt` column meanings from the `.gp` scripts; record script and line in `source`):
- 1a: every (Δλ, l2) and (Δλ, linf) row of the three `conv-CAM-FV-sp-gs-cfl*.dat` files, `better=lower`, `variant=sp`, `time=T`. Rates are not bars.
- 1b: `quantity=l2`, `value=0.033`, `better=threshold`, at (0.5°, CN 0.2) and (0.75°, CN 1.2), cosine bells.
- 1c: each (τ, ℓ_f) pair of `lf-camfv-dx{1.5,0.75}-sp-cfl{0.2,1.2}.dat` with τ ≤ 0.8 where ℓ_f > 0, `better=toward100`, `time=T/2`. The `un` files are placeholders (all 1.0) and give no bars.
- 1d: min and max of each `rough-CAM-FV-dx{1.5,0.75}-sp-CFL{0.2,1.2}.nc` field, converted to φmin/φmax against the slotted-cylinder range [0.1, 1.0], `better=magnitude`.
- 1e: ℓr, ℓu, ℓo from `all.txt` rows 10/13, columns 29–31 (1.5°) and 52–54 (0.75°), `better=lower` (`zero` where the value is exactly 0), `time=T/2`.
- 1f: ℓ2 and linf from columns 22/23 (`lower`) and the φ pair from columns 24/25 read as (φmax, φmin) (`magnitude`), 1.5°, CN 0.2 and 1.2, divergent flow, cosine bells, `time=T`. Before writing them, confirm the reading against LSPT2012's φ definitions and record the confirmation in `source`.

- [ ] **Step 1: Write the failing tests** in `tests/validation/test_lauritzen2014.py`:
  - `test_camfv_csv_reproducible` (no marker): `build_camfv.suite1_rows()` equals the committed suite-1 rows.
  - `test_suite1(bar)` parametrised over `load_bars(suite="1")`, marked `validation`; ids `"{test}-{quantity}-{resolution_deg}-cn{cn}-{variant}"`. Each param runs (or reuses, via a module-level cache keyed by `Run2D`) the matching case, computes the quantity with the Task 2–3 diagnostic, appends a results record `{"bar": asdict(bar), "ours": x, "verdict": v, "cmax": …, "wall_s": …}`, and asserts `v == "pass"` with message `f"ours {x:.4g} vs CAM-FV {bar.value:.4g} ({bar.source})"`. A `not runnable` run fails with its reason.
  - `validation_quick` marker on the params with the coarsest resolution of each test.

- [ ] **Step 2: Run** `conda run -n climt python -m pytest tests/validation/test_lauritzen2014.py -k reproducible -v` → FAIL; implement `build_camfv.py`, write the rows, rerun → PASS.

- [ ] **Step 3: Run the quick tier** `conda run -n climt python -m pytest -m validation_quick tests/validation/test_lauritzen2014.py -v` and record pass/fail counts and wall time in the commit message. Failures are findings, not blockers for this task.

- [ ] **Step 4: Commit** `feat(validation): Lauritzen et al. 2014 suite with CAM-FV bars`.

---

### Task 6: DCMIP 2012 cases (Kent et al. 2014) on height levels

**Files:**
- Create: `validation/cases/dcmip2012.py`, `tests/validation/test_dcmip_cases.py`
- Modify: `validation/run.py` (add `Run3D`, `run_3d`)

**Interfaces:**
- Consumes: `LatLonGrid(…, nlev=…)`, `split_sweeps(..., vertical_mass_flux=...)`, `vertical_ffsl` semantics (flux is air mass per step on nlev+1 faces, positive toward increasing level index, zero at both ends).
- Produces:
  - For tests 1-1 and 1-2: `levels(nlev) -> np.ndarray` (heights of layer edges), `density(z) -> np.ndarray`, `winds(lon, lat, z, t) -> (u, v, w)`, `initial_tracers(lon, lat, z) -> dict[str, np.ndarray]` (1-1: q1–q4; 1-2: q1), constants from Kent et al. Tables 2 and 5, each docstring citing the equation numbers in `kent2014.txt`
  - `@dataclass class Run3D: test: str ("1-1"|"1-2"|"1-3"), dlambda_deg: float, nlev: int, dt: float, variant: str`
  - `run_3d(cfg: Run3D) -> dict` with the same keys as `run_2d`; cell air mass = ρ(z_k)·area·Δz_k, vertical mass flux = ρ(z_f)·w·area·Δt on level faces
  - `representable_1_3() -> tuple[bool, str]`: whether terrain-following levels of test 1-3 can be expressed through cell air masses and vertical mass fluxes alone with the library as it is; if not, the reason

- [ ] **Step 1: Write the failing tests:**
  - `test_1_1_air_mass_steady`: on L = 32, nlev = 12, one period, total air mass conserved to rtol 1e-13 and cell air mass within 1e-10 relative of its initial value (the 1-1 flow is non-divergent in ρV).
  - `test_1_1_sum_tracer_initially_one`: (3/10)(q1+q2+q3)+q4 = 1 to 1e-14.
  - `test_1_2_returns`: 1-2 at L = 32, nlev = 15, one period, monotone: q1 l2 error < 0.5 (smoke; the bars come in Task 7).
  - `test_dt_rule`: base Δt is 1800 s at 1°, scaled with Δλ (900 s at ½°, 3600 s at 2°); sensitivity runs at Δt/2 and 2Δt are produced by `Run3D` with `dt` set explicitly.
  - `test_representable_1_3_reports`: returns a bool and a non-empty reason.

- [ ] **Step 2: Run** `conda run -n climt python -m pytest tests/validation/test_dcmip_cases.py -v` → FAIL.

- [ ] **Step 3: Implement.** Confirm the 1800 s base step from Kent et al. 2014, Hall et al. (2016) or the DCMIP 2012 test-case document and cite it in the module docstring; if none states CAM-FV's step, keep 1800 s and say "assumed, CAM-FV default at 1°" in the docstring and in every results record.

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** `feat(validation): DCMIP 2012 tracer cases on height levels`.

---

### Task 7: Suite 2 — DCMIP bars and tests

**Files:**
- Modify: `validation/reference/camfv.csv`, `validation/reference/build_camfv.py` (hand-entered table rows in a `SUITE2_ROWS` list)
- Create: `tests/validation/test_dcmip2012.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 3, 6.
- Produces: `camfv.csv` rows with `suite="2"`.

Bars (Kent et al. 2014; `source` = "Kent et al. 2014 Table N, row, column"):
- 2a (1° L60, t = 12 days): Table 3, l1/l2/linf for q1, q2, q3, q4 and the sum (15 rows; e.g. q1 l2 0.0998). Table 4 mixing at t = 6 days on the five levels around 4900 m: ℓr 1.04e-3, ℓu 2.86e-4 (`lower`), ℓo 0.0 (`zero`).
- 2b (2° L30, 1° L60, ½° L120, t = 24 h): Table 6, nine rows (e.g. l2 0.2047, 0.0536, 0.0159). The rates (1.93/1.84/1.66) are reported only.
- 2c: Tables 8 and 9 rows, only if `representable_1_3()` is true; otherwise one report record with the reason and no test params.

- [ ] **Step 1: Write the failing tests:** `test_suite2_rows_reproducible` (no marker) and `test_suite2(bar)` parametrised as in Task 5 (marker `validation`; the 2° L30 1-2 params also `validation_quick`), plus `test_suite2_dt_sensitivity` (marker `validation`) that runs 2a and 2b at Δt/2 and 2Δt and records them without asserting.

- [ ] **Step 2: Run** the reproducibility test → FAIL; add rows → PASS.

- [ ] **Step 3: Run** `conda run -n climt python -m pytest -m validation_quick tests/validation/test_dcmip2012.py -v`; record counts and wall time in the commit message.

- [ ] **Step 4: Commit** `feat(validation): DCMIP 2012 suite with CAM-FV bars`.

---

### Task 8: Suite 3 — terminator toy chemistry

**Files:**
- Create: `validation/cases/terminator.py`, `tests/validation/test_terminator.py`
- Modify: `validation/reference/camfv.csv`, `validation/reference/build_camfv.py` (`SUITE3_ROWS`)

**Interfaces:**
- Consumes: Tasks 1, 2, 4.
- Produces:
  - `k_rates(lat, lon) -> (k1, k2)`, `initial_state(lat, lon) -> (X, X2)`, `chemistry_step(lat, lon, X, X2, dt) -> (X, X2)` (Lauritzen et al. 2015 eqs.; analytic one-step solution as in `chemistry.F90` `tendency`)
  - `run_terminator(L=144, dt_tracer=900.0, dt_coupling=1800.0, variant="sp") -> dict` with `"lt"` = list of `(day, l2, linf)` for XT = X + 2X₂ every 6 h; transport sub-steps of `dt_tracer` within each coupling step, then one `chemistry_step` of `dt_coupling`

Bars: Fig. 7 read-offs of CAM-FV ℓ2 and ℓ∞ at days 3, 6, 9, 12, `better=lower`, `tolerance=factor:1.25`, `source="Lauritzen et al. 2015 Fig. 7, read-off from the published PDF, log axis"`. Read them off the page image (PDF page 9) and state in the commit message how (pixel positions against the decade gridlines).

- [ ] **Step 1: Write the failing tests:**
  - `test_initial_state_is_steady`: chemistry tendency at the initial state is 0 to 1e-20 at 100 random points (the F90 test program's first check).
  - `test_matches_fortran` (skipped with reason if `shutil.which("gfortran")` is None): compile `chemistry.F90` into a tmp dir, run its test program, and compare every printed number with `initial_state`/`chemistry_step` at the same (lat, lon, dt) to rtol 1e-12.
  - `test_xt_constant_without_transport`: chemistry alone for 12 days → XT unchanged to 1e-14 relative.
  - `test_suite3(bar)` parametrised over `load_bars(suite="3")`, marker `validation`; asserts `judge(...) == "pass"` and reports "inconclusive" distinctly in the message.

- [ ] **Step 2: Run** `conda run -n climt python -m pytest tests/validation/test_terminator.py -v` → FAIL; implement; rerun → non-`validation` tests PASS.

- [ ] **Step 3: Commit** `feat(validation): terminator toy-chemistry test with Fig. 7 bars`.

---

### Task 9: Report

**Files:**
- Create: `validation/report.py`, `validation/__main__.py` (dispatches `report`), `tests/validation/test_report.py`

**Interfaces:**
- Consumes: the results JSON records of Tasks 5, 7, 8.
- Produces: `python -m validation report <results.json>` writes `<results>.md` and PNG figures next to it; `build_report(records: list[dict]) -> str`.

The report has: a header (git sha, date, configuration of §5.2, conda package versions); a summary count of pass/fail/inconclusive/not runnable per suite; one table per test (quantity, resolution, CN, ours, CAM-FV, verdict, source); the reported-only numbers (rates, our interpolated Δλ_m, Δt sensitivity, max Courant numbers); figures: 1a convergence (ours over CAM-FV, log–log), 1c ℓ_f(τ), 1e mixing scatter (ours over CAM-FV's), suite 3 ℓ2(t)/ℓ∞(t) with the read-off points; and, for every non-pass, a "Finding" line left for a human to fill.

- [ ] **Step 1: Write the failing tests:** `test_report_counts` (three fake records → summary counts 1/1/1), `test_report_lists_failures` (a fail record yields a "Finding" line naming its bar), `test_report_writes_figures` (tmp dir, fake 1a records → a PNG exists).

- [ ] **Step 2: Run** → FAIL; implement (matplotlib with the `Agg` backend); rerun → PASS.

- [ ] **Step 3: Commit** `feat(validation): markdown report from results`.

---

### Task 10: Full run and recorded results

**Files:**
- Create: `validation/results/<sha>.json`, `validation/results/<sha>.md` (+ figures), `validation/README.md`
- Modify: `docs/superpowers/specs/2026-12-13-climt-fv-validation-design.md` (a dated "Results" note at the end of §5.6), `README.md` (one paragraph pointing at `validation/README.md`)

- [ ] **Step 1: Run the full tier in the background** on a clean tree: `conda run -n climt python -m pytest -m validation -p no:cacheprovider -q > validation/results/run.log 2>&1`. Runs that would exceed a working day (estimate from the quick tier's per-step cost) are not started; list each with its estimate.

- [ ] **Step 2: Build the report** `conda run -n climt python -m validation report validation/results/<sha>.json` and check it opens with every bar accounted for (count of bars in `camfv.csv` = pass + fail + inconclusive + not runnable + not started).

- [ ] **Step 3: Write `validation/README.md`:** how to run each tier, where results go, the pass rule, and how to add a bar.

- [ ] **Step 4: Commit** `docs(validation): first full validation run`. Report the summary counts and every failure to the user; do not edit code to turn a failure green.

---

## Self-review notes

- Spec coverage: §5.1 layout (Tasks 1–9), §5.2 configuration/time step/resolution (Global Constraints, Tasks 4, 6), §5.3 suites (Tasks 5, 7, 8), §5.4 diagnostic checks (Tasks 2, 3, 8 Fortran), §5.5 pass rule (Task 1 `judge`), §5.6 tiers and report (Tasks 1, 9, 10), §6 builder items (mass fluxes Task 4, DCMIP geometry Task 6, runtime Task 10, overlays Task 9), §7 vendoring and licence (Task 1).
- Not covered by a gate, by design: CAM-FV's published rates and Δλ_m (reported only, spec §5.3–5.4).
