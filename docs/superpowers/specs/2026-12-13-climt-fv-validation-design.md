# climt-fv validation suite against published CAM-FV results — design

**Date:** 2026-12-13
**Status:** approved 2026-12-13 (builder-checked)
**Depends on:** `main` at 0330881 (milestone 1 plus the departure-point Courant numbers)

## 1. Intent

Nothing from climt-fv goes into climt (the GFS tracer adapter, the Codron ocean seam, anything else) until the library has been validated against the standard transport test cases in the literature. This suite comes before all other climt-fv work.

**The bar, set by the user:** on every published diagnostic, climt-fv must match or beat CAM-FV. CAM-FV is NCAR's Lin–Rood (1996) flux-form semi-Lagrangian scheme on a regular latitude–longitude grid. It is the closest published scheme to this library: the same 1-D FFSL family, on the same kind of grid.

The existing 453 tests check the code against itself: oracles, orders, bounds, parity. Three of them use literature cases (Williamson et al. 1992 test 1, Nair & Lauritzen deformational flow, slotted cylinders), but they assert an order or a bound and are never compared with published numbers. This suite adds that comparison.

## 2. Goals, non-goals, anti-goals

**Goals**
- Run three published test suites at CAM-FV's published settings, compute their diagnostics, and compare each number with CAM-FV's:
  1. Lauritzen et al. (2014, GMD 7, 105–145) / Lauritzen et al. (2012, GMD 5, 887–901): the 2-D standard suite.
  2. Kent, Ullrich & Jablonowski (2014, QJRMS 140, 1279–1293): the DCMIP 2012 3-D tracer tests 1-1, 1-2, 1-3.
  3. Lauritzen et al. (2015, GMD 8, 1299–1313): the terminator toy-chemistry test.
- Show that the diagnostic code itself is right before trusting any comparison made with it (§5.4).
- Produce a report that shows our numbers next to CAM-FV's (and the other published schemes', where the data exist), from the same run that passed the assertions.

**Non-goals**
- Tuning the library to win. A failed comparison is a finding, recorded and explained (as the polar cap was), not something to fix inside this project.
- JAX validation. The parity tests (§8 G of the library spec) already tie the JAX path to NumPy; the suite runs on NumPy.
- Comparing against schemes other than CAM-FV as pass/fail. Other schemes appear in the report for context only.
- HEALPix, milestone 2 features, or the GFS adapter.

**Anti-goals** (would make this a failure even if every test passed)
- A comparison that is not like for like: limited against unlimited, a different time step, a coarser or finer grid, a different diagnostic definition.
- A "beats CAM-FV" result produced by a diagnostic coded differently from the paper's.
- Validation dependencies (netCDF, xarray, matplotlib, scipy) leaking into `climt_fv` itself. Import hygiene (§8 I of the library spec) must still hold.
- Reference numbers in the repo with no record of where each came from.

## 3. Constraints

- NumPy, float64. Library code under test is the public API (`LatLonGrid`, `split_sweeps`, `ffsl_sweep`, `vertical_ffsl`, the grid's `courant_x`/`courant_y`).
- Grids are s2fft Gauss–Legendre samplings, nlon = 2L − 1. CAM-FV used regular latitude–longitude grids. Resolution is matched by the paper's measure, the mean zonal spacing Δλ = 360°/nlon at the equator (§5.2).
- The full suite takes much longer than the default `pytest` run (the 3-D cases at 0.5° may take hours). It must not slow the default run.
- Reference data from the GMD supplements are vendored into the repo (user's decision, §7); the builder confirms the journal's licence allows it first.

## 4. Approaches considered (chosen: C)

| Option | What it is | Trade-off |
|---|---|---|
| A. Pytest only | `tests/validation/`, behind a marker; each test runs a case and asserts against a CAM-FV number stored with its source. | Simplest. But the only output is pass/fail; seeing our numbers next to CAM-FV's means rerunning. |
| B. Runner and report; pytest reads stored results | `python -m validation run …` writes a results file and a report; pytest checks the committed results. | Best view of the comparison, but results go stale: a code change fails nothing until someone reruns. |
| **C. Shared library, fresh runs, report from the same run** (chosen 2026-12-13) | A `validation/` package holds cases and diagnostics. The pytest tier runs the cases fresh and asserts; the same run writes the results the report is built from. | A little more than A. It is the only option that checks both the comparison and the measuring tool: the diagnostics are first fed CAM-FV's own published output fields and must reproduce CAM-FV's published diagnostic values (§5.4). |

## 5. Design

### 5.1 Layout

```
validation/                      # in the climt-fv repo, not in the climt_fv wheel
  cases/                         # initial conditions, winds, mass fluxes, settings; one module per paper
    lauritzen2012.py             # the non-divergent and divergent flows of LSPT2012, hills, bells, slotted cylinders, correlated tracers
    dcmip2012.py                 # Kent et al. 2014 tests 1-1, 1-2, 1-3
    terminator.py                # Lauritzen et al. 2015 forcing and initial state
  diagnostics.py                 # normalised l1/l2/l∞, φmin/φmax, convergence-rate fit, Δλ_m,
                                 # filament ℓ_f(τ), mixing ℓ_r/ℓ_u/ℓ_o — each docstring cites the paper's equation
  run.py                         # run one case at one configuration → a results record
  report.py                      # results → markdown report with tables and figures
  reference/
    camfv.csv                    # every CAM-FV number used as a bar, one row each (§5.5)
    lauritzen2014/               # vendored CAM-FV files from the GMD supplement (≈ 8 MB) + README with licence
    terminator2015/              # chemistry.F90 from the GMD supplement + README
tests/validation/
  test_diagnostics.py            # §5.4: diagnostics reproduce CAM-FV's published values from its own fields
  test_lauritzen2014.py
  test_dcmip2012.py
  test_terminator.py
```

`validation/` may import netCDF/xarray/matplotlib; `climt_fv` still may not. The import-hygiene test is extended to check that importing `climt_fv` does not import `validation`.

### 5.2 Configurations: matching CAM-FV like for like

**Which configuration is "ours"** (my call, after the builder review). One fixed configuration throughout, no per-test choice: `scheme="centred4"` (whose unlimited edges are PPM's, library spec §8 J) with `limiter="monotone"` against CAM-FV's shape-preserving runs, and with `limiter="positive"` against its unlimited ones. That is CAM-FV's own reconstruction, so the comparison tests the 2-D combination, the grid and the time stepping, not a different polynomial. Picking the best scheme per test would be the cherry-picking §2 rules out. The report may add WENO5-Z as context, never as a verdict.

Each comparison fixes four things to CAM-FV's published values:

1. **Resolution.** The Gauss–Legendre grid whose equatorial Δλ = 360°/(2L − 1) is nearest CAM-FV's: L = 90 (2.01°), 120 (1.51°), 180 (1.00°), 240 (0.751°), 360 (0.501°), 720 (0.250°), 1440 (0.125°). The report shows our Δλ and theirs side by side.
2. **Time step** (rule is my call, after the builder review). Where CAM-FV's Δt is published, use it as a fraction of the period T (Lauritzen et al. 2014, app. A1: T/2400 and T/480 at 1.5°, T/7200 and T/960 at 0.75°, for CN ≈ 0.2 and ≈ 1.2). Elsewhere (the other convergence resolutions, CN 0.8, DCMIP) there is none, and the published ones are not mutually consistent: with CN = u_max·Δt/Δx at the equator (LSPT2012 eq. 24), T/7200 at 0.75° is CN ≈ 0.15, not 0.2. The rule: hold LSPT2012's CN at its nominal value (0.2, 0.8, 1.2), anchored on the 1.5° steps (Δt ∝ Δλ from T/2400 and T/480), rounded to a whole number of steps per period. For DCMIP, Kent et al. (2014) give no Δt: use 1800 s at 1°, scaled with Δλ, which I believe is CAM-FV's usual step at 1° (the builder confirms it from Kent et al., Hall et al. 2016 or the DCMIP 2012 documents and records the source), and also run Δt/2 and 2Δt as a reported sensitivity; the verdict is taken at the base Δt. We record our own maximum zonal and meridional Courant numbers in every run; they differ from CAM-FV's because the grids differ near the poles.
3. **Shape preservation.** Our monotone-limited sweeps are compared with CAM-FV's shape-preserving ("sp") runs, and our unlimited (positive only, or no limiter where the library allows) with CAM-FV's unlimited ("un") runs, where those exist. Lauritzen et al. (2014) report mostly sp data for CAM-FV.
4. **Diagnostic definition and time.** As in the paper, with equation numbers in the docstring.

Winds are evaluated analytically at n + ½, as CAM-FV's runs did (Lauritzen et al. 2014, §3.1.3), and passed to the grid's departure-point Courant numbers. Sweep order alternates every step.

### 5.3 The test cases and CAM-FV's numbers

**Suite 1 — Lauritzen et al. (2014), 2-D, Nair–Lauritzen flows, T = 12 days.** "Non-divergent" below is the deformational flow with zonal translation of LSPT2012 eqs. (18)–(19), the one `examples/deformational_flow.py` uses; "divergent" is LSPT2012's divergent flow (Lauritzen et al. 2014, §3.6). The builder takes both from LSPT2012 and cites its equation numbers. CAM-FV reference values come from the supplement (`gmd-7-105-2014-supplement.zip`): `conv/data/conv-CAM-FV-sp-gs-cfl{0.2,0.8,1.2}.dat`, `lf/data/lf-camfv-*.dat`, `scatter/data/mix-CAM-FV-*.dat`, and the summary table `histogram/all.txt` (rows 10 and 13). Column meanings of `all.txt` come from the supplement's gnuplot scripts: 3/4 Δλ_m un/sp; 5/6 and 7/8 κ₂/κ∞ un and sp; 18–21 and 22–25 divergent-flow ℓ₂, ℓ∞, φmin, φmax un and sp at 1.5°; 26–28 and 29–31 mixing ℓ_r, ℓ_u, ℓ_o un and sp at 1.5°; 49–54 the same at 0.75°; 79/80 the τ at which ℓ_f ≈ 80 at 1.5°. The builder confirms every column against the scripts and records the script and line in `camfv.csv`.

| Test | Set-up | CAM-FV bar (sp unless noted) |
|---|---|---|
| 1a Convergence | Gaussian hills, non-divergent, 2° → 0.125° | ℓ₂, ℓ∞ at each resolution for CN 0.2, 0.8, 1.2 (e.g. CN 1.2: ℓ₂ = 2.659e-2 at 1°, 1.789e-3 at 0.25°). The fitted rates κ₂ (1.6, 1.9) are reported, not used as a bar: no single fitting rule reproduces both published values from CAM-FV's own files (§5.4), and a scheme with lower error everywhere can still have a lower rate |
| 1b "Minimal" resolution | cosine bells, non-divergent | CAM-FV's Δλ_m = 0.5° (CN 0.2), 0.75° (CN 1.2) are its run resolutions, and its cosine-bell errors are not in the supplement. Bar: our ℓ₂ ≤ 0.033 on the GL grid nearest that resolution (L = 360 at CN 0.2, L = 240 at CN 1.2). Our own interpolated Δλ_m is reported |
| 1c Filaments | cosine bells, non-divergent, 1.5° and 0.75° | ℓ_f(τ) curves; CAM-FV's unlimited files hold placeholder 1.0 values, so only sp is compared |
| 1d Slotted cylinders | non-divergent | CAM-FV's fields at t = T/2 (`contour/data/rough-CAM-FV-*.nc`) → its min/max overshoots |
| 1e Mixing | correlated cosine bells, non-divergent, 1.5° and 0.75° | ℓ_r, ℓ_u, ℓ_o (e.g. CN 1.2, 1.5°: 1.29e-3, 7.85e-5, 1.95e-4) |
| 1f Divergent flow | divergent, cosine bells, same Δt as 1b, 1.5° | ℓ₂, ℓ∞, φmin, φmax (e.g. CN 1.2: ℓ₂ = 6.64e-2, ℓ∞ = 1.21e-1). The φ columns of `all.txt` are identified from LSPT2012's definitions, not from the gnuplot labels: for a shape-preserving scheme the peak-loss value is negative and the undershoot value near 0, and the data read that way only if columns 24/25 (and 20/21) are (φmax, φmin), the reverse of `div.gp`'s labels. The builder confirms this against LSPT2012 and records it |

**Suite 2 — Kent et al. (2014), DCMIP 2012 tracer tests.** CAM-FV numbers are in the paper's tables (author PDF: climate.ucdavis.edu/pubs/KUJ2013QJRMS.pdf). CAM-FV ran these with a floating Lagrangian vertical coordinate remapped to fixed levels (Lin 2004); climt-fv uses an Eulerian vertical FFSL sweep. The comparison is of outcomes on the same test, not of methods.

| Test | Set-up | CAM-FV bar |
|---|---|---|
| 2a Test 1-1, 3-D deformational flow | 1° L60, 12 days, tracers q1–q4 | Table 3: normalised ℓ₁/ℓ₂/ℓ∞ for each tracer and for (3/10)(q1+q2+q3)+q4 (e.g. q1: 0.1210/0.0998/0.1923); Table 4: mixing ℓ_r = 1.04e-3, ℓ_u = 2.86e-4, ℓ_o = 0.0 (five levels around 4900 m, t = 6 days) |
| 2b Test 1-2, Hadley-like circulation | 2° L30, 1° L60, ½° L120, 24 h | Table 6: ℓ₁/ℓ₂/ℓ∞ per resolution (ℓ₂: 0.2047, 0.0536, 0.0159) and rates (1.93/1.84/1.66) |
| 2c Test 1-3, thin clouds over orography | 1° L60; q4 at L30/L60/L120 | Tables 8 and 9 |

Test 1-3 needs terrain-following levels. If the library cannot represent them through cell air masses and vertical mass fluxes alone, 2c is reported as not run, with the reason, and becomes a milestone item; the rest of suite 2 does not wait for it.

**Suite 3 — terminator toy chemistry (Lauritzen et al. 2015).** Two reacting species advected by the Nair–Lauritzen deformational flow for 12 days. The diagnostic is ℓ₂(t) and ℓ∞(t) of the total XT = X + 2X₂, which should stay constant (their eq. 18 and §5). CAM-FV ran at 0.9° × 1.25° (192 × 288), tracer step 900 s, chemistry added once per 1800 s coupling step (their §4); we run on L = 144 (Δλ = 1.25°) with the same steps and the same coupling: transport sub-steps, then the chemistry tendency once per coupling step.

CAM-FV's values exist only as the curves of Fig. 7, on a log axis: ℓ₂ rises from about 1e-3 to 2e-3, ℓ∞ lies between about 3e-2 and 1e-1. The final supplement (downloaded 2026-12-13) holds no CAM-FV numbers: only CAM-SE output (`xtm.nc`), an animation of CAM-FV, and the forcing code `chemistry.F90`. So the bar is read off Fig. 7 at days 3, 6, 9 and 12, with a reading uncertainty of a factor 1.25 (a quarter of a decade's minor spacing, recorded in `camfv.csv` with the read-off method). A day passes only if ours < CAM-FV's / 1.25; otherwise it is "inconclusive", which fails (§5.5). The forcing follows the paper's equations; `chemistry.F90` (vendored, 5 KB) is the cross-check: our forcing must match its test program's output to rounding.

### 5.4 Checking the diagnostics first

Before any comparison, `tests/validation/test_diagnostics.py` checks each nontrivial diagnostic:

- **Mixing ℓ_r, ℓ_u, ℓ_o** (Lauritzen & Thuburn 2012). Feed CAM-FV's published scatter data (`mix-CAM-FV-dx{1.5,0.75}-sp-CFL{0.2,1.2}.dat`) through our code; it must reproduce `all.txt` columns 29–31 and 52–54 to 3 significant figures. Where a value rests on so few points that the printed input precision (≈ 6 digits) moves it, the tolerance comes from that: recompute with the inputs perturbed by half their last printed digit, and the published value must fall inside the resulting range. (The builder review's quick reimplementation matched 5 of 6 values at 1.5°; ℓ_o = 5.98e-10 against 5.78e-10 at CN 0.2 is the one that needs this.)
- **Slotted-cylinder bounds.** Our φmin/φmax on CAM-FV's `rough-*.nc` fields reproduce what the paper reports for them.
- **Filament ℓ_f(τ).** No CAM-FV fields exist for this; check it on analytic cases instead: the exact solution gives ℓ_f = 100 for every τ below the initial maximum; a field uniformly scaled by s gives the value computable by hand.
- **Rate fit.** Not a gate. The builder review found no single rule that reproduces both published CAM-FV rates from its own files (all points: 1.58/1.23 and 1.96/1.56 against 1.6/1.2 and 1.9/1.5; dropping 2°: 1.69 against 1.6). The report states the rule used (least squares in log–log over all resolutions run) and shows CAM-FV's rate recomputed with it next to the published one. Δλ_m has no CAM-FV data to recompute (see 1b).
- **Norm definitions on the sphere.** Area-weighted on our grid; checked on analytic fields against quadrature.

A diagnostic whose check fails blocks every comparison that uses it.

### 5.5 What "match or beat" means

- Each CAM-FV number is a row in `reference/camfv.csv`: suite, test, quantity, resolution, CN or Δt, sp/un, value, source (file and column, or table and cell, or figure and read-off uncertainty), and the direction of better: lower for error norms and mixing ℓ's; closer to 0 for the signed φmin and φmax; closer to 100 for ℓ_f; for 1b, our ℓ₂ ≤ 0.033.
- A test passes when our value is at least as good as CAM-FV's: ours ≤ theirs for lower-is-better quantities, within a relative tolerance of 1e-3 to absorb the three-figure rounding of published numbers. For figure read-offs the tolerance is the stated reading uncertainty, and only a win by more than it counts as a pass; otherwise the result is "inconclusive", which fails.
- Overshoot quantities that CAM-FV reports as exactly 0.0 (e.g. ℓ_o in Table 4) are matched by ours ≤ 1e-14 × the tracer range.
- A failure is never marked `xfail` to get a green run. It stays red and the report carries its explanation, as the spec did for the polar cap. The user decides whether a failure blocks climt.

### 5.6 Running it

- `pytest -m validation` runs the full suite; the default `pytest` run skips it (marker deselected in `pyproject.toml`). A `validation_quick` subset (one resolution per test, the coarsest CAM-FV used) runs in a few minutes, for use before commits that touch transport code.
- Every validation run appends one results record per (case, configuration) to `validation/results/<git-sha>.json`: our numbers, CAM-FV's, pass/fail, Courant numbers, wall time.
- `python -m validation.report <results file>` writes `validation/results/<git-sha>.md`: one table per test (ours, CAM-FV, verdict) and the paper's figures redrawn with our curve over the published schemes' (convergence plots, ℓ_f curves, mixing scatter). The report for the commit that is merged into climt is committed.

## 6. Left to the builder

- Decoding `all.txt` columns beyond those listed in §5.3, and every CAM-FV number's provenance in `camfv.csv`.
- Mass fluxes for the non-divergent flows: from a stream function at cell corners (exactly non-divergent discretely) or from interpolated face winds (as `examples/deformational_flow.py` does). Pick the one that matches what the library's GFS user will do, and say which in the report. My suggestion: interpolated face winds, since that is the realistic path, with the stream-function version as a diagnostic if air mass drifts.
- Air mass, vertical mass flux and level geometry for the DCMIP height-coordinate tests (ρ(z) × cell volume; ρw × face area), and whether test 1-3 is representable (§5.3).
- Runtime: whether the 0.125° and ½° L120 runs need the optional numba kernels or batching; a run that cannot finish in a working day is listed as not run with its estimated cost, not dropped silently.
- Which of the other published schemes to overlay in the report figures.

## 7. Decisions and calls to check

- Settled 2026-12-24 by the user: the filament score ℓ_f counts cells within 1e-12 below a threshold as reaching it. The lowest threshold, 0.10, is the bells' background, where rounding of about 1e-16 decided the score.
- Settled 2026-12-13 by the user: vendor the CAM-FV files (after the builder confirms the GMD licence allows it) rather than fetch them; the terminator supplement was downloaded and holds no CAM-FV numbers (§5.3, suite 3).
- Calls made in this document after the builder review, for the user to check: the fixed configuration (§5.2), the time-step rule including 1800 s for DCMIP (§5.2), κ reported rather than gated (§5.3, §5.4), the 1b replacement bar, the φ column reading (§5.3), and the ℓ_o tolerance (§5.4).

## 8. References

- Kent, J., P. A. Ullrich and C. Jablonowski, 2014: Dynamical core model intercomparison project: Tracer transport test cases. *Q. J. R. Meteorol. Soc.*, 140, 1279–1293.
- Lauritzen, P. H., W. C. Skamarock, M. J. Prather and M. A. Taylor, 2012: A standard test case suite for two-dimensional linear transport on the sphere. *Geosci. Model Dev.*, 5, 887–901.
- Lauritzen, P. H., and J. Thuburn, 2012: Evaluating advection/transport schemes using interrelated tracers, scatter plots and numerical mixing diagnostics. *Q. J. R. Meteorol. Soc.*, 138, 906–918.
- Lauritzen, P. H., et al., 2014: A standard test case suite for two-dimensional linear transport on the sphere: results from a collection of state-of-the-art schemes. *Geosci. Model Dev.*, 7, 105–145. Supplement: gmd-7-105-2014-supplement.zip.
- Lauritzen, P. H., A. J. Conley, J.-F. Lamarque, F. Vitt and M. A. Taylor, 2015: The terminator "toy" chemistry test: a simple tool to assess errors in transport schemes. *Geosci. Model Dev.*, 8, 1299–1313.
- Lin, S.-J., 2004: A "vertically Lagrangian" finite-volume dynamical core for global models. *Mon. Wea. Rev.*, 132, 2293–2307.
- Lin, S.-J., and R. B. Rood, 1996: Multidimensional flux-form semi-Lagrangian transport schemes. *Mon. Wea. Rev.*, 124, 2046–2070.
- Nair, R. D., and P. H. Lauritzen, 2010: A class of deformational flow test cases for linear transport problems on the sphere. *J. Comput. Phys.*, 229, 8868–8887.
