# A compressible finite-volume dycore for deep and shallow atmospheres: design

**Status:** draft for review, 2026-12-23; reviewed the same day against the code, against climt's `AGENTS.md` and
with small prototypes (numbers marked *measured* below). Covers every phase. Phase 0 has two implementation plans
that run in parallel: the refactors (`docs/superpowers/plans/2026-12-23-dycore-phase-0-groundwork.md`) and the
numerics hooks with CI (`docs/superpowers/plans/2026-12-23-dycore-phase-0-numerics-hooks.md`). Both are built and
merged, with CI green (§10 has the record). Each later phase gets its own spec section
review and plan when it starts.

**Readers:** whoever plans and builds a phase, and anyone wiring the dycore into climt.

**Builds on:** the climt-fv design (`2026-12-12-climt-fv-design.md`), the shallow-water design
(`2026-12-13-climt-fv-shallow-water-design.md`), the validation design (`2026-12-13-climt-fv-validation-design.md`)
and the LCS design (`2026-12-14-climt-fv-lcs-mccreary-design.md`).

## 1. Why

climt runs Earth, Mars, Titan, TRAPPIST-1e and hot Jupiters, but its only global dycore is the spectral GFS core:
hydrostatic, shallow and dilute (virtual temperature, fixed R/c_p), with a ln pₛ continuity equation. Three things it cannot do motivate this dycore:

1. **Non-dilute condensibles.** When the condensible is a large part of the air (CO₂ on Mars, which loses about a
   quarter of its surface pressure to the caps each year; steam atmospheres; methane on Titan near saturation),
   condensation removes air mass. The continuity equation needs a sink, ∂ρ/∂t + ∇·(ρu) = −C, and the
   thermodynamics needs the mixture's R, c_p and c_v. Finite volume closes the sink per cell to round-off; a
   spectral ln pₛ equation cannot. This is the main reason for the project.
2. **Deep atmospheres.** A 500 km top on Titan is 19% of its radius, and g falls by 30% over the column; hot-Jupiter
   domains are of order 10% of a. The shallow-atmosphere approximation is wrong there.
3. **Non-hydrostatic dynamics** on small planets and at high resolution.

**The equation sets follow White, Hoskins, Roulstone & Staniforth (2005, QJRMS 131, 2081, doi:10.1256/qj.04.49).**
They call an approximate global model *consistent* if it conserves axial angular momentum, energy and potential
vorticity and its momentum equations have Lagrange's form. With a spherical geopotential, four models pass:

| | hydrostatic or quasi-hydrostatic | non-hydrostatic |
|---|---|---|
| **shallow** (r → a, no cos φ Coriolis, no uw/r, vw/r terms; g constant) | hydrostatic primitive equations (HPE) | shallow non-hydrostatic (NHS) |
| **deep** (full r, full Coriolis vector, all metric terms; g ∝ 1/r²) | quasi-hydrostatic (QHE) | deep non-hydrostatic (NHD) |

The dycore is **one model with two switches, `deep` and `nonhydrostatic`**, where all four settings are consistent
models. The shallow model that keeps the cos φ Coriolis terms (a WRF option) is not consistent; it is kept as a
negative control that must fail the angular-momentum test.

## 2. Goals, non-goals, anti-goals

**Goals**
- The four White et al. models in one code path, selected by two switches.
- Non-dilute condensibles: a mass sink in continuity, mixture thermodynamics, and budgets that close with the
  sink's momentum and enthalpy.
- Mass conserved to round-off in every cell; energy and axial angular momentum drift measured against stated
  bounds, each bound fixed in phase 1.
- One implementation over NumPy and JAX (climt-fv's `xp` rule), jit-able, vmap-able and reverse-mode
  differentiable, float64 only.
- Usable from climt as a dynamical core (`build_gcm(dynamical_core="fv")`, §10 phase 5), and standalone from climt-fv for test cases and
  teaching.
- Every phase ends on a gate that can fail, against a published solution or reference model.

**Non-goals (for now)**
- A quasi-uniform grid before phase 9. Phases 2–8 run on the Cartesian and latitude–longitude grids.
- Terrain before it is needed (Earth and Mars runs with topography come after phase 8, unless a phase needs it).
- A numba path. Added per kernel only if profiling asks, with a parity test (climt-fv design §4.2).
- Moist physics inside the dycore. Condensation is a climt component that reports a rate; the dycore applies it.

**Anti-goals** (failure even if it runs)
- A dry-mass vertical coordinate. It has nothing to stand on when the non-condensing gas is 5% of the air (Mars)
  or 0% (pure steam).
- Separate code per equation set (four models drifting apart).
- A dycore that reads climt, sympl or any planet's constants from module literals.
- A third copy of the run loop, the C-grid operators or a test case.
- A dycore whose energy or angular-momentum budget nobody measures.

## 3. Constraints

- **climt-fv stays independent.** It imports NumPy only at import time; JAX is optional; no climt, sympl, scipy or
  numba at runtime. Pyodide must keep working (pure-Python wheel; `tests/test_import_hygiene.py`).
- **float64 everywhere** on the JAX path (`require_x64`).
- **climt's rules apply at the boundary** (climt `AGENTS.md`): one name per quantity, constants from sympl, one
  writer per field, conservation tests, opt-in defaults, refactors that don't move results.
- **Existing apps keep working, to round-off:** `shallow_water`, `lcs`, the validation suite, the Colab/teaching
  notebooks that use them, and climt's thickness-distribution sea ice
  (`climt/_components/sea_ice_itd/transport.py`), which already calls climt-fv's public functions.

## 4. Approaches

### 4.1 Vertical coordinate and time stepping (chosen: A, total-mass)

| | Approach | For | Against |
|---|---|---|---|
| **A (chosen)** | **Mass-based terrain-following coordinate** (Laprise 1992), generalised to deep atmospheres by Wood & Staniforth (2003, QJ 129, 1289, doi:10.1256/qj.02.153), **on total mass**. WRF-ARW-style split-explicit RK3 with a vertically implicit acoustic step (Klemp, Skamarock & Dudhia 2007). | The hydrostatic and quasi-hydrostatic rungs drop the w equation and diagnose the geopotential, as WRF and HOMME do; Wood & Staniforth's stated aim is to make a pressure-coordinate HPE model deep and non-hydrostatic with little new infrastructure. White et al. (§4) name this coordinate as the exact, acoustically unfiltered pressure-type form. Pierrehumbert & Ding (2016, eq. 3.4) show that in pressure-type coordinates the non-dilute case adds only −(P − E) to continuity. climt's physics already works in p and δp/g. NHD HOMME (Hughes et al. 2026, egusphere-2026-4425) is a deep non-hydrostatic mass-coordinate model to compare against. | The four sets must be rewritten in this coordinate (Wood & Staniforth do the Euler case). I found no split-explicit FV implementation of the deep non-hydrostatic equations in it. Every coordinate surface moves when mass condenses below it. |
| B | Height-based coordinate, MPAS/CM1/UM-style HEVI | Transcribes White et al. directly; the mass sink is a plain source. | White et al. §4: the HPE's w then needs Richardson's equation and the QHE's counterpart is "much more complicated", so realistically only NHS and NHD. Physics needs p diagnosed from ρ and θ. |
| C | FV3-style vertically Lagrangian with remap | Reuses the most FFSL. | No established deep or quasi-hydrostatic variant; adds a Riemann or semi-implicit sound solver plus remap. |

The coordinate is **total mass, never dry mass** (anti-goal). The sink enters the column-mass equation in the slow
(physics) part of the split step; the coordinate surfaces then move with it the same way they move with
divergence.

### 4.2 Horizontal grid (chosen: latitude–longitude with a polar filter, then quasi-uniform)

Start on climt-fv's `LatLonGrid` (C-grid, orthogonal, so White et al.'s spherical-polar metric terms carry over
directly) with a polar Fourier filter as in CAM-FV. With a zonal spacing of 2° (L = 90) the row next to the pole on
the `dh` grid (§8) is 0.5° from it and its Δx is 1/115 of the equatorial one. Without the filter the acoustic sub-step
would be about 47 times shorter than with it (cut-off at 45°). That holds only if both the momentum tendencies and the
mass fluxes are filtered (§8); with one of them the sub-step is still 5.3 times shorter than with both. On `gl` at the
same L the row is 1.5° from the pole, Δx is 1/38 and the factor is about 25 (24.7 with all tendencies filtered, 24.4
with the pressure gradient and the mass fluxes). These factors are ratios of the largest gravity-wave frequency, from
the eigenvalues of `cgrid`'s divergence of the gradient, not from a model run. The 1/57 in an earlier version is the Δx
ratio for rows 2° apart with the first 1° from the pole, which is `dh` at L = 45. A quasi-uniform grid (HEALPix as 12 panels, climt-fv design §4.1, or a cubed sphere) needs non-orthogonal vector momentum and is phase 9.

[What each horizontal grid can conserve](../../horizontal_grids.md) derives the energy and angular-momentum budgets of
latitude–longitude, hexagonal and cubed-sphere grids. Hexagons are orthogonal, so they do not need the non-orthogonal
momentum above. The page also shows that carrying angular momentum with plain averages fails next to the poles, and how
to repair it.

The alternative of starting on a quasi-uniform grid was dropped: it would put the hardest numerics (non-orthogonal
C-grid momentum) in front of every equation-set question.

### 4.3 Where the code lives (chosen: a climt-fv subpackage plus a climt adapter)

| | Option | Verdict |
|---|---|---|
| **(a) chosen** | `climt_fv.dycore`, beside `shallow_water` and `lcs`; climt wraps it as `FVDynamicalCore` | One test suite for the numerics; usable without climt (teaching, Colab, Pyodide); climt's component rules apply only in the adapter. Requires amending the climt-fv non-goal "No dynamical core" (§2 of the library design). |
| (b) | A new repository `climt-fv-dycore` | A third repository and release cycle for code that shares every operator with climt-fv; cross-repo refactors become version dances. |
| (c) | Inside climt | Pulls sympl and Fortran into the numerics' test loop; breaks standalone and Pyodide use; climt's `_components` are physics, not dycores (GFS already lives outside). |

## 5. The equations (structure fixed here, details in phase 1)

*`2026-12-23-dycore-equation-set.md`, approved 2026-12-24, replaces this section where they differ; its §11
lists the differences.*

Phase 1 writes the system in full. This section fixes what phase 1 must deliver.

**Prognostic variables** (per cell, in flux form):
- the column-mass density of the coordinate, μ = ∂π/∂η, where π is the hydrostatic pressure of the **total**
  mass (Wood & Staniforth 2003), with its surface value μ_s;
- horizontal momentum (vector-invariant, see below), and w when `nonhydrostatic`;
- the geopotential φ at interfaces when `nonhydrostatic` (diagnosed by hydrostatic integration otherwise);
- one energy variable that is conserved under changes of composition: either entropy density μ s or total energy.
  θ with a fixed κ is ruled out (it is not conserved when composition changes). Phase 1 chooses, following
  Thuburn (2017, QJ 143, doi:10.1002/qj.3020) for the Gibbs-potential route;
- tracer masses μ qᵢ, the condensible among them.

**Switches.** `deep` sets r from a fixed reference profile r(η) and turns on the cos φ Coriolis terms, the uw/r and vw/r
metric terms, and g = g₀a²/r²; with `deep=False`, r = a and g = g₀ everywhere. On a mass coordinate the height of an
η surface depends on the temperature below it, so r is strictly r(λ, φ, η, t). **Decided 2026-12-23 (maintainer), for
now: r = a + z(η), a profile built once from a reference state and held fixed through the run.** The geopotential still
evolves; only the metric and Coriolis terms and g(r) use the profile. *(The equation-set draft proposes the true radius
instead, for the reasons in `docs/dycore_equations.md`.)* `nonhydrostatic` turns on the
w equation (WRF's δ = 1); with `False`, the vertical momentum balance is hydrostatic (HPE) or quasi-hydrostatic
(QHE, when `deep`). The switches multiply terms; there is no second code path.

**Mixture thermodynamics.** p = ρ R(q) T with R(q) = (1 − q) R_d + q R_v, and c_p(q), c_v(q) the same way, where q
is the condensible's mass fraction. The pressure gradient, the acoustic step and the sound speed all use these.
No virtual temperature.

**Mass sink** (schematic; phase 1 writes it exactly). ∂μ/∂t + ∇·(μ u) + ∂(μ η̇)/∂η = −μ C/ρ. The sink removes mass with its own momentum and enthalpy, so
the budgets close with sink terms (§9.3).

**Phase 1 also chooses** (each a decision written into the phase-1 spec, with the reason):
- vertical staggering, Lorenz or Charney–Phillips;
- the momentum form, vector-invariant (extending the Sadourny operators already in `shallow_water`) or flux form;
- the reference state behind the fixed profile r(η), and how the model stays consistent in White et al.'s sense with it.
  Axial angular momentum per unit mass is r cos φ (u + Ω r cos φ), so its conservation needs −(2Ω cos φ + u/r)·Dr/Dt in
  the u equation. With r = r(η), Dr/Dt is η̇ ∂r/∂η, not the parcel's w: using w there breaks angular-momentum
  conservation, and the matching terms in the w equation must change with it to conserve energy (derived here, to be
  checked by phase 1's sympy tests);
- what the acoustic step is linearised about. The hook passes it whatever the slow tendency computed at the stage's
  state (`aux`, §8), so WRF-style perturbation variables and full variables both fit;
- which conservation laws hold exactly in the discrete system and which are measured, with a bound for each;
- the comparator for each rung (§10).

## 6. Software engineering: keeping climt-fv modular, maintainable and usable

climt-fv now has three users of its numerics: the shallow-water model, the LCS layer built on it, and the
validation suite. The dycore is the fourth and largest. The rules below come from what those three already show,
and they are written into a climt-fv `AGENTS.md` in phase 0 so that each phase is checked against them.

### 6.1 What the existing apps show

- **The run loop is inside `shallow_water.model`** (about 200 lines: stop points, chunked masked `lax.scan`, health
  guards, snapshots, step-0 checks, a traced-parameter split). `lcs.driver` reuses it by importing the shallow-water
  model. A dycore would need the same machinery; copying it would make a third loop with its own bugs.
- **The C-grid operators are Cartesian-only.** `shallow_water.operators` divides by scalar Δx and Δy. Shallow water
  on the sphere (phase 3) and the dycore's horizontal momentum need the same operators with the lat-lon metrics
  (face lengths, cell areas, cos φ).
- **Constants are module literals in `lcs.domain`** (`RE = 6.37e6`, `OMEGA`, `G`), while `LatLonGrid` defaults to
  6.371e6. These are the book's values and are right for the book, but the pattern must not spread to the dycore.
- **The static/traced split works.** `SWParams` (frozen, hashable, a static jit argument) holds the configuration;
  `SWPhys` (a NamedTuple of scalars, traced) holds the physical parameters, so runs that differ only in physics
  share one compilation and `jax.grad` works with respect to them. The dycore keeps this split.
- **There is no CI.** climt-fv is public on GitHub (CliMT/climt-fv) and has no workflow. Every merge so far was
  checked by hand.
- **The validation suite is on its own unmerged branch** (`feature/validation-suite`).

### 6.2 Layers and the import rule

```
climt (adapter: FVDynamicalCore, sympl constants, state dict ↔ NamedTuples)      outside climt-fv
──────────────────────────────────────────────────────────────────────────────
apps:     shallow_water   lcs (on shallow_water's public API)   dycore
──────────────────────────────────────────────────────────────────────────────
models:   driver (the run loop)   cgrid (metric-aware C-grid operators)   filters (polar)   planet
──────────────────────────────────────────────────────────────────────────────
core:     _xp   reconstruct   limiters   flux   transport   integrate   grids   stencil   positivity
```

- Imports point down only. Core never imports a models module or an app; a models module never imports an app.
- An app may build on another app only through that app's public `__init__` (as `lcs` does on `shallow_water`).
  No app reaches into another's private modules.
- `climt_fv/__init__.py` imports core only. Models and apps are imported by module (`from climt_fv.driver import run`,
  `import climt_fv.dycore`): a bare `climt_fv.run` would not say what it runs, and `import climt_fv` stays cheap.
- A test (`tests/test_layers.py`) parses every module's imports with `ast` and fails on an upward or sideways
  import. It runs with the import-hygiene test.

The "models" layer is new. It holds code that two or more apps need and that is not transport numerics. The
validation suite is a top-level `validation/` package beside `climt_fv/` (on its branch); it is a user of
climt-fv's public API and follows the same rule.

**Test-package shadowing.** `tests/` has no `__init__.py`, so in an environment where another editable package
ships a regular `tests` package (gfs_dynamical_core does, in `climt-dev`), `from tests.helpers import …` resolves
to the wrong package and 26 test modules fail to import. Phase 0 makes `tests/` a regular package.

### 6.3 One of each

The climt rule "one implementation per formula" applied to climt-fv:

| Thing | The one place | Users |
|---|---|---|
| Run loop (stop points, chunked masked scan, guards, snapshots) | `climt_fv.driver` | shallow_water, lcs, dycore |
| C-grid operators (divergence, gradient, centre↔face averages, corner vorticity, PV flux, kinetic energy, Laplacian) taking metric arrays from the grid | `climt_fv.cgrid` | shallow_water (Cartesian), shallow water on the sphere, dycore |
| Polar filter | `climt_fv.filters` | shallow water on the sphere, dycore |
| Tridiagonal solve (for the vertically implicit acoustic step) | `climt_fv.tridiagonal`, xp, batched | dycore; later climt may adopt it (follow-up, see §11) |
| Planet constants | a `Planet` NamedTuple (`climt_fv.planet`), passed in, never imported as literals | dycore, shallow water on the sphere |
| Each test case (initial state, parameters, reference values) | `climt_fv.dycore.cases` (and `shallow_water.cases` from phase 3) | tests, examples, docs |
| Equation set | one `tendency`/`fast_step` with the two switches | all four models |

A refactor that moves code into one of these places must not move results: save the outputs on the base commit
for a fixed input first, then check them after the change to round-off (1e-12 of each field's maximum, or 1e-10 when kernels are
reordered; climt `AGENTS.md`, "Changing behaviour"). The golden outputs are kept as `.npz` fixtures under
`tests/golden/`. They replace any copy of the old code in the tests: a test-only twin of a refactored function is not
kept. Two properties make a fixture usable at that bar, on CI's Linux as well as on the machine that made it:
- it is float64 (`lcs.book_frame` returns float32, so the LCS fixture uses a full-state snapshot);
- its state is not balanced, so that no tendency is a small residual of large terms. *Measured:* changing the input
  by one unit in the last place moves dv/dt by 2×10⁻¹¹ (relative) for a geostrophic bump, against 8×10⁻¹⁵ for an
  unbalanced state.

Where a copy is easy to make again, a test reads the source and fails on it (climt `AGENTS.md`, "One implementation per
formula"): `lax.scan` may appear only in `climt_fv/driver.py`, and in `climt_fv/tridiagonal.py`, whose sweeps over the
levels of a column are not a run loop.

### 6.4 Configuration, parameters and state

Each app has four kinds of input, each with one home:

| Kind | Type | jit | Dycore example |
|---|---|---|---|
| Configuration (shapes, switches, scheme choices, sub-step count) | frozen dataclass, hashable | static | `DycoreConfig(sampling="dh", L=64, nlev=30, deep=True, nonhydrostatic=False, energy="entropy", n_acoustic=6)` |
| Physical constants | NamedTuple of float64 scalars | traced (differentiable, vmap-able) | `Planet(radius, omega, g0, r_dry, cp_dry, r_vap, cp_vap, …)` |
| Algorithmic parameters that should stay differentiable | NamedTuple of float64 scalars | traced | `Numerics(divergence_damping, …)`. The box has none yet: its `off_centring` is a static field of `DycoreConfig` |
| State | NamedTuple of arrays | traced | `DycoreState(mu_s, mu, u, v, w, phi, energy, tracers)` |
| Forcing and physics | a pytree of tendencies (and the mass sink C) passed to `step` | traced | climt's physics tendencies, `C` from a condensation component |

Rules:
- No physical constant is a literal in a kernel. A test greps `climt_fv/dycore` for the usual offenders (9.81,
  9.80665, 6.371e6, 6.37e6, 7.292e-5, 287.0, 1004.) and fails on a hit.
- The dycore never has an Earth default inside a kernel. `Planet.earth()` exists as a convenience for tests and
  examples; climt builds the `Planet` from sympl's constants.
- **The configuration names the grid; it does not hold one.** `LatLonGrid` hashes by identity, so two equal grids
  would be two configurations and two compilations. The geometry is built from the configuration by a cached
  function, as `shallow_water` does with `SWParams`.
- **The planet's radius has one value, `Planet.radius`.** `LatLonGrid` also stores a radius (default 6.371e6 m), and
  a static grid radius beside a traced `Planet.radius` would be two values of one constant. The dycore builds its
  grid with `radius=1` and scales lengths by r and areas by r² in the kernel, with r = `Planet.radius`, plus the
  fixed z(η) when `deep`.
- An algorithmic parameter (off-centring, divergence damping, filter cutoff) is a field of the configuration or of
  `Numerics`, never of `Planet` and never a module constant. In climt each one becomes a keyword of
  `FVDynamicalCore`'s constructor; a physical constant never does (§6.9).

### 6.5 Public interface of an app

Each app exposes the same verbs, so a user who knows one knows the next:

- `Config`/`Params` and `State` types;
- `cases.<name>(...) -> (config, params, state)` for every published test;
- `tendency(...)`, `step(state, config, params, dt, t, forcing)`, `max_stable_dt(config, params)`;
- `run(...)`, a thin call into `climt_fv.driver.run` with the app's step, health check and stability limit;
- diagnostics: budgets (mass, energy, angular momentum) and the case's error norms;
- `estimate(...)` of cost and memory before a long run (the LCS precedent). It stays in each app until a
  second app needs the same estimate; then it moves to `driver`.

Errors say what failed, where, and what to change (the shallow-water guards are the model: "step n: the layer
thickness h reached … reduce dt …"). Resolution warnings follow the LCS pattern (cells per deformation radius).

### 6.6 Testing tiers

| Tier | What it checks | Marker | Runs |
|---|---|---|---|
| Unit | one operator against an analytic or sympy result | none | every PR |
| Parity | NumPy and JAX give the same result (rtol 1e-12) | `jax` | every PR |
| Reduction | a switch setting reduces to a known model; `q → 0` reduces to dry bit for bit; a refactor matches its golden fixture | none | every PR |
| Conservation | mass to round-off; energy, axial angular momentum and the sink terms within the phase-1 bounds | none, or `slow` | every PR, long ones nightly |
| Convergence | error falls at the designed order under refinement | `slow` | nightly |
| Gate | the phase's published benchmark (§10) | `slow`, `gate` | nightly and before a release |
| Negative control | a known-inconsistent model fails the test that the consistent one passes | `slow` | with its gate |

Each gate test states its bar and where the bar comes from (paper, table, figure), as the validation suite does
with CAM-FV.

### 6.7 CI, releases and the climt boundary

- **CI (phase 0).** GitHub Actions on every pull request: flake8 (the line length and rules already used in the
  repo), the fast tests on NumPy, the fast tests with JAX, the import-hygiene and layer tests, and the pure-Python
  wheel test. Slow and gate tests run on a schedule and on demand (`workflow_dispatch`). Branch protection on
  `main` is the maintainers' call, not this design's.
- **Releases.** Semantic versions; `HISTORY.rst` (the same file name as climt's) lists every added, renamed or removed public name. The dycore is
  marked experimental (`climt_fv.dycore.__experimental__ = True`, and a note in its docs) until phase 5's gate
  passes.
- **climt pins** a minimum climt-fv version, and climt's CI installs that tag. A climt-fv change that the adapter
  needs lands and is released first.
- **The adapter is climt's.** `FVDynamicalCore` (phase 5) is a climt `TendencyStepper` like `GFSDynamicalCore`. It
  builds the `Planet` from sympl constants when it is constructed (`get_constant`, and
  `climt._core.condensibles.get_condensible_constants()` for the condensible's `*_phase` values), takes the
  vertical coordinate and model top from climt's grid (`a_coord`, `b_coord`: hybrid levels of total hydrostatic
  pressure, π = a + b π_s, which is exactly the total-mass coordinate), converts the state dict to `DycoreState`
  and back, and applies physics tendencies and the mass sink. climt-fv never imports climt or sympl.
- **One writer for air mass.** The dycore is the only writer of μ, pₛ and the pressure fields. A condensation
  component reports the mass sink C under a registered climt name (chosen in phase 5 by climt's one-name rule) and
  never edits pressure itself.

### 6.8 Documentation

- Each app has a docs page with its equations, its cases and their reference figures, generated from the case
  functions (so the page and the tests can't disagree).
- Each phase's spec section is updated with what was decided, measured and rejected, as the climt-fv plans
  already do.
- Examples are thin scripts over `cases`, run by `tests/test_examples.py`.

### 6.9 Compatibility with climt's `AGENTS.md`

Checked rule by rule against climt's `AGENTS.md` (the working copy of 2026-12-23, 320 lines; `develop` still has a
110-line version without the component-type, composition and one-formula rules cited here, so that text has to be
committed before phase 5 relies on it). climt's rules bind the adapter
(`FVDynamicalCore`) and anything climt-fv hands to climt; inside climt-fv, §6.2–6.8 apply the same rules in
library terms. Rules with no bearing on a dycore (surface cell ownership, `CoupledSurface`, column drivers) are left
out.

| climt rule | How the design meets it |
|---|---|
| Physical constants from sympl, never a constructor keyword or a kernel literal | `FVDynamicalCore` builds `Planet` from `get_constant` and the condensible constants at construction; it has no `radius=`, `gravity=` or `planet=` keyword. The literal-grep test (§6.4) covers `climt_fv/dycore`. |
| One value per constant | `Planet.earth()` is a second statement of Earth's values, for climt-fv's standalone tests and examples only. The adapter never calls it, and a climt test asserts that `FVDynamicalCore`'s `Planet` equals sympl's values, and that `Planet.earth()` equals sympl's Earth defaults, so the two cannot drift apart unseen. c_v is computed as c_p − R where it is used, never stored. |
| Algorithmic parameters are constructor keywords | Each field of `DycoreConfig` and `Numerics` that a user may set is a keyword of `FVDynamicalCore` (`deep`, `nonhydrostatic`, `n_acoustic`, `divergence_damping`, `polar_filter_latitude`, …). |
| Model quantities in the registry, CF names | The adapter reads and writes climt's registered fields (`air_pressure`, `surface_air_pressure`, `air_temperature`, `eastward_wind`, `northward_wind`, `surface_geopotential`, the tracers). `upward_air_velocity` and `geopotential` are CF names that the registry does not have yet (checked 2026-12-23); phase 5 registers `geopotential` and phase 6 `upward_air_velocity`, in real units. A new prognostic (an entropy or energy variable, if phase 1 needs it in the state) is registered with a CF name where one exists and real units. The mass sink gets one registered 3-D name, after searching sympl, the registry and the CF table (the existing `*_precipitation_rate` fields are surface fluxes, a different quantity). |
| Component type follows how the state changes | `FVDynamicalCore` is a `TendencyStepper` that takes physics components, like `GFSDynamicalCore`. Physics is evaluated once per step and held fixed in the RK3 stages (§8), which keeps `TimeDifferencingWrapper` exact. |
| No second layer of plug-ins | The adapter exposes keywords and takes components; there are no equation-set objects, no scheme registries and no protocols inside it. The four models are two boolean keywords. climt-fv's `driver`, `cgrid` and `filters` are library functions called by the dycore, not plug-ins into a climt component. |
| Only declared fields cross a component boundary; parameters never leak | The dycore sees condensation only through the registered mass sink and the physics tendencies. It never computes q_sat or reads a physics component's keywords. |
| One writer per field | The dycore is the one writer of air mass: `surface_air_pressure`, `air_pressure` and the coordinate fields. Condensation components report the sink and never edit pressure. |
| No diagnostic under the name of one of its own inputs | The adapter returns fields it also reads (pressure, winds, temperature) only in the new state, never as diagnostics. |
| One implementation per formula | Saturation and condensation stay in climt (`huang_q_sat`, `HuangCondensation`). The tridiagonal solver is the one duplicate across the repositories; it carries a parity test (§11). The mixture R(q), c_p(q) live once, in `climt_fv.dycore.thermo`; climt's components don't compute them today, and if one needs them it calls climt-fv's or gets them as a dycore diagnostic. |
| Test-only twins go; outputs are frozen as golden fixtures | §6.3. This includes the pre-refactor C-grid helpers and `ws_rk3`: neither is copied into a test. The scalar transport oracles in `tests/reference/` predate the rule and stay, as independent derivations rather than copies. |
| A JAX path is kept, and a component it depends on gets one | `FVDynamicalCore` has the JAX path from phase 5. The condensation component that reports the sink gets a JAX path with it. |
| Condensible is sympl's; nothing is Earth's by default | The dycore is condensible-generic and reads the `*_phase` values. It refuses nothing by species. |
| Conservation tests; documented leaks | §9: mass to round-off; energy and angular momentum against bounds stated in phase 1, each pinned by a test and documented on the docs page. A filter or damping states in its docstring what it does not conserve (the polar filter keeps each row's mean and does not conserve energy). |
| Latent heat both ways | The energy split of §8 (mass sink) is fixed in phase 1 and tested from phase 2. |
| State carried in the state, so a restart is bit for bit | The dycore keeps no memory between steps inside the component: everything it needs at the next step is a state field. Phase 5's gate includes the bit-for-bit restart. |
| Every diffusion implicit | The rule is about diffusion components. The dycore's divergence damping and polar filter are numerics inside the dynamics, like the GFS core's hyperdiffusion. Vertical diffusion stays with climt's boundary-layer `Stepper`. |
| Refactors don't move results; physics changes in their own commit; defaults don't change; reduction tests | Golden fixtures (§6.3); `dynamical_core="fv"` is opt-in and the default stays the GFS core; q → 0 matches dry bit for bit, and the hydrostatic shallow setting matches phase 4. |
| Driver loop merges the new state first, diagnostics second | The examples and climt-side tests follow it. |
| Experiment scripts in `scripts/experiments/`, figures in `debug_data/`; log-pressure profile plots | climt-fv's `AGENTS.md` adopts the same rules (phase 0). |
| Pull requests to the default branch; tasks named in words | climt-fv work goes through pull requests to `main`. Issues, pull requests and commit messages name a phase by its words ("shallow water on the sphere"), never by a code such as "phase 3" alone. |
| sympl names are not shadowed | `Planet`'s field names are climt-fv's own; the adapter maps sympl's names onto them, and climt never sees them. |

## 7. Package layout (end state; each phase adds its part)

```
climt_fv/
  driver.py           # phase 0: run(), stop points, chunked masked scan, guards, snapshots
  cgrid.py            # phase 0: metric-aware C-grid operators (from shallow_water.operators)
  filters.py          # phase 0: polar Fourier filter
  planet.py           # phase 2: Planet NamedTuple, Planet.earth()
  tridiagonal.py      # phase 2: batched xp Thomas solver
  integrate.py        # phase 0 adds ws_rk3(..., fast_step=..., n_substeps=...)
  grids/latlon.py     # phase 0 adds deep metrics at interfaces
  shallow_water/      # phase 0: uses driver and cgrid; phase 3: on LatLonGrid, cases.py
  lcs/                # unchanged API
  dycore/
    __init__.py       # public API; __experimental__
    config.py         # DycoreConfig (static), cached geometry built from it
    state.py          # DycoreState, Params
    thermo.py         # mixture EOS, R(q), c_p(q), c_v(q), energy variable
    vertical.py       # total-mass coordinate, π, μ, geopotential, r(φ), g(r)
    momentum.py       # horizontal momentum RHS on cgrid, Coriolis and metric terms by switch
    acoustic.py       # fast_step: forward–backward horizontal, implicit vertical (tridiagonal)
    tracers.py        # tracer transport on the time-mean mass fluxes
    sink.py           # mass sink: column mass, momentum and enthalpy carried out
    budgets.py        # mass, energy, axial angular momentum, sink terms
    model.py          # tendency, step, max_stable_dt, run (via driver)
    cases/            # one module per family: slice.py, sphere.py, dcmip.py, planets.py
```

## 8. Numerics by component

**Time stepping.** WS-RK3 with acoustic sub-steps in each stage (climt-fv design §5.8; the WRF-ARW version 4 technical
note, NCAR/TN-556+STR, §3.1): the slow dynamics tendency (advection, Coriolis, metric terms) is computed once per stage.
Physics tendencies and the mass sink are computed once per step, from the state at the start of the step, and held fixed
in every stage, as WRF does. Held fixed, a tendency F adds exactly Δt·F over the RK3 step, the same increment as GFS's
forward-Euler physics step, so climt's `Steppers` behind `TimeDifferencingWrapper` stay exact (climt `AGENTS.md`,
"Choosing a component type"). Physics is never re-evaluated inside a stage;
`fast_step` advances the acoustic and gravity terms (horizontal forward–backward; vertical implicit, off-centred,
solved with the tridiagonal solver). Tracers move once per step on the time-mean mass fluxes of the final stage.

The hook is `fast_step(y, slow, aux, dτ) → (y, flux)`, with `rhs(state) → (slow, aux)`. `aux` is anything the slow
tendency already computed at the stage's state that the acoustic step needs: in WRF-ARW the acoustic variables are
departures from that state and the equation of state is linearised about it (technical note §3.1.2, eqs. 3.4–3.12), so a
hook without it would have to recompute them. The note refers to Klemp, Skamarock & Dudhia (2007) for the time
splitting; we could not open that paper.

*Sub-steps per stage.* With n sub-steps in the final stage, the three stages take one sub-step of Δt/3, n/2 of Δt/n and n
of Δt/n, each stage starting again from the state at the start of the step; n must be even (technical note §3.1.3 and
Fig. 3.1, even ratio in §3.3.2; Wicker & Skamarock 2002, MWR 130, 2088, §2d).

*Which flux the acoustic step returns.* `ws_rk3` returns the mean of `flux` over the final stage's sub-steps. Tracers
moved with it stay consistent with the mass only if `flux` is the whole mass flux. In the perturbation form the
divergence of the stage's own flux is part of `slow` and the acoustic step advances only the departure from it, so
`fast_step` must return the sum of the two fluxes, not the departure alone. Any other part of the mass tendency held in
`slow` must be applied to the tracers too (the mass sink goes to the condensible's tracer mass, below).

How to test its order. *Measured* on 1-D linear advection–acoustics (64 cells, U = 10 and c = 300 m s⁻¹, 6 sub-steps):
the wave speeds of the split scheme are second order (error ratio 4.0 when Δt is halved from 4 s to 2 s), but the
pointwise error of a run started from given u and p is first order (ratio 2.0). Forward–backward sub-steps leave u and p
offset by half a sub-step, a phase offset between the two fields that does not grow. Gates on time order (phase 2)
therefore measure the dispersion relation, or refine Δx and Δt together; they do not expect second order from halving
Δt alone.

When `nonhydrostatic=False`, the vertical implicit solve is replaced by the hydrostatic diagnosis of φ, and the
acoustic step carries only the horizontal (Lamb-wave) terms. *Not built (2026-12-25):* the box refuses sub-steps in the
hydrostatic model with an error.

**Horizontal.** C-grid on `LatLonGrid` (and `CartesianGrid` for slices), vector-invariant momentum with the
energy- or enstrophy-conserving PV flux already in `shallow_water`, generalised to the sphere in `cgrid`.

- *Metric form.* With U and V the mass fluxes per unit length, the PV flux averages transports and divides by the
  distance along the velocity: C_u = avg_y(q · avg_x(V·len_v))/dist_u and C_v = −avg_x(q · avg_y(U·len_u))/dist_v.
  Kinetic energy at centres is ½[avg_x(u²·len_u·dist_u) + avg_y(v²·len_v·dist_v)]/area. *Measured* on GL and DH grids
  at L = 32 with random fields: with both, the tendency of total energy is zero to round-off (10⁻¹⁵ of its terms or
  less). With the Cartesian form of either one it is not, by an amount that depends on the state: about 10⁻⁴ of its
  terms in the prototype, 3×10⁻⁷ to 2×10⁻⁵ in the test.
- *Signs.* Velocities are physical (u eastward, v northward). The rows of s2fft and of climt's default Gaussian grid run
  north-first, so every y-difference carries the grid's row-order sign, as `LatLonGrid.courant_y` does.
- *Sampling: `dh` for the sphere models* (decided 2026-12-23 while building `cgrid`; the maintainer can revisit it). In
  the row next to each pole the kinetic energy above weights u² by 1.25 and v² by 0.81 on `gl`, at any L, where a
  consistent average has 1. The weight on u² is close to twice the row's distance from the pole over that of its outer
  edge, and of the two grids only `dh` has the row midway. Steady flow over the pole at speed U, whose exact tendency is
  0, then gets a spurious acceleration that grows with L. *Measured* at L = 32 and 64: 2.95 and 5.89 U²/r on `gl`, 0.070
  and 0.034 on `dh`. With the exact kinetic energy `gl` converges too, so the weights are the cause, but changing them
  would break the exact energy identity. `CGridMetrics.latlon` still accepts `gl`, where the energy identity also holds.
  The cost of `dh`: twice as many rows as `gl` at the same L, so half the Δy, which the filter does not relax, and a
  polar row three times closer to the pole (§4.2). The rows of climt's GFS core are Gaussian, so a comparison with it
  needs interpolation; `dh`'s rows are those of climt's "regular" latitude grid with 2L rows, which runs
  south to north, unlike climt's default Gaussian grid.
- *Rows on a pole.* A row of cell centres on the pole has zero zonal spacing, so its x-face gradient and the vorticity
  of the polar cap it bounds are 0/0, and an eastward velocity there has no direction. `cgrid` therefore accepts
  samplings with no row on a pole (`dh`, and `gl` with the error above) and refuses `mw` and `mwss` with an error that
  says so. Transport and the polar filter still take all four.
- *Explicit diffusion near the poles.* `cgrid.laplacian_vector` does not converge on `dh` in the row next to the pole for
  every flow. *Measured*, for viscosity A: the error stays at 0.5 AU/r² for solid rotation over the pole, and at
  9.8 AU/r² for the streamfunction cos³φ cos 3λ. It is bounded and does not grow with L (on `gl` it can). A model that
  needs explicit diffusion near the poles will need another form.
- *Polar filter.* On a C-grid v lives on the cell edges (nlat + 1 rows), so the filter works at `lat_edges` as well as
  at the row centres. Filter the momentum tendencies, as mass × acceleration, and the velocity before it is multiplied by
  the mass, and return from `fast_step` the mass fluxes made with it.
  - Why both: the square of a gravity wave's frequency is a product of the gradient and the divergence, so filtering one
    of them leaves √σ. *Measured*, largest frequency on `dh` at L = 90 for unit radius and wave speed: 6530 unfiltered,
    725 with the mass tendency or the mass fluxes alone, 138 with both.
  - Why the fluxes and not the mass tendency: a filtered mass tendency is no longer the divergence of the flux that
    moves the tracers. *Measured* in linear gravity waves on `dh` (L = 32, 20 steps): a uniform tracer departs from 1 by
    4.4×10⁻³ near the pole, against 2.4×10⁻¹⁵ with filtered fluxes.
  - Energy and angular momentum: filtering mass × acceleration keeps each row's sum, so there is no torque; filtering the
    acceleration does not. Energy can then be exact in space. In time it still drifts at the order of the scheme.
  - Why the velocity and not the mass flux (the maintainer's choice, 2026-12-24): energy is exact without returned heat.
    The price is a step that falls as the square of the spacing when wind crosses the pole. Filtering the mass flux
    avoids that only if entropy, and probably all that the flux carries, is filtered too (equation set §6;
    `docs/sphere_gate.md`, section 3).

Two numerical terms are added to the dynamics by default, both configuration fields: the polar filter on the sphere, and
the off-centring (0.1) of the vertical solve in the acoustic sub-steps. Damping of the divergence is not one of them: the
box does not need it (`docs/acoustic_substeps.md`, section 2). On a rotating sphere this is open (§12).

**Vertical.** The total-mass coordinate η; vertical transport of mass and tracers by `vertical_ffsl`
(existing). Deep metrics: cell areas r²ΔΩ and interface areas r²_{k+½}ΔΩ, with r the fixed
profile of §5. *Measured:* split-sweep transport already conserves tracer mass and keeps a uniform tracer uniform to
round-off with three levels at a, 1.1a and 1.2a.

**Mass sink.** Held fixed over the step with the other physics tendencies, applied to μ and to the condensible's
tracer mass, with the momentum and enthalpy it carries; column mass and pₛ follow. The split of the energy
bookkeeping is fixed in phase 1 and tested from phase 2: the condensation component's heating is the latent heat
released into the air that stays, and the dycore removes the condensate with the condensate's own enthalpy, so
nothing is counted twice and freezing and melting carry their latent heat both ways.

*Changed 2026-12-24 (equation set, §5 and §6).* This is one case of a general rule: a process reports the masses, momenta and energy it brings, and one
function (`dycore/sources.py`, in place of `sink.py`) turns them into the change of mσ. Condensate may stay in the air as part of the mass and fall through it.
Vapour and condensate move with mσ in every stage, with the face values that the pressure force uses; only tracers that do not enter R and c_p move once per step.

## 9. Conservation and consistency checks

1. **Mass:** total air mass changes by exactly the integrated sink, every step, to round-off.
2. **Tracer mass:** to round-off; a uniform tracer stays uniform.
3. **Energy and axial angular momentum:** drift within the phase-1 bounds; with the sink, the budget includes the
   energy and momentum carried out by condensed mass.
4. **Consistency:** the inconsistent shallow model with cos φ Coriolis fails the angular-momentum bound that the
   four consistent models pass.
5. **Reductions:** `deep=False, nonhydrostatic=False` on a shallow planet matches phase 4's HPE results;
   `q → 0` matches dry bit for bit; a large radius makes deep match shallow.

## 10. Phases

Sizes: S is one plan of fewer than 10 tasks, M is one or two plans, L is several. Every phase ends on a gate that
can fail.

**Phase 0: groundwork (M).** The engineering foundation of §6 and the numerics the dycore inherits. Two plans, run in
parallel after a shared start (hygiene and golden fixtures): one for the refactors that touch `shallow_water` and `lcs`
(layer test, `driver`, `cgrid`), one for CI and the additions that don't (`fast_step`, deep metrics, polar filter).
- climt-fv `AGENTS.md`, CI, layer test, golden fixtures.
- `driver` extracted from `shallow_water.model`; `cgrid` extracted from `shallow_water.operators`, made
  metric-aware (§8). Both to 1e-12 of each field's maximum against the golden fixtures.
- WS-RK3 `fast_step` hook (§8), with the time-mean mass flux of the final stage returned for tracers.
- Deep metrics on `LatLonGrid` (interface areas from per-level radii), tested with non-constant radius.
- Polar Fourier filter (NumPy and JAX).
- The amendment to the climt-fv design's non-goal.
- Not in this phase, but needed before phase 4's gate: merging the validation suite (its own plan, 2026-12-13)
  and the remaining first-order split-step drift (open; climt-fv notes).

Gate: the existing suite passes, changed only where a test imports a private name that moved (`_jax_chunk`), and the
golden fixtures match; the C-grid operators on the sphere conserve total shallow-water energy to round-off; a 1-D linear
acoustic–advection problem stepped through `fast_step` matches the discrete dispersion relation of the split scheme, whose
wave speeds converge at second order; the polar filter scales each zonal wavenumber by its designed factor and
conserves each row's mean to round-off; CI is green on a pull request.

*Record, 2026-12-23.* Everything in the list above except its last item, which is not part of this phase, is built and
merged to `main` through the maintainer's pull request (CliMT/climt-fv#1), with CI green.

| Gate item | Result |
|---|---|
| Existing suite and golden fixtures | Whole suite after the merge, slow tests included: 848 passed, 2 expected failures (the known order loss over the pole, §11 risk 4). The fixtures match to 1e-12 of each field's maximum and were not regenerated. Apart from lint fixes made before the fixtures, existing tests changed only in the import of `_jax_chunk` (two files) and in the import-hygiene test, which now also imports `cgrid`, `driver` and `filters`. |
| Energy on the sphere | Residual at most 3×10⁻¹⁸ of the summed sizes of its terms, on `gl` and `dh` at L = 32 (bar 10⁻¹³). |
| Dispersion relation | The run matches the eigenvalues of the split scheme, and their error falls by 4.0 when Δt is halved. |
| Polar filter | Response within 1.1×10⁻¹⁴ of the design, row means kept to 2×10⁻¹⁶. |
| CI | Passed on PR #1 (run 51266134721, Linux): lint; Python 3.10 and 3.12 without JAX, 589 passed and 27 skipped on each; with JAX, 894 passed. The golden fixtures made on macOS match on Linux. The slow tests do not run on pull requests and have run only by hand on macOS, with jax 0.10. |

What turned out different from the design, or was settled while building:
- *Sampling.* `dh` replaces `gl` for the sphere models (§8). It is the one decision here that changes later phases.
- *Sub-steps.* `ws_rk3(..., fast_step=..., n_substeps=n)` follows the technical note's rule (§8), which
  `integrate.ws_rk3_substeps` states in one place. The condition on the returned flux is new in §8.
- *Polar filter.* `filters.polar_filter` multiplies zonal wavenumber m by min(1, cos φ / (cos φ_c |sin(mΔλ/2)|)) in rows
  poleward of φ_c. Zonal wave speeds there are limited as at φ_c if both the momentum tendencies and the mass fluxes are
  filtered (§8). The default φ_c = 45° is a starting value, not a tuned one.
- *Deep metrics.* `LatLonGrid.interface_measure` takes one radius per interface. The layer-centre radii stay in `radius`.
- *Gradients through the run loop* (measured with jax 0.10). Under `jax.grad` the health guard after each chunk still
  runs, and `grad` with respect to the initial state works. Under `vmap` over the parameters the guards after a chunk
  are skipped, but only if every health value is traced. A health function should therefore combine its fields into one
  boolean: one value per field can leave some of them concrete, and the guard then fails on the others.
- *Speed.* Nonlinear shallow water at 100 × 100 is 20–30 % slower with JAX and 14–25 % slower with NumPy than before the
  metric operators. Not profiled. We kept one set of operators rather than a special case for uniform grids.

Still open before phase 4's gate: the validation suite's merge and the split-step drift (last item of the list).

**Phase 1: equation-set spec (S, written).** Write the four models in the total-mass coordinate as one system with
the two switches, the mixture thermodynamics and the mass sink (§5). Wood & Staniforth (2003), White
et al. (2005) and Pierrehumbert & Ding (2016) are read. Choose staggering, momentum form, energy variable and the
conservation targets with bounds. Gate: sympy tests that each switch setting reduces to the published equations
(White et al.'s, and Wood & Staniforth's for NHD), that q → 0 gives the dry set, and the user approves the spec.

**Phase 2: vertical slice and Cartesian box, shallow (M).** *In two plans (2026-12-24): first the box with explicit time steps, which the Rayleigh–Bénard
rungs wait for and which gives the reference results; then the acoustic sub-steps, tested against it.* x–z then 3-D on `CartesianGrid`, non-hydrostatic with
the hydrostatic switch, dry then with a prescribed sink. Adds `planet`, `tridiagonal`, `dycore.thermo`,
`vertical`, `acoustic`, `sink`, `budgets`, `cases.slice`. Tests: Skamarock & Klemp (1994, MWR 122, 2623)
inertia–gravity wave against its linear analytic solution; Straka et al. (1993) density current; a rising bubble;
a slice with a prescribed condensation sink. Gate: the gravity-wave error converges at the designed order; mass is
conserved to round-off; the hydrostatic run reproduces the hydrostatic linear solution; with the sink, the column
mass loss equals the integrated sink to round-off and the energy and momentum budgets close with the sink terms.

*Record, 2026-12-24, first plan of phase 2 (the box with explicit time steps).* Built: `climt_fv.planet`; `climt_fv.dycore` with `thermo`, `config` (squares,
hexagons, a slice), `state`, `energy`, `motion`, `sources`, `model`, `budgets` and `cases.slice`; `docs/dycore_box.md` and `examples/density_current.py`.

| Gate item | Result |
|---|---|
| Linear gravity wave | The waves are those of an isothermal atmosphere under a lid of constant pressure, not Skamarock & Klemp's channel (`docs/vertical_slice.md` §1). The error of T′ falls 3.3 to 4.1 times per halving, both models. |
| Hydrostatic run against the hydrostatic linear solution | Within 1.25 times the prototype's error on three grids. |
| Mass | Exact to round-off, with and without the sink. |
| Budgets with the sink | Mass and vapour lost equal the integrated sink to round-off. The energy not accounted for is −1.75 J/m² of 3.7×10⁶ stated (rain) and falls 4.5 times at half the step; vapour that leaves, 5.1 times. |
| Rest over a 1000 m hill, largest wind after 1 and 3 h | 0.82 and 0.63 m/s hydrostatic, 0.56 and 0.51 m/s non-hydrostatic (bars 1.03 and 0.70). |
| Density current | Front inside the published range at 400 and 200 m. |
| Hexagons against squares | Largest w differs by 0.6 %. |

What departs from the plan or the design:
- *Name of the switch.* The package has `hydrostatic=False`, as `climt_fv.benard` has, where this design, the equation set and the plan write `nonhydrostatic=True` (the maintainer's decision, 2026-12-24).
- *No `tridiagonal`, `vertical`, `acoustic` or `sink`.* `sources` takes the place of the sink: processes state mass, water, momentum and energy. The box has its own
  lattices in place of `CartesianGrid`, since the energy argument is made on both squares and hexagons.
- *Exchange of heights out of balance.* The plan, and `docs/vertical_slice.md` §3, change the pressure of a layer that exchanges mass by g₀ per unit mass crossing. The
  package uses g₀ − lift, with lift = (∂H/∂z)/m_i, which equation (5) of the equation set (Dz/Dt = w) requires off balance; at rest the two are the same. The
  equation set's §6 said "as the depth of a balanced column does" and wrote the rejected rule as −W/ρ; with W positive downward it is +W/ρ. *Corrected 2026-12-25.*
- *Growth at rest under a high lid.* The same bullet of the equation set's §6 ended "with the rule, no mode grows" (*corrected 2026-12-25*). That is not true in general. It holds
  for the lid at 200 hPa, where it was tested, and no growth was found from 150 to 400 hPa. Under higher lids the non-hydrostatic model has growing sound waves at the grid scale, which the
  Runge–Kutta scheme damps at the default step, and, with layers of equal mass, growing gravity waves, which it does not: 0.29 per hour at 10 hPa with 10 layers and cells of 1 km, and 28 m/s after 36 h in a
  run with `centred2`. With the default `upwind3` the same noise reached 0.13 m/s at most in 120 h. The hydrostatic model never grew. The causes are not known and no cure was tried (`docs/vertical_slice.md` §3; a strict expected
  failure in `tests/test_dycore_stability.py`). Until this is settled, a non-hydrostatic box with cells of 2 km or less and a lid above 150 hPa is not known to be safe at rest, and the acoustic sub-steps, which change what damps sound, need the same test.
- *Correction to the point above, 2026-12-25.* The cause is not the lid but jumps in the thickness of the layers. With the lowest layer split into 4, air at rest moves by itself with the lid at 200 hPa too, and in the hydrostatic model too,
  at any spacing. *Cured the same day:* the force used the plain mean of two layers' pressures at the interface between them; it is now linear in mass, which is exact in balance. What remains is a slow gravity wave below a deep
  top layer, in the non-hydrostatic model with cells of 2 km or less (`docs/vertical_slice.md` §3). *Its cause was found, and it was cured, the same day:* the exchange of mass
  between layers pushes them unequally; its entropy is now interpolated by height and its heat shared by mass. Only extremely uneven layers still grow.
- *Two gate checks failed as expected failures; dropped by the maintainer, 2026-12-25.* (1) |front at 200 m − 15 289 m| < 100 m: that is the prototype's score with momentum faces that hold only the dissipative part of third-order
  upwind, so the check tested for another scheme. The two forms approach each other: 302, 190, 56 and 13 m apart at 400, 200, 100 and 50 m (`docs/vertical_slice.md` §4). The published range and the package's own front to 20 m stay. (2) The energy not accounted for falls
  more than fivefold at half the step: 4.5 for rain. The sources are held over a step (§8), which is first order, so the ratio tends to 2. The bar is more than twofold.
- *The limiter at the lid and the ground; decided by the maintainer, 2026-12-25.* The linear extrapolation beyond the two end layers hides an extremum there, so `limiter="monotone"` let a dry end layer beside air with q = 0.01 reach −6.7×10⁻⁴ at the lid and
  −7.5×10⁻⁴ at the ground (10 layers, overturning wind, 40 steps). With any limiter for water the parabola of the end layers is now also shrunk until it is nowhere negative (`limiters.positive_parabola`): the lowest q is 0, and next to the ends the errors for a smooth profile are
  unchanged. *Not chosen:* repeating the end layer beyond the boundary holds both bounds, but is first order there, with an error 21 times larger next to the ground with 20 layers. *Remains:* a moist end layer can still pass its largest value, by 7.5×10⁻⁴ of a step of 0.01.

Next: the acoustic sub-steps, prototyped first in `docs/` (off-centring, and whether damping is still needed, are open), tested against this plan's gates at 6 to 10
times longer steps. The Rayleigh–Bénard box can start on this box.

*Prototype of the acoustic sub-steps, 2026-12-25* (`docs/acoustic_substeps.md`). Off-centring 0.1 in the vertical solve is needed; damping of the divergence is not. The heat that the exchange between layers returns belongs in the
sub-steps. With 4 sub-steps the step is 6 s per km of cell width in a slice, on the box's benchmarks and on climt's 28 layers. In wind c Δt √(Σ 1/Δx²) must stay below 2.8 however many the sub-steps, so in three dimensions the step is shorter. Open, for the maintainer: off-centring removes energy (0.35 W/m² in the density current at 400 m), to be accepted or returned as heat.
Next: the plan for the package.

*Record, 2026-12-25, second plan of phase 2 (the acoustic sub-steps).* Built: `climt_fv.tridiagonal.solve`; `climt_fv.dycore.acoustic`, one sub-step of sound linearised about a stage's state; `DycoreConfig.n_acoustic` and `off_centring`; `step` through the
`fast_step` hook of `ws_rk3`; the limit with sub-steps in `max_stable_dt` and `run`; `--substeps` of `examples/density_current.py`. Without `n_acoustic`, the default, the step is the explicit one and no result moved. How to use the sub-steps is in `docs/dycore_box.md`, and what was measured in `docs/acoustic_substeps.md`.

| Check | Result |
|---|---|
| A step at rest equals its sub-steps | To 8×10⁻⁹ of the largest entry of the matrices, on equal layers and on climt's. Without the returned heat in the sub-steps, sound grows by 2.2 e-foldings per hour on the equal layers. |
| Against the explicit step | At short steps the difference falls at least 3.8 times when the step is halved. |
| Longest step | c Δt √(Σ 1/Δx²) = 2.8, c with the wind, holds in the full model in a slice, on squares and on hexagons: noise decays over 2400 steps, and at 1.2 times the limit all three blow up. On climt's layers in a slice the step is 71 (1 km) and 704 (10 km) times the explicit one. |
| Growth of Fourier modes | At most 1.6×10⁻⁵ per hour on climt's layers, at 0, 20 and 60 m/s and cells of 1, 10 and 100 km. The extremely uneven layers still grow, 0.10 per hour at rest (strict expected failure). |
| Benchmarks at about four times the explicit step | Errors, fronts and winds within the bars of the explicit step, but for the waves with 40 layers (below). Hexagons and squares differ by 0.6 %. |
| Mass and water | Exact to round-off, with sources too. With `limiter="monotone"` a dry end layer stays at 0 in the overturning wind. |
| Cost | For the density current at 200 m a split step cost 2.9 explicit ones with nothing else of ours running, and 1.5 to 2.3 in three earlier pairs of runs, so the run was 1.5 to 2.8 times faster. The ratio varies this much with the machine's load; the prototype had 1.3 to 1.6. |

What departs from the plan:
- *The waves with 40 layers take 0.75 s, not 1.5 s.* The prototype had not run them. At 1.5 s, stable, the errors of T′, u and w are 0.0081, 0.0148 and 0.0441, beyond the bars of u and w (0.01375 and 0.04), and T′ falls by 2.92 from 20 layers, where the bar is 3: off-centring is first order in time. At 0.75 s every bar holds, but u only just,
  with 0.01374. **Open, for the maintainer:** whether that margin is good enough.
- *The negative control of the limit runs 50 steps at 1.5 times the limit, not 100.* After 100 steps the runs in three dimensions are no longer finite, and a comparison with nan fails. The bar, growth of more than ten times, is unchanged; 50 steps give 430 times and more.
- *Tests added:* a short sub-step moves departures as the whole tendency says, over hills, with two waters and out of balance; the mass fluxes and the heat that a sub-step returns are those of its wind; the step can be traced; the limit under `jit` and `grad`. The first two hold terms that vanish for dry air at rest over flat ground, which the planned tests did not see.
- *The test of water is stricter:* the plan asked for a tenth of the undershoot without a limiter, and the test asks for none, as with the explicit step.
- *Gradients:* the test differentiates `step` without `jit`. With it, the backward pass of 2 steps had not compiled after 15 minutes of processor time. The cause was not looked into.

**Open, for the maintainer:** the energy that off-centring removes is stated and bounded by tests, not returned as heat: 0.35 W/m² in the density current at 400 m, 0.004 W/m², as a mean over the first day, on climt's layers with cells of 10 km and noise of 1 m/s. Not built: sub-steps in the hydrostatic model, with rotation or on the sphere.

**Phase 3: shallow water on the sphere (S–M).** *Replaced 2026-12-25 by [`2026-12-25-shallow-water-sphere-design.md`](2026-12-25-shallow-water-sphere-design.md), approved: the angular-momentum form
instead of the vector-invariant one, and its own gates. The rest of this paragraph is the earlier text; its notes on corners and on q concern the vector-invariant form.*
`shallow_water` on `LatLonGrid` through `cgrid` and `filters`.
Tests: Williamson et al. (1992) tests 2, 5 and 6; Galewsky et al. (2004) jet. Gate: published error norms for
test 2 at matched resolution; the unperturbed Galewsky jet stays balanced to the reference time.
- *Thickness at corners.* Average h to corners by cell area, not plainly as the Cartesian model does. With the plain mean, thin layers under
  a zonal jet are unstable: *measured* 0.15–1.3 per day for layers of 100 m to 1 m at 24 rows and 30 m/s (`docs/sphere_gate.md`, section 5).
- *Traced radius.* `CGridMetrics` will need a way to scale the metrics of a grid of radius 1 by a traced radius: r for
  the lengths, r² for the areas.
- *q at the poles.* With the enstrophy scheme, h averaged to a polar corner with `existing=True` differs by longitude
  while ζ has one value there, so q at the pole needs a rule.

**Phase 4: 3-D HPE on lat-lon, the first GCM rung (M).** Tests: Jablonowski & Williamson (2006) baroclinic wave and
Held–Suarez. Gate: the baroclinic wave within the reference spread of Lauritzen et al. (2010); Held–Suarez
zonal-mean u within stated bounds of CAM-FV and of climt's GFS core, interpolated to one latitude grid (§8, sampling).

**Phase 5: wire into climt (M).** `FVDynamicalCore`, a new opt-in keyword value `build_gcm(dynamical_core="fv")` (default
`"gfs"`; the existing `dycore=` keyword is already a dict of `GFSDynamicsJAX` options and keeps that meaning, as the
options of whichever core is chosen), FV tracers, physics coupling held fixed over the step, the registered mass-sink name and the
registry entries for any new prognostic, the JAX jit, and the climt-side parity tests of §6.9 (tridiagonal
solver, `Planet` against sympl). Gate: an Earth aquaplanet with climt physics stays within stated bounds of
the GFS-core climatology; a restart is bit for bit; climt's full suite passes, as its `AGENTS.md` runs it (without
`tests/test_hd209458b_reproduction.py`, which is never run).

**Phase 6: non-hydrostatic, shallow (M).** Turn on w on the sphere. Tests: the DCMIP 2012 small-planet
non-rotating gravity wave (test 3-1); the baroclinic wave at Earth radius matching phase 4 at large scales. Gate:
both pass; energy drift within the phase-1 bound.

**Phase 7: deep, quasi-hydrostatic then non-hydrostatic (M–L).** r(η), cos φ Coriolis and metric terms, g(r).
Tests: Ullrich et al. (2014, QJ 140, 1590) deep and shallow baroclinic waves, at Earth size and on a small planet;
the NHD HOMME small-planet Held–Suarez (whose equatorial easterly bias comes from dropping the cos φ Coriolis
terms); axial angular-momentum drift with the negative control. Gate: Ullrich et al.'s deep-minus-shallow
differences reproduced; angular-momentum drift within bound; the negative control fails.

**Phase 8: planets and non-dilute condensibles (M).** Hot Jupiter after Mayne et al. (2014, GMD 7, 3059), deep
against shallow; Titan; the Mars CO₂ cycle with a simple CO₂ condensation component (the seasonal surface pressure
at the Viking lander sites, as in Forget et al. 1999); a condensible-rich case after Ding & Pierrehumbert (2016).
Gate: the published jet structures and the sign of the deep-minus-shallow difference; the Viking pₛ cycle within
stated bounds; budgets close with the sink.

**Phase 9: quasi-uniform grid (L, its own project).** HEALPix panels or a cubed sphere, non-orthogonal momentum, no
polar filter.

**Ordering, still open:** if the first science use is the planets rather than Earth-like GCM runs, the
quasi-hydrostatic half of phase 7 moves ahead of phase 6 (under coordinate A it is a small step from the HPE), and
phase 2 can shrink to the hydrostatic slice tests. Phase 0 is the same either way.

## 11. Risks and follow-ups

**Risks, largest first**
1. No split-explicit FV implementation of the deep non-hydrostatic equations in a total-mass coordinate that I
   could find. Phase 7 is research; NHD HOMME is the check. *Found in phase 1:* GMCORE (Cui et al. 2026, GMD 19, 10533) is
   close, on a latitude–longitude C grid in a dry-mass coordinate, and is a second check.
2. Discrete angular-momentum conservation. The vector-invariant form gives energy and PV properties; angular
   momentum needs its own choice in phase 1.
3. Polar-filter cost above about 1° (`dh` has twice as many rows to filter as `gl`, §8); beyond that phase 9 becomes
   necessary.
4. The open polar-cap order loss in transport (about 1.5 over the pole) affects tracers on every rung until fixed
   or explained.
5. Moving coordinate surfaces under strong condensation (Mars caps) inside the acoustic step: a stability question
   for phase 2's sink slice to answer early.
6. The fixed radius profile (§5). Its error is the departure of an η surface's height from the profile, over r: small on
   Earth, perhaps not on a hot Jupiter, whose day and night sides differ in thickness. Phase 8 measures it there. Moving
   to an evolving r would make every horizontal metric a 3-D field that changes each step. *Found in phase 1:* it costs one
   3-D factor on the winds, and the draft equation set uses the evolving r.
7. `LatLonGrid`'s winds and Courant numbers are being rewritten on `feature/validation-suite` (uncommitted there on
   2026-12-23). Phase 0 adds to `latlon.py` without touching those methods, so that the two merge.

**Follow-ups outside this design**
- climt has its own tridiagonal solvers (`climt/_core/tridiagonal.py`, `solve_tridiagonal_batched` and the JAX
  twin `solve_tridiagonal_jax`). climt-fv cannot import them. Until one repository owns the solver for both, the
  second copy is allowed only with a parity test (climt `AGENTS.md`), which phase 5 adds to climt. Whether climt
  should adopt climt-fv's solver (making climt-fv a hard dependency of climt) is a separate decision.
- The climt condensation components (`HuangCondensation`, Emanuel) do not yet report a mass sink; phase 5 or 8
  adds that in climt.

## 12. Left to the builder of each phase

- Everything §5 assigns to phase 1.
- File-level layout inside `dycore/` beyond §7.
- Bars for each gate, taken from the cited paper or reference run, written into the test with their source.
- The default sub-step count, starting from the acoustic Courant limit in the WRF-ARW technical note, §3.3.2, and
  confirmed by the builder. How the count is split over the stages is fixed (§8). The Courant limit alone is not enough
  with rotation and no divergence damping: *measured* on a resting rotating sphere (linear, `dh`, L = 24, filter on both,
  6 sub-steps, limit 9657 s), the fastest mode grows by 1e-4, 0.02, 0.34 and 0.74 per day at Δt = 2400, 3600, 4800 and
  7200 s. The semi-discrete operator is neutral, so the growth comes from the time stepping. Damping was not tried; decide
  on it together with the count.
