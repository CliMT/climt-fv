# LCS model and McCreary & Shetye notebooks — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend climt-fv's shallow-water core into the book's linear continuously stratified (LCS) model, and ship six
Colab notebooks that run 18 of McCreary & Shetye's movies, each checked against an analytic or published answer.

**Architecture:** Each LCS vertical mode is the core's linear 1½-layer shallow water with g′ = cₙ²/Hₙ, H = Hₙ,
r = A/cₙ², plus new h damping A′/cₙ², sponges, and general winds. The mode-dependent scalars become traced run-time
arguments (`SWPhys`), so all modes share one compiled step. A thin `climt_fv.lcs` layer adds degree-based domains,
wave initial states, a per-mode driver, and (later) the vertical-mode solver. Plotting and notebooks live in
`physical_oceanography`.

**Tech Stack:** Python ≥ 3.10, NumPy (no scipy at import), optional JAX (float64), pytest; matplotlib and nbformat in
`physical_oceanography`.

**Spec:** `docs/superpowers/specs/2026-12-14-climt-fv-lcs-mccreary-design.md` (commit 0d0ebd5). Book:
`~/Dropbox/IISER_Stuff/Teaching/Oceanography/Shetye_McCreary_Book/NIObook(VerSN).pdf`. Extract its text with
`pdftotext -layout` when a step says "read the book". Captions are at the end of each chapter, and Appendix C is on
pp. 541–548.

**Where the work happens**
- climt-fv: worktree `~/github/climt-fv-lcs`, branch `feature/lcs` (from `main` = v0.1.0, 9bbfea6).
- physical_oceanography: create a worktree. Never switch branches in `~/github/physical_oceanography` itself.
  ```bash
  git -C ~/github/physical_oceanography worktree add ~/github/po-mccreary -b feature/mccreary-02-waves feature/gyre-notebook
  ```
  Notebooks 03–07 each branch from the previous notebook's branch. Before deleting a merged base branch, retarget the
  PRs stacked on it, or GitHub closes them.
- Tests: `conda run -n climt python -m pytest <args>` from the repository root. The full climt-fv suite is
  `conda run -n climt python -m pytest -m "slow or not slow"`. JAX tests run on CPU (`tests/conftest.py`).

## Global Constraints

- climt-fv imports nothing beyond NumPy at import time. scipy and sympy may appear in tests only (the `test` extra).
- Operators are `xp`-generic with no in-place writes. The JAX path is float64; if `jax_enable_x64` is off, raise
  `climt_fv._xp.JaxPrecisionError`.
- The code is in SI units. Book conversions: 1 dyn cm⁻² = 0.1 N m⁻²; ν_h: 1 cm² s⁻¹ = 10⁻⁴ m² s⁻¹; A and A′:
  1 cm² s⁻³ = 10⁻⁴ m² s⁻³ (2.6×10⁻⁴ cm² s⁻³ = 2.6×10⁻⁸ m² s⁻³).
- Constants: Re = 6.37×10⁶ m; Ω = 7.292×10⁻⁵ s⁻¹ (so β = 2Ω/Re = 2.29×10⁻¹¹ m⁻¹ s⁻¹, where the book prints 2.28);
  g = 9.81 m s⁻²; τ₀ = 0.15 N m⁻²; single-mode default c₁ = 2.65 m s⁻¹, H₁ = 1/(3.59×10⁻³ m⁻¹) = 278.6 m.
- Sponges (C.3): σ_d(d) = Σⱼ γⱼ (xⱼ − d)/xⱼ for d < xⱼ, where d is the distance from the wall of the open side.
  - Book: L_d = 20°, (x₁, γ₁) = (500 km, cₙ/86.2 km), (x₂, γ₂) = (1500 km, cₙ/750 km).
  - Smooth: L_d = 40°, (500 km, cₙ/500 km), (4000 km, cₙ/2000 km).
  - Applied to the u and p equations only.
- Wind stress (C.7): τ = τ₀ X(x) Y(y) T(t), with X = ½[1 + cos(2π(x − x_m)/Δx)] for |x − x_m| < Δx/2 and 0 outside.
  Y has the same form. T(t) = 1 (switched on at t = 0) or sin(2πt/P). The wind's vertical structure (C.6) is
  normalised to ∫Z dz = 1, which gives the prefactor 4/(3h_m) with h_m = 100 m.
- Budget per notebook run: ≤ 5 min on Colab's free CPU including compilation, ≤ 1 GB of frames, compilation
  ≤ 30 s. The stand-in for Colab is the laptop limited to 2 threads, with the wall time doubled.
- v0.1.0 behaviour is kept: every existing test passes unchanged, and the gyre notebook runs on the new tag.
- Each test docstring records its measured errors and bars (climt-fv practice). Long runs are marked `slow`, JAX
  tests `jax`.
- Book-read numbers (gates 11 and 16) pass within ±30%. A miss is investigated, and the notebook ships with a note
  only once the cause is understood. Analytic gates are hard.
- **Joy approves:** every push, tag, merge to `main`, and file download (the WOA data in Task 22). Stop at those
  steps and ask.
- Book equation numbers are checked against the PDF before they go into code comments.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **JAX x64 switched off in Colab** (the student restarted the runtime and skipped the first cell). `run_modes`
   raises `JaxPrecisionError` naming `jax_enable_x64`, and never runs in float32. Test in Task 6.
2. **Frames that would exceed 1 GB** (a long run, many frames, a big domain). `run_modes` raises `ValueError` before
   stepping, giving the estimated size and the fix (fewer frames). Test in Task 6.
3. **A knob that pushes a run past the time budget** (large ν_h shrinks Δt; a large c does too). `run_modes` warns
   before stepping with the predicted cost. Test in Task 6.
4. **Equatorial β-plane with the equator not on a v row** (a southern edge that is not a whole number of cells from
   0°). `Domain` raises `ValueError`. Test in Task 5.
5. **A wind patch outside the interior or reaching into a sponge.** `Domain.regime_warnings` returns a message: a
   patch in a sponge is damped, and a patch outside does nothing. Test in Task 5.

---

## Part A — climt-fv core extensions (the v0.2.0 interface, changed once)

### Task 1: Traced physical scalars and a snapshot hook

**Files:**
- Modify: `climt_fv/shallow_water/params.py`, `operators.py`, `model.py`, `diagnostics.py`, `__init__.py`
- Test: `tests/test_sw_phys.py`, `tests/test_sw_phys_jax.py`

**Interfaces:**
- Produces:
  - `class SWPhys(NamedTuple): gprime; H; r; gamma_h; A`. Each field is a Python float or a 0-d array.
  - `SWParams.phys(self) -> SWPhys`, with `gamma_h=0.0` until Task 2 adds the field.
  - `phys=None` (None means `p.phys()`) is added to `tendency`, `step`, `max_stable_dt(p, safety=0.9, phys=None)`,
    `rest_state(p, xp=np, phys=None)`, `mass_fluxes`, `potential_vorticity`, `bernoulli`, `viscous`, `energy` and
    `potential_enstrophy`.
  - `run(state, p, dt, nsteps, *, save_every=None, forcing=None, check_every=200, wind_scale=1.0, phys=None,
    snapshot=None)`.
    - `snapshot(state) -> pytree` is applied to each saved state, and `RunResult.snapshots` stacks its outputs.
    - `phys` must hold concrete floats; under JAX it is passed to the chunk as traced float64 scalars.
    - `p`, `forcing` and the chunk length stay static.

- [ ] **Step 1: Write the failing tests.**
  - `test_phys_default_matches_params`: `tendency(s, p)` and `tendency(s, p, phys=p.phys())` are identical.
  - `test_phys_overrides_params`: with `pa`, `pb` differing in `gprime`, `H`, `r` and `A`,
    `tendency(s, pa, phys=pb.phys())` equals `tendency(s, pb)` to 1e-14 relative. Run it linear, and nonlinear for
    `gprime`, `r` and `A`.
  - `test_max_stable_dt_phys`: `max_stable_dt(pa, phys=pb.phys()) == max_stable_dt(pb)`.
  - `test_snapshot_hook`: `snapshot=lambda s: s.h[:, 0]` gives an array of shape `(nsave, ny)` equal to the slice of
    the full snapshots.
  - In the jax file, `test_run_phys_one_compile`: two runs with the same `p` and two `phys` values grow
    `_jax_chunk()._cache_size()` by exactly 1. Each run matches the NumPy run with the corresponding `p` to 1e-12.
  - In the jax file, `test_snapshot_hook_jax`: the same as the NumPy snapshot test.
- [ ] **Step 2: Run them and see them fail.**
  `conda run -n climt python -m pytest tests/test_sw_phys.py tests/test_sw_phys_jax.py -v`. Expected: FAIL (no
  `SWPhys`).
- [ ] **Step 3: Implement.** Every read of `p.gprime`, `p.H`, `p.r` or `p.A` in `operators.py`, `model.py` and
  `diagnostics.py` goes through `phys`. `_jax_chunk`'s `chunk` gains a positional `phys` argument (traced). In the
  NumPy path, `snapshot` is applied after each save. In the JAX path, it is applied to the state returned by each
  chunk at a save stop.
- [ ] **Step 4: Run the new tests and the whole suite.**
  `conda run -n climt python -m pytest -m "slow or not slow"`. Expected: all pass, including every v0.1.0 test
  unchanged.
- [ ] **Step 5: Commit.** `feat(sw): traced physical scalars (SWPhys) and run snapshot hook`

### Task 2: Damping of h (A′) and its stability limit (gate 1)

**Files:**
- Modify: `climt_fv/shallow_water/params.py`, `model.py`
- Test: `tests/test_sw_damping.py`, plus one parity case in `tests/test_sw_phys_jax.py`

**Interfaces:**
- Produces:
  - `SWParams.gamma_h: float = 0.0`, validated ≥ 0 and carried by `phys()`.
  - `tendency` adds `dh −= gamma_h·(h − H)`.
  - `max_stable_dt` takes its real-axis rate as `max(r, gamma_h) + 4A(1/dx² + 1/dy²)`.

- [ ] **Step 1: Write the failing tests (gate 1).**
  - `test_h_damping_rate`: doubly periodic, f0 = β = 0, r = A = 0, `h = H + η₀` uniform, u = v = 0. After n steps,
    (h − H)/η₀ equals (1 − a + a²/2 − a³/6)ⁿ with a = γ_h·dt to 1e-12. This is RK3's exact amplification.
  - `test_u_damping_rate`: the same for a uniform u with r > 0 and γ_h = 0.
  - `test_max_stable_dt_gamma_h`: with γ_h ≫ the other rates, the result is 0.9·2.51/γ_h.
  - `test_gamma_h_validation`: γ_h < 0 raises `ValueError`.
  - JAX parity: `test_gamma_h_parity`.
- [ ] **Step 2: Run them and see them fail.** `… pytest tests/test_sw_damping.py -v`. Expected: FAIL (unknown field).
- [ ] **Step 3: Implement** the field, the h-damping term and the stability rate.
- [ ] **Step 4: Run them, then the whole suite.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(sw): h damping gamma_h (LCS A′ term)`

### Task 3: Winds of any shape and a free Coriolis reference latitude (gate 2)

**Files:**
- Modify: `climt_fv/shallow_water/params.py`, `model.py`, `__init__.py`
- Test: `tests/test_sw_wind.py`, `tests/test_sw_wind_jax.py`

**Interfaces:**
- Produces:
  - The spec type:
    ```python
    @dataclass(frozen=True)
    class WindSpec:
        component: str            # "x" or "y"
        tau0: float               # N m⁻²
        x_m: float | None = None  # m; None → X ≡ 1
        dx: float | None = None
        y_m: float | None = None  # m; None → Y ≡ 1
        dy: float | None = None
        x_flat: str = "none"      # "none" | "west" | "east": X ≡ 1 on that side of x_m (Video 12.3d)
        y_plateau: float = 0.0    # m; Y ≡ 1 for |y − y_m| < y_plateau, cosine taper of width dy/2 outside
        time: str = "step"        # "step": T = 1 for t ≥ 0; "sin": T = sin(2πt/period)
        period: float | None = None  # s, required for "sin"
    ```
  - The plateau taper is ½[1 + cos(2π(|y − y_m| − y_plateau)/dy)] for y_plateau ≤ |y − y_m| < y_plateau + dy/2, and 0
    beyond. y_plateau = 0 recovers (C.7b). y_plateau = 10° with dy = 20° about the equator is the EUC profile, which
    caption 16.8a numbers "(16.1)" inside the caption; it is not the book's eq. 16.1.
  - New `SWParams` fields:
    - `winds: tuple = ()`. Setting `winds` together with `wind != "none"` raises `ValueError`.
    - `y0: float | None = None`. f = f0 + β(y − y0), with None meaning Ly/2 (the v0.1.0 behaviour).
  - `SWGeometry.tau_terms`: a tuple of `(component, array, time, omega)`. The array lives on u faces `(ny, nxu)` for
    "x" and on v faces `(nyv, nx)` for "y".
  - `tendency` adds `wind_scale·Σ T(t)·τ/(ρ₀ h_face)`, where h_face is `phys.H` when linear and `h_at_u`/`h_at_v` when
    nonlinear.

- [ ] **Step 1: Write the failing tests.**
  - `test_wind_profiles`:
    - X(x_m) = 1, X(x_m ± dx/2) = 0, and ∫X dx = dx/2 to 1e-10 (fine grid).
    - The plateau profile is 1 inside and 0 beyond y_plateau + dy/2.
    - With `x_flat="west"`, X = 1 for x ≤ x_m.
  - `test_ekman_inertial_uniform_tau_y` (gate 2, book Ch. 10):
    - Set-up: doubly periodic, β = 0, f = 2Ω sin 30°, H = 278.6 m, uniform τʸ = 0.15 N m⁻² switched on, 3 inertial
      periods at `max_stable_dt`.
    - Reference: u = U_E(1 − cos ft) and v = U_E sin ft with U_E = τ/(ρ₀Hf). h stays H.
    - Assert max error ≤ a bar set from the measurement (expect ~1e-6 relative) and record it.
  - `test_sin_time_factor`: the same set-up with `time="sin"` and P = 2 d. The reference integrates the two-variable
    ODE u′ − fv = 0, v′ + fu = F sin ωt with `scipy.integrate.solve_ivp` (rtol 1e-10).
  - `test_y0_reference_latitude`: on the row where `y_f == y0`, `f_v == f0`.
  - `test_wind_validation`: `winds` with `wind="single"`, a bad component, or `"sin"` without a period each raise
    `ValueError`.
  - JAX: `test_ekman_inertial_jax`, the same as the NumPy test, with t traced.
- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (no `WindSpec`).
- [ ] **Step 3: Implement** in `geometry` and `tendency`. The legacy `tau_u` path stays bit-identical.
- [ ] **Step 4: Run them and the whole suite.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(sw): general wind specs (C.7) and free Coriolis reference y0`

### Task 4: Sponges (C.3)

**Files:**
- Modify: `climt_fv/shallow_water/params.py`, `model.py`, `__init__.py`
- Test: `tests/test_sw_sponge.py`, plus parity in `tests/test_sw_wind_jax.py`

**Interfaces:**
- Produces:
  - The spec type:
    ```python
    @dataclass(frozen=True)
    class SpongeSpec:
        side: str                                # "west" | "east"
        ramps: tuple[tuple[float, float], ...]   # (x_j in m, rate_j per unit c in m⁻¹)
    ```
  - `SWParams.sponges: tuple = ()`. Sponges with `periodic_x` raise `ValueError`, as does more than one sponge per side.
  - `SWGeometry.sponge_u` `(1, nxu)` and `sponge_h` `(1, nx)` hold Σⱼ rateⱼ·(xⱼ − d)/xⱼ in m⁻¹. Here d is the distance
    from that side's wall face, measured at face x for u and at centre x for h.
  - In `tendency`, c = √(phys.gprime·phys.H). Then `du −= c·sponge_u·u` and `dh −= c·sponge_h·(h − H)`; v is untouched.
  - `max_stable_dt`'s real-axis rate becomes
    `max(r + c·max(sponge_u), gamma_h + c·max(sponge_h)) + 4A(1/dx² + 1/dy²)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_sponge_profile`: with the book ramps, at the wall the rate is c(1/86.2 km + 1/750 km). At d = 500 km it is
    c·(1/750 km)·(1 − 500/1500). Beyond 1500 km it is 0.
  - `test_sponge_tendency`: u = v = 0 and h − H uniform gives dh = −c·sponge_h·(h − H) exactly.
  - `test_sponge_rate_scales_with_phys`: the same p with two `phys` values gives rates in the ratio of their c.
  - `test_sponge_validation`: a sponge with `periodic_x` raises `ValueError`.
  - `test_max_stable_dt_sponge`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them and the whole suite.** Expected: PASS. (Reflection, gate 3, is measured in Task 8, once
  wave states exist.)
- [ ] **Step 5: Commit.** `feat(sw): double-ramp sponges for open boundaries (C.3)`

## Part B — climt-fv LCS layer for the waves notebook

### Task 5: `climt_fv.lcs.domain` — modes, degree-based basins, winds in degrees

**Files:**
- Create: `climt_fv/lcs/__init__.py`, `climt_fv/lcs/domain.py`
- Test: `tests/test_lcs_domain.py`

**Interfaces:**
- Consumes: `SWParams`, `SWPhys`, `WindSpec`, `SpongeSpec` (Tasks 1–4).
- Produces:
  - Constants `RE`, `OMEGA`, `G`, `BETA_EQ = 2*OMEGA/RE` and `RHO0`. For RHO0, use the ρ₀ the book states in Ch. 5.2;
    read the book. If it states none, use 1025.0, and record the choice in a comment.
  - `BOOK_SPONGE` and `SMOOTH_SPONGE`: each a `(L_d_deg, ramps_per_c)` pair with the Global Constraints values.
  - The mode type:
    ```python
    @dataclass(frozen=True)
    class Mode:
        c: float
        H: float
        A: float = 0.0
        A_prime: float = 0.0
    ```
    - `Mode.phys(nu_h: float) -> SWPhys` returns `(c²/H, H, A/c², A_prime/c², nu_h)`.
    - `MODE1 = Mode(2.65, 1/3.59e-3)`.
  - `p_from_h(h, mode)` = (h − H)c²/H; `h_from_p(p, mode)`; `sea_level(p)` = p/G.
  - The domain type:
    ```python
    @dataclass(frozen=True)
    class Domain:
        lon_w: float
        lon_e: float
        lat_s: float
        lat_n: float              # interior, degrees
        res: float                # degrees
        coriolis: str             # "f" | "beta" | "equatorial"
        lat0: float | None = None # f and beta; default (lat_s + lat_n)/2
        open_west: bool = False
        open_east: bool = False
        periodic_x: bool = False
        sponge: str = "book"      # "book" | "smooth"
    ```
    - `params(self, mode, nu_h=0.0, winds=(), rho0=RHO0) -> SWParams`. The extended domain adds L_d on each open side.
      Coriolis:
      - "f": f0 = 2Ω sin θ₀, β = 0.
      - "beta": f0 = 2Ω sin θ₀, β = 2Ω cos θ₀/Re, y0 = y_of(θ₀).
      - "equatorial": f0 = 0, β = BETA_EQ, y0 = y_of(0).
    - `wind(self, component, tau0=0.15, lon_m=None, dlon=None, lat_m=None, dlat=None, x_flat="none", lat_plateau=0.0,
      time="step", period_days=None) -> WindSpec`.
    - `x_of(lon)` and `y_of(lat)`: metres in the extended domain, with x = 0 on its western wall and y = 0 on the
      southern wall.
    - Interior coordinates `lon_c`, `lat_c`, `lon_u`, `lat_v`, and crop slices `crop_c`, `crop_u`, `crop_v`.
    - `regime_warnings(self, mode, nu_h=0.0, winds=()) -> list[str]`. This task adds the wind-patch checks; Task 8 adds
      the resolution checks and Task 14 the Munk check.

- [ ] **Step 1: Write the failing tests.**
  - `test_extended_domain`: open on both sides with the book sponge.
    - Lx = (lon_e − lon_w + 40)·Re·π/180.
    - nx = (lon_e − lon_w + 40)/res.
    - `params().sponges` has one east and one west spec with the book ramps.
    - `lon_c[0] == lon_w + res/2`.
  - `test_equatorial_coriolis`: on the v row at 0°, f = 0 exactly; β = BETA_EQ.
  - `test_equator_misaligned_raises` (Review Focus 4): `lat_s=-20.1, res=0.25` with "equatorial" raises `ValueError`.
  - `test_beta_plane_reference`: on the row at θ₀, f = 2Ω sin θ₀, and β = 2Ω cos θ₀/Re.
  - `test_wind_in_degrees`: `x_m == x_of(lon_m)` and `dx == dlon·Re·π/180`.
  - `test_wind_patch_warnings` (Review Focus 5): a patch reaching into the sponge gives a warning containing "sponge";
    a patch fully outside the interior gives one containing "outside".
  - `test_mode_phys`: `Mode(2.65, 278.6, 2.6e-8, 2.6e-8).phys(500.0)` gives the values listed above.
  - `test_p_h_roundtrip`: g′(h − H) == p.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(lcs): Mode, degree-based Domain, winds in degrees`

### Task 6: `climt_fv.lcs.driver` — per-mode time steps, frames, budgets

**Files:**
- Create: `climt_fv/lcs/driver.py`
- Test: `tests/test_lcs_driver.py`, `tests/test_lcs_driver_jax.py`

**Interfaces:**
- Consumes: `Domain`, `Mode` (Task 5); `run(..., phys, snapshot)` (Task 1).
- Produces:
  - `CELL_STEPS_BUDGET = 3.6e9`. Its docstring records the derivation: 2.4 ms per step at 115 200 cells on JAX CPU
    (2026-12-14) is 2.1×10⁻⁸ s per cell-step; ×2 for 2 threads and ×2 for Colab gives 8.3×10⁻⁸ s; 300 s then allows
    3.6×10⁹ cell-steps. Task 11 re-measures it.
  - `book_frame(domain, mode) -> Callable[[SWState], dict]`: cropped float32 fields `p`, `d`, `u` and `v`.
  - `estimate(domain, modes, nu_h, frame_interval, n_frames, snapshot=None) -> dict` with keys `steps` (a list per
    mode), `cell_steps` and `frame_bytes`.
  - `run_modes(domain, modes, initial=None, *, nu_h=0.0, winds=(), frame_interval, n_frames, snapshot=None,
    backend="jax", safety=0.9, memory_limit=1e9) -> ModeRun`.
    - Uses one static `p = domain.params(modes[0], nu_h, winds)` for all modes, and `phys = mode.phys(nu_h)` per mode.
    - Steps per frame: kₙ = ceil(frame_interval / max_stable_dt(p, safety, phys)), and dtₙ = frame_interval/kₙ.
    - Calls `run(..., save_every=kₙ, check_every=kₙ, phys=phys, snapshot=snapshot or book_frame(domain, mode))`.
    - `initial` is a list of `SWState`, one per mode; None means rest.
  - `run_mode(domain, mode, initial=None, **kw) -> ModeRun`, a single-mode convenience.
  - `@dataclass class ModeRun: t: np.ndarray; frames: list; dt: list[float]; steps_per_frame: list[int]`. Here
    `t = frame_interval·(1..n_frames)`, and `frames` holds one stacked snapshot pytree per mode.
  - **Compilation:** one per distinct kₙ, because the chunk length is static. The inertial cap gives most high modes
    the same kₙ. Task 23 measures the total; only if it exceeds 30 s, round kₙ up to the ladder {2ᵃ, 3·2ᵃ}.

- [ ] **Step 1: Write the failing tests.**
  - `test_two_modes_match_separate_runs` (NumPy, small closed domain, cosine bump): each mode's frames equal a direct
    `run` with that mode's p to 1e-13.
  - `test_frames_align`: `t == frame_interval·arange(1, n+1)`, dtₙ·kₙ == frame_interval to 1e-12, and
    dtₙ ≤ max_stable_dt.
  - `test_memory_guard` (Review Focus 2): with `n_frames` large enough to exceed `memory_limit`, `run_modes` raises
    `ValueError` with "GB" in the message. Monkeypatch `run` to fail if it is called.
  - `test_cost_warning` (Review Focus 3): a `UserWarning` fires when `cell_steps > CELL_STEPS_BUDGET`.
  - `test_x64_disabled_raises` (Review Focus 1, jax): run a `subprocess` with `jax_enable_x64` off;
    `run_modes(backend="jax")` raises `JaxPrecisionError` whose message contains "jax_enable_x64".
  - `test_compiles_once_per_distinct_k` (jax): three modes with two distinct kₙ grow `_jax_chunk()._cache_size()` by
    at most 2.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(lcs): multi-mode driver with per-mode dt, frame reducer and budgets`

### Task 7: `climt_fv.lcs.waves` — equatorial wave theory and the Ch. 7–8 initial states

**Files:**
- Create: `climt_fv/lcs/waves.py`
- Test: `tests/test_lcs_waves.py`

**Interfaces:**
- Consumes: `Domain`, `Mode`, `h_from_p` (Task 5).
- Produces:
  - `hermite_function(j, eta)`: ψⱼ = Hⱼ(η)e^{−η²/2}/(2ʲ j! √π)^{1/2}, by recursion.
  - `omega_of_k(k, j, c, beta, branch)` with branch "rossby", "gravity_east" or "gravity_west": the roots of
    ω³/c² − (k² + (2j+1)β/c)ω − βk = 0, via `numpy.roots`.
  - `k_of_omega(omega, j, c, beta, branch)` with branch "long" or "short". k = [−β/ω ± √(β²/ω² + 4(ω²/c² −
    (2j+1)β/c))]/2, and "long" is the root with the smaller |k|. Check it against (15.3b). For the Yanai wave (j = 0),
    use `yanai_k(omega, c, beta)` = ω/c − β/ω (8.24).
  - `group_velocity(omega, k, j, c, beta)` = (2k + β/ω)/(2ω/c² + βk/ω²). It holds for Yanai with j = 0 too, because
    (ω/c + k)(ω/c − k − β/ω) is the j = 0 relation.
  - Free-wave fields: for v̂ = V ψⱼ(y/R₀) and D = k² − ω²/c²,
    û = (−iωβy v̂/c² + ik v̂′)/D and p̂ = (iω v̂′ − ikβy v̂)/D. These follow from the x-momentum and continuity
    equations.
  - Initial states. Each returns an `SWState` in core variables (h = H + pH/c²) at C-grid positions, in the extended
    domain:
    - `cosine_bump(domain, mode, lon_m, lat_m, R_deg, d0=0.10)`: p = g·d0·(1 + cos πr/R)/2 for r < R, with r in
      degrees; u = v = 0 (7.1, 7.2b).
    - `coastal_kelvin(domain, mode, lon_m, dlon, d0=0.10, with_u=True)`: p = g·d0·X(x)·e^{−(y − y_wall)/R} and
      u = p/c, with R = c/|f| at the southern wall and X = cos(π(x − x_m)/Δx) for |x − x_m| < Δx/2 (7.4a).
    - `equatorial_kelvin(domain, mode, lon_m, dlon, d0=0.102, with_u=True)`: p = g·d0·X·e^{−η²/2} and u = p/c, with
      η = y/R₀, R₀ = (c/β)^{1/2} (8.3a).
    - `rossby_packet(domain, mode, period_days=45.0, lon_m=90.0, dlon=100.0, j=1, branch="long", d0=0.10, t=0.0,
      envelope=True)` (8.1a).
    - `yanai_packet(domain, mode, period_days=15.0, lon_m=30.0, dlon=60.0, d0=0.10, t=0.0, envelope=True)` (8.2a).
    - Amplitudes follow the captions: (β/ω)cV/g = d0 for the Rossby packet, and (β/ω)cV/(√2 g) = d0 for the Yanai
      packet. Check both against (8.12) and (8.25) and record.

- [ ] **Step 1: Write the failing tests.**
  - `test_hermite_orthonormal`: ∫ψᵢψⱼ dη = δᵢⱼ to 1e-10 for i, j ≤ 4.
  - `test_dispersion_roundtrip`: `omega_of_k(k_of_omega(ω))` returns ω. At P = 45 d, c = 2.64 m/s and β = BETA_EQ,
    the long root is westward with the smaller |k|.
  - `test_group_velocity_fd`: agrees with a centred finite difference of `omega_of_k` to 1e-6 relative.
  - `test_free_wave_tendency`: the key test.
    - Set-up: `envelope=False` on a cyclic domain whose length holds a whole number of wavelengths (pick k, get ω
      from `omega_of_k`).
    - Assertion: `tendency(state(t=0))` matches the analytic ∂/∂t of the fields to a relative L2 error ≤ the measured
      bar, falling about 4× when Δ is halved.
    - Cases: Kelvin, Rossby j = 1 and Yanai.
  - `test_bump_amplitude`: the peak sea level is 0.10 m. `test_coastal_kelvin_balance`: u·c == p at the wall row.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(lcs): equatorial wave theory and Ch. 7–8 initial states`

### Task 8: Wave gates 5, 6, 3, and the measured validated regime

**Files:**
- Create: `tests/test_lcs_wave_gates.py` (slow, jax), `tests/lcs_helpers.py`
- Modify: `climt_fv/lcs/domain.py` (resolution checks in `regime_warnings`)

**Interfaces:**
- Consumes: Tasks 5–7.
- Produces:
  - Constants `MIN_CELLS_PER_DEFORMATION_RADIUS` and `MIN_CELLS_PER_EQUATORIAL_RADIUS`, each set from the
    measurements below, with the measurement table in the docstring.
  - `regime_warnings` also checks:
    - c/|f| at the poleward interior edge ("f" and "beta");
    - R₀ for "equatorial";
    - a sponge narrower than the book default.
  - Test helpers `centroid_x(field, x)` and `efold_fit(profile, coord)`.

- [ ] **Step 1: Write the gate tests.** Each is measured at res ∈ {1.0, 0.5, 0.25}°. The bar is 1.5× the error
  measured at the grid the notebook will use (spec §9a.1), and each docstring records its table.
  - `test_coastal_kelvin_speed_and_decay` (7.4a set-up): the centroid speed of p is within the bar of c, and the
    offshore e-fold is within the bar of c/f.
  - `test_equatorial_kelvin_speed_and_decay` (8.3a set-up): the speed is within the bar of c, and the meridional
    e-fold of p ∝ e^{−y²/2R₀²} is within the bar of R₀. The caption's R₀ = 351 km disagrees with (c/β)^{1/2} =
    341 km at c = 2.65 m/s; use the model's R₀ and note the discrepancy in the docstring.
  - `test_rossby_packet_group_velocity` (8.1a) and `test_yanai_packet_group_velocity` (8.2a): the centroid speed of
    the v² envelope over 60 days is within the bar of `group_velocity`.
  - `test_sponge_reflection` (gate 3), for an equatorial Kelvin wave into an east sponge and a long Rossby packet into
    a west sponge, with both the book and the smooth sponge.
    - Reflection = max over the interior, after the incident wave has entered the sponge, of |p − p_wide|/max|p_inc|.
    - p_wide is the same run with that side's sponge twice as far away.
    - Target ≤ 5%. If the book sponge misses it, try the smooth sponge, then record. If ≥ 5% remains, stop and report
      to Joy (an anti-goal).
  - `test_regime_warnings_resolution`: a coarse grid gives a message naming "deformation radius" and the number of
    cells; the notebook grid gives none.
- [ ] **Step 2: Run them; they fail where `regime_warnings` lacks the checks.**
- [ ] **Step 3: Measure, set the constants and bars, and implement the checks.**
- [ ] **Step 4: Run them.** `… pytest tests/test_lcs_wave_gates.py -m "slow or not slow" -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `test(lcs): wave gates 3, 5, 6 with measured bars; resolution warnings`

### Task 9: climt-fv v0.2.0

**Files:**
- Modify: `pyproject.toml` (version 0.2.0), `README.md` (an "LCS layer" section and the validated list),
  `climt_fv/lcs/__init__.py` (exports)

- [ ] **Step 1: Run the full suite.** `conda run -n climt python -m pytest -m "slow or not slow"`. Expected: all pass.
- [ ] **Step 2: Run the gyre notebook on this code.**
  `PYTHONPATH=~/github/climt-fv-lcs conda run -n climt jupyter nbconvert --to notebook --execute --output /tmp/gyre_check.ipynb ~/github/physical_oceanography/notebooks/01_wind_driven_gyre.ipynb`.
  Expected: no errors.
- [ ] **Step 3: Update the README and exports.**
- [ ] **Step 4: Commit.** `release: climt-fv 0.2.0 (LCS layer, general winds, sponges)`
- [ ] **Step 5: CHECKPOINT. Ask Joy to approve merging `feature/lcs` into `main`, tagging v0.2.0 and pushing.** Do
  nothing further until Joy says yes.

## Part C — physical_oceanography: helper and notebook 02 Waves (early February 2027)

### Task 10: The `lcs_movies` helper package

**Files:**
- Create in `~/github/po-mccreary`: `pyproject.toml` (name `lcs-movies`; depends on numpy, matplotlib, and
  `climt-fv[jax] @ git+https://github.com/CliMT/climt-fv@v0.2.0`), `src/lcs_movies/__init__.py`,
  `src/lcs_movies/render.py`
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: `ModeRun`, `Domain`, `WindSpec`.
- Produces:
  - `sea_level_movie(run, domain, *, mode_index=0, arrows=True, arrow_every=None, sqrt_arrows=False, vmax=None,
    winds=(), title="") -> FuncAnimation`.
    - Draws filled contours of d in cm, equal aspect in degrees, a calibration arrow, a day counter, and the wind
      structure as arrows.
    - `sqrt_arrows` applies (C.9): (u, v) → (u, v)/|u|^{1/2}.
  - `show(anim)` returns IPython HTML via `to_jshtml`. `save_mp4(anim, path)`.

- [ ] **Step 1: Write the failing tests** (Agg backend, using a synthetic 3-frame `ModeRun`).
  - The animation has 3 frames.
  - Under `sqrt_arrows`, the arrow lengths equal |u|^{1/2}.
  - `show` returns HTML containing `<script`.
- [ ] **Step 2: Run them and see them fail.** `conda run -n climt python -m pytest tests -v` in the worktree.
- [ ] **Step 3: Implement**, following the style of the gyre notebook's figures.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat: lcs_movies rendering helper`

### Task 11: Notebook 02 Waves (7.1, 7.2b, 7.4a, 8.3a, 8.1a, 8.2a)

**Files:**
- Create: `notebooks/build_02_waves.py`, `notebooks/02_waves.ipynb` (generated), `scripts/standin_timing.py`

**Interfaces:**
- Consumes: `Domain`, `MODE1`, `run_mode`, the Task 7 initial states, `regime_warnings`, `sea_level_movie`, `show`.

- [ ] **Step 1: Record each movie's set-up in a table at the top of `build_02_waves.py`.**
  - Take it from the captions. 7.2b chains through 7.2a.
  - The captions give no domain extents, frame intervals or run lengths. Read them off the book's figures and text,
    and record each choice with a reason.
- [ ] **Step 2: Choose each movie's grid.** It is the coarsest res whose Task 8 errors are within the bars. If the run
  then exceeds budget, shrink the domain before coarsening.
- [ ] **Step 3: Write `scripts/standin_timing.py <build-script> <movie>`.**
  - It runs that movie's cell with `OMP_NUM_THREADS=2` and
    `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`, checks with `ps` that CPU stays
    ≤ 200%, and prints 2× the wall time, compilation included.
  - Re-measure `CELL_STEPS_BUDGET`; if it is off by more than 20%, update it in climt-fv in a follow-up commit.
  - Expected: every movie under 300 s.
- [ ] **Step 4: Write the build script**, as the gyre build script does.
  - A pinned install cell (climt-fv v0.2.0 and lcs-movies at this branch's tag).
  - JAX x64 on.
  - Per movie: one marked knob cell with the knobs of spec §6.2 that apply; a "what do you expect?" prompt; `run_mode`;
    `show(sea_level_movie(...))`; a "how does it differ?" prompt.
  - `regime_warnings` is printed before each run.
- [ ] **Step 5: Build and execute the notebook.** `conda run -n climt python notebooks/build_02_waves.py`, then
  `jupyter nbconvert --execute` with `PYTHONPATH` set to the climt-fv worktree. Expected: no errors and no regime
  warnings at the defaults.
- [ ] **Step 6: Compare against the book.** Render 3 frames per movie to PNG and compare them with the book's figures
  for the same solutions (the Ch. 7–8 figures). Note any disagreement and investigate it before going on.
- [ ] **Step 7: Commit.** `feat: notebook 02 waves (7.1, 7.2b, 7.4a, 8.3a, 8.1a, 8.2a)`
- [ ] **Step 8: CHECKPOINT. Ask Joy to time the notebook in Colab** (this needs v0.2.0 pushed, Task 9), and to
  approve pushing and merging the branch.

## Part D — notebook 03 Ekman (10.1a, 10.4)

### Task 12: Gate 10a — x-uniform equatorial wind (the 10.4 set-up)

**Files:**
- Test: `tests/test_lcs_equatorial_gates.py`

- [ ] **Step 1: Write the test** `test_x_uniform_equatorial_jet`.
  - Set-up: equatorial β, cyclic x, walls at ±30°, uniform τˣ switched on.
  - On the equator, u_t = F − p_x + βyv with F = τ₀/(ρ₀H₁). With p_x = 0 and y = 0, the equatorial u is exactly F·t.
    Assert this within the bar, using the mean of the two u rows beside the equator's v row.
  - For |y| ≥ 5R₀, the time mean of v over the local inertial period is within the bar of the Ekman drift
    −F/(βy).
  - This replaces spec gate 10's "until the fronts arrive" with an exact statement. Task 18 keeps the 14.1a patch
    measurement as a reported number.
- [ ] **Step 2: Run it.** Expected: PASS. If it fails, debug the equator placement first.
- [ ] **Step 3: Commit.** `test(lcs): x-uniform equatorial wind gate (10a)`

### Task 13: Notebook 03 Ekman

**Files:**
- Create: `notebooks/build_03_ekman.py`, `03_ekman.ipynb`, on branch `feature/mccreary-03-ekman` off the 02 branch.

- [ ] **Step 1: Write the set-ups.** 10.1a: constant f at 30°N, uniform τʸ, cyclic. 10.4 chains through 10.3a:
  equatorial β, uniform τˣ, cyclic, `sqrt_arrows=True`. Record the run lengths.
- [ ] **Step 2: Build the notebook** as in Task 11, steps 4–5.
- [ ] **Step 3: Run the stand-in timing.** Expected: < 300 s.
- [ ] **Step 4: Compare** frames with the book's Ch. 10 figures.
- [ ] **Step 5: Commit**, then **CHECKPOINT**: Joy's Colab timing, push and merge.

## Part E — notebook 04 Sverdrup and Ekman pumping (11.1a, 11.3b, 12.1a, 12.3a)

### Task 14: Gates 7 and 8, and the Munk-width regime

**Files:**
- Create: `tests/test_lcs_forced_gates.py` (slow, jax)
- Modify: `climt_fv/lcs/domain.py` (`MIN_CELLS_PER_MUNK`)

- [ ] **Step 1: Write the tests.**
  - `test_fplane_ekman_pumping_growth` (gate 7, 12.1a set-up, constant f):
    - Reference: by Ekman pumping, ∂p/∂t = −c²·curl τ/(ρ₀H₁f), with curl τ = −τ₀X(x)Y′(y).
    - Assert that after 5 inertial periods, the relative L2 error of p/t against that rate over the patch interior
      (more than 3R from its edge) is ≤ the bar.
  - `test_sverdrup_interior` (gate 8): once the long Rossby front (speed βR²) has crossed the patch, v is within the
    bar of curl τ/(ρ₀H₁β).
    - To keep the run short, use the 11.1b latitude (12.5°N) and a 10° patch at 0.5°, recorded as a deviation from
      11.1a.
  - `test_munk_width_lcs` (11.3b set-up, ν_h = 500 m² s⁻¹): the western boundary current width from
    `boundary_current_width` is within the bar of (ν_h/β)^{1/3} at the notebook grid. From this, set
    `MIN_CELLS_PER_MUNK` and its `regime_warnings` check.
- [ ] **Step 2: Run, measure, set the bars.** Expected: PASS.
- [ ] **Step 3: Commit.** `test(lcs): Ekman pumping, Sverdrup interior and Munk-width gates`

### Task 15: Notebook 04 Sverdrup and Ekman pumping

- [ ] **Step 1: Write the set-ups.**
  - 11.1a: τˣ patch 20°×20° at (60°E, 30°N), mid-latitude β, open W.
  - 11.3b, chained through 11.3a: (40°E, 30°N), ν_h = 500 m² s⁻¹, closed W, open E.
  - 12.1a: (50°E, 30°N), constant f, open E and W.
  - 12.3a: the same as 12.1a with mid-latitude β.
  - Run lengths: about 1000 days for the Rossby front to cross 20° at 30°N. Measure, and record.
- [ ] **Steps 2–5:** as in Task 13, steps 2–5. If 11.1a misses the budget, shrink the domain (spec §9a.1).

## Part F — notebook 05 Coastal (13.2a, 13.4d)

### Task 16: Gate 9 — coastal response to alongshore wind

**Files:**
- Test: add to `tests/test_lcs_forced_gates.py`

- [ ] **Step 1: Write the tests.**
  - `test_coastal_jet_growth` (gate 9):
    - Set-up: constant f at 30°N (the 13.1 set-up, the f-plane parent of 13.2a); y-periodic, y-uniform τʸ; closed
      east wall; open west.
    - Reference, from the long-wave equations u_t − fv + p_x = 0, v_t + fu = F, p_t + c²u_x = 0 with u = 0 at the
      wall: v = F·t·e^{(x − x_E)/R} and p = c·F·t·e^{(x − x_E)/R}, with R = c/f. Equatorward τʸ lowers p
      (upwelling).
    - Assert that the coastal growth rates of v and p, averaged over inertial periods, are within the bar of F and cF,
      and the offshore e-fold is within the bar of R.
  - `test_coastal_kelvin_poleward` (13.1 band set-up): the coastal p signal's front travels poleward at c, within the
    bar.
- [ ] **Step 2: Run, measure, set the bars.** Expected: PASS.
- [ ] **Step 3: Commit.** `test(lcs): coastal jet and poleward Kelvin gate (9)`

### Task 17: Notebook 05 Coastal

- [ ] **Step 1: Write the set-ups.**
  - 13.2a, chained through 13.1: τʸ with X ≡ 1, Y from (C.7b) with Δy = 20° and y_m = 30°N; mid-latitude β; closed E,
    open W; switched on.
  - 13.4d, chained through 13.4a: the same with T = sin(2πt/365 d).
  - Knobs: P, ν_h, f option.
- [ ] **Steps 2–5:** as in Task 13, steps 2–5.

## Part G — notebook 06 Equatorial (14.1a, 14.4, 15.4a; March 2027)

### Task 18: Gate 10b (reported) and gate 11 (basin resonance, soft)

**Files:**
- Test: add to `tests/test_lcs_equatorial_gates.py` (slow, jax)

- [ ] **Step 1: Write the tests.**
  - `test_yoshida_patch_growth` (14.1a: Δx = 20° at 60°E, Y ≡ 1, open E and W): record u(x_m, 0, t)/(F·t) until it
    departs by 10%, and the time it departs. Assert only that the early-time ratio is within the bar of 1.
  - `test_basin_resonance_ratio` (gate 11, soft):
    - The basin is 20°E–100°E (L_x = 80°, inferred from the 14.2d and 15.3 captions; record this), closed, with
      ν_h = 500 m² s⁻¹. Forcing: τˣ (C.7b) with Δx = Δy = 20° at (60°E, 0°), sin at P = 155.6 d.
    - Read §15.4.1 for the book's amplitude metric, and use it.
    - Assert both ratios within ±30% of 0.35 ([0.245, 0.455]): this run against the open-west run (15.4b), and the
      P = 311.2 d run (15.4c) against this one.
    - Run 4 forcing periods and use the last 2.
  - On a miss, investigate (sponge reflection, ν_h, grid); ship with a note only once the cause is understood.
- [ ] **Step 2: Run them; record the numbers.** Expected: PASS, or an understood miss reported to Joy.
- [ ] **Step 3: Commit.** `test(lcs): Yoshida patch growth and basin resonance (gate 11)`

### Task 19: Notebook 06 Equatorial

- [ ] **Step 1: Write the set-ups.**
  - 14.1a as in Task 18.
  - 14.4: 14.1a closed on both sides.
  - 15.4a: closed, with the period knob preset to 155.6 d and 311.2 d, and a toggle for the open west of 15.4b.
- [ ] **Steps 2–5:** as in Task 13, steps 2–5. 15.4a is the longest run; check it against the budget first.

## Part H — vertical modes and notebook 07 EUC

### Task 20: `climt_fv.lcs.modes` — the vertical-mode solver (gates 12, 13, 15a)

**Files:**
- Create: `climt_fv/lcs/modes.py`
- Test: `tests/test_lcs_modes.py`

**Interfaces:**
- Produces:
  - `wind_structure(z, h_m=100.0)`: (C.6) with prefactor 4/(3h_m), so that ∫Z dz = 1.
  - `class VerticalModes(NamedTuple): c; z; dz; psi; norm; H; psi_int`, where `psi` is `(n, nz)` with ψ(0) = 1,
    `norm` = ∫ψ², `H` = norm/∫Zψ, and `psi_int` = ∫_{−D}^{z}ψ.
  - `vertical_modes(N2, D=4000.0, n_modes=25, nz=1000, h_m=100.0) -> VerticalModes`. `N2` is a callable of z, or a
    `(z, N2)` pair interpolated linearly.
  - `project(f_z, modes, include_barotropic=True)` and `synthesize(coeffs, modes, z)`.
  - Discretisation: ψ at nz uniform cell centres; ψ_z/N² on faces, with 0 at the top and bottom faces. The
    symmetric tridiagonal operator goes to dense `numpy.linalg.eigh` (about 0.3 s at nz = 1000). Drop the
    barotropic λ = 0 mode.

- [ ] **Step 1: Write the failing tests.**
  - `test_constant_N` (gate 12): N_b = 2.2237×10⁻³ s⁻¹.
    - cₙ = N_bD/(nπ) and ψₙ = cos(nπz/D), within the measured bar; second-order convergence in nz.
    - Hₙ matches Table 5.1's upper block (read the book). Record why c₁ = 2.83 m/s here and 2.85 m/s in the table.
  - `test_exponential_N` (gate 13): N = N₀e^{z/b}. With ξ = (N₀b/c)e^{z/b}, ψ_z/N² = a J₀(ξ) + b′ Y₀(ξ) vanishes at
    both ends. The eigencondition is J₀(ξ₀)Y₀(ξ_D) − J₀(ξ_D)Y₀(ξ₀) = 0, with ξ₀ = N₀b/c and ξ_D = ξ₀e^{−D/b}. Solve it
    with `scipy.special` and `scipy.optimize.brentq` (test-only). cₙ agrees within the bar.
  - `test_wind_structure_integral`: ∫Z = 1. Under constant N_b, xZpsi (∫Zψ₁/∫Z) = 1.000 to 3 decimals (Table 5.1).
  - `test_projection_converges` (gate 15a): Z synthesised from N = 25, 50, 100 modes plus the barotropic mode; the L2
    error falls monotonically.
  - `test_runtime`: 25 modes at nz = 1000 in < 2 s.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(lcs): vertical-mode solver (gates 12, 13, 15a)`

### Task 21: Multi-mode reconstruction and the equatorial reducer (gate 15b); climt-fv v0.3.0

**Files:**
- Create: `climt_fv/lcs/reconstruct.py`
- Test: `tests/test_lcs_reconstruct.py`

**Interfaces:**
- Consumes: `VerticalModes`, `run_modes`.
- Produces:
  - `equatorial_snapshot(domain) -> Callable[[SWState], dict]`, returning `u_eq` (the mean of the two u rows beside
    the equator, cropped, float32) and `w_eq` (= −(∂ₓu + ∂ᵧv) at the equator).
  - `section(amps, modes, z)` = Σ aₙψₙ(z) → `(nz, nx)`, and `w_section(w_amps, modes, z)` = Σ wₙ ψ_intₙ(z).

- [ ] **Step 1: Write the failing tests.**
  - `test_section_sums_modes`: compared against a hand-computed two-mode sum.
  - `test_discrete_continuity` (gate 15b): for a two-mode run, reconstruct u and v at levels from full-field frames,
    and w from `w_section`. The residual of ∂ₓu + ∂ᵧv + ∂_zw (C-grid differences in x and y, the exact ψ_int relation
    in z) is ≤ 1e-12 relative.
- [ ] **Step 2: Run them, implement, run again.** Expected: PASS.
- [ ] **Step 3: Run the full suite and update the README and version to 0.3.0. Commit.**
  `release: climt-fv 0.3.0 (vertical modes, reconstruction)`
- [ ] **Step 4: CHECKPOINT. Ask Joy to approve merging to `main`, tagging v0.3.0 and pushing.**

### Task 22: The realistic N_b profile (gate 14)

**Files:**
- Create in physical_oceanography: `scripts/build_nb_profile.py`, `src/lcs_movies/data/nb_realistic.txt` (z in m and
  N² in s⁻², with a header naming the source), `checks/check_table_5_1.py`

- [ ] **Step 1: CHECKPOINT. Ask Joy before downloading.** The download is the World Ocean Atlas 2023 annual-mean
  temperature and salinity at 1° from NOAA NCEI. Give the file names and sizes, found from the NCEI listing without
  downloading. Use them only on a yes.
- [ ] **Step 2: Write `build_nb_profile.py`.**
  - Average T and S over 5°S–5°N, 40–100°E; compute N² with `gsw` (script-only dependency); smooth with a running
    mean over ~20 m; extend to 4000 m.
  - Write the table.
- [ ] **Step 3: Write `check_table_5_1.py`.**
  - `vertical_modes` on the table, then compare c₁…c₅ with 2.65, 1.67, 1.05, 0.748, 0.597 m/s; pass within 3%.
  - Check the Hₙ⁻¹ shape: H₁⁻¹ ≈ 3.59 km⁻¹, and mode 2 couples more strongly with r₂ = 1.55.
  - Print the table.
- [ ] **Step 4: Run it.** Expected: PASS. If WOA cannot meet 3% after reasonable smoothing choices, digitise
  Fig. 5.1 from a `pdftoppm` render of its page, record how, and re-run.
- [ ] **Step 5: Commit.** `feat: realistic N_b profile (WOA) and Table 5.1 check`

### Task 23: EUC cost, gate 16, section movie, notebook 07

**Files:**
- Modify: `src/lcs_movies/render.py` (add `section_movie`)
- Create: `checks/check_euc_16_8b.py`, `notebooks/build_07_euc.py`, `07_euc.ipynb`

**Interfaces:**
- Produces: `section_movie(sections_u, sections_w, x_lon, z, t, *, w_scale, title="") -> FuncAnimation`: u shaded,
  (u, w) arrows, with the w scaling labelled.

- [ ] **Step 1: Write the set-up** (16.8b, chained through 16.8a).
  - Realistic N_b, N = 25, A = A′ = 2.6×10⁻⁸ m² s⁻³, ν_h = 0.
  - τˣ: X from (C.7b) with Δx = 40° at 60°E; Y with y_plateau = 10° and dy = 20° about the equator; switched on.
  - Equatorial β, open E and W (book sponge; smooth if reflections show).
  - Read the basin extent and frame interval from the book's Ch. 16 figures, and record them.
- [ ] **Step 2: Measure the run length.** The time for the EUC core speed to change by < 5% over 6 months, compared
  with the book's video description (§16.2.3.2). Record it.
- [ ] **Step 3: Measure cost** with `standin_timing.py`, and the compilation total. If over budget, apply the §8
  levers in order, and record which:
  1. Narrow the meridional domain.
  2. Use a 0.5° grid, accepted only if the EUC depth and core speed change by < 10%.
  3. Use fewer frames.
  4. Ship stored output plus a cheaper live variant.

  If compilation exceeds 30 s, apply the kₙ ladder of Task 6.
- [ ] **Step 4: Write `check_euc_16_8b.py`** (gate 16, soft).
  - Define the EUC thickness as the vertical distance between the depths where u falls to half its core maximum, at
    the longitude of the core maximum, at the measured steady state.
  - Pass within ±30% of 100–150 m ([70, 195] m).
  - Also print the core depth and speed.
- [ ] **Step 5: Implement `section_movie`** (a test like Task 10's), and build and execute the notebook with the
  `equatorial_snapshot` reducer. The knobs are A = A′, the open or closed sides (16.8c and d), and N.
- [ ] **Step 6: Compare** with the book's Ch. 16 EUC figures.
- [ ] **Step 7: Commit**, then **CHECKPOINT**: Joy's Colab timing, push and merge.
