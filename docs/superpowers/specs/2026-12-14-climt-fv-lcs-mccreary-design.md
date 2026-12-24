# climt-fv: the linear continuously stratified (LCS) model, and the McCreary & Shetye notebooks — design

Date: 2026-12-14. Status: draft for approval (builder check done; Joy's answers of 2026-12-14 folded in).

## 1. Intent

Students in Joy's oceanography class (the same class as the gyre notebook, starting late January 2027) run, in Google
Colab, the model solutions that McCreary & Shetye use to explain upper-ocean dynamics. They change the forcing period,
the walls or β, and watch what happens. The book's solutions come from the **linear, continuously stratified (LCS)
model**. That model expands the ocean in vertical normal modes and solves one linear shallow-water problem per mode.

**Source.** McCreary & Shetye, *Observations and dynamics of circulations in the North Indian Ocean* (Springer),
draft of 4 May 2022: `~/Dropbox/IISER_Stuff/Teaching/Oceanography/Shetye_McCreary_Book/NIObook(VerSN).pdf`. The
model is in Ch. 5.2 (eqs. 5.10–5.18, Table 5.1, Fig. 5.1) and Appendix C (eqs. C.1–C.9). Each chapter ends with its
video captions. None of the book's model videos are on disk; the 13 mp4s in that folder are the observational
videos of Ch. 1–4.

**Why.** The book's movies are the way the dynamics gets taught: "derive in the morning, watch the numerical solution
in the afternoon" (book preface). Running them, rather than watching them, lets students ask "what if" and see the
answer. For climt-fv, this is the next rung after the gyre core. It adds general forcing, open boundaries and
vertical modes, and the gyre spec's §9 had already listed "more layers" as a later step.

**Rule carried over (2026-12-13):** every piece is checked against an analytic solution or a published result before
students get the notebook that uses it. The book supplies most of those answers.

## 2. Decisions taken with Joy (2026-12-14)

1. Scope: **18 movies**, not the book's 184. That is 17 single-mode movies plus the multi-mode Equatorial
   Undercurrent (16.8b, "the EUC is worth it"). The list is in §6.
2. **Students run them in Colab**, as in the gyre notebook. **3–5 minutes per run is acceptable.**
3. **Released topic by topic** as the course reaches each subject, not all at once.
4. **Approach A** (§9): extend climt-fv's shallow-water core. Do not write a separate LCS model.
5. **Timing:** waves in early February 2027, equatorial in March. Ekman, Sverdrup and coastal fall between them; the
   EUC follows the equatorial notebook.
6. **Book-read numbers are soft checks.** Gates 11 (amplitude ratio ≈ 0.35) and 16 (EUC 100–150 m) compare against
   numbers the book reads off its own movies. They pass within ±30%. A miss is investigated, and the notebook ships
   with a note only once the cause is understood. Gates against analytic solutions stay hard.

## 3. Goals, non-goals, anti-goals

**Goals**
- climt-fv: the core extensions of §5.1, the vertical-mode solver (§5.2), the multi-mode driver (§5.3) and the
  equatorial/coastal wave initial states (§5.4), with the validation gate of §7 as pytest tests.
- `physical_oceanography`: six topic notebooks (§6) and a small book-style rendering helper (§5.5).
- Every run in a notebook finishes in **≤ 5 min on Colab's free CPU**, compilation included.

**Non-goals**
- The other 166 movies as shipped artefacts. The knobs (§6.2) let students reach many of them, for example 13.4a → 13.4d.
- Ch. 17 (the 2½-layer model with entrainment and detrainment), Video 1.3 and Videos 17.1a/b (realistic coastline,
  SCOW and Hellerman–Rosenstein winds, a JAMSTEC model run).
- Spherical geometry. The book itself works in Cartesian coordinates (App. C).
- Nonlinear terms. The LCS model is linear by construction.
- The Kelvin-wave damper σ_k (C.5) and the offshore damper ν_hd v_xx (C.4). None of the 18 movies uses them.
- Remaking the book's PyFerret look pixel for pixel.

**Anti-goals** (failures even if the code works)
- A run that takes longer than ~5 min in Colab: students stop experimenting.
- Sponges that reflect visibly. Waves coming back from a supposedly open boundary teach the wrong physics.
- A movie that looks like the book but disagrees with the book's analytic solution.
- Students having to read library code to change a knob: all knobs sit in one marked cell per experiment.
- Default settings outside the validated regime: wave speeds, decay scales or boundary-layer widths off by more than
  the gate's measured bars (§9a.1), with no warning shown.

## 4. The model

### 4.1 Equations (book App. C, eq. C.1, restricted to what the 18 movies use)
For each baroclinic mode n, with pₙ the modal pressure (velocity², ρ absorbed), cₙ its characteristic speed and Hₙ
its wind-coupling depth:

    ∂uₙ/∂t − f vₙ + ∂pₙ/∂x =  τˣ/(ρ₀Hₙ) − γₙ uₙ + ν_h ∇²uₙ − σ_d(x) uₙ
    ∂vₙ/∂t + f uₙ + ∂pₙ/∂y =  τʸ/(ρ₀Hₙ) − γₙ vₙ + ν_h ∇²vₙ
    ∂pₙ/∂t /cₙ² + ∂uₙ/∂x + ∂vₙ/∂y = −(γ′ₙ + σ_d(x)) pₙ/cₙ²

γₙ = A/cₙ² and γ′ₙ = A′/cₙ², where A and A′ are the book's vertical-mixing constants. Sea level from mode n is
dₙ = pₙ/g (5.18c). The book uses cgs units; the code uses SI.

### 4.2 Mapping onto the existing core (why approach A works)
This system is climt-fv's linear 1½-layer shallow water with

    H := Hₙ,   g′ := cₙ²/Hₙ,   h − H = pₙ Hₙ/cₙ²,   r := γₙ,   A_visc := ν_h.

Then g′∇h = ∇pₙ, the wind term τ/(ρ₀H) matches, and continuity divided by H is the pₙ equation. The core keeps h
internally. The LCS layer converts to pₙ and dₙ at its boundary, so students see the book's variables. Two terms are
missing from the core and are added in §5.1: the damping of h (γ′ₙ) and the sponge σ_d.

### 4.3 Vertical structure (book §5.2.3–5.2.6)
- Modes ψₙ(z) solve (ψₙ_z / N_b²)_z = −ψₙ/cₙ² with ψₙ_z = 0 at z = 0 and z = −D. The surface is a rigid lid,
  D = 4000 m, and ψₙ(0) = 1 (5.10a–c).
- Wind coupling: 1/Hₙ = ∫Z ψₙ dz / ∫ψₙ² dz (5.17), with Z(z) from (C.6) and h_m = 100 m: constant in the top 50 m,
  falling linearly to 0 at 100 m, ∫Z dz = 1. The prefactor printed in (C.6) is hard to read in the PDF text. Fix it
  from the stated normalisation ∫Z dz = 1 (it comes out as 4/(3h_m)) and check against Table 5.1 (xZpsi = 1.000 for
  mode 1 at constant N_b).
- Reconstruction (5.15): u = Σ uₙψₙ(z), p = Σ pₙψₙ(z), w = Σ wₙ ∫_{−D}^{z} ψₙ dz′. Here wₙ = −(∂ₓuₙ + ∂ᵧvₙ); this
  follows from (5.16c) and (5.18a), and holds exactly with or without A′ damping when κ_h = 0.
- **Two N_b profiles.**
  - Constant: N_b = 2.2237×10⁻³ s⁻¹. Analytic ψₙ = cos(nπz/D) and cₙ = N_bD/(nπ). This gives c₁ = 2.83 m/s, but
    Table 5.1 says 2.85 m/s; the builder finds out why (rounding, or a different D or N_b) and records it.
  - **Realistic: the book does not tabulate it; Fig. 5.1 only draws it.** Proposal: build it from World Ocean Atlas
    annual-mean T and S averaged over 5°S–5°N, 40–100°E. That is the averaging region the Video 17.1 caption uses for
    a profile "similar to the observed N_b profile in Fig. 5.1". Accept it if c₁…c₅ fall within ~3% of Table 5.1
    (2.65, 1.67, 1.05, 0.748, 0.597 m/s) and the Hₙ⁻¹ row keeps its shape (mode 2 couples to the wind more strongly
    than mode 1, r₂ = 1.55). If WOA cannot meet that, digitise Fig. 5.1 instead.
  - The profile ships as a small text table in `physical_oceanography`, with the script that built it. Only the EUC
    movie uses it.
- **Single-mode movies (Ch. 7–15) take c₁ and H₁ from Table 5.1 directly** (realistic block: c₁ = 2.65 m/s,
  H₁ = 1/3.59 km⁻¹ ≈ 279 m; the Ch. 8 captions use c = 2.64 m/s). They need no mode solver.

### 4.4 Geometry, forcing and boundaries (book App. C)
- Cartesian domain given in degrees: x = Re·λ, y = Re·φ, Re = 6370 km, no cos φ factor (App. C).
  Δx = Δy = 0.25° (0.1° for basins narrower than 80°).
- Coriolis, three options: constant f = 2Ω sin θ₀; mid-latitude β-plane f₀ + β₀(y − y₀) with θ₀ at mid-domain and
  β₀ = 2Ω cos θ₀/Re; equatorial β-plane f = βy with β = 2Ω/Re = 2.28×10⁻¹¹ m⁻¹ s⁻¹.
- Walls: closed and no-slip, or cyclic east–west. **Open boundaries** extend the domain by L_d = 20° (40° where the
  caption says so) and add the double-ramp damper (C.3) to the u and p equations. The steep ramp has x₁ = 500 km,
  γ₁ = cₙ/(86.2 km); the gentle ramp has x₂ = 1500 km, γ₂ = cₙ/(750 km). The "smoothed" variant some equatorial
  runs use has L_d = 40°, γ₁ = cₙ/(500 km), x₂ = 4000 km, γ₂ = cₙ/(2000 km). Damping regions are cropped from plots.
- Wind (C.7): τ = τ₀ X(x) Y(y) T(t) for either component.
  - X = ½[1 + cos(2π(x − x_m)/Δx)] inside |x − x_m| < Δx/2 and 0 outside; Y has the same form (C.7b).
  - X ≡ 1 or Y ≡ 1 where a caption says so; Y from (16.1) for the EUC.
  - T(t) = θ(t) (switched on) or sin(ωt) θ(t).
  - Default τ₀ = 1.5 dyn cm⁻² = 0.15 N m⁻².
- Initial-value movies (Ch. 7–8) start from analytic states (§5.4) with no wind.

## 5. What gets built

### 5.1 Core extensions in `climt_fv.shallow_water`
1. **Wind of any shape:** τˣ and τʸ on their own faces, built from hashable specs (component, τ₀, x_m, y_m, Δx, Δy,
   profile kinds, time kind, period). The time factor is evaluated in the tendency from t, so it stays traced under
   JAX. The current `wind="single"|"double"|"none"` options keep working.
2. **Damping of h** (−γ′(h − H)) alongside the existing momentum drag r.
3. **Sponges:** σ_d(x) for an east and/or west open side, built into the geometry from a hashable spec and applied in
   the tendency to u and to h − H.
4. **Coriolis reference latitude y₀ is free**, so the equator can sit anywhere in the domain. The three f options of
   §4.4 are provided through a degrees-based domain helper.
5. **Mode-dependent scalars traced, not static.** g′, H, r and γ′ (and dt, already traced) become run-time arguments.
   Then the 25 EUC modes share **one** JAX compilation. With `SWParams` static, every mode would recompile, and 25
   compilations alone could cost minutes.
6. `max_stable_dt` includes the new damping and sponge rates in its real-axis limit.
7. Existing behaviour and the existing gate stay unchanged: the gyre notebook pins v0.1.0 and must keep working on
   the new tag.

### 5.2 Vertical modes (`climt_fv.lcs` or similar; names are the builder's)
A NumPy-only Sturm–Liouville solver: finite differences on a fine z grid, then a symmetric generalised eigenproblem
(no scipy at import, per the climt-fv rule). It returns cₙ, ψₙ(z), ∫ψₙ², Hₙ for a given Z(z), and ∫_{−D}^{z}ψₙ.

### 5.3 LCS driver
- `mode_params(c, H, A, A′, …)` gives the per-mode shallow-water parameters (§4.2). Single-mode and multi-mode runs
  both return pₙ, dₙ, uₙ, vₙ at frame times.
- **Each mode gets its own time step,** chosen as an integer fraction of the frame interval, so frames line up. The
  gravity-wave limit grows like 1/cₙ, but the inertial limit √3/f_max caps it. So the cost is not N mode-1 runs, but
  neither is it Σ cₙ/c₁ (§8).
- **Memory:** the driver takes a reducer, so a multi-mode run keeps only what the movie shows. For the EUC that is the
  equatorial row of uₙ and wₙ per frame. Single-mode frames are kept cropped (sponges removed) in float32. Budget:
  ≤ 1 GB per run in Colab.
- Reconstruction of u, w and p on (x, z) or (y, z) sections from the modal amplitudes (§4.3).

### 5.4 Initial states (book Ch. 7–8)
- Cosine bump p₀(1 + cos πr/R)/2 for r < R (7.1, 7.2b).
- Coastal Kelvin wave (7.4a): p₀X(x)e^{−y′/R}, u = p/c, R = c/f.
- Equatorial Kelvin wave (8.3a): p₀X(x)e^{−η²/2}, η = y/R₀, R₀ = (c/β)^{1/2} = 351 km, u = p/c.
- Long-wavelength j = 1 Rossby packet (8.1a, eqs. 8.12 with k from 15.3b) and Yanai packet (8.2a, eqs. 8.24–8.25).
  Both need Hermite-function meridional structures and the equatorial dispersion relation.
- Each packet uses the caption's envelope X(x) = cos(πx′/Δx) inside |x′| < Δx/2 and is cyclic east–west.

### 5.5 Rendering helper (in `physical_oceanography`, builder's call: plotting stays out of climt-fv)
- Sea level d in cm as filled contours, with current arrows subsampled. Use the √-amplitude option (C.9) where the
  caption asks for it. Add a calibration arrow, a time counter and the wind structure as arrows.
- Domain plots in degrees with equal aspect, so the book's slope correction (C.8) is not needed.
- For the EUC, an equatorial (x, z) section of u (shading) with (u, w) arrows, w scaled for visibility and the
  scaling labelled.
- Output: an inline Colab animation (matplotlib `to_jshtml` or `to_html5_video`) and optionally an mp4. House style
  follows the gyre notebook.
- Installed in Colab next to climt-fv from the `physical_oceanography` repository (pinned).

## 6. The notebooks

### 6.1 The 18 movies, by topic (= release order, following the book's chapters)

| Notebook | Movie | What it shows | Set-up (from the caption) |
|---|---|---|---|
| 02 Waves | 7.1 | Gravity waves from a small bump; geostrophic adjustment | constant f at 10°N, R = 1°, closed |
| | 7.2b | Large bump on the β-plane: adjustment, then westward Rossby drift | mid-lat β, centre (60°E, 30°N), R = 10°, open E and W |
| | 7.4a | Coastal Kelvin wave | constant f at 10°N, cyclic |
| | 8.3a | Equatorial Kelvin wave | equatorial β, R₀ = 351 km, cyclic |
| | 8.1a | Long j = 1 Rossby packet, P = 45 d | equatorial β, cyclic |
| | 8.2a | Yanai packet, P = 15 d | equatorial β, cyclic |
| 03 Ekman | 10.1a | Inertial oscillations and Ekman drift, switched-on uniform τʸ | constant f at 30°N, cyclic |
| | 10.4 | The same on the equator with uniform τˣ: Ekman divergence | equatorial β, cyclic, √ arrows |
| 04 Sverdrup and Ekman pumping | 11.1a | Rossby waves set up the Sverdrup interior | τˣ, 20° × 20° at (60°E, 30°N), mid-lat β, open W |
| | 11.3b | Closed western boundary: Munk layer | (40°E, 30°N), ν_h = 5×10⁶ cm² s⁻¹, closed W, open E |
| | 12.1a | Ekman pumping on an f-plane: keeps growing | τˣ at (50°E, 30°N), constant f, open E and W |
| | 12.3a | The same on the β-plane: Rossby waves carry it west, a steady state | mid-lat β |
| 05 Coastal | 13.2a | Eastern-boundary upwelling under alongshore τʸ | Y from (C.7b), Δy = 20°, y_m = 30°, mid-lat β, closed E, open W |
| | 13.4d | Annual alongshore forcing: Rossby waves radiate from the coast | P = 365 d |
| 06 Equatorial | 14.1a | Switched-on τˣ: Yoshida jet, Kelvin and Rossby waves | Δx = 20° at 60°E, Y ≡ 1, equatorial β, open E and W |
| | 14.4 | The same in a closed basin: reflections and ringing | closed E and W |
| | 15.4a | Basin resonance at P = 4L_x/c = 155.6 d | L_x = 80°, c = 2.647 m/s, ν_h = 5×10⁶, closed |
| 07 EUC | 16.8b | Equatorial Undercurrent under switched-on easterlies | realistic N_b, N = 25, A = A′ = 2.6×10⁻⁴ cm² s⁻³, τˣ 40–80°E, Y (16.1), open E and W |

Basin extents, plot windows, frame intervals and run lengths are **not in the captions.** The builder reads them off
the book's figures and the surrounding text (where the PDF is unclear, chooses values that show the process) and
records each choice.

### 6.2 Shape (as the gyre notebook)
- Repository `physical_oceanography`, files `notebooks/0N_<topic>.ipynb` generated by `build_0N_<topic>.py` scripts.
  The first cell pins the climt-fv tag and the helper, and enables JAX x64.
- Per movie: one parameter cell, a one- or two-line "what do you expect?" prompt, `run`, the animation, and a "how does
  it differ?" prompt. Notation follows the book (pₙ, cₙ, Hₙ, dₙ), which is also the notation of the lectures that use
  these movies.
- **Knobs** are the parameters the book itself varies between related videos: forcing period, wind component
  (τˣ/τʸ), which sides are open or closed, f (constant, mid-latitude β, equatorial β), ν_h, the mode's cₙ, and
  τ₀. Warnings appear when a choice leaves the validated regime, as defined by measured error in §9a.1, or when a
  sponge is narrower than the default.
- Naming: the core's viscosity is called `A`, but the book's A is vertical mixing. The notebooks use ν_h and A as the
  book does, and the LCS layer maps them.

## 7. Validation gate

Each item is a pytest test in climt-fv, or a check script in `physical_oceanography` for the data-dependent ones. Each
asserts against an analytic solution or a number the book (or a cited paper) gives. Bars are set from measurements
and recorded in the docstrings (climt-fv practice). A notebook ships only when the items it uses pass.

**Core extensions (needed by 02 onward)**
1. Damping: a uniform h anomaly decays at exactly γ′, and u at r; the existing tests still pass.
2. Wind: a uniform switched-on τʸ on an f-plane (cyclic) gives the analytic Ekman drift τ/(ρ₀Hf) plus inertial
   oscillations of period 2π/f (book Ch. 10 solution). This also checks the τʸ placement and T(t).
3. Sponge: the reflection coefficient of an incident coastal or equatorial Kelvin wave and of a long Rossby wave at
   the open side stays below a measured bar (target ≤ 5% in amplitude). Measured against the same run in a domain
   twice as wide.
4. Coriolis y₀ and the equatorial β-plane: covered by 5 and 6.

**Waves (02)**
5. Coastal and equatorial Kelvin waves travel at c within the bar and keep their e-folding scales c/f and
   (c/β)^{1/2}.
6. The Rossby and Yanai packets move at the group velocity of the Matsuno/book dispersion relation (8.12, 8.24,
   15.3b).

**Sverdrup, pumping, coastal (04, 05)**
7. 12.1a: on the f-plane, the response under the wind-curl patch grows linearly at the rate set by the curl, as in the
   book's Ch. 12 constant-f solution.
8. 11.1a: once the long Rossby front, travelling at βR², has passed, the interior matches the Sverdrup transport
   (the existing Sverdrup check in a new geometry).
9. 13.2a: alongshore flow and coastal pressure grow as in the book's Ch. 13 coastal solution, and the Kelvin signal
   travels poleward at c.

**Equatorial (06)**
10. 14.1a: the Yoshida jet's growth rate on the equator matches Ch. 14's analytic value until the Rossby and Kelvin
    fronts arrive.
11. 15.4a–c: the eastern-ocean amplitude at P = 155.6 d in the closed basin, against the open-west case and against
    the anti-resonant P = 311 d. The book reports both ratios as about 0.35. A literature check of the whole chain
    of reflections.

**Vertical modes and the EUC (07)**
12. Constant N_b: cₙ and ψₙ match cₙ = N_bD/(nπ) and cos(nπz/D), and Hₙ matches Table 5.1's upper block.
13. A second analytic profile: exponential N_b = N₀e^{z/b} has Bessel-function modes and eigenvalues.
14. The realistic profile reproduces Table 5.1's lower block within the bar of §4.3 (check script).
15. Reconstruction: summing the modal projections of Z(z) recovers Z, converging with N; w from wₙ satisfies discrete
    continuity with u.
16. 16.8b reaches the book's steady state: a well-defined EUC 100–150 m thick (book §16.2.3.2), unlike the undamped
    16.8a, whose EUC keeps thinning.

## 8. Cost and the 5-minute budget

Measured 2026-12-14 on Joy's laptop for one mode on 480 × 240 cells (120° × 60° at 0.25°), c = 2.65 m/s,
Δt = 5560 s: **JAX on CPU 2.4 ms per step = 14 s per model year**, NumPy 55–67 s per model year. Colab is assumed
about 2× slower, and the builder measures it.

- Single-mode movies run 1–3 model years, so they take under a minute to a few minutes on Colab. 15.4a needs several
  155.6-day cycles, about 2–4 years, and is the longest.
- **EUC:** 25 modes over a run length the builder measures (gate 16), probably a few years. Damping alone would be
  far slower for mode 1: 1/γ₁ = c₁²/A ≈ 8.6 years at A = 2.6×10⁻⁸ m² s⁻³ (mode 25: about 6 days). In the open basin
  the steady state comes mostly from waves leaving through the sponges, so the run length is measured as the time for
  the EUC to settle, guided by the book's video. With per-mode time steps capped by √3/f_max, the estimate at 0.25° over ±30° is about 8 mode-1
  equivalents. That is ~5 min on the laptop and ~10 min on Colab, over budget. In order, the levers are:
  1. narrow the meridional domain (the forcing sits within ±20°; f_max falls, so the cap rises);
  2. use a 0.5° grid, with a check that the EUC's depth and core speed change by less than a recorded tolerance;
  3. use fewer frames;
  4. last resort: ship stored output for the full run and let students vary a cheaper version live.
  The builder measures and picks.
- Compilation: one per notebook configuration (§5.1.5), target ≤ 30 s.

## 9. Approaches considered (chosen with Joy, 2026-12-14)

| | Approach | Trade-off | Outcome |
|---|---|---|---|
| A | Extend `climt_fv.shallow_water`; a thin LCS layer maps each mode onto it | Reuses a validated core; only the new pieces need checks; per-mode time steps; works in h internally, so p and d are converted at the edge | **Chosen** |
| B | A separate LCS model in the book's p form with all modes in one array | Same notation as the book; duplicates the C-grid code and its validation; one time step for all modes makes the EUC ~6× slower | Rejected |
| C | Small standalone models inside each notebook | Fastest to write; no shared validation or reuse; every fix made six times | Dropped |

## 9a. Calls made after the builder check (2026-12-14; Claude's calls, for Joy to check)

1. **Grid per movie, set by measured error rather than the book's rule.** On the book's grid (0.25° for basins ≥ 80°
   wide, 0.1° otherwise), the mid-latitude movies have c₁/f ≈ 36 km at 30°N, about 1.3 cells at 0.25°. 11.3b's Munk
   width is about 1 cell. So the "deformation radius below 2 cells" warning in §6.2 is replaced by a measured rule. For
   each movie, the builder measures the errors that gates 5–9 check (Kelvin and long-Rossby speeds, decay scales,
   Munk width) at the candidate grid. The default grid is the coarsest one whose errors stay within the gate's bars,
   and the notebook warns only when a student's knob pushes the error past those bars. If that grid misses the
   5-minute budget, the builder shrinks the domain to what the movie needs before coarsening the grid. The gates are
   measured at the grids the notebooks use.
2. **Colab timing.** Merging a notebook needs a stand-in timing: the laptop limited to 2 threads, times 2, under
   5 min. Releasing a notebook to students needs Joy's own Colab timing, as for the gyre notebook. The plan has one
   hand-off checkpoint per notebook for it.
3. **Order of work.** Waves are about seven weeks away, so the run-time-argument change of §5.1.5 is made first,
   with the other core extensions. The library's interface then changes once, in v0.2.0, before the first notebook.

## 10. Release

- climt-fv: a new tag (e.g. v0.2.0) once the items for the first notebook pass. Later tags follow as further pieces
  land; each notebook pins the tag it was validated on. Pushing tags and the repository is a step Joy approves when it
  comes, as for v0.1.0.
- `physical_oceanography`: each notebook on its own branch and merged when its gate passes and its Colab timing is
  measured.
- Order follows §6.1: 02 Waves first, 07 EUC last.

## 11. Left to the builder
Names and signatures; how the hashable wind and sponge specs are shaped; whether the LCS layer is a module or a
subpackage; the eigen-solver discretisation; basin extents, frame intervals and run lengths per movie (§6.1);
grid placement of the equator (the book puts v on y = 0, Video 16.3 caption); w scaling in section plots; test
resolutions and bars from measurements; which EUC cost lever to pull (§8); notebook figure details within the house
style. Equation numbers cited from the book are checked against the PDF before they go into code comments.

## References
McCreary & Shetye, *Observations and dynamics of circulations in the North Indian Ocean* (Springer; draft 4 May 2022),
Ch. 5, 7, 8, 10–16, Appendix C. Cane & Moore 1981 and Gent 1981 (basin resonance, via book §15.4.1). Matsuno 1966
(J. Meteor. Soc. Japan 44, 25–43; equatorial waves). McCreary 1980 (LCS model, via book §5.2). Moore & McCreary 1990
(double-ramp damper, via book App. C). World Ocean Atlas (realistic N_b). climt-fv shallow-water design,
`docs/superpowers/specs/2026-12-13-climt-fv-shallow-water-design.md`. Citations to be checked against the originals
(Zotero) by the builder.
