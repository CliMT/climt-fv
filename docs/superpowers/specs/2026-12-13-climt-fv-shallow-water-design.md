# climt-fv: rotating shallow water on a β-plane, and the wind-driven gyre notebook — design

Date: 2026-12-13. Status: draft for approval (Joy's answers to the builder check, 2026-12-13, folded in).

## 1. Intent

Two things, one feeding the other.

1. **A rotating shallow-water (RSW) core in climt-fv**: one active layer on a Cartesian β-plane in a closed basin, with
   wind-stress forcing, bottom drag and lateral viscosity, and a switch for the nonlinear terms. It is the "shallow
   dycore" rung decided on 2026-12-13 (momentum balance in climt-fv, first long-term user a shallow-water upper ocean for
   tidally locked planets). This design covers the Cartesian rung only; the sphere comes after the notebook (§9).
2. **A teaching notebook** for Joy's oceanography class, about six weeks out (late January 2027). Students run it
   themselves in Google Colab and change parameters. It spins up a subtropical gyre from rest under a wind stress, and
   shows how the western boundary current depends on the equations: Stommel (bottom drag), Munk (lateral viscosity),
   no β, and the nonlinear terms switched on.

**Why.** The class needs a hands-on model where changing one term of the equations visibly changes the circulation. The
library needs a first momentum-balance target that is small, has analytic answers and a deadline.

**Rule carried over from climt-fv's validation decision (2026-12-13):** the RSW core is validated before anything is
built on it. Here each validation item passes against **a standard literature test or an analytic solution** (user,
2026-12-13). **The notebook is drafted alongside the core** (user, 2026-12-13); what is gated is its **release to
students**, which needs the must-pass part of §6 (§6.5).

## 2. Goals, non-goals, anti-goals

**Goals**
- RSW core: continuity in flux form, vector-invariant momentum on an Arakawa C-grid, Coriolis f = f₀ + βy, reduced
  gravity g′, wind stress, linear bottom drag, Laplacian lateral viscosity with no-slip or free-slip walls, a switch for
  the nonlinear terms. NumPy and JAX through climt-fv's single `xp` implementation.
- The validation gate of §6, as pytest tests in climt-fv.
- Gyre diagnostics: transport streamfunction, western-boundary-current width, energy, enstrophy, total mass.
- The notebook (§7), running each experiment in **≤ 60 s on Colab's free CPU** after JAX compilation (first compilation
  ≤ 30 s).

**Non-goals (this design)**
- The sphere (latitude–longitude metric terms, polar rows, Williamson tests): next rung, §9.
- More than one layer; thermodynamics; topography; coastlines other than the rectangular basin walls.
- Positive-definite or high-order (FFSL, WENO) transport of h. The layer thickness stays far from zero in every
  configuration here, and the energy-conserving scheme needs h at faces as a simple average (§4.3).
- The Arakawa–Lamb (1981) energy-and-enstrophy-conserving scheme. Sadourny's energy- and enstrophy-conserving
  variants cover the teaching and test needs; AL81 can come later.
- Implicit or split-explicit time stepping.

**Anti-goals** (failure even if the code works)
- A notebook whose runs take minutes: students then stop changing parameters, which is the point of the class.
- A boundary layer narrower than ~3 grid cells in any default configuration: the "Stommel vs Munk" comparison would then
  show grid noise rather than physics. Defaults sit at ~5 cells (§7) so that the changes the notebook suggests (e.g.
  halving r) stay resolved, and the notebook **warns** whenever a student's setting takes δ_S, δ_M or δ_I below 3 cells
  (builder's call, recorded 2026-12-13).
- Teaching parameters tuned so the pictures look right while the solution disagrees with the analytic Stommel or Munk
  solution: every default must sit inside the regime the gate tested.
- Notebook code that students must read to change a parameter: all knobs sit in one marked cell.

## 3. Equations

One active layer of thickness h(x, y, t) over a deep, motionless layer (reduced gravity g′); setting g′ = g and h ≈ the
full depth gives the barotropic case with the same code. With u = (u, v), ζ = ∂v/∂x − ∂u/∂y, f = f₀ + βy:

    ∂h/∂t + ∇·(h u) = 0
    ∂u/∂t + (f + ζ) k × u = −∇(g′h + ½|u|²) + τ/(ρ₀ h) − r u + A ∇²u      (vector-invariant form)

**Nonlinear switch** (`nonlinear=False` is the classical linear Stommel/Munk problem):
- momentum: drop ζ in (f + ζ) and drop ½|u|²;
- continuity and wind stress: use the rest thickness H in place of h in the mass flux h u and in τ/(ρ₀ h).

With `nonlinear=False` the steady state is exact for the classical equations: taking the curl of the linear momentum
equations and using ∇·u = 0 (steady linear continuity) gives

    β ∂ψ/∂x = k·∇×τ/(ρ₀ H) − r ∇²ψ + A ∇⁴ψ,    u = −∂ψ/∂y, v = ∂ψ/∂x,

Stommel's equation (A = 0, ψ = 0 on the walls) and Munk's (r = 0, ψ = 0 and ∂ψ/∂n = 0 on no-slip walls). This is
what makes §6.2 an analytic test of the discrete steady state, not a qualitative one.

**Wind stress** (default): τ_x = −τ₀ cos(π y / L_y), τ_y = 0 on 0 ≤ y ≤ L_y: a single subtropical gyre. A double-gyre
option, τ_x = −τ₀ cos(2π y / L_y), is cheap and useful in class (inter-gyre jet in the nonlinear runs).

## 4. Discretisation (approach A, chosen 2026-12-13)

### 4.1 Grid and walls
- `CartesianGrid` with both axes bounded (`periodic=(False, False)`) for the basin; periodic in x, bounded in y for the
  channel tests; doubly periodic for the f-plane wave tests. h at cell centres (ny, nx); u on x-faces (ny, nx+1); v on
  y-faces (ny+1, nx); ζ and q at cell corners (ny+1, nx+1). climt-fv's face convention: face k lies between cells k−1
  and k.
- No normal flow: u = 0 on the x-walls, v = 0 on the y-walls, held exactly at every RK stage.
- Corner vorticity on walls: **free-slip** ζ = 0 on the wall; **no-slip** ζ from a ghost velocity mirrored with opposite
  sign (tangential velocity 0 on the wall), i.e. ζ_wall = ±2 u_tangential/Δ from the adjacent face. The choice is a
  parameter (`walls="no-slip" | "free-slip"`); Munk's classical solution is no-slip.

### 4.2 Pressure gradient and continuity
- Continuity in flux form with climt-fv's `flux_divergence`: mass flux U = h_u u on x-faces, V = h_v v on y-faces, with
  h_u, h_v the two-point averages of h (H in linear mode). Total mass is conserved to round-off by construction.
- Gradient of the Bernoulli function B = g′h + ½·(the Sadourny average of u² and v² at centres) by centred differences
  to the faces.

### 4.3 Coriolis and the nonlinear term: the PV flux
- Potential vorticity at corners q = (f + ζ)/h_q, h_q the four-point average of h (H in linear mode; f alone when the
  nonlinear switch is off).
- PV flux (q h) k × u in **Sadourny's (1975) energy-conserving form** (default) and his enstrophy-conserving form
  (option), with the averages of Sadourny (1975, J. Atmos. Sci. 32, 680–689); the builder reads the original and
  cites its equation numbers in the code. The energy-conserving form makes the Coriolis term do no work exactly in
  the linear case, which the f-plane wave tests check.
- The same operator does Coriolis and nonlinear advection; the switch changes only q and B.

### 4.4 Forcing and dissipation
- Wind stress τ/(ρ₀ h_u) on u-faces (τ evaluated at face positions); drag −r u on faces.
- Laplacian viscosity in the vector-invariant identity ∇²u = ∇(∇·u) − k × ∇ζ (as MITgcm does), with the divergence at
  centres and ζ at corners. Wall conditions then enter only through the corner ζ (§4.1). The builder may choose another
  form if it passes the Munk test (§6.2) with no-slip and free-slip walls.

### 4.5 Time stepping
- climt-fv's `ssp_rk3` (or `ws_rk3`) on the pytree (u, v, h). All terms explicit.
- Stability: gravity-wave Courant number c·Δt/Δx with c = √(g′H) below the RK3 bound for the C-grid (the builder
  measures it; ~1.2 in 2-D), r·Δt ≪ 1, A·Δt/Δx² below the RK3 diffusion bound. A helper returns the largest stable Δt.
- A `run(state, params, nsteps, save_every)` loop; under JAX a `jax.lax.scan` inside `jax.jit` with params as static or
  traced arguments so that changing τ₀, r, A or the switch does not retrace unnecessarily (builder's call on which are
  static). JAX in x64, as climt-fv requires.

### 4.6 API (shape decided; names are the builder's)
A new module (e.g. `climt_fv/shallow_water.py`) with: a parameters record (L_x, L_y, nx, ny, f₀, β, g′, H, ρ₀, τ₀,
wind profile, r, A, walls, nonlinear, PV scheme); a state record (u, v, h); `tendency(state, params)`; `step`; `run`;
`max_stable_dt`; and the diagnostics of §5. Pure `xp` code, no numba, no scipy at import (climt-fv rule).

## 5. Diagnostics
- Transport streamfunction ψ from the discrete transports: ψ at corners by summing −U along y from the southern wall
  (exact for the discrete steady state, whose discrete divergence is zero), in Sverdrups for the notebook.
- Western boundary current: v·h profile along x at mid-basin; e-folding width from the wall; analytic δ_S = r/β,
  δ_M = (A/β)^{1/3}, inertial δ_I = (U/β)^{1/2} with U the boundary-current speed.
- Sverdrup interior transport against k·∇×τ/(ρ₀ β) (in Sv).
- Total energy ∑(½ h |u|² + ½ g′ h²), potential enstrophy ∑ h q², mass ∑ h, with the Sadourny-consistent averages.

## 6. Validation gate (Cartesian; must pass before the notebook is built on the core)

Each item is a pytest test (marked `slow` where it is) asserting against an analytic solution or a literature result.
Second order in space is the design order; bars are set from measurements, at or above 1.8 for convergence orders
unless noted, and every test docstring records the measured numbers (climt-fv practice).

### 6.1 Linear waves and adjustment (linear mode, inviscid, unforced)
1. **Inertia–gravity waves, f-plane, doubly periodic.** A single Fourier mode; the measured frequency matches the
   **discrete C-grid dispersion relation** (Arakawa & Lamb 1977) to the time-stepping error, and converges to the
   continuous ω² = f² + gH(k² + l²) at 2nd order. Energy is constant to the RK3 error.
2. **Kelvin wave along a wall** (channel, f-plane): phase speed √(g′H) along the wall and offshore decay length
   L_d = √(g′H)/f, both converging at 2nd order.
3. **Rossby waves, β-plane channel** (periodic in x, walls in y): normal-mode frequency
   ω = −βk/(k² + (nπ/W)² + L_d⁻²) at 2nd order.
4. **Rossby adjustment** (Gill 1982, §7.2–7.3): a step in h in an f-plane channel; after the gravity waves leave the
   region, the steady geostrophic state matches Gill's analytic profile (decay scale L_d, PV conserved) at 2nd order.
5. **Steady geostrophic balance** (f-plane, an h bump in geostrophic balance, linear): stays steady; drift converges at
   2nd order.

### 6.2 Forced, dissipative, steady gyres (linear mode)
6. **Stommel (1948).** Run to steady state; ψ against Stommel's closed-form solution for the rectangular basin with
   τ_x = −τ₀ cos(πy/L_y); normalised error converges at 2nd order (δ_S resolved by ≥ 4 cells at the coarsest grid).
7. **Munk (1950).** Same, with A and no-slip walls; reference: a high-resolution solution of the Munk equation
   β ∂ψ/∂x = curl τ/(ρ₀H) + A∇⁴ψ (ψ = ∂ψ/∂n = 0), from an independent solver written in the test (dense or banded
   linear solve, test-only scipy allowed). The analytic boundary-layer form (Munk 1950; e.g. Vallis 2017, §19.2) checks
   the width and the overshoot qualitatively. Free-slip: the same against the free-slip Munk reference.
8. **Sverdrup interior** (both): interior meridional transport against k·∇×τ/(ρ₀ β H) away from the western boundary
   layer.

### 6.3 Nonlinear terms
9. **Manufactured solution** with walls: a smooth (u, v, h) satisfying the wall conditions, the forcing that makes it
   exact added; every term on (nonlinear PV flux, Bernoulli gradient, viscosity with no-slip and free-slip, drag,
   stress); error converges at 2nd order in space with Δt ∝ Δx.
10. **Conservation** (nonlinear, inviscid, unforced, closed basin, a random smooth initial state): mass to round-off;
    energy (energy-conserving scheme) and potential enstrophy (enstrophy-conserving scheme) change only by the time
    error, which converges at ≥ 3rd order in Δt at a fixed grid (Sadourny 1975).
11. **Fofonoff (1954) free inertial gyre.** The steady inviscid solution with q a linear function of ψ (quasi-geostrophic,
    e.g. Vallis 2017, §19.6). Initialised in balance in the SW model, it stays steady over several advective times,
    with a drift that falls as the Rossby number does.
12. **Qualitative (not a gate):** the nonlinear Munk gyre at several Reynolds numbers against Bryan (1963, J. Atmos.
    Sci. 20, 594–606): northward overshoot of the boundary current and the recirculation cell appear in the same order.

### 6.4 Backends
13. NumPy vs JAX parity on every operator and on a short run; `jax.grad` through a short run finite (the differentiable
    requirement of climt-fv).

### 6.5 What gates the release to students (proposal accepted 2026-12-13)
- **Must pass before students get the notebook:** 1–3 (waves), 5 (geostrophic balance), 6–8 (Stommel, Munk,
  Sverdrup), 9 (manufactured solution), mass conservation from 10, and 13 (parity: the notebook runs on JAX).
- **May follow after the class if time is short:** 4 (Rossby adjustment), the energy/enstrophy part of 10, 11
  (Fofonoff), 12 (Bryan, qualitative). They stay in the gate for the sphere rung and the tidally locked ocean.
- If a must-pass item fails late, the notebook experiment that depends on it is held back, not shipped unvalidated.

## 7. The notebook

**Where:** the `physical_oceanography` repository (now empty), e.g. `notebooks/01_wind_driven_gyre.ipynb`. It opens in
Colab from a GitHub link.

**Install:** a first cell `pip install "git+https://github.com/<CliMT org>/climt-fv@<tag>"`, plus enabling JAX x64.
Decided 2026-12-13: climt-fv becomes a **public GitHub repository** with a tag the notebook pins. This publishes
climt-fv before its CAM-FV transport validation suite has run; the README must say which parts are validated (the
shallow-water core, by this gate) and which are not yet.

**Shape:**
- **One parameter cell** at the top of each experiment: τ₀, r, A, β on/off, nonlinear on/off, walls, run length.
  The solver is in the library; the notebook holds parameters, a call to `run`, and plots.
- **Short prompts, not a textbook** (decided 2026-12-13): each experiment opens with a one- or two-line "what do you
  expect?" and ends with "how does it differ?"; the explanations live in Joy's lectures. **Notation and sign
  conventions follow Vallis (2017), ch. 19** (ψ sign, symbols, δ_S, δ_M, δ_I).
- **Ladder of experiments:**
  1. Spin-up from rest (linear Stommel): an animation or a few snapshots of h; Rossby waves crossing westward; the
     gyre settling; the Sverdrup interior against curl τ/β.
  2. Stommel: the boundary-current profile against δ_S = r/β; students halve r and predict the change.
  3. Munk: viscosity instead of drag; width (A/β)^{1/3} and the offshore counter-current (overshoot); no-slip vs
     free-slip.
  4. β = 0: a symmetric gyre, no western intensification.
  5. Nonlinear: switch on; increase τ₀ until δ_I = (U/β)^{1/2} is comparable to δ_M or δ_S; the current overshoots
     northward and the gyre's centre moves north-west. Optional: double gyre and the separating jet.
- **Plots:** ψ in Sv, h anomaly, zonal sections of v at mid-basin with the analytic width overlaid. House style of the
  teaching notebooks (`~/github/model_tour_climate/gemini_output`): model lines/markers, analytic `'r--'`,
  `grid(True, alpha=0.3)`, `tight_layout()`, two-panel `figsize=(12, 5)`.

**Teaching parameters (decided 2026-12-13: physical values, approach 3a).** The layer is a thermocline layer over a
deep, motionless ocean, and the notebook says so: g′ = 0.02 m s⁻², H = 500 m (√(g′H) ≈ 3.2 m/s, deformation radius
≈ 32 km at f₀ = 10⁻⁴ s⁻¹); h is plotted as thermocline depth. A 2000 km basin on 100 × 100 cells (Δx = 20 km),
β = 2×10⁻¹¹ m⁻¹ s⁻¹, r = 2×10⁻⁶ s⁻¹ (δ_S = r/β = 100 km, 5 cells), A ≈ 2×10⁴ m² s⁻¹ (δ_M = (A/β)^{1/3} ≈ 100 km),
τ₀ ~ 0.1 N m⁻² (the builder sets τ₀ so that the nonlinear experiment reaches δ_I ≈ δ_M while h stays well above 0).
These are starting values; the builder adjusts within the ≥ 3-cell rule and records what was measured.

Spin-up takes about one long-Rossby-wave basin crossing, L β⁻¹ f₀² / (g′H) ≈ 3 years, about 26 000 steps at
Δt ≈ 3800 s (gravity-wave Courant number 0.6). For reference, the step count against g′H:

| g′H (m² s⁻²) | wave speed | Rossby crossing | spin-up | Δt | steps |
|---|---|---|---|---|---|
| 10 (g′ = 0.02, H = 500 m) — **chosen** | 3 m/s | 1160 d | ~1160 d | 3800 s | ~26 000 |
| 1200 (artificial, rejected: its spin-up is not physical) | 35 m/s | 10 d | ~50 d | 350 s | ~12 000 |
| 39 000 (barotropic, 4 km) | 200 m/s | 0.3 d | ~50 d | 60 s | ~69 000 |

**If a run from rest misses the 60 s budget on Colab** (the builder measures the jitted step time there), the notebook
ships stored spun-up states (small .npz files in the repository) and runs each experiment from the nearest one for a
shorter adjustment; the spin-up animation of experiment 1 is then precomputed and loaded, with a note saying so. The
physical values are not changed to make the budget.

## 8. Approaches considered

| | Approach | Trade-off | Outcome |
|---|---|---|---|
| A | Vector-invariant C-grid, Sadourny PV flux, flux-form h with climt-fv fluxes, climt-fv RK3 | New momentum code; standard ocean-model discretisation (MITgcm, MOM); walls and no-slip natural; one switch for the nonlinear terms; sharp conservation tests; carries to the lat–lon C-grid | **Chosen** (user, 2026-12-13) |
| B | Flux-form momentum advected with climt-fv's FV schemes on staggered control volumes (CM1-like) | Reuses the library, prepares the CM1 path; no PV/energy conservation, Coriolis averaging trouble at walls, extra wall stencils, a less clean nonlinear switch | Rejected |
| — | Collocated A-grid | Poor geostrophic adjustment, checkerboard modes | Dropped |
| — | Streamfunction–vorticity (barotropic vorticity equation) | Fast, but not shallow water | Dropped |

## 9. After the notebook (not in this design)
- Sphere: the same operators on climt-fv's `LatLonGrid` C-grid with metric terms; validated by Williamson et al. (1992)
  test cases 2, 5 and 6 and Galewsky et al. (2004). This gates the tidally locked ocean (Codron-ocean follow-on).
- Arakawa–Lamb (1981) scheme; a second layer; coastlines via closed faces (climt-fv's `open_cells` machinery).

## 10. Decisions from the builder check (2026-12-13)
1. Colab install: climt-fv as a public GitHub repository with a pinned tag (§7). Creating the remote and pushing is a
   step Joy approves when it comes.
2. The notebook is drafted alongside the core; only its release to students is gated, by §6.5.
3. Physical thermocline values; stored spun-up states if the 60 s budget is missed (§7).
4. Short "what do you expect?" prompts; Vallis (2017) ch. 19 notation.
5. Builder's call: defaults at ~5 cells per boundary layer, with a notebook warning below 3 cells.

Left for later (Joy, 2026-12-13): anything else, including what to drop beyond §6.5 if the schedule slips further.

## 11. Left to the builder
Names and signatures; Sadourny's exact averages (from the paper); the viscosity form if §4.4's fails a test; which
`run` arguments are static under JAX; grid and g′H for the notebook within §7's rules; test resolutions and bars set
from measurements; the notebook's figures within the house style.

## References
Arakawa & Lamb 1977 (Methods Comput. Phys. 17, 173–265); Arakawa & Lamb 1981 (Mon. Wea. Rev. 109, 18–36); Bryan 1963
(J. Atmos. Sci. 20, 594–606); Fofonoff 1954 (J. Mar. Res. 13, 254–262); Galewsky, Scott & Polvani 2004 (Tellus 56A,
429–440); Gill 1982 (Atmosphere–Ocean Dynamics, ch. 7); Munk 1950 (J. Meteor. 7, 79–93); Sadourny 1975 (J. Atmos.
Sci. 32, 680–689); Stommel 1948 (Trans. AGU 29, 202–206); Vallis 2017 (Atmospheric and Oceanic Fluid Dynamics, 2nd
ed., ch. 19); Williamson et al. 1992 (J. Comput. Phys. 102, 211–224). Citations to be checked against the originals
(Zotero) by the builder before they go into code comments.
