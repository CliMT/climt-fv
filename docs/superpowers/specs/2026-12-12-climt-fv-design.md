# climt-fv: finite-volume transport and time stepping — design

**Status:** draft for review, 2026-12-12.
**Repository:** `~/github/climt-fv`, to be pushed to `github.com/CliMT/climt-fv`. The import name is `climt_fv`.
**Readers:** whoever plans and builds milestone 1, and anyone wiring the library into climt or `gfs_dynamical_core`.

---

## 1. Why this library exists

climt needs transport schemes that conserve mass, keep tracers positive and stay differentiable. Its spectral dycores can't provide that. The first user is the GFS dynamical core:
- The JAX core (`gfs_dynamical_core/jax/`) advects tracers horizontally with spectral gradients.
- It advects them vertically with Thuburn's (1993) flux-limited scheme.
- The component then clips negative moisture.

Spectral advection makes Gibbs oscillations, so a tracer can't keep "mass conserved to round-off, no spurious extrema". That is the acceptance criterion of work package 4-6 in `gfs_dynamical_core/docs/specs/research_program_four_tracks.md`. Finite-volume transport with a positivity constraint does meet it. Finite-volume tracers also live in grid space and never pass through s2fft, so one implementation serves the JAX backend and the NumPy (browser) backend.

Later users:
- **A hierarchy of shallow- and deep-atmosphere dycores** on the sphere, eventually on HEALPix, which climt intends to move to.
- **A CM1-like nonhydrostatic cloud model:** 5th- and 6th-order advection, Runge–Kutta time stepping and a split-explicit acoustic step.
- **climt components that transport heat or tracers on a grid.** The first is the Codron two-layer ocean, through its face-value seam (§6.2).

The schemes live in their own repository so that a dycore, an ocean and a cloud model can share one tested implementation. None of them has to depend on climt.

## 2. Goals, non-goals, anti-goals

**Goals**
1. **Reconstructions:** upwind-biased orders 1, 3 and 5; centred orders 2, 4 and 6; WENO5-JS; WENO5-Z.
2. **Flux evaluators:**
   - method-of-lines, as in CM1;
   - flux-form semi-Lagrangian (FFSL), the 1-D operator of Lin & Rood (1996), which allows zonal Courant numbers above 1 near the poles. On the sphere it is combined across dimensions by mass-consistent split sweeps (Easter 1993; §5.7.2).
3. **Limiters:** monotone (Colella & Woodward 1984) and positive-definite. Every flux-form operator conserves mass to round-off.
4. **Time integrators:** SSP-RK3 and Wicker–Skamarock RK3, with a defined place for a split-explicit acoustic step.
5. **Grids:**
   - Cartesian boxes, periodic or walled on each axis;
   - latitude–longitude grids for all four rectangular s2fft samplings (`gl`, `mw`, `mwss`, `dh`);
   - a design for HEALPix that the core already accommodates.
6. **Closed faces:** coastlines, walls and poles lower the reconstruction order next to them, with no special cases in the kernels.
7. **Backends:** one implementation runs on NumPy (and so in Pyodide) and on JAX in float64, and is differentiable with `jax.grad`, `jit` and `vmap`.

**Non-goals (for now)**
- No dynamical core in the transport core. Dynamical cores live in app subpackages (`shallow_water`, and `dycore` per `2026-12-23-compressible-dycore-design.md`) on top of it.
- No GPU tuning, no domain decomposition and no MPI. JAX `vmap` and `shard_map` over a batch axis are the caller's business.
- No numba path in milestone 1 (see §4.2).
- No unstructured or icosahedral grids.

**Anti-goals** (each would count as failure even if the code worked):
- Importing JAX, scipy or numba on `import climt_fv`, or needing a compiler to install. That would break climt's Pyodide wheel.
- Two hand-maintained copies of each scheme that drift apart.
- A WENO or limiter that is silently non-limiting for small-magnitude tracers (see §5.3).
- Gradients that are NaN somewhere in the input space because an untaken `where` branch divides by zero.
- Changing the Codron ocean's schemes. Its parameters were tuned with centred and upstream fluxes. The library only offers a seam it can adopt later.

## 3. Constraints

- **Runtime dependency:** NumPy only. No scipy, no compiled extension. The wheel is `py3-none-any`.
- **JAX** is optional (an extra, `climt-fv[jax]`). JAX code paths require `jax_enable_x64`, and the library raises a clear error otherwise, mirroring `climt._core.jax_support.require_x64`. The library does not depend on climt, so it carries its own copy of that check.
- **Python ≥ 3.10**, as climt. Packaging with setuptools via `pyproject.toml`, as climt.
- **Tests:** pytest. JAX test files start with `jax = pytest.importorskip("jax")` and `pytestmark = pytest.mark.jax`, as in climt.
- **License:** BSD-3-Clause, as climt.

## 4. Approaches considered

Three choices shape everything else. Each was settled with the user on 2026-12-12.

### 4.1 How HEALPix fits (chosen: 12 square panels)

| Option | What it is | Trade-off |
|---|---|---|
| **(a) 12 panels** (chosen) | In the HEALPix projection of Calabretta & Roukema (2007), pixel edges are straight and every pixel is the same square. Each of the 12 base pixels becomes a uniform nside × nside array, and halos are filled across panel edges. | Matches the rectangular-array core exactly: uniform spacing, no polar Courant problem, and the same halo code later gives a cubed sphere. Costs geometry code: panel adjacency and orientation, 8 corners where three base pixels meet, conversion of winds to projected components, and reordering from s2fft's ring order. |
| (b) Rings | Each HEALPix ring becomes a latitude band of equal cells (4, 8, … 4·nside per ring), stored in ring order: a reduced latitude–longitude grid. | Reuses the milestone-1 zonal code directly. But cells of neighbouring rings don't line up (offset by half a cell in the equatorial band), so every meridional step must remap the neighbouring rings onto the current ring's cells. That smooths the field every step. Ragged rings also need padding under JAX. |

The projection is equal-area, so its Jacobian determinant is constant. The transport equation in projected coordinates x is therefore ∂(ρq)/∂t + ∇ₓ·(ρq ẋ) = 0, where ẋ is the parcel velocity in projected coordinates. That is the plain flux form, with no metric factor in the divergence.

### 4.2 NumPy and JAX code (chosen: one implementation over an array namespace)

| Option | What it is | Trade-off |
|---|---|---|
| **(a) One `xp` implementation** (chosen) | Every kernel is written once against `xp`, which is `numpy` or `jax.numpy`, chosen from the inputs without importing JAX. The independent check is a slow scalar-loop version written straight from the papers, kept in the tests. | One copy to maintain as the library grows. NumPy–JAX parity tests check the backends, and the scalar version checks the maths. Requires the coding rules in §5.10. |
| (b) climt's convention | Separate `kernels.py` (NumPy, the reference) and `kernels_jax.py`. | Each backend can be idiomatic. But about 20 schemes get written twice, and both copies come from the same derivation, so a shared mistake passes the parity test. |

Pure JAX was ruled out because JAX does not run in Pyodide. numba is left out of milestone 1: the kernels are whole-array stencil arithmetic, where numba gains little over vectorised NumPy. If profiling of the Pyodide/NumPy path later shows a hot kernel, a numba version can be added for that kernel, tested for parity against the `xp` version.

### 4.3 Time stepping on the sphere (chosen: FFSL in mass-consistent split sweeps for latitude–longitude tracers, plus method-of-lines)

On Gaussian grids the polar row's zonal spacing is 25–50 times smaller than at the equator. With a 20 m s⁻¹ wind, the zonal Courant number in the polar row is:

| Grid (nlon × nlat) | Polar-row latitude | Polar-row Δx | Δt | Courant number |
|---|---|---|---|---|
| 128 × 62 | 87.8° | 12.0 km | 600 s | 1.0 |
| 192 × 94 | 88.5° | 5.3 km | 600 s | 2.3 |
| 256 × 128 | 88.9° | 2.9 km | 450 s | 3.1 |

These use Δx = a·cos φ·Δλ at the row's latitude. The library's Courant number is swept area over cell area (§5.6.2), so it divides by the polar wedge cell's mean width, which is smaller. That makes it 1.25 times the table's values: 1.25, 2.82 and 3.84. The grid tests (§8, K) check those numbers.

A linear stability analysis (computed for this spec) gives the RK3 limits on the Courant number. Any 3-stage, 3rd-order RK shares the amplification polynomial 1 + z + z²/2 + z³/6, and the limits match Wicker & Skamarock (2002):

| Scheme | RK3 Courant limit |
|---|---|
| upwind-3 | 1.63 |
| upwind-5 | 1.43 |
| centred-4 | 1.26 |
| centred-6 | 1.09 |

| Option | Trade-off |
|---|---|
| **(a) FFSL** (chosen for latitude–longitude tracers) | One forward step per dycore step, using step-mean mass fluxes. Whole-cell displacements move exactly, and only the fractional part is reconstructed. Any zonal Courant number is allowed. This is the standard choice for latitude–longitude grids (Lin & Rood 1996; FV3's tracer transport). |
| (b) Method-of-lines + RK3 sub-cycling | One family of code, but every tracer sub-cycles at the polar row's step everywhere. Under JAX the sub-step count must be fixed when tracing. |

Method-of-lines with SSP-RK3 and WS-RK3 also ships in milestone 1. It serves the CM1 path, Cartesian tests and convergence-order tests. Both evaluators share the same reconstructions (§5.1).

### 4.4 Combining the 1-D FFSL steps in 2-D (chosen: mass-consistent split sweeps)

This was decided on 2026-12-12, after the builder review found that 2-D Lin–Rood is neither positive nor bounded in the regime this library is for.

**Why Lin–Rood fails.** Take a polar-row cell holding q = 1 among zeros, with zonal Courant number 1 < cₓ < 2 and a small meridional outflow c_y.
- The outer zonal flux sweeps more than the whole cell, so it removes all of qⁿ.
- The outer meridional flux acts on the field after a half-step of zonal advection, q + ½·(zonal advective update). That field still holds ½qⁿ in this cell, so the meridional flux removes about ½c_y more.
- The total outflow, about 1 + ½c_y, exceeds what the cell holds.

The ½qⁿ term comes from Lin–Rood's time-centring, so changing the inner operator doesn't remove it.

**Measured** (first-order 1-D operators, which are positive and monotone in 1-D; sharp 0/1 fields; one step). The scripts are in `evidence/2026-12-12-2d-positivity/`, next to this file: `lr_polar.py`, `lr_pos6.py`, `lr_mono.py`, `lr_pos4.py` and `split_check.py`, which share helpers from `lr_pos5.py`. Run them from that folder.

| Case | Lin–Rood (both its 1996 and its FV3 inner form) | Split sweeps |
|---|---|---|
| Non-divergent flow next to a wall, cₓ = 1.7–2.9, c_y ≤ 0.15 | q from −0.04 to −0.11 at the low end, and from 1.04 to 1.11 at the high end | q in [0, 1] exactly, in both sweep orders |
| Non-divergent flow, \|c\| ≤ 1 | q in [0, 1] (4,300 random cases) | q in [0, 1] |
| Divergent flow meeting the 1-D condition on each axis | q as low as −0.12 | q in [0, 1] (3,000 random cases) |

| Option | Trade-off |
|---|---|
| **(b) Mass-consistent split sweeps** (chosen) | Positive and bounded at any zonal Courant number, by construction (§5.7.2). Uniform q stays uniform. Costs: splitting error, which alternating the sweep order makes O(Δt²); and the intermediate air mass between sweeps is distorted (down to 0.88 of its value in the polar cases above). The vertical step is already split this way. |
| (a) Lin–Rood + 2-D outflow renormalisation (Skamarock 2006) | Positive and conserving, and never triggers for uniform q. But the overshoots remain. Kept as a milestone-2 option, for accuracy in smooth flow. |
| (c) Plain Lin–Rood, with callers filling negatives | What FV3 does. Fails work package 4-6 ("no spurious extrema") at the poles. |
| (d) 2-D flux-corrected transport | Needs a monotone low-order 2-D solution. First-order Lin–Rood isn't one when cₓ > 1, so this would sit on top of (b) anyway. |

## 5. Design

### 5.1 The organising idea: edge pairs

Every operation is 1-D, along one axis of a rectangular array that carries halo cells.

1. **Reconstruct.** A reconstruction gives each cell i two numbers: q_L[i] at its left edge and q_R[i] at its right edge. Upwind-biased schemes give two different numbers per face, one from each side. Centred schemes give one face value, stored as q_R[i−1] = q_L[i].
2. **Limit.** Limiters and positivity fixes only adjust the pair (q_L, q_R) of each cell. They never change the cell mean q̄.
3. **Evaluate fluxes.**
   - *Method of lines:* the flux at a face is the upwind edge value times the face mass flux.
   - *FFSL:* the flux is the integral, over the region swept through the face in one step, of the parabola that has edge values q_L, q_R and mean q̄ (Colella & Woodward 1984).
4. **Update.** All updates are in flux form: the change in a cell's tracer mass is the net inflow through its faces.

Grid modules fill halos and supply face mass fluxes, cell masses and the static table of closed faces (§5.4). A latitude–longitude grid, HEALPix and a Cartesian box differ only in their grid modules.

### 5.2 Array conventions and staggering

- **Transport axis.** Kernels act along one axis, given by `axis` (default −1). Leading axes are batch dimensions: levels, tracers, ensemble members.
- **Faces.** Face k lies between cell k−1 and cell k: it is the west, south or bottom face of cell k, as in CM1 and WRF.
  - A bounded axis with n cells has n+1 faces (k = 0 … n).
  - A periodic axis has n faces, where face 0 lies between cell n−1 and cell 0.
- **C-grid.** Face-normal velocities and mass fluxes are face quantities with those shapes. In 2-D on a latitude–longitude grid, x-faces have shape (…, nlat, nlon), periodic in longitude, and y-faces have shape (…, nlat+1, nlon).
- **Halos.** Kernels receive arrays padded with h = 3 cells on each side of the transport axis, and the grid module does the padding. h = 3 covers every milestone-1 scheme: the 6th-order face value at face k uses cells k−3 … k+2. In periodic directions, FFSL's whole-cell displacement uses modular indexing on the unpadded row, so a Courant number above 3 does not need a wider halo.
- **Masses.**
  - Air mass per cell: m = δp·A, in Pa m². The factor 1/g cancels in mixing ratios and is left out.
  - Tracer mass per cell: m·q.
  - Mass fluxes through faces are in Pa m² per step (FFSL) or Pa m² s⁻¹ (method of lines).
- **Orientation.** Grids accept rows in either order (north-first, as climt and s2fft use, or south-first). No data is flipped. Tests check that reversing the row order mirrors the result.

### 5.3 Reconstructions

All formulas below take cell means q̄ and assume uniform spacing in the index coordinate. Order is the convergence order of the edge value; each was checked numerically on exact cell means of sin(2πx).

**Upwind-biased, odd order.** The edge pair of cell i comes from a stencil centred on cell i:

| Order | q_R[i] | q_L[i] |
|---|---|---|
| 1 | q̄_i | q̄_i |
| 3 | (−q̄_{i−1} + 5q̄_i + 2q̄_{i+1})/6 | (2q̄_{i−1} + 5q̄_i − q̄_{i+1})/6 |
| 5 | (2q̄_{i−2} − 13q̄_{i−1} + 47q̄_i + 27q̄_{i+1} − 3q̄_{i+2})/60 | (−3q̄_{i−2} + 27q̄_{i−1} + 47q̄_i − 13q̄_{i+1} + 2q̄_{i+2})/60 |

**Centred, even order.** One value at face k (between cells k−1 and k) sets both q_R[k−1] and q_L[k]:

| Order | Face value at face k |
|---|---|
| 2 | (q̄_{k−1} + q̄_k)/2 |
| 4 | [7(q̄_{k−1} + q̄_k) − (q̄_{k−2} + q̄_{k+1})]/12 |
| 6 | [37(q̄_{k−1} + q̄_k) − 8(q̄_{k−2} + q̄_{k+1}) + (q̄_{k−3} + q̄_{k+2})]/60 |

The 4th-order face value is also PPM's unlimited edge value (Colella & Woodward 1984). So "PPM" in this library means centred-4 edges, a parabola, and optionally the monotone limiter.

**An identity used as a test** (Wicker & Skamarock 2002): for face k with upwind cell k−1, the upwind-5 face value equals the centred-6 value minus a dissipation term:

    face₅ = face₆ − sign(M) · (q̄_{k+2} − 5q̄_{k+1} + 10q̄_k − 10q̄_{k−1} + 5q̄_{k−2} − q̄_{k−3})/60

Here M is the face mass flux. In other words, the odd-order scheme is the next even-order scheme plus a 6th-derivative hyperdiffusion whose sign follows the flow. Checked to 4e-16 on random data.

**WENO5.** q_R[i] is a weighted sum of three 3rd-order candidates (q_L[i] is the mirror image):

    p₀ = (2q̄_{i−2} − 7q̄_{i−1} + 11q̄_i)/6
    p₁ = (−q̄_{i−1} + 5q̄_i + 2q̄_{i+1})/6
    p₂ = (2q̄_i + 5q̄_{i+1} − q̄_{i+2})/6

The linear weights are d = (1/10, 6/10, 3/10). With these weights the sum is exactly the upwind-5 value. The smoothness indicators are:

    β₀ = 13/12 (q̄_{i−2} − 2q̄_{i−1} + q̄_i)² + 1/4 (q̄_{i−2} − 4q̄_{i−1} + 3q̄_i)²
    β₁ = 13/12 (q̄_{i−1} − 2q̄_i + q̄_{i+1})² + 1/4 (q̄_{i−1} − q̄_{i+1})²
    β₂ = 13/12 (q̄_i − 2q̄_{i+1} + q̄_{i+2})² + 1/4 (3q̄_i − 4q̄_{i+1} + q̄_{i+2})²

- **WENO5-JS** (Jiang & Shu 1996): αₖ = dₖ/(ε + βₖ)², and ωₖ = αₖ/Σα.
- **WENO5-Z** (Borges et al. 2008): αₖ = dₖ[1 + (τ₅/(βₖ + ε))^p], where τ₅ = |β₀ − β₂|.

**The size of ε matters for tracers.** β has units of q². JS's customary ε = 1e-6 suits q of order 1. For specific humidity (about 1e-3 to 1e-5 kg/kg), β ≈ (Δq)² is far below 1e-6. Then ε dominates, the weights collapse to d, and the scheme silently becomes unlimited upwind-5.
- WENO5-JS therefore takes `eps` as a required argument, documented in units of q².
- WENO5-Z depends on q only through the ratio τ₅/β, so it is scale-free. Its ε is only a guard against division by zero: default 1e-40.

**WENO-Z is the default WENO, with p = 2** (my call). With p = 2, (τ₅)² = (β₀ − β₂)² has no kink, so the weights are smooth functions of q and their gradients exist everywhere. Borges et al. (2008) introduced the scheme with p = 1, which is still available as an option. The builder should confirm the p = 1 statement against the paper.

### 5.4 Closed faces and order reduction (masks, walls, poles)

**The rule.** At a face where a full stencil would cross a closed face, use the highest-order scheme of the same family whose stencil stays on open cells. The flux through a closed face is exactly zero.

**How it's computed.** The grid computes, once and statically, the number of open cells on each side of each cell along each axis, capped at h. A closed face is one of:
- a domain wall;
- a polar face of a latitude–longitude grid;
- a face touching a masked (land) cell.

The kernel computes every candidate edge pair it might need and picks one per cell with `xp.where`:
- upwind family: 5 → 3 → 1;
- centred family: 6 → 4 → 2 → 1;
- WENO5 → WENO3 → upwind-1. WENO3 is the standard 3-point WENO; it is added only as this fallback and isn't exposed on its own.

The order needed for each cell is a static integer array, so the selection is trace-safe and has no effect on gradients.

**Per cell or per face** (my call):
- Upwind-biased and WENO schemes choose per cell, because each edge pair comes from a stencil centred on its cell.
- Centred schemes choose per face, because their stencil is symmetric about the face. Face k uses the highest even order whose cells k−o/2 … k+o/2−1 are all open, where o is the order.

**Halo values beyond a closed face are never selected, but they must be finite.** JAX differentiates both branches of a `where`, so a NaN or Inf in an unused candidate poisons the gradient. Grids pad bounded axes by repeating the edge value (`mode="edge"`).

**Poles.** Polar faces have zero length and are always closed. The polar rows simply see a wall. There are no cross-pole halos (my call): s2fft's GL and MW grids have nlon = 2L − 1 points, an odd number, so the cell 180° across the pole is not a whole number of cells away. A cross-pole halo built from a Fourier half-turn (exact for band-limited fields) is a possible later refinement.

**Coastlines.** The same machinery handles them. Milestone 1 builds it from walls and poles; milestone 2 adds land masks to the grid constructors and coastline-specific tests (§7).

### 5.5 Limiters and positivity

**Notation for one cell:** Δq = q_R − q_L and q₆ = 6[q̄ − (q_L + q_R)/2]. The parabola over the cell, in the local coordinate ξ ∈ [0, 1], is

    q(ξ) = q_L + ξ [Δq + q₆ (1 − ξ)]

Its mean over the cell is q̄.

**Monotone limiter** (Colella & Woodward 1984), applied per cell in this order:
1. If (q_R − q̄)(q̄ − q_L) ≤ 0, the cell is a local extremum: set q_L = q_R = q̄.
2. Else if Δq·q₆ > Δq², set q_L = 3q̄ − 2q_R.
3. Else if −Δq² > Δq·q₆, set q_R = 3q̄ − 2q_L.

This removes new extrema inside the cell. The builder follows the paper, including its pre-limiting of face values to lie between neighbouring means, and cites the equation numbers in the docstring.

**Positive-parabola scaling** (in the style of Zhang & Shu 2010):
- Let q_min be the minimum of the parabola over the cell. It lies at an edge, or at ξ* = (Δq + q₆)/(2q₆) when q₆ < 0 and 0 < ξ* < 1. There its value is q_L + (Δq + q₆)²/(4q₆).
- If q_min < 0 ≤ q̄, set θ = q̄/(q̄ − q_min) and replace q_L ← q̄ + θ(q_L − q̄) and q_R ← q̄ + θ(q_R − q̄).

In words: shrink the parabola towards its mean until its minimum is exactly 0. This keeps q̄, makes every sub-cell integral non-negative, and is continuous in q. Combined with FFSL it gives positive updates under the condition in §5.6.2. It works with any edge pair: upwind, centred or WENO.

**Positive-definite flux renormalisation for method of lines** (Skamarock 2006), applied on the final RK3 stage:
- For each cell, add up its outgoing fluxes over the step.
- If that would remove more tracer mass than the cell held at the start of the step, scale all of the cell's outgoing fluxes by the ratio (tracer mass held) / (outgoing total).

Each face's flux leaves exactly one cell, so the scaling is unique. This is CM1's positive-definite option. The builder takes the exact form from the paper.

**Which flux gets renormalised** (my call): the step's combined flux.
- WS-RK3 restarts each stage from uⁿ, so its step flux is simply the final stage's flux.
- SSP-RK3's step flux is the weighted sum of its stage fluxes, F_step = ⅙F(uⁿ) + ⅙F(u¹) + ⅔F(u²). That weighted sum is what the Shu–Osher form adds to uⁿ.

So the integrators return the step flux alongside the new state, and the renormalisation acts on it.

**Not in milestone 1:** monotone limiting for method of lines (FCT, Zalesak 1979; Skamarock 2006 also gives a monotone variant). It is listed for milestone 2.

### 5.6 Flux evaluators

#### 5.6.1 Method of lines

At face k with mass flux M_k:

    F_k = max(M_k, 0) · q_R[k−1] + min(M_k, 0) · q_L[k]

The tendency of tracer mass in cell i is F_i − F_{i+1}. In several dimensions the 1-D flux divergences are summed, unsplit, in each RK stage, as in CM1.

#### 5.6.2 FFSL with Courant numbers above 1

At face k, the step moves a swept amount s_k through the face: a length u_k·Δt for horizontal winds, or a mass for vertical mass fluxes. The swept region is the stretch of that size directly upstream of the face. It contains some number n_k of whole cells plus a fraction α of the next cell, counted from that cell's downstream edge.

Two modes cover all uses:

1. **Air mass from a geometric Courant number** (horizontal). The Courant number is the area swept between face k and its departure point, divided by the area A of the upwind cell; in units of cells, c is the distance to the departure point over the cell's mean width. The departure point is found with the midpoint rule (below, "Departure points"); with a wind that is uniform along the sweep this is c_k = u_k·Δt·L_k/A, with L_k the face length.
   - On latitude–longitude rows all cells of a row have the same area, so n_k = floor(|c_k|) and α = |c_k| − n_k.
   - The area form also covers rows sitting on a pole (MW, MWSS), where a formula using cos φ at the row would divide by zero.
   - Meridionally, cells differ in area from row to row, and |c| < 1 is assumed. In σ = sin φ the swept area is a²·Δλ·|σ_k − σ_d|, so α = |σ_k − σ_d|/Δσ of the upwind cell.
   - The air-mass flux F^m_k is the mass of the whole cells crossed, plus the fraction α of the next cell's mass. That fraction is taken from the parabola reconstructed for δp, multiplied by the cell's area.
2. **Tracer from a given mass flux.** The swept amount is the mass s_k = F^m_k, given by mode 1 or by the caller (for example a vertical mass flux). Whole cells are counted until their summed mass reaches s_k, and α is the remaining mass divided by the mass of the next cell. The tracer flux is

        F^q_k = Σ (over whole cells j) m_j q̄_j  +  (s_k − Σ m_j) · q̂(α)

   Here q̂(α) is the mean of that cell's q parabola over the swept fraction:
   - for flow in the + direction (the fraction at the cell's right end): q̂ = q_R − (α/2)[Δq − q₆(1 − 2α/3)];
   - for flow in the − direction (the left end): q̂ = q_L + (α/2)[Δq + q₆(1 − 2α/3)].

   Both formulas were checked by integrating the parabola.

**Departure points.** (Changed 2026-12-13; before, c_k = u_k·Δt·L_k/A for any wind.) Each sweep solves a 1-D problem along its axis, and its exact air-mass flux sweeps the region between the face and the face's departure point under the wind along that axis. Lin (2004) says as much below his eq. (6): the flux integral should be taken along the backward trajectory of the cell edge. Lin–Rood and FV3 then take the swept length as the time-centred face wind times Δt. That drops a term of the departure point

    x_d = x_k − u·Δt + ½·u·(∂u/∂x)·Δt² + O(Δt³),

an O(Δt²) error per step, so O(Δt) over a run wherever the wind varies along the sweep. Santos, Mouallem & Peixoto (2025, eq. 39) show this makes FV3's 1-D scheme first order in time. FV3 is still second order for non-divergent winds, because the Lin–Rood advective inner operators (their eqs. 65–66) cancel the error; for divergent winds it is first order. Split sweeps (§5.7.2) have no inner operators, so nothing cancels: with face-wind Courant numbers the B5 orders were 1.0 in non-divergent flow (§8). Santos et al. use second-order (RK2) departure points (their eq. 40, after Durran 2010, ch. 7); this library does the same, with the midpoint rule

    s_mid = s_k − ½·Δt·w(s_k),    s_d = s_k − Δt·w(s_mid),

with w between faces a cubic in cell index along a row. Meridionally the rule is taken on the latitude, dφ/dt = v/a, with v a quadratic in latitude that leaves out the polar faces, and the swept area sin φ_k − sin φ_d is then exact. (Both changed after the first version, which interpolated w and v·cos φ linearly. That erred by O(Δt²) per step, and next to the poles it made the air mass drift.) Its error is O(Δt³) per step. The wind is held constant over the step; with the time-centred wind (time level n + ½) the rule stays second order, because s_mid only needs to be accurate to O(Δt²). The grid's `courant` methods compute this, so the caller passes the step's effective wind as before. Measured on B5 (§8): deformational flow 1.01/1.27 → 1.27/2.32 (3.22 from L = 128 to 256); solid body across the pole 0.99/0.99 → 1.64/1.52. RK4 trajectories with 16 sub-steps give the same orders as the midpoint rule, so departure-point accuracy is no longer the limit. Evidence: `evidence/2026-12-13-b5-time-order/`.

**Properties that follow from the construction.**
- **Constant q stays constant.** If q ≡ q₀, then F^q = q₀·F^m. The two-field update (§5.7.3) then returns exactly q₀ in any flow, divergent or not.
- **Mass is conserved.** Every flux leaves one cell and enters its neighbour.
- **Integer Courant numbers translate exactly.** For example, c = 2 exactly shifts the row by two cells, to round-off.
- **Positivity and bounds in 1-D.** Suppose the swept regions of a cell's two faces don't overlap. That holds when departure points keep their order, x_k − s_k increasing with k. Since ∂(x − uΔt)/∂x = 1 − Δt·∂u/∂x, this needs Δt·∂u/∂x < 1 along the sweep: in cell units on a row of equal cells, c_{k+1} − c_k < 1. Strong divergence breaks it by emptying a cell; strong convergence never does. (An earlier version of this spec had the sign reversed; the evidence scripts carried the same reversed filter, which no case came near, and their outputs are unchanged with it corrected.)
  - Then the tracer mass left in a cell is (m − outflowing mass) times the mean of q over the part not swept out.
  - So the new q is a mass-weighted average of parabola means, each within the parabola's range.
  - With positive parabolas, q stays ≥ 0. With monotone-limited parabolas, q stays within the range of the upstream cell means.
  - This is the condition each sweep's tests must respect. In 2-D it applies to each sweep separately, on the air mass that sweep starts from (§5.7.2). It is not a condition on the 2-D flow as a whole, which isn't enough (§4.4).

**Static shapes for JAX.**
- With uniform cells (latitude–longitude rows), n_k = floor(|c_k|).
- With non-uniform cells (vertical, or mode 2 with given mass fluxes), the whole-cell count needs a static bound `max_whole_cells`. The kernel adds the upwind cell masses one at a time for n = 1 … `max_whole_cells` in a vectorised loop and counts the partial sums below s_k.
- In both modes the whole-cell sums Σ m_j and Σ m_j q̄_j are dyadic block sums: blocks of 2^j cells on a static number of levels (at most ceil(log2 n), fewer when `max_whole_cells` is smaller), the window picked by the bits of n_k and gathered with `take_along_axis`. Differences of a prefix sum (`cumsum`) were used first, but they carry the rounding of the row's running total, about n·eps of the whole row rather than of the window. That broke the D1 positivity threshold (q ≥ −1e-14·max q) at n ≥ 100: −1.14e-14 at n = 100, growing with n.
- Mode 1 builds F^m as `swept_flux_courant(m, μ·δp edges, c, 1)` rather than from δp with cell measure μ. The two are equal algebraically, but this way the whole-cell part of F^m is bitwise the Σ m_j that mode 2 subtracts, so an integer c leaves s_k − Σ m_j exactly 0.
- On the NumPy path the bound is checked and a violation raises. Under JAX it can't raise inside `jit`, so a host-side `check_courant` helper is provided and its use documented.

### 5.7 Transport operators

#### 5.7.1 Method of lines, unsplit
A tendency function for tracer mass, given face mass fluxes on each axis and q, for any grid. It is used with the RK3 integrators (§5.8).

#### 5.7.2 Split sweeps on the latitude–longitude grid (Easter 1993)

A 2-D step is two 1-D FFSL sweeps, each finished with the two-field update (§5.7.3) before the next one starts.

1. **x-sweep** (zonal, any Courant number):
   - air-mass flux by mode 1, from the geometric Courant numbers applied to the current air mass m;
   - tracer flux by mode 2, using that air-mass flux;
   - then m* = m − Σ F^m, (mq)* = mq − Σ F^q, and q* = (mq)*/m*.
2. **y-sweep** (meridional, |c| < 1): the same, starting from m* and q*. The geometric Courant numbers are applied to the intermediate air mass m*, so a sweep never removes more air than its cell holds.

**Ordering.** The order is reversed every step (x, y, then vertical; next step vertical, y, x). That makes the splitting error O(Δt²) over a pair of steps. Strang's x(Δt/2) y(Δt) x(Δt/2) was measured on 2026-12-13 and gives the same B5 orders as alternating order (solid body across the pole: 1.64/1.52 for both), so alternating order stays.

**Why it is positive and bounded.** Each sweep is a 1-D update with the property of §5.6.2: given ordered departure points along the sweep, the new q is a mass-weighted average of parabola means. Applying that twice keeps q ≥ 0, and with monotone limiting keeps it within the upstream range.
- There's no cross term carrying ½qⁿ, so the polar-row failure of Lin–Rood (§4.4) cannot occur.
- Uniform q stays uniform after each sweep, so it stays uniform after the step.
- Tracer mass is conserved, because every sweep is in flux form.

**What it costs.** The air mass between sweeps is distorted by the 1-D divergence of the sweep, even when the 2-D flow is non-divergent. It must stay positive, which the per-sweep condition guarantees. Splitting error remains: accuracy tests in smooth flow (§8, B5) measure it.

**The polar cap limits the time order of flow across the pole.** Measured with a hill crossing the pole (B5, α = π/2): the error grows at second order or better while the hill is away from the pole, and nearly all of the remaining error is made while it crosses the polar cap. That increment converges at about 1.5 at Δt ∝ Δx (1.50 from L = 128 to 256), whether the departure points are exact or midpoint and whether the order alternates or is Strang's. My reading, a conjecture not yet tested on its own: the zonal sweep's 1-D divergence near the pole is ∂u/∂x ≈ u₀/(a·cos φ). In the j-th row from the pole, with Δt ∝ Δx at fixed meridional Courant number c_y, Δt·∂u/∂x ≈ c_y/j at every resolution. So the x–y splitting error in those rows does not shrink with refinement, and only the shrinking polar-cap area makes the global error converge. With Δt ∝ Δx² the same tests give about 1.95. Flow that stays away from the poles (α = 0; the deformational flow) is not affected.

**Why Lin–Rood would not help here.** (Added 2026-12-13.) Lin–Rood's advective inner operators (Lin & Rood 1996, eqs. 2.19 and 2.24) remove the splitting error that breaks a uniform field. Mass-consistent sweeps never have that error. Lin–Rood is second order in non-divergent flow only because its cross-term shortfall cancels the error from face-wind Courant numbers, so it cannot be combined with departure-point Courant numbers (§5.6.2). Near the pole Δt·∂u/∂x ≈ c_y/j does not shrink with refinement, so neither splitting nor Lin–Rood is in its asymptotic regime there. The polar-cap order is set by the grid's geometry, not by how the sweeps are combined.

Lin–Rood with a 2-D outflow renormalisation can be added in milestone 2, behind the same interface, as an option for smooth flow (§4.4). It must take face-wind Courant numbers, not the grid's departure-point ones, for the reason above.

#### 5.7.3 Vertical
A 1-D FFSL in mass coordinates (mode 2), on a bounded axis with closed top and bottom, given the vertical mass flux at layer interfaces. It replaces the GFS core's Thuburn scheme. It is the third sweep of the split step, in the order set in §5.7.2.

**The two-field update.** Advance the air mass m and the tracer mass m·q with the same fluxes, then divide:

    m^{n+1} = m^n + Σ_faces F^m
    (mq)^{n+1} = (mq)^n + Σ_faces F^q
    q^{n+1} = (mq)^{n+1} / m^{n+1}

### 5.8 Time integrators

Both act on a state that is an array, or a tuple or dict of arrays, with a small internal tree-map so that JAX isn't needed. L(·) is the tendency.

- **SSP-RK3** (Shu & Osher 1988):

      u¹ = uⁿ + Δt L(uⁿ)
      u² = ¾ uⁿ + ¼ [u¹ + Δt L(u¹)]
      uⁿ⁺¹ = ⅓ uⁿ + ⅔ [u² + Δt L(u²)]

- **WS-RK3** (Wicker & Skamarock 2002):

      u* = uⁿ + (Δt/3) L(uⁿ)
      u** = uⁿ + (Δt/2) L(u*)
      uⁿ⁺¹ = uⁿ + Δt L(u**)

  It is 3rd-order for linear problems and 2nd-order for nonlinear ones. Every stage restarts from uⁿ, which is what lets an acoustic sub-cycle fit inside each stage.

**Where the split-explicit acoustic step fits** (design only; built in milestone 4):
- WS-RK3 gets an optional `fast_step(y, slow, aux, dτ) → (y, flux)` callable, with `rhs(state) → (slow, aux)`: `aux` carries what the acoustic step needs from the stage's state (amended 2026-12-23, dycore design §8).
- In each stage, the slow tendency is computed once at the stage's starting state. The state is then advanced from uⁿ by a number of acoustic sub-steps of size dτ = Δt/n_s, holding the slow tendency fixed.
- The caller gives the number of sub-steps of the final stage, an even integer; the counts of the other stages follow Wicker & Skamarock (2002) and Klemp, Skamarock & Dudhia (2007), which the builder confirms.
- `fast_step` also returns the mass fluxes of each sub-step. The driver averages them over the final stage, and tracers are transported with those time-mean mass fluxes using the method-of-lines operator. This is how CM1 and WRF keep tracers consistent with the acoustically updated mass.

### 5.9 Grid modules

Every grid supplies:
- `pad(q, axis)`;
- the static open-cell counts for each axis (§5.4);
- cell masses from δp;
- face lengths or areas;
- face-normal winds or Courant numbers from cell-centre winds.

**`grids.cartesian`.** Uniform Δx, Δy and Δz, in 1, 2 or 3 dimensions, with each axis periodic or walled. Optional cell mask (masks tested in milestone 2).

**`grids.latlon`.**
- **Construction:** from `(sampling, L)` for `gl`, `mw`, `mwss`, `dh`, or from explicit latitude and longitude arrays. Sample positions are computed with NumPy, using `numpy.polynomial.legendre.leggauss` for GL. The library does not depend on s2fft.
- **Sizes, as in s2fft 1.4/1.5:**

  | Sampling | nlat | nlon | Latitudes |
  |---|---|---|---|
  | `gl` | L | 2L−1 | Gaussian |
  | `mw` | L | 2L−1 | equiangular; last row on the south pole |
  | `mwss` | L+1 | 2L | equiangular; rows on both poles |
  | `dh` | 2L | 2L−1 | equiangular |

  These shapes were checked against `s2fft.sampling.s2_samples.f_shape` (1.4.0). Note that `get_grid_dimensions` in `gfs_dynamical_core/jax/transforms.py` disagrees for `dh`, where it returns (2L, 2L), and for `mwss`, where it returns (L, 2L). That helper is wrong for those two samplings. The library takes its shapes from s2fft's definitions, not from that helper.
- **Cell edges.**
  - GL: the edge sines are the cumulative Gaussian weights, sin φ_edge = −1 + cumsum(w) from south to north. Cell areas then equal the quadrature weights times 2πa²/nlon, so the finite-volume global integral matches the dycore's. This is the same rule as the Codron ocean plan.
  - Other samplings: edges at midpoints between rows, ±90° at the ends. A row sitting on a pole (MW, MWSS) gets half-height wedge cells from the pole to the first midpoint. No special polar cap is needed.
- **Metrics:** cell area A = a²Δλ(sin φ_{j+½} − sin φ_{j−½}); zonal face length a(φ_{j+½} − φ_{j−½}); meridional face length a·cos φ_edge·Δλ, which is zero at the poles.
  - The radius a may be an array that broadcasts over levels. A deep-atmosphere geometry is then a change of input, not of code: radius rᵢ at layer centres and r_{k+½} at interfaces, with vertical face areas r²·(solid angle). Milestone 1 tests only constant a.
- **Winds.** The dycore's (u, v) at cell centres (A-grid) are interpolated to face-normal components on the C-grid:
  - u to x-faces by 2nd- or 4th-order averaging in longitude, then averaged in latitude over the face's span;
  - v to y-faces by 2nd- or 4th-order interpolation in latitude on the non-uniform spacing, averaged in longitude over the face at 4th order.

  Both are means over the face, because the swept area is the integral of the wind along it. A point value of u at the row's latitude is only first order where that latitude is off the middle of the row, as in the Gauss–Legendre polar rows. The divergence of a non-divergent flow then does not converge there.

  The grid then gives Courant numbers as swept area over cell area (§5.6.2): c = uΔt·L_z/A zonally, uniform along a row; and α = |v|Δt·L_m/A_upwind meridionally.
- **Index space.** Reconstruction works in index space. Gaussian latitudes are close to uniform in φ, so this costs little accuracy horizontally. Vertical layers are not uniform in mass. There, mode 2 measures the swept region in mass, and the reconstruction stays in index space, as CM1 does on stretched grids.

**`grids.healpix`** (design only, milestone 3):
- **Layout:** 12 panels, each an nside × nside array of square cells in the HEALPix projection. Reordering from s2fft's ring order to panels uses static permutation index arrays built once.
- **Panel adjacency:** a table gives, for each panel edge, the neighbouring panel and the index transform: rotation by a multiple of 90° and/or a flip. Halos are filled from it.
- **Corners:** the 8 points where only three base pixels meet (at z = ±2/3) need a corner rule for halo cells, as on a cubed sphere (Putman & Lin 2007).
- **Winds:** cell-centre (u, v) are converted to projected components with the analytic Jacobian of the projection. The cell area is the same for every pixel, 4π a²/(12 nside²).
- **A known accuracy issue to measure in milestone 3** (my derivation from the projection formulas; to verify):
  - Inside each north and south base pixel the projection switches at |z| = 2/3, from Lambert cylindrical equal-area to the Collignon-type polar form.
  - The map and its area scale are continuous there, but the polar form shears x with latitude. So the map's derivative jumps across that line, except along the panel's centre meridian.
  - A smooth field on the sphere therefore has a kink in projected coordinates along that line. High-order reconstructions across it drop to about 2nd order, as at gnomonic cubed-sphere panel edges.
  - Possible remedies: lower the order at that line with the §5.4 machinery, or reconstruct in a locally smooth coordinate.

### 5.10 The array namespace and its rules

**Choosing the namespace.** `climt_fv._xp.namespace(*arrays)` returns `jax.numpy` if any argument is a `jax.Array`, and `numpy` otherwise. It checks `sys.modules.get("jax")` and never imports JAX, as `climt._core.jax_support.is_jax_array` does.

**Kernels may use:**
- arithmetic, `where`, `maximum`, `minimum`, `abs`, `floor`, `sqrt`;
- `concatenate`, `stack`, `pad`, `roll`, `take`, `take_along_axis`, `cumsum`, `moveaxis`, `reshape`, `sum`.

**Kernels may not use:**
- in-place assignment;
- boolean-mask indexing;
- Python `if` or `while` on array values;
- shapes that depend on data;
- NumPy-only functions such as `np.add.at` or `stride_tricks`;
- float32.

**Safe `where`.** Both branches of every `where` must be finite for all inputs. Guard divisions before the `where` (the "double where" pattern), because JAX differentiates both branches.

**Static arguments:** scheme names, orders, h, `max_whole_cells`, and the open-cell count arrays. Grid geometry is built with NumPy and converted once per backend.

**Loops:** Python loops run only over small static counts: RK stages, axes, `max_whole_cells`, panels.

**No internal `jit`.** Public functions are pure, and the caller jits them. The tests jit and vmap every public function to prove it traces.

### 5.11 Differentiability

- **The `xp` code is JAX-traceable,** so `jax.grad`, `jit` and `vmap` work through every operator.
- **WENO5-Z with p = 2 is smooth in q** (§5.3). WENO5-JS is smooth for ε > 0.
- **Limiters, positivity scaling, upwind selection on the sign of M, and FFSL's floor(|c|) make the maps piecewise smooth.**
  - The fluxes are continuous across every switch, including at integer Courant numbers.
  - Gradients exist almost everywhere and jump across switches. At a switch, JAX returns the derivative of the branch `where` picks.
  - For adjoint or calibration work, the unlimited schemes and WENO5-Z are the smooth choices. The documentation must say so.
- **No NaN gradients anywhere** in the input space: constant fields, zeros, zero velocities, integer Courant numbers, masked cells. This is enforced by the safe-`where` rule and tested (§8, H2).

### 5.12 Package layout and API sketch

```
climt_fv/
  __init__.py           # imports NumPy only
  _xp.py                # namespace(), require_x64(), tree helpers
  reconstruct.py        # edge_pairs(q_padded, scheme, axis=-1, order_table=None, eps=None, p=2)
  limiters.py           # ppm_monotone(qbar, qL, qR), positive_parabola(qbar, qL, qR)
  flux.py               # upwind_flux(qL, qR, mass_flux)
                        # swept_flux_courant(qbar, qL, qR, mbar, mL, mR, courant, periodic)   (mode 1)
                        # swept_flux_mass(qbar, qL, qR, m, mass_flux, max_whole_cells)        (mode 2)
  positivity.py         # renormalise_outflow(...)  (Skamarock 2006)
  transport.py          # mol_tendency(...), split_sweeps(...), vertical_ffsl(...), two_field_update(...)
  integrate.py          # ssp_rk3(state, rhs, dt), ws_rk3(state, rhs, dt)
  grids/cartesian.py
  grids/latlon.py       # LatLonGrid.from_sampling("gl", L, radius), .pad, .order_table, .courant, ...
  grids/healpix.py      # milestone 3
tests/
  reference/            # scalar-loop oracle, written from the papers, never imported by climt_fv
  ...
docs/superpowers/specs/ # this file
examples/               # cosine bell on a GL grid; deformational flow
```

Names and exact signatures are the builder's to settle. The split into reconstruct → limit → flux → transport → integrate is the design.

## 6. How climt and the GFS dycore use it

### 6.1 GFS tracers (first user)

The adapter lives in `gfs_dynamical_core`, not in the library. Its outline:

1. **State.** Tracers are kept in grid space as cell means on `LatLonGrid.from_sampling("gl", L, a)` (north-first, nlon = 2L−1). They leave the spectral state; physics tendencies are applied to them in grid space.
2. **Each dycore step:**
   - take the step's effective winds. For the JAX core's IMEX Runge–Kutta step, that is the stage winds weighted by the scheme's b-coefficients. This choice is the adapter's to make;
   - interpolate them to C-grid faces;
   - diagnose the vertical mass flux;
   - run the split sweeps (x, y and vertical, in alternating order) on (m, m·q), each sweep ending with the two-field update.
3. **Point values versus cell means.** The dycore's grid values are point values; finite volume treats them as cell means. That identification is 2nd-order accurate, the usual practice (FV3 does the same for physics). It limits the formal order at the coupling, not inside the transport.

**An open decision for the GFS integration spec, not for this library: matching the dycore's air mass.** The dycore's continuity equation is spectral, in ln pₛ. Air moved by the finite-volume fluxes won't match it exactly, which is the problem Jöckel et al. (2001) describe. Options:
- **(i)** Divide by the dycore's new δp: q = (mq)^{n+1}/δp_dycore. This conserves tracer mass but does not keep a uniform q uniform.
- **(ii)** Carry the tracers' own air mass with the same fluxes, which keeps q uniform exactly. Diagnose the vertical mass flux from the finite-volume horizontal divergence, so that this air mass keeps the hybrid form A + B·pₛ. Reconcile it with the dycore's pₛ each step or by relaxation. This needs a rule for the mismatch.
- **(iii)** Correct the face mass fluxes so their divergence matches the dycore's δp tendency. This is consistent but needs an elliptic solve.

The library supports all three through mode 2 and the two-field update. I'd measure the size of the mismatch at T62 before choosing.

The Fortran-backed `GFSDynamicalCore` keeps its own spectral tracers. It is not a user of this library.

### 6.2 The Codron ocean's face-value seam

`climt/_components/codron_ocean/kernels.py` (planned in `climt/docs/superpowers/plans/2026-12-12-codron-ocean.md`) defines `face_value_centred(t_south, t_north)` and `face_value_upstream(t_from, t_to, mass_flux)`. These see only the two cells next to a face. Every scheme above 2nd order needs a wider stencil, so a later climt change would replace the seam with a whole-field call:

    face_values(q, mass_flux, axis, scheme, order_table) → value at every face

The library provides this as an upwind selection from edge pairs. Three things to know for that change:
- **Same answers first.** The ocean's current schemes are the library's centred-2 (meridional) and upwind-1 (zonal). A parity test must show identical fluxes to rtol 1e-14 before any scheme is changed.
- **Face numbering differs.** The ocean numbers zonal face i as lying between columns i and i+1; the library puts face i between i−1 and i. The adapter rolls by one.
- **The deep layer flows the opposite way.** Call the library with −M for it.

None of this happens now: the ocean plan freezes its schemes.

### 6.3 climt as a dependency

climt would list `climt-fv` as a runtime dependency. It is pure Python, so climt's Pyodide wheel keeps working. `import climt_fv` must not import JAX, scipy or numba (§8, I).

## 7. Milestones

**Milestone 1: GFS tracers on rectangular sphere grids, plus Cartesian test grids.**
1. Package skeleton: `_xp` namespace, `require_x64`, an import-hygiene test.
2. Reconstructions:
   - upwind 1/3/5, centred 2/4/6, WENO5-JS (explicit ε) and WENO5-Z (p = 2), all as edge pairs;
   - order reduction at closed faces, from the static open-cell counts (walls and poles).
3. Limiters: PPM monotone; positive-parabola scaling.
4. Flux evaluators:
   - method-of-lines upwind flux;
   - FFSL mode 1 (uniform cells, any Courant number, periodic);
   - FFSL mode 2 (given mass flux, static `max_whole_cells`, bounded or periodic).
5. Skamarock (2006) positive-definite renormalisation for method of lines.
6. SSP-RK3 and WS-RK3, without the fast-step hook.
7. Grids:
   - `cartesian`: 1-D, 2-D or 3-D, periodic or walled per axis;
   - `latlon`: `gl`/`mw`/`mwss`/`dh` or explicit arrays; either row order; odd or even nlon; closed poles; A→C winds at 2nd and 4th order; Courant numbers; cell masses from δp; radius broadcastable over levels.
8. Transport:
   - the unsplit method-of-lines tendency;
   - mass-consistent split sweeps on `latlon` (§5.7.2);
   - vertical FFSL as the third sweep;
   - the two-field update.
9. The tests of §8, plus two examples: solid-body rotation of a smooth hill on a GL grid (Williamson et al. 1992, test 1) and the Nair & Lauritzen (2010) deformational flow.

**Milestone 2: coastlines and the climt seam.**
- Land masks in the `latlon` and `cartesian` constructors.
- Closed-basin and channel tests.
- The `face_values` helper of §6.2 with its parity test against the Codron ocean's functions, once climt chooses to adopt it.
- A monotone limiter for method of lines (FCT).
- The monotone limiter's pre-limiting of edge values against neighbouring means must use the open-cell counts, so that an ocean cell is never clipped against a land value. In milestone 1, walls and poles need nothing, because edge padding repeats the boundary cell.
- Lin–Rood 2-D with a 2-D outflow renormalisation, as an option behind the split-sweep interface, for accuracy in smooth flow (§4.4). Take the inner and outer operators from Lin & Rood (1996) and Putman & Lin (2007), and cite their equation numbers in the docstrings. Use face-wind Courant numbers for its outer operators, not `Grid.courant`'s departure-point ones (§5.7.2, "Why Lin–Rood would not help here"); it does not change the polar-cap order.

**Milestone 3: HEALPix.** The 12-panel grid module of §5.9, the corner rule, and measurement of the |z| = 2/3 accuracy issue. A cubed-sphere grid module follows cheaply if wanted.

**Milestone 4: the CM1 path.**
- The WS-RK3 fast-step hook and time-mean mass fluxes from acoustic sub-steps.
- Helpers for advecting C-grid momentum: control volumes centred on u, v and w faces, with advecting velocities averaged to their faces.
- Deep-atmosphere metrics exercised on `latlon`.

**Optional, any time after milestone 1:** numba versions of hot kernels, if profiling of the NumPy path shows a need, each with a parity test against `xp`.

## 8. Test strategy

All tests run in float64. Thresholds are initial values; the builder records the measured numbers next to each threshold in the test file.

**A. Reference oracle.**
- Every reconstruction, limiter and flux evaluator has a scalar-loop version in `tests/reference/`, written from the paper's equations (or this spec's formulas), one cell at a time.
- The vectorised NumPy result matches it to rtol 1e-13 on seeded random padded fields, for every scheme and both flow signs.

**B. Convergence order on smooth fields.**
- **B1 — reconstruction only.** On a periodic domain [0, 1), take exact cell means of sin(2πx) and compare face values with exact point values. The observed order between N = 64, 128 and 256 must be ≥ nominal − 0.1 for upwind 1/3/5 and centred 2/4/6 (measured for this spec: 1.0, 3.0, 5.0, 2.0, 4.0, 6.0). WENO5-JS and WENO5-Z: ≥ 4.8.
- **B2 — critical points** (Henrick et al. 2005), q = sin(πx − sin(πx)/π): WENO5-Z ≥ 4.5. Record WENO5-JS's order, which is expected to be lower.
- **B3 — method-of-lines advection,** 1-D periodic, constant wind, one revolution, SSP-RK3: L1 order ≥ nominal − 0.2. Take Δt ∝ Δx^{max(p,3)/3}. For p < 3 that is Δt ∝ Δx, because shrinking Δt more slowly than Δx would raise the Courant number past upwind-1's RK3 limit of 1.26. For p > 3, Δt ∝ Δx^{p/3} makes the time error shrink as fast as the spatial error. Start from a small enough Courant number that the time error stays below the spatial error: 0.5 for p ≤ 3, 0.1 for p = 4 and 5, and 0.05 for p = 6, at N = 64. Computed from the schemes' Fourier symbols, the time error would otherwise be 33 times the spatial error for p = 5, and 770 times for p = 6.
- **B4 — FFSL in 1-D.**
  - Constant c = 0.4 and c = 2.7 with unlimited PPM: order ≥ 2.8.
  - c = 2 exactly: an exact shift to 1e-14.
- **B5 — on the sphere.** (Restated 2026-12-13 from the measurements in §5.6.2 and §5.7.2.)
  - Solid-body rotation of a smooth (Gaussian) hill on GL grids L = 32, 64, 128, at α = 0, π/2 − 0.05 and π/2: normalised l2 error order ≥ 1.8. Met at α = 0 (3.15/2.29). Across the pole (α = π/2 − 0.05 and π/2) it is not met: measured 2.24/1.24 and 1.64/1.52, limited by the polar cap (§5.7.2). Those two tests assert order ≥ 1.2 (face-wind Courant numbers gave 1.0) and keep 1.8 as a strict expected failure, so an improvement fails them until the mark is removed.
  - The Lauritzen et al. (2012) smooth Gaussian hills in the non-divergent deformational flow: order ≥ 1.8 between L = 64 and 128 (measured 2.32; 3.22 from 128 to 256). L = 32 is spatially pre-asymptotic (order 1.04 from 32 to 64 even at small Δt), so the 32 → 64 order (1.27) is not asserted.

**C. Shape preservation.**
- **C1 — TVD.** Upwind-1, 1-D, square wave: TV(qⁿ⁺¹) ≤ TV(qⁿ)·(1 + 1e-13) at every step.
- **C2 — discrete maximum principle.** FFSL with the monotone limiter, 1-D, square wave plus Gaussian (Jiang & Shu 1996), c ∈ {0.3, 0.9, 2.6}: values stay within the initial bounds ± 1e-13 × range at every step. TV is reported but not asserted, because a monotonicity-preserving limiter doesn't guarantee TVD.
- **C3 — on the sphere.** Split sweeps with the monotone limiter on the Lauritzen et al. (2012) slotted cylinders, non-divergent flow: values stay within the initial bounds ± 1e-13 × range.
- **C4 — the polar-row case of §4.4.** A sharp 0/1 field next to a closed wall, non-divergent flow, zonal Courant numbers 1.5–3: q stays in [0, 1] (± 1e-13) after every step, in both sweep orders. This is the regression test for the reason split sweeps were chosen.

**D. Positivity.**
- **D1 — FFSL.** With positive-parabola scaling, on fields with zeros and sharp edges, in 1-D, 2-D Cartesian and latitude–longitude, including the divergent deformational flow of Lauritzen et al. (2012), with departure points ordered along every sweep (§5.6.2, §5.7.2): min q ≥ −1e-14 × max q at every step.
- **D2 — method of lines.** With Skamarock (2006) renormalisation, using SSP-RK3 and WS-RK3 up to each scheme's own stability limit (upwind-5: 1.43, centred-6: 1.09; in 2-D unsplit, the sum c_x + c_y must stay within it): min q ≥ −1e-14 × max q.

**E. Conservation and consistency.**
- **E1.** Σ m·q is conserved to rtol 1e-13 by every flux-form operator, with periodic boundaries, walls and poles.
- **E2.** Constant q stays constant to 1e-13 relative under divergent flow with the two-field update: 1-D, 2-D Cartesian, latitude–longitude and vertical.
- **E3.** The flux through every closed face is exactly zero.

**F. Order reduction.**
- **F1.** A unit test of the order table: the order each cell uses, given its open-cell counts.
- **F2.** In a walled 1-D channel with smooth data, reconstruction converges at the full order on cells at least 3 from a wall. Everything is finite.
- **F3.** On `latlon`, the polar rows use the reduced orders, and E1–E3 hold.

**G. NumPy–JAX parity.**
- Every public function, on seeded random inputs including closed faces and both row orders: rtol 1e-12, atol 1e-14 × the data scale.
- Also checked under `jit` and under `vmap` over a leading batch axis.

**H. Differentiability.**
- **H1.** `jax.grad` matches central finite differences (relative step 1e-6) to rtol 1e-6 for the unlimited schemes and WENO5-Z (p = 2), on smooth fields.
- **H2.** Gradients are finite, with no NaN or Inf, for every scheme and limiter on adversarial inputs: constant fields, zeros, steps, zero velocities, exactly integer Courant numbers, masked cells.
- **H3.** Split sweeps: the gradient with respect to a wind scale factor matches finite differences on smooth fields, with Courant numbers kept away from integers.

**I. Import hygiene and Pyodide.**
- In a subprocess, `import climt_fv` leaves `jax`, `scipy` and `numba` out of `sys.modules`.
- The built wheel is `py3-none-any`.
- An actual Pyodide test run is deferred until climt's Pyodide CI exists.

**J. Identities.**
- Upwind-5 equals centred-6 minus the dissipation term of §5.3 (rtol 1e-14).
- WENO5 with equal βₖ reproduces upwind-5.
- PPM's unlimited edges equal centred-4.

**K. Grids.**
- Areas sum to 4πa² (rtol 1e-12) for all four samplings.
- GL cell areas equal the quadrature weights × 2πa²/nlon.
- Reversing the row order mirrors the geometry.
- Odd and even nlon both work.
- Courant numbers match hand calculations at the polar row, as in the table in §4.3.

## 9. Left to the builder, and calls made here

**Calls made in this spec (correct any of them):**
- Repository `climt-fv`, import `climt_fv`, BSD-3-Clause, setuptools.
- Face k lies between cells k−1 and k on every axis. Halo h = 3.
- Poles are closed faces with order reduction; no cross-pole halos.
- WENO5-Z with p = 2 is the default WENO. WENO5-JS requires an explicit ε.
- Positivity: positive-parabola scaling for FFSL, and Skamarock (2006) renormalisation for method of lines.
- Order-reduction machinery is in milestone 1; coastline tests are in milestone 2.
- The fast-step hook and numba are deferred.
- Deep-atmosphere geometry enters through a radius that broadcasts over levels.
- The reference oracle lives in `tests/`.
- Split sweeps reverse their order every step: x, y, vertical, then vertical, y, x.
- Courant numbers are swept area over cell area, from midpoint-rule departure points (§5.6.2). The intermediate air mass of each sweep is what the next sweep's geometric Courant numbers act on.
- Positivity renormalisation acts on the step's combined flux; for SSP-RK3 that is ⅙F(uⁿ) + ⅙F(u¹) + ⅔F(u²).
- Order reduction is per cell for upwind and WENO schemes, and per face for centred schemes.

**Left to the builder:**
- Whether Strang splitting is needed in place of alternating order: decided 2026-12-13 from the B5 measurements, it is not (§5.7.2).
- How the meridional air-mass flux is computed on rows of unequal area, within the mode-1 definition.
- Function names and signatures.
- WENO3's fallback formulas.
- The acoustic sub-step counts per stage (milestone 4).

**Outside the library:** the GFS air-mass coupling (§6.1) and the choice of effective winds per step.

## 10. References

- Borges, R., M. Carmona, B. Costa and W. S. Don, 2008: An improved weighted essentially non-oscillatory scheme for hyperbolic conservation laws. *J. Comput. Phys.*, 227, 3191–3211.
- Calabretta, M. R., and B. F. Roukema, 2007: Mapping on the HEALPix grid. *Mon. Not. R. Astron. Soc.*, 381, 865–872.
- Colella, P., and P. R. Woodward, 1984: The piecewise parabolic method (PPM) for gas-dynamical simulations. *J. Comput. Phys.*, 54, 174–201.
- Durran, D. R., 2010: *Numerical Methods for Fluid Dynamics: With Applications to Geophysics*, 2nd ed., Springer, ch. 7 (semi-Lagrangian methods).
- Easter, R. C., 1993: Two modified versions of Bott's positive-definite numerical advection scheme. *Mon. Wea. Rev.*, 121, 297–304.
- Górski, K. M., et al., 2005: HEALPix: a framework for high-resolution discretization and fast analysis of data distributed on the sphere. *Astrophys. J.*, 622, 759–771.
- Henrick, A. K., T. D. Aslam and J. M. Powers, 2005: Mapped weighted essentially non-oscillatory schemes: achieving optimal order near critical points. *J. Comput. Phys.*, 207, 542–567.
- Jiang, G.-S., and C.-W. Shu, 1996: Efficient implementation of weighted ENO schemes. *J. Comput. Phys.*, 126, 202–228.
- Jöckel, P., et al., 2001: On a fundamental problem in implementing flux-form advection schemes for tracer transport in 3-dimensional general circulation and chemistry transport models. *Q. J. R. Meteorol. Soc.*, 127, 1035–1052.
- Klemp, J. B., W. C. Skamarock and J. Dudhia, 2007: Conservative split-explicit time integration methods for the compressible nonhydrostatic equations. *Mon. Wea. Rev.*, 135, 2897–2913.
- Lauritzen, P. H., W. C. Skamarock, M. J. Prather and M. A. Taylor, 2012: A standard test case suite for two-dimensional linear transport on the sphere. *Geosci. Model Dev.*, 5, 887–901.
- Lin, S.-J., 2004: A "vertically Lagrangian" finite-volume dynamical core for global models. *Mon. Wea. Rev.*, 132, 2293–2307.
- Lin, S.-J., and R. B. Rood, 1996: Multidimensional flux-form semi-Lagrangian transport schemes. *Mon. Wea. Rev.*, 124, 2046–2070.
- Nair, R. D., and P. H. Lauritzen, 2010: A class of deformational flow test cases for linear transport problems on the sphere. *J. Comput. Phys.*, 229, 8868–8887.
- Price, M. A., and J. D. McEwen, 2024: Differentiable and accelerated spherical harmonic and Wigner transforms (s2fft). arXiv:2311.14670.
- Putman, W. M., and S.-J. Lin, 2007: Finite-volume transport on various cubed-sphere grids. *J. Comput. Phys.*, 227, 55–78.
- Santos, L. F., J. Mouallem and P. S. Peixoto, 2025: Analysis of finite-volume transport schemes on cubed-sphere grids and an accurate scheme for divergent winds. *J. Comput. Phys.*, 522, 113618.
- Shu, C.-W., and S. Osher, 1988: Efficient implementation of essentially non-oscillatory shock-capturing schemes. *J. Comput. Phys.*, 77, 439–471.
- Skamarock, W. C., 2006: Positive-definite and monotonic limiters for unrestricted-time-step transport schemes. *Mon. Wea. Rev.*, 134, 2241–2250.
- Thuburn, J., 1993: Use of a flux-limited scheme for vertical advection in a GCM. *Q. J. R. Meteorol. Soc.*, 119, 469–487.
- Wicker, L. J., and W. C. Skamarock, 2002: Time-splitting methods for elastic models using forward time schemes. *Mon. Wea. Rev.*, 130, 2088–2097.
- Williamson, D. L., et al., 1992: A standard test set for numerical approximations to the shallow water equations in spherical geometry. *J. Comput. Phys.*, 102, 211–224.
- Zalesak, S. T., 1979: Fully multidimensional flux-corrected transport algorithms for fluids. *J. Comput. Phys.*, 31, 335–362.
- Zhang, X., and C.-W. Shu, 2010: On maximum-principle-satisfying high order schemes for scalar conservation laws. *J. Comput. Phys.*, 229, 3091–3120.
