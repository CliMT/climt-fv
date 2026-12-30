# The hydrostatic model on the sphere: design

**Status: in the library since 2026-12-26,** when Joy asked for the [plan](../plans/2026-12-26-hydrostatic-sphere.md) and the move; section 9 says what the move changed. It fills in phase 4 of [`2026-12-23-compressible-dycore-design.md`](2026-12-23-compressible-dycore-design.md) (§10), the first
model here that can run a climate. The prototype, its tests and all results are in [`evidence/2026-12-25-hydrostatic-sphere/`](evidence/2026-12-25-hydrostatic-sphere/), written so that they move into the library as they are.

## 1. Why, and what for

Both halves exist. The box (`climt_fv.dycore`) has the column: layers of mass, moist thermodynamics with entropy, budgets that close. Shallow water on the sphere has the horizontal: `climt_fv.angular_momentum`,
tested at the poles. This model is the two put together, one shallow-water layer per level, coupled by pressure and by the exchange of mass between the layers.

- **Goal 1:** a dry and moist hydrostatic model of a shallow atmosphere on a rotating sphere, NumPy and JAX, whose mass, water and angular momentum are exact and whose energy is exact in space.
- **Goal 2:** scores on the baroclinic wave, on Held and Suarez's climate and on Reed and Jablonowski's cyclone that can be laid beside published models and climt's spectral GFS core.
- **Not in this phase:** acoustic sub-steps, w, the deep atmosphere, HEALPix, the wiring into climt, processes as `Sources` (section 4.6).
- **It would have failed if** the horizontal operators had to change for 3-D, or if climt's physics later found that a budget does not close.

## 2. Ways to build it

| | For | Against |
|---|---|---|
| **1. A model of its own, `dycore/sphere.py`,** from the box's column functions and the sphere's operators (recommended) | no line of the box or of the operators changes; about 350 lines, already written and tested | the box and the sphere each have a `tendency` |
| 2. Teach the box's lattice the sphere: row-dependent areas, faces, a filter, a polar row | one `tendency` | the box moves the wind, the sphere must move angular momentum: the branch would run through every function of `motion.py`, which another branch is changing now |
| 3. Wait for the acoustic sub-steps and start with them | long steps from the first day | nothing to check the sub-steps against, and errors of two new things at once |

Explicit steps first, as in the box. In hydrostatic balance only the fast wave along the ground limits the step, not the thickness of the layers, so little is lost: by the limits of the two schemes (c Δt √(Σ 1/Δx²) below 0.87 explicit, below 2.8 with sub-steps) the sub-steps would make the step about 3 times longer, not the 700 times of the box on climt's layers at 10 km. In the box each such step then costs 1.3 to 2.9 explicit ones.

## 3. Equations

Shallow atmosphere: r → a in every length, g constant. m is the mass of a layer per unit area, R = a cos φ, A = R(u + ΩR), σ the entropy variable of the equation set, §8, and q the waters. D/Dt includes the exchange between layers, ṁ.

    ∂m/∂t       = −∇·(m u⃗) − δṁ
    ∂(m A)/∂t   = −∇·(m A u⃗) − δ(ṁ A) − m α ∂p/∂λ − m g ∂z/∂λ
    ∂v/∂t       = −u⃗·∇v − (ṁ/m) δv − (u² tan φ)/a − 2Ω u sin φ − (α ∂p/∂φ + g ∂z/∂φ)/a
    ∂(m σ)/∂t   = −∇·(m σ u⃗) − δ(ṁ σ) + heat/T
    ∂(m q)/∂t   = −∇·(m q u⃗) − δ(ṁ q)
    p = p_top + g Σ m above,      z = ground + Σ R_gas T m/p below

In words: u changes only by what is carried and by what pushes, and after all layers are summed the only push left is that of the ground. Pressure, temperature and height follow from m, σ and q without iteration.

## 4. Scheme

1. **Grid.** The rows "dh" of the shallow-water model. m, σ and q in the cells, u on the west faces, v on the inner row edges, all at the same levels; ṁ, p and z on the interfaces. Level 0 is at the top.
2. **Mass and winds along the ground:** `mass_fluxes`, `outflow`, `advect` and `push` of `climt_fv.angular_momentum`, called with m × area. *Nothing in that module changes.*
3. **Layers.** A layer keeps a fixed share of any change of the column's mass (`Column.shares`), as in the box. ṁ is what this takes. CAM's hybrid levels are one choice of shares: δB.
4. **Entropy and water** ride on the mass fluxes, with third-order upwind faces. Beyond a pole a row goes on half way around the globe, so `columns` must be even.
   *The filter needs no copy for them.* It acts on the velocity that carries mass. Entropy and water take that same flux, so a uniform mixture stays uniform to round-off, and no tracer sees a wind that the mass did not.
   *Limiters.* The options are the box's: `None`, `"monotone"`, `"colella_sekora"`, or a pair of them, one for entropy and one for the waters. The default is `(None, "monotone")`: every tracer that must not become negative is limited, entropy is not.
   A limiter on the faces alone does not keep water above zero, because several faces of a cell can together take out more than it holds, and `colella_sekora` does not promise it even for one. So with either limiter the flows out of a cell are also scaled
   down until they take no more than was there at the start of the step (Skamarock 2006, as in `climt_fv.positivity`). This is done before the energy is counted, so the energy stays exact.
5. **Heat closes the energy.** Each flux moves energy: it climbs a slope of g z + Gibbs energy. The pressure force pays for most of that. What it does not pay for, and what the upwind faces take from the winds, goes back as heat, cell by cell. So the total energy
   is exact in space for any scheme, limiter and ground. `Report.heat` says how much was returned.
   The pressure force itself is a difference of face values on both winds. The alternative on v, the force whose work the fluxes already do, needs less heat but drifts more: 0.33 against 0.25 hPa for the balanced jets after 3 days at 32 rows. Over a mountain they are alike. The option goes.
6. **Forcing** acts after the step, `forcing(state, dt, config, planet, column) → state`. The two test forcings are relaxations and adjustments, which must be implicit, so this is the natural place. climt's physics brings rates of mass and energy instead. For those the box has `Sources` and one rule for the
   heat; its version for the sphere belongs to the wiring into climt (phase 5), where there is something to test it with.
7. **Time:** `integrate.ws_rk3`, everything explicit. The longest step is that of the shallow-water model with the speed of sound in place of √(gh): with the filter from 45°, about 850 s at 32 rows, 425 s at 64, 150 s at 180 (the limit itself for the balanced jets; the default takes 0.8 of it). Wind W over a pole shortens it much more than a jet does, because the cells next to the pole are narrow and the filter keeps the wind that crosses it. On its own it allows √3 a Δφ Δλ/(2W), and the inverses of the two limits add. At 64 rows (warm air at rest: 466 s) a jet of 65 m/s at 45° gives 432 s, and 25 m/s over the pole 248 s.
   The climate of section 6.2 has such winds: the estimate fell from 861 to 647 s at 32 rows and from 430 to 236 s at 64. For such wind the estimate is cautious: the 64-row run stayed stable at 306 s. At 1° the same 25 m/s leaves about 46 s of the 150. So a climate run takes its step from the wind to come over the pole and not from air at rest.

## 5. Where the code goes

| File | Holds | Now |
|---|---|---|
| `climt_fv/dycore/sphere.py` (new) | `SphereConfig` (static: levels, rows, columns, `upwind`, `scalar_scheme`, `limiter`, `lat_cut`), `SphereState`, `Air`, `Report`, `from_winds`, `winds`, `air`, `tendency`, `step`, `max_stable_dt`, `run` through `climt_fv.driver`, `totals` | `hydrostatic.py` |
| `climt_fv/dycore/cases/sphere.py` (new) | the initial states of section 6, Held and Suarez's forcing, CAM's 26 levels | `cases.py` |
| `climt_fv/dycore/cases/simple_physics.py` (new) | Reed and Jablonowski's physics, for that test only | `simple_physics.py` |
| `tests/test_dycore_sphere*.py` | the gates; long ones marked slow | `test_hydrostatic.py`, `test_cases.py` |
| `docs/dycore_sphere.md` | the model, one runnable example, the scores, what is not conserved | |

- `by_height` and `by_mass` (once `_by_height` and `_by_mass`) of `climt_fv/dycore/motion.py` have public names, since two models use them. That is the only change to an existing file besides the lists in `AGENTS.md`, `README.md` and `HISTORY`.
- `SphereConfig` refuses an odd number of columns, unknown schemes and fewer than 4 levels, with a message that says what to change.
- The state has room for w and z later: they are two more fields and the same fluxes.

## 6. Gates

Bars marked † come from runs of the prototype, so they only guard against getting worse. The others follow from the equations or from a publication.

### Every run of the tests (seconds)

| Test | Bar | Prototype |
|---|---|---|
| Rates of energy, of angular momentum less the ground's torque, of mass and of each water; random states over random ground, uneven layers, 0 to 2 waters, with and without limiter, with the outflow of water cut | 10⁻¹³ of the sum of sizes | passes, 12 cases |
| The same without the returned heat | must fail | fails |
| Uniform mixture; shares of the layers; 5 steps over flat ground keep mass and angular momentum | round-off | passes |
| Flow over the poles in every layer, Ω = 0, 16 → 32 → 64 rows | largest error of ∂u/∂t halves | 0.070, 0.036, 0.018 W²/a |
| Balanced jets of Jablonowski and Williamson: force left on v, rows and levels doubled together | falls by more than 3 | passes |
| Cyclone: force left on the vortex as a share of the pressure force, 4° → 2° | halves (the profile is not smooth at its centre) | 0.67, 0.32; 0.15 at 1° |
| Moist patches in dry air, noisy winds, 40 steps at 0.8 of the longest, four choices of limiter | lowest vapour exactly 0, its mass to 10⁻¹³ | passes |
| The same without a limiter | must fail | −5.5 g/kg |
| Smooth water | the cap on the outflow changes nothing, bit for bit | passes |
| Simple physics on 40 random columns | climt's `SimplePhysics` kernel to its own round-off (float32 constants, 2×10⁻⁷) | passes |
| NumPy against JAX; restart after three of six steps; gradient of the kinetic energy with respect to an initial entropy | 10⁻¹²; bit for bit; 10⁻⁵ of a central difference | all pass (2×10⁻⁷ for the gradient) |
| Settings that make no sense (odd columns, unknown schemes, fewer than 4 levels) | refused, with the setting's name | passes |

### Slow

| Test | Bar | Prototype |
|---|---|---|
| Balanced jets without the bump, 32 rows, 5 days | rms of p_s below 0.5 hPa, the paper's own bar for "held" | 0.30 hPa, waves 10⁻¹² hPa |
| Rest over a mountain of 2000 m, 32 rows, 2 days | largest wind below 0.6 m/s † | 0.46 m/s |
| Baroclinic wave, 64 rows, 26 levels, against the spectral core | rms of p_s below 0.55 hPa at day 7 and 2.2 at day 9 †; falls from 32 to 48 to 64 rows on days 5 to 10 (6.1) | 0.46 and 1.94 hPa; it falls |
| Held and Suarez, 64 rows, 20 levels, 240 days, means of the second half, against the spectral core with 96 longitudes | jets within 3° of latitude of the core's in both hemispheres; zonal-mean wind within 3 m/s rms by mass † | 44° and 44° against 46° and 43°, 1.8 m/s |
| Cyclone with simple physics, 64 rows, 2 days | runs; vapour never below 0; mass to 10⁻¹³ (6.3) | lowest vapour 10⁻⁸ g/kg, mass 3×10⁻¹⁵ |
| Energy over the baroclinic wave (no forcing; the filter is on, since it does no net work) | drift in time below 0.01 W/m² (equation set, §7) | −5×10⁻⁷ W/m² over 10 days at 64 rows |

### 6.1 The baroclinic wave

Jablonowski and Williamson (2006): a small push on a balanced jet grows into a chain of lows and highs in 10 days. The reference is climt's spectral GFS core with 256 longitudes, on the same 26 levels and from the same state. It is one run and not itself shown to be converged.
The score is the rms difference of surface pressure, as in Lauritzen et al. (2010, [JAMES 2, 15](https://www.image.ucar.edu/staff/rnair/LJTN2009JAMES.pdf)).

| Day | 32 rows (5.6°) | 48 (3.75°) | 64 (2.8°) | Lag in longitude at 32, 48, 64 rows | Lowest p_s at 64 rows, and in GFS |
|---|---|---|---|---|---|
| 5 | 0.38 hPa | 0.21 | 0.14 | 4.8°, 3.0°, 2.0° | 997.3, 996.7 hPa |
| 7 | 0.83 | 0.63 | 0.46 | 7.8°, 4.5°, 3.0° | 989.7, 986.1 |
| 9 | 3.00 | 2.55 | 1.94 | 9.3°, 6.8°, 4.8° | 957.1, 941.8 |
| 10 | 4.26 | 3.59 | 2.69 | 9.0°, 7.8°, 5.3° | 939.0, 930.8 |

- **What the error is.** The wave is late and too weak. Moving ours by the lag removes about half of the squared difference on days 7 to 9 at 64 rows. Both parts shrink as the grid gets finer.
- **How fast it shrinks.** Between 48 and 64 rows the lag falls with a power of about 1.4 of the spacing and the rms with 1.0 to 1.4. That is not yet the second order of the scheme. These grids are too coarse to show it.
- **Beside CAM-FV.** At 2° it is 0.3 hPa from its references at day 7 and 1.5 at day 9, at 1° 0.11 and 0.53; the references differ among themselves by 0.12 and 0.41. (Read off figures 21 and 23 to about 15 %, and against other references.) Ours at 2.8° is a little worse than CAM-FV at 2°.
- **The gate of the parent design,** within the spread of the published references, cannot be met at these grids by any of the models of that paper: none had converged at 2°, and at 1° CAM-FV was only getting there. So it becomes: **at 180 rows (1°), no further from the references than CAM-FV at 1°.** Run on 28 December 2026 with the library (0a07477) and met: 0.106 hPa on day 7 and 0.481 on day 9, with lags of 0.4° and 0.9°. Day 7 is level with CAM-FV rather than better, since its 0.11 was read off to 15 %. From 64 to 180 rows the rms falls with a power of about 1.4 of the spacing. The rms cannot show more than that here, because the core is one run that is not shown to be converged.

### 6.2 Held and Suarez's climate

Held and Suarez (1994): the air is relaxed towards a fixed temperature and slowed near the ground, and a climate with jets and storms forms by itself. The reference is climt's spectral GFS core with 96 longitudes (3.75°) on CAM's 26 levels; ours has 20 levels. All means are over longitude and the second half of the run.

| | 32 rows (5.6°) | 64 rows (2.8°) | Spectral core (5.6°) | Spectral core (3.75°) |
|---|---|---|---|---|
| Days of the mean | 150 to 300 | 120 to 240 | 150 to 300 | 150 to 300 |
| Jets, south and north | 34.2, 35.6 m/s | 36.5, 35.9 | 33.3, 35.4 | 35.2, 36.4 |
| Their latitudes | 31°, 31° | 44°, 44° | 42°, 36° | 46°, 43° |
| Westerlies of the lowest layer | 5.5 m/s at 37° | 9.1 at 46° | 9.3 at 47° | 9.6 at 46° |
| Easterlies of the lowest layer | 7.6 m/s | 9.3 | 9.7 | 9.7 |
| Largest eddy flux of heat | 15.1 K m/s | 20.6 | 17.7 | 20.4 |
| Largest eddy flux of momentum | 40 m²/s² | 75 | 62 | 76 |
| Zonal-mean wind against the core at 3.75°, rms by mass | 6.9 m/s | 1.8 | 4.0 | |

- **What sets the jets' latitude.** The storms carry westerly momentum into the latitudes where they grow, and that holds the jet and the westerlies at the ground there. At 5.6° the storms are too weak, as in the baroclinic wave (6.1): their flux of momentum is half of the core's, and the jet stays near the edge of the tropics. At 2.8° the flux is the core's and so are the jets.
- **Grid, not scheme.** The two runs share the scheme, the levels and the forcing, and differ in the grid (and the time step that goes with it). The core changes the same way at 5.6°: weaker storms, and jets 4° to 7° nearer the equator. Ours loses more there, 12° to 15°. A likely reason, not tested, is that upwind faces damp waves a few cells long, which a spectral core does not. So 32 rows are too coarse for this climate, and the gate is at 64.
- **The stratosphere is not compared.** Over the equator the highest layer has easterlies of 9 m/s in ours and 32 in the core, but the core's highest layer is at 4 hPa and ours at 17.
- **Upwinding returned as heat:** 0.6 W/m² in the mean at 64 rows and 0.9 at 32, with an rms over the columns of 2.3 and 2.2. The scheme takes this out of the winds and gives it back to the air, so none is lost.
- **CAM-FV** is in the parent design's gate too. This repository holds no Held and Suarez run of it, so that half of the gate waits for one.

### 6.3 Reed and Jablonowski's cyclone

A weak warm vortex (Reed and Jablonowski 2011) over a uniform sea of 29 °C, in air at rest, with their simple physics (2012): rain, surface fluxes and a boundary layer. The initial state and the physics give the numbers of climt's ports (section 6, first table).

**What has been run is a test of the code, not of the storm.** At 64 rows, 2.8°, the vortex is about as wide as a cell, and it fades: 1013.6 hPa and 3.8 m/s after 2 days. Without the limiter vapour fell to −3.4×10⁻⁴ g/kg; with it the lowest is 10⁻⁸, and the storm changes by 0.1 hPa.
Vapour grows by 7×10⁻⁴ of itself, from the sea.

**The scores to aim for** come from Willson et al. (2024, [GMD 17, 2493](https://gmd.copernicus.org/articles/17/2493/2024/)), who ran this case in the DCMIP 2016 models on 30 levels. The ranges are read from their figures:

| Grid | Lowest pressure, days 4 to 10 | Strongest wind |
|---|---|---|
| 50 km | 950–970 hPa in ACME-A, CAM-SE and FV3; 970–990 in the others | 25–35 or 35–55 m/s |
| 25 km | 920–940 hPa | 50–60 m/s |

So the gate is a run at 0.5° (360 rows) for 10 days: a storm that deepens below 990 hPa and lies within the range of those models.

**Done on 30 December 2026: it passes** ([scores and figure](evidence/2026-12-27-waiting-simulations/results/cyclone-360-scores.txt)). The strongest wind is theirs: the largest mean over a ring, 1 km above the sea.

| Days 4 to 10 | This model, 26 levels | Published at 50 km, 30 levels |
|---|---|---|
| Lowest pressure, every 6 hours | 966 to 981 hPa, mean 973; below 990 from day 1.5 on | 950–970 or 970–990 |
| Strongest wind, daily | 39 to 48 m/s, mean 43 | 35–55 in the stronger five, 25–35 in the others |
| Radius of the strongest wind, mean profile | 97 km | about 100 km in all but GEM and NICAM |
| Wind 600 km out | 7 m/s | below 10 m/s |

- **Pressure of the weaker group with wind of the stronger one** is what DYNAMICO and ICON have too.
- **The lowest pressure jumps by 4.9 hPa on average from one output to the next.** This is not the grid missing the centre: a smooth round low fitted to the field jumps by 3.9. It is the storm's core, within 80 km of the centre; farther out the jumps are below 1 hPa. ACME-A, CAM-SE and FV3 also jump by 5 hPa or more.
- **Budgets:** mass to 4×10⁻¹⁵, vapour never below zero, vapour +0.75 % from the sea.
- **The lowest layer, 67 m up, flows in too steeply:** 13 to 23 m/s inward and 6 to 8 m/s around at 100 to 200 km, an angle of 62 to 71°, while the layer above, at 268 m, still goes round at 29 to 48 m/s. The published scheme gives this. Its mixing, C_d |v| z of the lowest layer, is only 2.4 to 4.4 m²/s, so the drag acts on the lowest layer almost alone. A steady linear balance with the same drag and mixing gives 49 to 72° ([`cyclone_inflow.py`](evidence/2026-12-27-waiting-simulations/cyclone_inflow.py)). At 100 km the balance is less steep than the model (49 and 57° against 71°), which is not explained. The scores above are at 1 km and do not see it.
- **Not shown:** that the storm is converged. In ACME-A and CAM-SE it deepens by about 30 hPa from 50 to 25 km. Their track is not given, so ours (north-west at 2.8 m/s, to 28.5° N, 170° E) has nothing beside it.

*Not read:* the paper of 2012 itself and the DCMIP 2012 document, which could not be opened; the physics
follows climt's port of the DCMIP code.

## 7. What this changes elsewhere

- **The parent design, phase 4.** Its gate for the baroclinic wave gets a resolution: 1° or finer (section 6.1). Its open item before this phase, merging the validation suite, is done.
- **The equation set, section 6.** The old pole term in the 3-D prototype is gone, because this model uses the operators as merged. Third-order faces for A and upwind faces for v in 3-D, which that section still wanted, are tested here.
- **`dycore/motion.py`:** two helpers get public names (section 5).
- **Nothing in climt.** One thing to look at there: `SimplePhysics` lets the mixing of the boundary layer fade over 20 000 Pa by default, where DCMIP's own Fortran has 10 000 Pa. The paper's form is used here.

## 8. What stays open

1. **The wave at 1°.** Done on 28 December 2026 (section 6.1): 5 to 6 minutes a day of the wave on the performance cores.
2. **A cyclone that can be compared.** Done on 30 December 2026 (section 6.3): about 20 hours for 10 days on the performance cores, without one gap of 13 hours.
3. **Wind over a pole at fine grids.** The filter acts on the wind, so the wind over the pole limits the step (section 4.7). The runs here could carry that. A climate at 1° would take steps about three times shorter for it, and sub-steps for the fast waves do not help, because this is the wind's own limit. The equation set names the two ways out; one of them is needed before a long climate run at 1°.
4. **The rotated versions** of the baroclinic wave cannot be run, because the planet turns about the grid's axis.
5. **Transport over a pole** is of order 1.5, not 2, as in the library's tracer transport. Entropy and water inherit that.
6. **The mass sink** of rain stays with climt's wiring. In the cyclone a layer keeps its mass when it loses vapour, as in the paper, so energy and dry air do not close there by design.

## 9. What the move into the library changed

- **Rates:** none. They equal the prototype's to 10⁻¹² (`tests/test_dycore_sphere.py`).
- **A defect of the prototype is cured.** Where vapour was below zero by rounding and nothing flowed out of the cell, the cap on the outflow was 0/0, and one step from rest gave NaN. The prototype still has it.
- **Rest over a mountain.** The false push at the start is set by the levels, not by the rows: 7×10⁻⁵ m/s² on 26 levels for 32 to 128 rows, 2×10⁻⁵ on 52 levels at 32 rows. The gate at 32 rows therefore says nothing about finer grids; more levels would lower it.
- **Names:** the column is `SphereColumn`, since the box's `Column` has no ground. `return_heat` is a keyword of `tendency`, for negative controls only.
- **The longest step also counts the exchange between layers,** as in the box with sub-steps: no more than the mass of the lighter layer may pass an interface in a step. Without this, air that turned over at 30 m/s through a layer with 1 % of the others' mass failed at the fourth step. In the wave and the cyclone at 32 rows it
  shortens the step by less than 2 %.
- **Shared code:** the simple physics calls `climt_fv.tridiagonal.solve`, not a solve of its own.
- **`run` refuses a step beyond `max_stable_dt(..., safety=1)`** of its first state, as the box and shallow water do. A climate run that is restarted from a windy state may need a shorter step than it had.
- **The jets' gate for the climate is tight:** the prototype's southern jet is 2.8° from the core's, against a bar of 3° and rows 2.8° wide.
