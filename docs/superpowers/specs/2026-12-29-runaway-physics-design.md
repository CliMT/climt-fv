# Physics for steady states near the runaway greenhouse: design

**Status: approved by Joy on 29 December 2026, with the three recommendations of section 9.** The equations were tried in throwaway code, which is in
[`evidence/2026-12-29-runaway-physics/`](evidence/2026-12-29-runaway-physics/) with its output.

**Moved on 29 December.** Radiation, convection and the columns are physics, not numerics. They live in climt-research, folder `runaway-greenhouse`, and use climt-fv as a library. climt-fv keeps the sphere and its sources. So the paths in climt-fv that this design names for them (`dycore/moist.py`, `grey.py`, `column/`) no longer hold; the equations, tests and order of the steps do. The simple column is built there (branch `study/runaway-greenhouse`). Issue 166 has the state of the work.

**Added after the review of the simple column.** Dry air raises the threshold only because the optical depth of the background is held fixed. With a fixed absorption per kg of air the threshold does not depend on the dry air once the ground is hidden. The sphere runs must choose which one they hold (issue 166).

## 1. Why, and what for

Joy wants steady states of an atmosphere approaching the runaway greenhouse (28 December). The sphere with sources (issue 155, pull request 163) closes mass, water and energy at any share of vapour. Three things are missing: radiation, a wet ground with a heat budget, and convection for vapour-rich air. This design adds them, first in a single column.

**The picture.** The ground warms until the planet emits what it absorbs, C dT/dt = S − OLR(T). In a saturated column OLR(T) rises, peaks and falls to a limit set by the vapour alone. Below the peak there is a cool steady state; above it there is none. Close to the peak the slope of OLR goes to 0, so the climate becomes very sensitive and very slow at the same time.

**The question for the sphere.** Dry regions emit more than saturated ones. How far beyond the column's peak do they let steady states exist? The column gives the reference, and says at which heights the humidity matters.

- **Goal 1:** the threshold of a column and its sensitivity to humidity, dry air and opacity, in seconds.
- **Goal 2:** the same radiation, ground and convection in the column and on the sphere, with budgets that close from thin vapour to pure steam.
- **Goal 3:** the published cases of Ding & Pierrehumbert (2016, column) and then Pierrehumbert & Ding (2016, sphere).
- **Not here:** realistic thresholds, clouds that act on radiation, sunlight absorbed by vapour, ice, and a convection scheme with plumes (CliMT/climt#280).

**Is grey gas enough?** For testing convection, ground and budgets, yes, and the two papers use it. Its thresholds in W/m² and K are not realistic: it has no window and no pressure broadening. So radiation is a function handed to the model. climt's CORK can take its place later, without climt-fv importing climt.

## 2. Two columns, not one

| | A. Prescribed structure | B. Full column |
|---|---|---|
| Temperature | saturated pseudoadiabat below, no colder than the skin of a grey gas above | computed: radiation, convection, ground |
| Answers | OLR(T), threshold, sensitivities | the steady state, its rain, how it gets there |
| Differentiable | yes, tested | not promised, see section 6 |
| Cost | seconds | seconds to minutes |

**Recommended: build A first, then B.** A needs no convection scheme, because it assumes what convection achieves. B tests the physics that the sphere will use, against A.

Alternatives set aside: only B, differentiated by Newton's method (worked in thick air only, section 6); going straight to the sphere (weeks of model time per question, and nothing to compare with).

## 3. Equations

Enthalpies and the latent heat are those of `climt_fv.dycore.thermo`, L(T) = L_ref + (c_vap − c_cond)(T − T_ref). p is pressure, q the vapour's share of the mass, x its mole fraction, e_s(T) the saturation pressure.

**Radiation.** Optical depth from the top, for vapour and a well-mixed background:

    τ(p) = ∫ κ q dp/g + τ_b p/p_s
    OLR = σ T_s⁴ exp(−τ_s) + ∫ σ T⁴ exp(−τ) dτ

The ground absorbs all sunlight. Above the cold trap the vapour keeps the share it has there, as in the paper. Within a layer σT⁴ varies linearly with τ, from the layer's edge to its middle and on to its other edge. Without the middle, temperatures aloft alternate from layer to layer (seen in the first trial).

**Condensation.** The unknown is the share d of a layer's mass that condenses, at constant pressure and enthalpy:

    x((q − d)/(1 − d)) p = e_s(T(d)),   (1 − d) h(T(d), q(d)) + d h_cond(T(d)) = h(T, q)

Solving for d, and not for the change in q, keeps this regular in pure steam, where q stays 1 and only T changes. Six Newton steps meet it to 1e-14. Its mass goes to `raining_out`, as pull request 163 asks for vapour-rich air.

**Convection: the adjustment of Ding & Pierrehumbert (2016).** Where the temperature of two neighbouring layers falls faster than the pseudoadiabat, both go to the saturated pseudoadiabat with their joint enthalpy and water kept, from the bottom up and several times over. Each layer keeps its total mass, so **vapour that goes up changes places with dry air that comes down**. The condensate then falls and takes its enthalpy and potential energy along. Too little water for saturation: the same change of temperature, vapour shared out in proportion to saturation, no rain. The new state minus the old, over the step, gives the sources:

    S_q = change of the layer's vapour / Δt
    S   = −(condensate that left the layer) / Δt
    S_E = change of its energy / Δt

The dry air of a layer changes by S − S_q, and these changes add up to 0 over the column. Summed over the column, S is minus the rain, and S_E is minus the energy that the rain brings to the ground.

Two properties to keep in mind. The scheme starts on temperature and not on density, so it overturns light air above heavy air too; the authors name this as a gap. And it acts in one step, with switches, so it is not smooth.

**Ground.** A slab with heat capacity C and water:

    C dT_s/dt = S_abs + F_down − σT_s⁴ − SH − E h_vap(T_s) + energy of the rain + (E − P) h_cond(T_s)
    E = v (e_s(T_s) − e) / (R_vap T)

This is the box's formula for evaporation, with v = C_D times the wind. It also works in pure steam, where a formula in q gives 0 because the ground and the air both have q = 1.

**One gradient for the threshold.** At the peak ∂OLR/∂T_s = 0, so for any parameter a

    d(threshold)/da = ∂OLR/∂a at the peak

One reverse pass gives this for every parameter at once, and for the humidity of every level.

## 4. What column A gives (tested)

With κ = 0.1 m²/kg and τ_b = 1.2, as in Ding & Pierrehumbert:

| | Published | Here |
|---|---|---|
| Peak, 10⁴ kg/m² of dry air | 258 W/m² at 320 K | 256 to 258 at 318 to 321 K |
| Limit at high T | 210 W/m² | 207, reached from above; 211.5 at 420 K |
| 62.1 kg/m² of dry air | steady at 279.9 K under 208.5 W/m² | emits 209.5 at 280 K, close to its peak |

What the gradient adds (480 levels):

| Dry air, kg/m² | Threshold, W/m² | Humidity 10 % lower everywhere | Half of that comes from above | Twice the dry air |
|---|---|---|---|---|
| 10⁴ | 256.5 at 318 K | +3.6 | 101 hPa | +8.5 |
| 3000 | 241.5 at 299 K | +3.3 | 34 hPa | +8.5 |
| 1000 | 228.6 at 287 K | +3.1 | 11 hPa | +7.6 |
| 62.1 | 209.4 at 281 K | +3.5 | below 1 hPa | +3.2 |

The table's own thresholds confirm the last column: from 3000 to 10⁴ kg/m² they rise by 8.6 per doubling. At 60 % humidity the peak is near 276 W/m² (240 levels, sharp tropopause). So the humidity that counts sits near the emission level, and that level moves up as dry air is removed. This is where dry regions on the sphere should matter most. It is a prediction from a column, not yet a result for the sphere.

**A trap.** With a sharp tropopause the gradient agreed with tiny differences to nine digits and was still useless: 41 W/m² per doubling of dry air, where a change of 1 % gives 12. The tropopause jumped from level to level. Rounding the kink over 4 K cured it: 17.9 per unit of ln(dry air), against 18.2 and 18.4 from changes of 1 and 10 %. **Gradients must be tested with changes of 1 and 10 %, not only with tiny ones.**

**Dry, thin columns end early.** (Corrected on 29 December. An earlier version said that 62.1 kg/m² of dry air at 60 % humidity gives a limit of 236 W/m² and no peak. That was a solver that had not converged: it held up to 52 times the dry air asked for.) The temperature follows the saturated pseudoadiabat, so p is at least e_s, and at humidity h at least 1 − h of the molecules are dry air. Above some ground temperature a column with little dry air therefore does not exist in this description:

| Dry air, kg/m² | Humidity | Exists up to | Highest emission, W/m² |
|---|---|---|---|
| 62.1 | 0.9 | 302 K | 213.2 at 282 K, a peak |
| 62.1 | 0.8 | 291 K | 217.5 at 284 K, a peak |
| 62.1 | 0.6 | 282 K | 228.3 at 282 K, the end: no threshold found |
| 1000 | 0.6 | 332 K | 246.0 at 293 K, a peak |
| 10⁴ | 0.6 | 392 K | 275.8 at 319 K, a peak |

This is a limit of the description and not of nature: steam below saturation can have p below e_s, but then it does not lie on a saturated pseudoadiabat. So column A cannot say what dry regions do in thin, vapour-rich air. That is for the full column and the sphere.

## 5. What column B is

Layers with fixed shares of the mass, as on the sphere, and the same exchange between them; no wind. Shares are fine near the ground and logarithmic aloft, to 0.01 hPa: the emission level is at g/κ, 1 hPa here and 10 hPa with the κ of the paper on the sphere.

Tested, with a stand-in for the convection: energy closes to 5e-12 W/m² and dry air to rounding, in made-up states from 1 % to 99.99 % vapour. In thick air under 238 W/m² it settles in about 90 implicit steps; the emission then equals the sunlight to four decimals, and the rain is 5.8e-5 kg/m²/s, as published (5.82e-5). The ground is at 299.5 K, or 302.9 K with half the evaporation speed; published is 306.3 K. Their exchange at the ground is not fully stated, so a gap of a few K cannot be blamed on one cause.

## 6. What did not work

These were attempts at a smooth convection scheme that Newton's method could differentiate.

| Form | Result |
|---|---|
| Neighbouring layers mix when the lower air, lifted, is lighter | too cold: 286 K for a published 306 K, and 267.5 K for 279.9 K. Air below saturation never starts deep convection |
| Relaxation to a lifted parcel, the balance spread over all layers | one version settled at 302.9 K with the air 2 K colder than the parcel; a simpler one dried the top of the clouds and did not settle |
| Relaxation to a parcel from the lowest layer, balance taken near the ground | **works in thick air**; in thin air it does not settle, and air reaches 1.4 times saturation |
| The last one plus mixing of neighbours | alternates from layer to layer, does not settle |
| Swaps between any two layers | lowest air hotter than the ground, does not settle |

**Why thin air is hard.** Rising vapour carries the dry air up. If convection does not bring it back, dry air, which is the heavier gas, collects aloft, and overturning must then start at the base of that cap and not at the ground. This is the constraint on dry air in CliMT/climt#280, seen from the failing side. The published adjustment avoids both problems: it brings dry air down for the vapour that goes up, and it does not ask which air is lighter. It was not tried here; the paper's own thin case is its first test below.

So steady states of B come from stepping in time, and its sensitivities from runs with changed parameters. Whether the adjustment can be differentiated at its steady state is open.

## 7. Where the code goes

| Module | Holds | Used by |
|---|---|---|
| `climt_fv/dycore/moist.py` | saturation pressure (moved from `benard.physics`), the share that condenses, the pseudoadiabat, the adjustment | column, sphere, Bénard box |
| `climt_fv/grey.py` (models) | up and down fluxes | column, sphere, the steam box of issue 156 |
| `climt_fv/slab.py` (models) | the wet slab and its evaporation (shared with the box) | column, sphere, Bénard box |
| `climt_fv/column/` (app) | `threshold`, `olr` (A); `step`, `run` (B); `cases` with the published numbers | |
| `climt_fv/dycore/sphere_sources.py` | one more maker: vapour and dry air that convection exchanges between layers | sphere |

**Corrected while planning (29 December).** The moist functions sit in `dycore`, because they need its thermodynamics and a models module may not import an app. Column A is grey only, since its stratosphere follows from grey gas; the radiation is a function handed in from column B on. The share that condenses is built with the adjustment, its first user.

NumPy and JAX, constants from `Planet`, new names in `HISTORY.rst`. The radiation is any function (T, q, p at the edges, T_s) → (up, down), so that CORK fits. The plume scheme of CliMT/climt#280 can later replace the adjustment in the same way.

## 8. Order of work, each with a test that can fail

1. **Thermodynamics.** Condensation from 1e-6 to pure vapour; the pseudoadiabat against entropy; the box unchanged with `==`.
2. **Radiation.** Isothermal air; the limit of pure steam; second order in the layers.
3. **Column A.** Peak 258 ± 3 W/m² at 320 ± 3 K. Gradients against changes of 1 and 10 %, within 10 %.
4. **Adjustment.** Budgets on single pairs, then the published thin case: 208.5 W/m² and 62.1 kg/m² give 279.9 K, 9.75 hPa and 6.12e-5 kg/m²/s. The surface temperature depends on their exchange at the ground, so the bar is ±3 K. **Stop here and decide** if it is missed.
5. **Column B.** Budgets to rounding; steady below the threshold of A and running away above it.
6. **Sphere.** Without winds and with uniform sunlight every column equals B. Then a coarse grid at 300 W/m² with 10⁴, 300, 50 and 0 kg/m² of dry air. Published: 294.4, 287.4, 292.7 and 287.8 K.

Steps 1 to 3 do not touch the sphere. Pull request 163, which step 6 needs, is in `main` (ed4a59a). Its long runs go through the simulation queue after a timing and Joy's word.

**A shallow slab at first.** The steady state of a column does not depend on C, but the time to reach it is C/(dOLR/dT). At the 1 to 1.5 W/m²/K found at 300 K, 50 m of water need 4 to 7 years and 1 m about 30 to 50 days; close to the threshold the time grows without bound. On the sphere weather makes the answer depend on C a little, so the final runs should test two depths.

## 9. Decided (Joy, 29 December: as recommended)

1. **A, then B?** Recommended.
2. **The published adjustment as the first convection scheme?** Recommended: it is the only form with published numbers in thin air. The plume scheme stays with CliMT/climt#280.
3. **Physics in climt-fv?** Recommended: the box has its simple physics here too, and the column needs a changing mass, which climt's column does not have. The other way is components on climt's `post-v1` branch.

**Not known:** the background opacity of the sphere paper is not in its main text. With τ_b = 1.2, as in the column paper, a saturated column at 300 W/m² is near 290 to 303 K, a few K above the published values. Its supplement has to be read before step 6.

## Sources

- Ding, F. & Pierrehumbert, R. T. (2016), *Convection in condensible-rich atmospheres*, ApJ 822, 24.
- Pierrehumbert, R. T. & Ding, F. (2016), *Dynamics of atmospheres with a non-dilute condensible component*, Proc. R. Soc. A 472, 20160107.
