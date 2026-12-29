# Acoustic sub-steps: a prototype for the non-hydrostatic box

*2026-12-25. **The scheme is now in the package:** `DycoreConfig(..., n_acoustic=4)`, with the sub-step in `climt_fv.dycore.acoustic`. [The page on the box](dycore_box.md#how-long-a-step-may-be) says when to use it, how long a step may be and what it costs.
This page explains the scheme and keeps the measurements of the prototype from which it was built (`docs/superpowers/specs/evidence/2026-12-25-acoustic-substeps/`). **Its numbers are the prototype's, except where the text says "in the package".***

**The problem.** The explicit step moves sound with everything else, so sound may not cross a layer in one step. The lowest of the 28 layers of `climt.get_grid` is 46 m deep, which limits the step to 0.09 s, however wide the cells.

**The answer.** Sound is stepped apart from the rest: implicitly in the vertical, and with short forward–backward sub-steps along. With 4 sub-steps the whole step can then be 6 s per km of cell width in a slice. *Measured* on climt's layers:
6 s with cells of 1 km (64 times the explicit step) and 60 s with cells of 10 km (680 times). **In three dimensions the limit is lower,** about 4.5 s per km with the package's margin of 0.8, and more sub-steps do not raise it (section 3). Two choices were open in the design:

- **Off-centring:** 0.1 in the vertical solve is needed: without it sound grows in wind. In cells of 1 km and wider it is also enough, except on one extremely uneven grid. On climt's layers with cells of 250 m sound still grows a little,
  0.02 e-foldings per hour at rest; the damping stops that too.
- **Damping of the divergence:** 0.05, needed in wind with shear (section 3, "Sound in wind with shear"). The prototype had no shear and did without. In the usual form, pressure extrapolated in time, it makes gravity waves grow unless off-centring offsets it.

## 1. The step

The Runge–Kutta stages are those of `climt_fv.integrate.ws_rk3` with sub-steps. Each stage starts again from the state y at the start of the step and integrates

    dy/dt = F(y*) + L (y − y*)

y* is the stage's state, F the package's whole tendency there, and L the part of F that carries sound, linearised about y*. Whatever L leaves out is not lost: it stays in F(y*), one value per stage.

L holds, for the departures from y* (written with ″):

1. *Wind:* the pressure force of p″, z″ and m″, in the package's flux form, so that over flat ground it sums to zero.
   p″ is the linearised equation of state, with ∂p/∂(depth) = −(c_p/c_v) p/depth.
2. *Mass, entropy, water:* the fluxes (face mass)* · (u − u*), with the face values that F used, and the exchange between layers that these fluxes need.
3. *Heat:* what those fluxes and that exchange return to the entropy. One part is still held over the stage: the work of the lift when the exchange moves the heights. It is 0 in a balanced column.
4. *Heights:* w − w*, and what the fluxes do to z.
5. *w:* −[Δp″ + (g₀ − lift*) m″]/m, Δp″ being p″ above the interface minus p″ below.

The advection of the wind and of w is not in this list: it is held over the stage. So the mass that the fluxes of item 2 move does not take its momentum along, and over flat ground the momentum of the box changes a little over a step, although no net force acts. This is a property of the scheme;
[the page on the box](dycore_box.md#what-is-not-conserved) says how large the change is.

One sub-step takes the wind forward by half its push with the old pressure, then 2 to 4 with that wind, then w and z together, and then the wind by the other half with the new pressure. The prototype pushed the wind once, at the start, with the old pressure; every
number of the prototype below is for that order. The next paragraph but one says why the package changed it. With the share s = (1 + off-centring)/2 for the new values, w solves one symmetric tridiagonal system per column:

    m_k w_k + (s Δτ)² [ P_(k−1) (w_k − w_(k−1)) + P_k (w_k − w_(k+1)) ] = known,     P = (c_p/c_v) p/depth > 0

Its diagonal always dominates, so it can be solved for any step and any layers.

**The heat must be in the sub-steps.** In air at rest no term is slow, so a step must equal its sub-steps. In the first version it did not: sound grew by 2 to 4 e-foldings per hour (10 equal layers, cells of 1 km, step 6 s). The heat of the exchange between
layers is linear in the wind even at rest, and it had been left in F(y*). With item 3 the step and its sub-steps agree, and the growth is gone. (In the package, with half of the wind's push after, sound does not grow without the heat either, but a step at rest then differs from its sub-steps by 3×10⁻², against 2×10⁻⁹ with it.) `check.py` tests this, and so does this block (the prototype needs JAX):

```python
import sys

import jax
import numpy as np

sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-25-acoustic-substeps")
import amplify

waves = amplify.Modes(np.linspace(1000., 1e5, 11), 1e3)      # 10 equal layers, cells of 1 km, at rest
wave = 2 * np.pi / 6                                         # 6 cells long
whole = waves.amplification(wave, 6., 4, offcentre=.1, damping=0.)
sub_step = waves.sub(wave, 1.5, .1, 0.)[0][:5 * waves.nz]
four = np.linalg.matrix_power(sub_step, 4)
assert np.abs(whole - four).max() < 1e-5 * np.abs(four).max()
assert amplify.largest(whole, 6., 6)[0] < 1e-5               # e-foldings per hour
```

**Why half before and half after.** Let E be the energy of the fast motion and C the rate at which the pressure works on the horizontal winds. A sub-step of length Δτ that pushes the winds once, with the old pressure, does not keep E but

    E + (Δτ/2) C

(for the linear terms, up to second order in Δτ). In dry flow that does no harm: C goes up and down with the waves, so E does too, and no trend is left. Condensation between two steps keeps E but warms the air, so C jumps and the sum with it. The sub-steps
then keep the new sum. As C decays, its share (Δτ/2)·(jump of C) stays behind in E: a cloud that forms gains energy that nothing brings, in proportion to Δτ. *Measured* for a cloudy bubble at 200 m, this expression predicts +1.058 W/m² and the run gave +1.062 (at 400 m +0.426 and +0.389).

Half the push before and half after makes the sub-step symmetric: without off-centring the same sub-step with −Δτ undoes it (`tests/test_dycore_acoustic.py`). The term of first order in Δτ is then gone, and with it the gain. *Measured* with `compare.py` in `docs/superpowers/specs/evidence/2026-12-26-symmetric-substep/`, old order against new:

| | winds pushed once | half before, half after |
|---|---|---|
| cloudy bubble, 400 m, 6 min | +0.39 W/m² | −0.07 W/m² |
| cloudy bubble, 200 m, 8 min | +1.06 W/m² | −0.02 W/m² |
| bubble with prescribed rain, 250 m, 10 min, without off-centring | −0.14 W/m² | +0.01 W/m² |
| the same with off-centring 0.1 | −0.23 W/m² | −0.07 W/m² |
| change of the mean wind over flat ground, at the longest step ([table](dycore_box.md#what-is-not-conserved)) | 5×10⁻⁶ to 10⁻² m/s | 8 to 75 times smaller |
| error of one step against explicit steps, when the step is halved, without off-centring | a quarter | an eighth |

What is left of the energy error is mostly off-centring (section 5). With it, z and w keep the old order of accuracy.

*What it costs.* The second push needs the pressure once more. *Measured* as processor time of a whole step, old and new taking turns on a busy laptop: 0 to 3 % more in a slice and 12 % on hexagons under JAX, 8 to 10 % in NumPy; a quarter of the pairs on hexagons cost 25 % or more.

*What it does not improve.* The errors of the waves of section 4 rise by up to 8 % (T′) and 3 % (w): with 40 layers and steps of 0.75 s from 0.0071, 0.0137 and 0.0371 to 0.0077, 0.0137 and 0.0383, where the explicit step has 0.0072, 0.0134 and 0.0380. Probably the old error in time had cancelled a part of the error in space, since the old sub-steps scored better than the
explicit step, to which both should tend; not tested. In the dry density current at 400 m without off-centring the energy changes by +13 J/m² in 900 s, where it was −1.4.

## 2. Does anything grow?

*Measured:* the largest amplification of any Fourier mode by one step, as e-foldings per hour, for small disturbances to a uniform wind over flat ground. 12 cells, dry, 288 K. "0" is below 10⁻⁵.

**At rest,** sub-steps of 0.5 and 0.85 of sound's limit along; the larger of the two is shown:

| layers | cells | (0, 0) | (0.1, 0) | (0, 0.1) | (0.1, 0.1) |
|---|---|---|---|---|---|
| 28 of `climt.get_grid` | 250 m | 0.25 | 0.024 | 0.063 | 0.001 |
| | 1 km | 8×10⁻⁵ | 0 | 0.25 | 0.001 |
| | 10 km | 0 | 0 | 1.5 | 3×10⁻⁵ |
| 10 of equal mass, lid at 10 hPa | 1 km | 3×10⁻⁵ | 0 | 0.31 | 0.001 |
| | 10 km | 0 | 0 | 1.6 | 0 |
| the same, top layer split into 4 | 250 m | 4.1 | 0 | 0.13 | 4×10⁻⁴ |
| | 1 km | 5×10⁻⁵ | 0 | 0.50 | 0.002 |
| the same, lowest layer split into 4 | 1 km | 4×10⁻⁵ | 0 | 0.31 | 0.002 |
| 14 extremely uneven (`vertical_slice.md`, section 3) | 250 m | 0.31 | 0.30 | 0.31 | 0.31 |
| | 1 km | 2.4 | 0.19 | 0.32 | 0.002 |

The columns are (off-centring, damping). At 100 km only damping without off-centring grows, by about 0.01 at most.

**In wind,** steps of 6 s per km, 4 sub-steps, `upwind3`; largest of 0, 20 and 60 m/s:

| layers | cells | (0, 0) | (0.1, 0) | (0.3, 0) | (0.1, 0.1) |
|---|---|---|---|---|---|
| 28 of `climt.get_grid` | 1 km | 25 | 2×10⁻⁵ | 2×10⁻⁵ | 1×10⁻⁵ |
| | 100 km | 0.18 | 0 | 0 | 0 |
| 10 of equal mass | 1 km | 3×10⁻⁵ | 0 | 0 | 0 |
| | 100 km | 0.16 | 0 | 0 | 0 |

- *Off-centring.* A centred vertical solve damps nothing, so sound that the stages of the advection amplify keeps growing. 0.1 is WRF's default too.
- *Damping.* It extrapolates the pressure that drives the wind but not the heights, and the one without the other is no longer the gradient that balances a gravity wave. That is a conjecture; the growth is measured.
- *Centred advection.* With `centred2` in wind (10 equal layers, 1 km), gravity waves grow by 0.02 per hour at 20 m/s and 0.1 at 60 m/s with off-centring 0.1, and by 0.6 with 0.3. More off-centring is worse there. `upwind3`, the default, damps them.
- *The extremely uneven grid* still fails, by 0.3 per hour at 250 m whatever the choice. The sub-steps do not cure it.

**In the package** the same scan of whole steps gave the prototype's growth to three digits while the package pushed the winds once, at 0, 20 and 60 m/s (`tests/test_dycore_acoustic_stability.py`): at most 1.6×10⁻⁵ per hour on climt's layers, and 0.9×10⁻⁵ with half before and half after, and nothing above round-off on 10 equal layers or with the top or the lowest of them split into 4.
On the extremely uneven grid, at rest and with cells of 1 km, a whole step of 6 s grows by 0.10 per hour without damping, and not with the package's 0.05; with cells of 250 m it grows by 0.30 with either. The 0.19 of the first table is for sub-steps alone, at other lengths.

## 3. The longest step

Everything above is a slice with steps of 6 s per km, that is c Δt/Δx = 2.0. How much longer may the step be? `sound_limit.py` keeps only sound and `upwind3` advection in one layer, with no vertical. *Measured* there, the largest
c Δt/Δx at which no wave grows, for winds of 5, 20 and 60 m/s:

| | sub-steps | no damping | damping 0.1 |
|---|---|---|---|
| wind and waves along x | 4 | 2.8, 2.8, 2.8 | 3.6, 3.4, 3.2 |
| | 8 | 3.0, 3.0, 3.0 | 7.2, 7.0, 4.0 |
| squares, wind along both | 4 | 2.0, 2.0, 2.0 | 2.4, 2.4, 2.0 |
| | 8 | 2.0, 2.0, 2.0 | 5.0, 5.0, 2.4 |

- *In still air* sound allows c Δt/Δx up to the number of sub-steps. Any wind ends that near 3.
- *Why 3:* the shortest wave of sound has the frequency 2c/Δx, or 2√2 c/Δx on squares. It goes round once per step at c Δt/Δx = π, or π/√2 = 2.2. The advection is held over a stage, so there it can push the wave in step with itself. That the limit is this resonance is
  a conjecture; that it does not move with the number of sub-steps fits it.
- *So more than 4 sub-steps gain little,* and the step must obey c Δt √(Σ 1/Δx²) < 2.8, the sum over the directions.
- *Damping raises the limit,* most with many sub-steps and weak wind. At 60 m/s with 4 sub-steps it gains nothing on squares.

The vertical is missing here, and the prototype ran no more than slices.

**In the package** the limit has been tried in the full model and in three dimensions (`tests/test_dycore_acoustic_jax.py`). The air has 10 layers of equal mass at 288 K under a lid at 10 hPa, cells of 1 km, a wind of 20 m/s along x and, outside the slice, along y (on hexagons along two of the three directions), and noise of 10⁻⁶ m/s in it. The limit is
(c + wind) Δt √(Σ 1/Δx²) = 2.8. *Measured,* the noise at the end over that at the start, with the winds pushed once → half before and half after:

| step | steps | slice | squares | hexagons |
|---|---|---|---|---|
| the limit | 400 | 0.38 → 0.37 | 0.32 → 0.32 | 0.35 → 0.36 |
| the limit | 2400 | 0.30 → 0.31 | 0.12 → 0.12 | 0.18 → 0.19 |
| 1.1 × the limit | 1000 | 9.7 → 0.59 | 28 → 0.35 | 0.38 → 0.37 |
| 1.2 × the limit | 1000 | blows up → 2.0×10³ | blows up → 8.3×10⁴ | blows up → 130 |
| 1.5 × the limit | 50 | 430 → 1.0 | 3.1×10⁴ → 1.9 | 2.0×10³ → 1.4 |
| 1.5 × the limit | 200 | blows up → 23 | blows up → 1.3×10³ | blows up → 34 |

So the bound from one layer holds in the full model, now with a tenth to spare but not a fifth. Beyond it noise grows much more slowly than before, but it grows, and at 1.75 times the limit a run blows up within 50 steps, so the limit stays. The rows with 400 steps and with 200 are tests; the others were run once. `max_stable_dt` takes 0.8 of the limit and adds a term for the exchange of mass between layers, which is 0 here.

*Other winds and numbers of sub-steps*, each run once, with the winds pushed once. In the slice with the same 10 layers, no Fourier mode grows at the limit by more than 2×10⁻¹⁰ per step, with winds of 0, 20, 60 and 100 m/s and 2, 4, 8 and 12 sub-steps. In three dimensions, at 20 m/s and with 2 and 8 sub-steps, the noise falls
in 400 steps at the limit to 0.29 to 0.41 of what it was, on squares and on hexagons.

### Sound in wind with shear

Without damping, sound grows in wind with shear at the package's default step, 0.8 of the limit. *Measured* with the same 10 layers, cells of 1 km, `upwind3`, 4 sub-steps, and a wind that changes evenly from 60 m/s in the top layer to −20 m/s in the lowest. The air itself is stable: the lowest Richardson number is 3.6. The growth of the fastest wave,
in e-foldings per hour:

| | step, share of the limit | no damping | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|---|---|
| slice | 0.7 | 11 | 0.4 | 0 | 0 | 0 | 0.02 |
| | 0.8 | 15 | 6.9 | 0 | 0 | 0 | 0.02 |
| | 1 | 15 | 6.1 | 0 | 0 | 0 | 0.03 |
| cells of 500 m | 0.8 | 27 | 12 | 0 | 0 | 0 | – |
| twice the shear | 0.8 | 30 | 21 | 13 | 0 | 0 | – |
| squares | 0.8 | 20 | – | – | 0 | 0 | – |
| hexagons | 0.8 | 17 | – | – | 0 | 0 | – |

- *Which waves:* those of sound that turn through half a circle per step. In the growing cases above the eigenvalue sits at 0.97 to 1.00 π. A conjecture for the reason: sound going east and sound going west then both just change sign, the terms held over the stage cannot tell them apart, and the shear lets one feed the other.
- *When, without damping:* in the slice of the table nothing grows at 0.6 of the limit, and 4.5 per hour at 0.65. The shortest wave reaches half a turn at c Δt √(Σ 1/Δx²) = π/2, which is 0.56 (1 + wind/c) of the limit, and below that no wave can. At the default step the fastest grows by 27, 15 and 1.2 per hour with cells of 0.5, 1 and 2 km and not with
  cells of 4 and 10 km. With the lowest wind at 0 it is 0 for 20 m/s of shear over the depth, 6 for 40 and 7 for 60. Noise in a small box, which holds few waves, can miss it.
- *What does not help instead of damping:* off-centring of 0.3 (12 per hour), 8 sub-steps (14), `upwind5` (12), `centred2` (25), 20 layers (15).
- *The damping* is a field of the configuration, `sound_damping`: the second push of a sub-step takes the new pressure p and adds 2 × `sound_damping` × (p − the pressure before the sub-step). The change of pressure in a sub-step is minus the convergence of the air times its stiffness, so this pushes against convergence, that is against sound, and hardly against slow motion.
- *Why 0.05:* 0.02 is too little for twice the shear, and with 0.2 long waves begin to grow. With 0.05 no wave grew with cells of 0.5 to 100 km, 2 to 8 sub-steps, `upwind3` or `upwind5`. With `centred2` the fastest grows by 0.04 per hour, and without off-centring by 0.06.
- *What else it cures:* sound at rest on climt's layers with cells of 250 m, from 0.02 per hour to 3×10⁻⁵.
- *What it does not change:* the difference between two runs with other noise grows slowly in a wind of 20 m/s over a hill of 1000 m, 9 times in 3.9 hours with the damping and without. With the explicit step it does so at much the same rate, so it belongs to the flow. In still air over the hill the noise rose to 7 times its start and fell again without damping, and stays near its start with it.
- *The longest step:* in the uniform wind of the table above, noise shrinks over 400 steps at 1.4 times the limit, in the slice, on squares and on hexagons, where without damping it grows from 1.2 times on. At 1.5 times the limit a run now blows up within 50 steps, where it grew slowly. `max_stable_dt` stays the same for 4 or more sub-steps.
- *The longest sub-step* gets shorter. For sound of frequency ω at rest a sub-step Δτ is stable while (ω Δτ)² (1 + 2 `sound_damping`) < 4: *derived* for one wave without off-centring. A sub-step takes its two numbers, wind and pressure, by a matrix with determinant 1 − d s² and trace 2 − (1 + d) s², with s = ω Δτ and d = `sound_damping`, and the wave that changes sign each time sets the bound. With 2 sub-steps this sets the limit, 5 % shorter with 0.05, and `max_stable_dt` counts it. Without that, sound at rest between plates grew by one e-folding per step at the limit itself, though not at the default 0.8 of it.
- *What it costs the waves* of section 4: nothing that shows with 10 layers, up to 5 % with 20, and with 40 layers and steps of 0.75 s the errors of T′, u and w rise from 0.0077, 0.0137 and 0.0383 to 0.0081, 0.0148 and 0.0400. This is an error in time: with steps of 0.375 s they are 0.0073, 0.0137 and 0.0372, and the explicit step has 0.0072, 0.0134 and 0.0380.
- *In a run,* noise of 10⁻⁶ m/s in the slice grew 7×10⁴ times in an hour without damping and fell to 0.28 of itself with it (`tests/test_dycore_acoustic_jax.py`).

*What it costs.* The damping takes energy out of the motion, and like that of the off-centring it does not come back as heat:

| | time | no damping | 0.05 |
|---|---|---|---|
| Bénard box with rain, strongly forced, 50 s after its start | 40 s | −2.5 W/m² | −7.0 W/m² |
| | 400 s | −0.04 | −0.10 |
| dry box, the same | 40 s | −5.3 | −12.3 |
| a calmer box with rain after 900 s, w up to 27 m/s | 40 s | −0.07 | −0.14 |
| | 400 s | −0.00 | −0.00 |

So it matters while a start still rings with sound. In a cloud that forms from rest it takes 0.17 and 0.15 W/m² out, with cells of 400 and 200 m (section 5 has the numbers without it). Each split step now differs from the explicit one by the second order of the step in the winds too, where without damping it is the third. A dry layer beside a limited moist one can fall to −4×10⁻⁷ kg/kg, where it stayed at round-off.
The scans, the runs and their scripts are in `docs/superpowers/specs/evidence/2026-12-27-sound-in-shear/`.

**Uniform wind and other settings.** *Measured* without damping, from noise in 800 steps on squares: at the limit nothing grows in winds of 0, 60 and 100 m/s along x or 60 m/s along both, with vapour of 0.02 at the ground, or at 20 m/s with `upwind1`, `upwind5`, `weno5z` or a limiter. `centred2`, `centred4` and `centred6` damp nothing and stay level.
Over a hill of up to 1000 m the noise goes up and down with the flow, by a factor of 7 at most, without a trend.
Scripts for this and for the scans without damping: `step_limit.py`, `shear.py` and `resonance.py` in `docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/`.

## 4. The box's benchmarks

Off-centring 0.1, no damping, 4 sub-steps unless stated. **The rows with 6 and 8 sub-steps lie beyond the limit of section 3** (c Δt/Δx = 3.5 to 4.2). There the shortest waves should grow by 0.01 to 0.1 e-foldings per step; runs of 100 to 225 steps from smooth states were too short to
show it. Do not take them as steps to use. "Energy lost" is not accounted for by the sources, as a rate per area.

| case | step | against the explicit step | score, explicit → split | energy lost, W/m², explicit → split |
|---|---|---|---|---|
| waves, 10 layers | 6 s | 4.1 × | errors of T′, u, w: 0.091, 0.129, 0.275 → 0.084, 0.123, 0.258 | 10⁻⁸ → 2×10⁻⁷ |
| the same, 8 sub-steps | 12 s | 8.2 × | → 0.084, 0.124, 0.265 | → 2×10⁻⁷ |
| waves, 20 layers | 3 s | 4.1 × | 0.027, 0.048, 0.137 → 0.024, 0.047, 0.123 | 2×10⁻⁹ → 1×10⁻⁷ |
| rest over a hill of 1000 m | 6 s | 4.6 × | largest wind after 1 and 3 h: 0.49, 0.54 → 0.50, 0.53 m/s | 2×10⁻⁶ → 1×10⁻⁴ |
| density current, 400 m | 2.4 s | 4.4 × | front 15 406 → 15 420 m | 0.013 → 0.35 |
| the same, 6 sub-steps | 4 s | 7.3 × | → 15 412 m | → 0.39 |
| density current, 200 m | 1.2 s | 4.4 × | front 15 474 → 15 475 m | 0.003 → 0.20 |
| warm bubble, 250 m | 1.5 s | 4.2 × | largest w 8.738 → 8.743 m/s | 0.003 → 0.05 |
| the same, 8 sub-steps | 3 s | 8.5 × | → 8.743 m/s | → 0.05 |
| bubble with rain | 1.5 s | 4.2 × | largest w 21.82 → 21.81 m/s | 0.003 → 0.23 |

Mass changes by round-off where there is no rain. A split step with 4 sub-steps costs 1.3 to 1.6 times an explicit one in the larger cases (hill, density current at 200 m).

**In the package** the rows with 4 sub-steps came out the same, to one unit of the last digit shown, while it pushed the winds once. With half before and half after, [the page on the box](dycore_box.md#scores) has the scores (`tests/test_dycore_acoustic_gates.py`); the largest changes are a T′ error of 0.088 for 0.084 in the waves with 10 layers and a front 12 m further back at 400 m. The cost is less certain. For the density current at 200 m a split step cost 2.9 explicit ones (23 against 7.7 ms, the fastest of three runs of each with nothing else of ours running), and 1.5, 1.9 and 2.3 in three
earlier pairs of runs. The whole run was 1.5 times faster in the first case and 1.9 to 2.8 times in the others. The ratio varies this much with the machine's load, so these times do not show whether a split step costs more in the package than in the prototype. The gain is large only where layers are much thinner than the cells are wide.

**In the package, waves with 40 layers** and cells of 250 m, which the prototype's table lacks, show the price of a long step. At 1.5 s the errors of T′, u and w are 0.0090, 0.0149 and 0.0453, against 0.0072, 0.0134 and 0.0380 with the explicit step, and T′ falls by only 2.9 from 20 layers. Off-centring makes the error first order in time.
When step and cells are halved together this part halves, while the error in space falls to about a quarter, so it shows on the finest grid first. Without off-centring the errors at 1.5 s are 0.0077, 0.0136 and 0.0408, but then sound grows in wind (section 2). At 0.75 s the errors are 0.0077, 0.0137 and 0.0383. The test uses this step. These numbers are without the damping of sound (section 3), which raises them; the test has bars of its own for 40 layers.

**climt's 28 layers,** 16 cells, `upwind3`, from random noise in the wind:

| cells | step | wind | run | noise at the start | largest \|u′\| at the end | largest \|w\| |
|---|---|---|---|---|---|---|
| 1 km | 6 s | 0 | 12 h | 10⁻³ m/s | 3×10⁻³ m/s | 1×10⁻³ m/s |
| 1 km | 6 s | 20 m/s | 12 h | 1 m/s | 0.56 m/s | 0.08 m/s |
| 10 km | 60 s | 20 m/s | 5 days | 1 m/s | 0.51 m/s | 0.04 m/s |

"Noise" is the standard deviation. The first row also holds with `centred2`.

## 5. The energy that off-centring takes

The split step loses more energy than the explicit one. In the density current at 400 m with steps of 2.4 s the loss is

| off-centring | 0 | 0.1 | 0.2 |
|---|---|---|---|
| lost in 900 s, J/m² | 1.4 | 315 | 580 |

so nearly all of it is the off-centring, and it falls with the step (178 J/m² at 1.2 s). It is motion that the implicit solve damps, and the model does not return it as heat, as it does for the advection's losses. In this violent case it is 0.35 W/m²; on climt's layers with
noise of 1 m/s, 0.26 W/m² at 1 km (mean over 12 hours) and 8×10⁻⁴ W/m² at 10 km (mean over 5 days).

With rain 81 of the 137 J/m² were lost without any off-centring. That was the order of the sub-step (section 1) and not the sources held over a longer step, as this page once supposed: with half of the push before and half after, the same run changes by +5 J/m².

Returning the loss as heat looks possible: the trapezoidal rule conserves the quadratic energy of the linear system, so the loss of a sub-step is a sum of squares per layer. Not tried.

**In the package** the losses were the same while it pushed the winds once. With half before and half after they are 311 J/m² at 400 m (+13 J/m² without off-centring) and 175 J/m² at 200 m in the density current, and 41 J/m² with rain, 22 at half the step. On climt's layers with cells of 10 km the loss is 150 J/m² in the first day, a mean of 0.002 W/m², where it was 356; the package was not run for longer. The package does not return the loss as heat, and whether it should is not decided.

**The violent start with nearly pure vapour** (`test_nearly_pure_vapour`, 600 s) has an energy error that was suspected to be sound. It is not: it comes from the condensation, which is held over a step. *Measured* over a ground at 305 K and without the damping of sound, the energy that the budget does not account for, W/m²:

| step | sub-steps | with condensation | without |
|---|---|---|---|
| 0.25 s | explicit | 6.2 | −0.06 |
| 0.125 s | explicit | 3.1 | −0.01 |
| 0.25 s | 4 | 5.2 | −0.14 |
| 0.5 s | 4 | 10.5 | |
| 1 s | 4 | 21.6 | |

The error follows the length of the whole step, however finely sound moves. Over a ground at 320 K it is 10.7, 5.4, 6.6, 13.6 and 91 W/m², so there a step of 1 s is too long for the condensation.
Script: `docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/violent.py`.

## 6. Not tested

- Water and hills in the linear scans.
- Shear together with hills beyond one run.
- The limiter on water beyond one case. The sub-steps change the mass and the fluxes after the limited face values are fixed, so nothing guarantees the bounds. In the one case tried in the package (the limiter `monotone`, a dry layer at the lid or the ground beside vapour of 0.01, overturning wind, 40 steps at the longest step) the lowest mass
  fraction was 0, against −1.4×10⁻³ at the lid and −2.0×10⁻³ at the ground without a limiter.
- Rotation, the sphere, the polar filter and the hydrostatic switch, which would drop the vertical solve. The package refuses sub-steps in the hydrostatic model.

**An idea, not adopted:** let the mass that the sub-steps move take the momentum of the stage's wind along (section 1). Its numbers are from before the winds were pushed half before and half after, which cuts the same change 8 to 75 times by itself. One more term in the wind's sub-step does it. In a trial outside the package it cut the change of momentum after 100 steps, of the longest or nearly so, by 18 to 85 times in four boxes: from 1.2×10⁻² to 1.4×10⁻⁴ of the sum of mass × |wind| in a
slice with random differences between cells of 10 km, from 2.5×10⁻³ to 1.4×10⁻⁴ with cells of 2 km, from 1.5×10⁻³ to 7×10⁻⁵ on hexagons, and from 4.1×10⁻⁶ to 7×10⁻⁸ in the density current at 800 m. Whether it stays stable in wind with shear, what it does to the benchmarks and whether w needs the same term was not looked at.

## 7. For the package

What the prototype asked for. Points 1 to 4 are built, with the step of the waves with 40 layers shortened (section 4). Point 5 is open.

1. Off-centring 0.1 as the default, a field of the configuration; no divergence damping (since then 0.05, section 3); 4 sub-steps; the step limited by section 3 and not by the length of a sub-step.
2. The returned heat in the sub-steps, with the test that a step at rest equals its sub-steps.
3. The scans of section 2 as a test on climt's layers, on a split top layer and on a split lowest layer, and the benchmarks at the explicit step's bars.
4. `ws_rk3(..., fast_step=...)` fits: `aux` is the prototype's `Frozen`; `flux` must be the whole mass flux, where the prototype returns the departure alone. The tridiagonal solver is `climt_fv.tridiagonal.solve`.
5. A decision on the energy of section 5: accept it, or return it as heat.

## Running it

From the root of the repository, with it and the folder of the code on `PYTHONPATH`:

| script | what it does |
|---|---|
| `check.py` | the fast terms against the linearised model; a step at rest against its sub-steps |
| `rest.py`, `wind.py` | the scans of section 2, one grid and spacing per call |
| `sound_limit.py` | the longest step of section 3 |
| `box.py` | the benchmarks of section 4 |
| `long.py` | the runs on climt's layers |

`acoustic.py` is the step itself, `amplify.py` the matrices of the scans. The comparison of the two orders is `compare.py` in `docs/superpowers/specs/evidence/2026-12-26-symmetric-substep/`; its first lines list what it can measure.
