# Why the box between plates is unstable with acoustic sub-steps

Issue 113. **The recommended cure is now in the package** ([last section](#in-the-package)). Everything before that section
is from commit 3538583, when the library still refused these steps and the scripts here took them. Two-dimensional slices, NumPy,
4 sub-steps unless said otherwise. "Share" is dt over the longest step that the dycore gives for sub-steps, 0.498 s in the
issue's case (Ra 10⁴, contrast 0.1, 24 × 24 cells).

**Cause.** Conduction and viscosity are evaluated once and held over the step. With sub-steps the shortest sound wave turns
by more than half a turn within a step. Its wind has then reversed, and the held friction pushes along with it.

**Recommendation.** Evaluate the conduction and viscosity of the plates at every Runge-Kutta stage when `n_acoustic` is
set. Keep the refusal until that is built. A shorter step would also be stable, but in square cells it costs more than no
sub-steps at all.

## The mechanism

A sound wave has the wind u and the scaled pressure p and turns at the rate ω, so z = u + ip becomes exp(iω dt) z in a step.
Friction at the rate σ, held at its first value, is the constant push −σ u(0), and

    z(dt) = exp(iω dt) z(0) − σ u(0) (exp(iω dt) − 1)/(iω).

As a matrix for (u, p) this has the determinant 1 − (σ/ω) sin(ω dt). To put it another way, held friction damps the wave
while ω dt < π and feeds it beyond, however weak it is.

- *Without sub-steps* the longest step has ω dt = 1.73, so held friction always damps. This is why the explicit box works.
- *With sub-steps* the shortest wave along and up reaches ω dt = π at the share 0.40 in square cells, and 7.6 at the share 1.
- *With friction taken anew at the stages*, the last stage uses the wind at dt/2, and the determinant is about
  1 − 2(σ/ω) sin(ω dt/2): damping up to ω dt = 2π.

This much is a derivation for one wave with exact sound (`estimate.py`). It gives the cause but not the numbers: it leaves
out the off-centring of the vertical solve, and so it fails for cells wider than deep. There it puts the start of growth at
the share 0.14 (4 times as wide); the model's is between 0.6 and 0.8. `waves.py` therefore takes each wave through the
sub-step as coded, with conduction. On paper and with cells 4 times as wide, growth starts between 0.1 and 0.2 without
off-centring and between 0.6 and 0.8 with the usual 0.1: the off-centring damps the vertical sound that would grow first.

## Does the model do this?

`modes.py` takes the matrix of a whole step of the model about air at rest. ln of the largest amplification per step, on
paper / in the model:

| Box | Held, 0.4 | Held, 0.5 | Held, 0.6 | Held, 0.8 | At the stages, up to 1 |
|---|---|---|---|---|---|
| the issue's case | none / none | 0.003 / 0.004 | 0.023 / 0.009 | 0.038 / 0.035 | none / none |
| 12 cells | none / none | none / none | 0.004 / 0.001 | 0.017 / 0.011 | none / none |
| 36 cells | 0.000 / 0.000 | 0.019 / 0.020 | 0.029 / 0.029 | 0.060 / 0.058 | none / none |
| contrast 0.02, 307 m | none / none | none / none | 0.002 / 0.001 | 0.007 / 0.006 | none / none |
| contrast 0.3, 4600 m | 0.034 / 0.033 | 0.083 / 0.081 | 0.120 / 0.127 | 0.131 / 0.136 | none / none |
| contrast 0.1, 4600 m | 0.008 / 0.006 | 0.022 / 0.023 | 0.037 / 0.034 | 0.071 / 0.075 | none / none |
| Ra 1000 | 0.038 / 0.038 | 0.121 / 0.117 | 0.126 / 0.131 | 0.140 / 0.142 | none / none |
| Ra 10⁶ | none / none | none / none | 0.001 / none | 0.003 / none | none / none |
| cells 4 × as wide | none / none | none / none | none / none | 0.005 / 0.005 | none / none |
| cells 16 × as wide | none / none | 0.28 / 0.30 | 0.58 / 0.60 | 1.00 / 1.01 | from 0.6 / from 0.6 |

The last row is not sound. The limit of viscosity is there 0.30 of that of sound, and `box.max_stable_dt` takes the
smaller one; below it nothing grows.

Whole runs agree in the issue's case. Held, the old sub-step fails from the share 0.5 on (505 s) and the new one from 0.6 on
(709 s); both run 1200 s at 0.4. At the stages it runs 600 s at 0.5, 0.6, 0.8 and 1, with the same largest |w|, 10.58 m/s.
At the stages all nine other boxes run 600 s at 0.4, 0.6 and 0.8, but for the widest cells beyond the limit of viscosity.

**Viscosity or conduction?** Each is enough by itself. At the share 0.55 the model's growth is 0.045 with viscosity alone,
0.022 with conduction alone and 0.021 with both. With a tenth or less of both, or neither, nothing grows
in the model. Whole runs
cannot show this for conduction: without viscosity they fail at 425 to 437 s with every kind of step, explicit too.

## The three cures

| | Longest share | Error of w after 300 s | Processor time per second of the run |
|---|---|---|---|
| explicit, held (today) | 0.8 of its own limit, 0.087 s | 2.4e-4 | 71 ms |
| sub-steps, held, shorter step | 0.3, 0.149 s | 4.3e-4 | 86 ms |
| **sub-steps, at the stages** | **0.8, 0.399 s** | **5.6e-5** | **33 ms** |
| sub-steps, applied before the step | 0.8, 0.399 s | 5.4e-3 | 32 ms |

- **At the stages.** On paper none of 216 boxes (Ra 10³ to 10⁶, contrast 0.02 to 0.3, 12 to 48 cells, cells 0.5 to 16 times
  as wide as deep) grows at any share up to 1 of the smaller of the two limits, with 2, 4, 6 or 8 sub-steps. The model was
  tried in the ten boxes above with 4, and in two with 2, 6 and 8.
- **A limit on the step.** With held sources 119 of the 216 boxes grow, the first at 0.4 of the smaller limit; with 8
  sub-steps the first is at 0.25. So 0.3 would hold for 4 sub-steps, but in square cells that is slower than the explicit
  step. It would gain something only in cells wider than deep.
- **Applied before the step** (splitting) is as stable and simple but has 100 times the error of the stages.

## If it is built

- Only the plates' conduction and viscosity move to the stages, and only with `n_acoustic`; explicit results stay.
- The heat through the plates in the ledger must be that of the last stage, since the step is the first state plus dt
  times the rates of the last stage. A test of the energy budget has to show it.
- The limit of viscosity can stay as it is.
- At the stages the explicit box would be more accurate too (error of w 9e-7 instead of 2.4e-4 at the same step), but its
  results would change. That choice belongs to issue 48.

## What is not shown

- Three dimensions, hexagons, the hydrostatic box, JAX and the ledger were not tried.
- The times are medians of NumPy steps of a small slice on a busy machine. The ratio under JAX may differ.
- Growth is computed for air at rest. Some whole runs live longer than it says: held at the share 0.5 the new sub-step
  should gain a factor of about 10⁷ in 1200 s, yet runs. Why is open; motion may detune the wave.
- For weak friction (Ra 10⁶) paper gives a growth of up to 0.003 per step that the model does not have. Why is open.
- `modes.py` leaves out real positive eigenvalues as convection. They grow at the same rate per second at every step length
  (`controls.py real`), so no sound hides among them.

## In the package

`box.step` evaluates the conduction and viscosity of plates at every stage if `n_acoustic` is set. Radiation is held, as
all sources are over other surfaces. Nothing mixes tracers between the plates, so nothing of theirs moved to the stages, and
air between plates has no water. The heat through the plates, the slab's energy and the entropy budget are booked from the
last stage. Of the held radiation, the entropy is booked with the temperature of the last stage, an error of first order.

*Without `n_acoustic`* the outputs are those of the commit before, bit for bit (68 arrays, `tests/golden/benard_box.npz`).

*Three dimensions.* Growth per step at the step of `max_stable_dt`, Ra 1000, 8 cells in every direction
(`tests/test_benard_plates_substeps.py`; "none" is round-off):

| | slice | squares | hexagons |
|---|---|---|---|
| held | 0.034 | 0.054 | 0.044 |
| at the stages | none | none | none |

*Against the explicit box* (`package.py`, the issue's case, 300 s, each at 0.8 of its limit). Errors are against explicit steps
of 0.022 s with held sources, whose own error is of the size of the last row, so that row is an upper bound:

| | Step | Error of w | Error of the heat through the lid | Energy not accounted for |
|---|---|---|---|---|
| explicit | 0.087 s | 1.8e-4 | 1.4e-4 | 0.22 W/m² |
| 4 sub-steps | 0.398 s | 7.0e-5 | 3.7e-6 | 0.010 W/m² |

The heat through the lid is 23 800 W/m² (the viscosity is that of Ra 10⁴, 600 m²/s). Processor time per second of the run, one thread, medians on a busy machine:

| | explicit | 4 sub-steps | faster |
|---|---|---|---|
| slice of 24 × 24, NumPy | 157 ms | 69 ms | 2.3 × |
| slice of 24 × 24, JAX | 35 ms | 12 ms | 2.9 × |
| 24 × 24 × 24, NumPy | 2374 ms | 1122 ms | 2.1 × |
| 24 × 24 × 24, JAX | 2003 ms | 710 ms | 2.8 × |

These times are for steps of 0.8 of each one's limit. In sheared wind the sub-steps need shorter ones, which the next section
gives.

## In sheared wind (issue 136)

*This section is from before `DycoreConfig.sound_damping`. With its default, 0.05, none of this sound grows and the step of
`max_stable_dt` can be used as it is: see [the end of the section](#with-the-damping-of-sound). With `sound_damping=0` all of
it still holds.*

**Take `max_stable_dt(..., safety=.5)`. The default, 0.8, is not safe.** Sub-steps make sound grow in wind that changes with
height, whatever acts on the air (issue 136), and convection between plates makes such wind itself. Conduction and viscosity
damp this sound but do not stop it.

*Waves* (`sheared.py package`, the matrix of `box.step`). The wind goes linearly from U at the lid to −U at the ground. Growth
of the fastest-growing sound, ln per step, at shares of the limit; "none" means that all of it decays. Contrast 0.1:

| | U | up to 0.6 | 0.62 | 0.64 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|
| slice, 24 levels, Ra 10⁶ | 20 m/s | none | none | 0.0006 | 0.003 | 0.009 |
| the same | 45 m/s | none | none | none | 0.021 | 0.031 |
| the same, Ra 10⁷ | 30 m/s | none | none | 0.008 | 0.010 | 0.021 |
| squares, 8 levels, Ra 10⁶ | 20 m/s | none | 0.002 | none, but 0.003 at 0.66 | none, but 0.002 at 0.75 | none |
| the same | 40 m/s | none | none | 0.004 | 0.021 | 0.024 |
| hexagons, 8 levels, Ra 10⁶ | 40 m/s | none | none | 0.001 | 0.028 | 0.039 |

- **Where it starts.** Nothing grows at 0.6 or below in any of the 45 cases scanned; the lowest growth is at 0.62. The wave that
  grows turns by about half a turn per step, as in the issue.
- **More damping helps.** At Ra 10⁴ nothing grows up to 0.9, and at contrast 0.3 growth starts at 0.8 or later.
- **The explicit step has no such growth** in the five cases measured (`sheared.py explicit`: slices at Ra 10⁵ and 10⁶, U from 20 to
  45 m/s). All its sound decays, by 0.002 to 0.003 per step.

*Whole runs* of 2400 s from noise, slices of 24 × 48 cells. Measured is the part of w that changes sign with every step, which is
this sound. The winds reach 22 m/s along the slice at Ra 10⁶ and contrast 0.1:

| share of the limit | `centred2`, contrast 0.1 | `upwind5`, contrast 0.1 | `centred2`, contrast 0.3 |
|---|---|---|---|
| 0.3 to 0.7 | none | none | none |
| 0.74 | none | **2 to 4 m/s, all 6 runs** | |
| 0.77 | none | none | |
| 0.80 | none | **failed after 1753 s** | none |
| 0.84 | none | none | |
| 0.91 | **2 to 4 m/s, all 6 runs** | **5 to 23 m/s, all 6 runs; one failed after 2150 s** | |
| 0.95 | none | none | **5 m/s at the end** |
| explicit step, 0.8 of its limit | none | none | |

All at Ra 10⁶. The rows 0.74, 0.77, 0.84 and 0.91 are 6 runs each with other noise (`blowup.py`), the others single runs
(`sheared.py runs`); 0.5, 0.6 and 0.7 were done both ways.

- **It is this sound that makes a run fail.** In the minute before the failure at 0.91 the part of w that changes sign grew from
  0.7 to 11 m/s. The run that failed at 0.80 was not looked at in this way.
- **A run can hold at 0.77 and not at 0.74.** A box holds few waves, and whether one of them turns by half a turn depends on the
  step. So one run that holds does not show that its step is safe.

*The gain at safe steps.* A step costs the same whatever its length, so the runs are faster than the explicit ones, at 0.8 of
their limit, by

| share of the limit with sub-steps | 0.8 | 0.6 | 0.5 |
|---|---|---|---|
| slice, NumPy / JAX | 2.3 / 2.9 × | 1.7 / 2.2 × | 1.4 / 1.8 × |
| 24 × 24 × 24, NumPy / JAX | 2.1 / 2.8 × | 1.6 / 2.1 × | 1.3 / 1.8 × |

The first column is measured, the others follow from it.

### With the damping of sound

The same scripts with `sound_damping=0.05` (`output/damped/`).

*Waves.* Growth of the fastest-growing sound, ln per step, the largest at eleven shares of the limit from 0.5 to 0.8:

| | U | no damping | 0.05 |
|---|---|---|---|
| slice, 24 levels, Ra 10⁶ | 20 m/s | +0.009 | −0.018 |
| the same | 45 m/s | +0.031 | −0.020 |
| the same, Ra 10⁷ | 30 m/s | +0.023 | −0.017 |
| squares, 8 levels, Ra 10⁶ | 20 m/s | +0.003 | −0.017 |
| the same | 40 m/s | +0.024 | −0.017 |
| hexagons, 8 levels, Ra 10⁶ | 40 m/s | +0.039 | −0.015 |

*Whole runs* of 2400 s at Ra 10⁶ and contrast 0.1, 6 with other noise at each step. The part of w that changes sign with every
step, at most:

| share of the limit | scheme | no damping | 0.05 |
|---|---|---|---|
| 0.74 | `upwind5` | 2 to 4 m/s | 0.004 m/s |
| 0.77 | `upwind5` | 0.004 | 0.004 |
| 0.91 | `upwind5` | 5 to 23, one run failed | 0.006 |
| 0.91 | `centred2` | 2 to 4 | 0.004 |

The single run that failed after 1753 s at 0.80 (`sheared.py runs`, `upwind5`) now holds to the end, and so do those at 0.3 to
0.95. What is left is the flow's own change from step to step, as in the undamped runs that hold.

*Rerunning the scripts.* They take the package's `sound_damping`; for the numbers without damping set it to 0. `plates.py` has its own step, so they still run; but `runs.py check` compares held sources with
`box.step`, and with 4 sub-steps the two now differ, as they should.

## Files

`plates.py` the step, `estimate.py` one wave, `waves.py` all waves with the coded sub-step, `modes.py` the model's matrix,
`runs.py` whole runs, accuracy and cost, `controls.py` the checks, `package.py` the package against the explicit box, `run_all.sh` everything (about 45 minutes on six
efficiency cores), `sheared.py`, `run_sheared.sh` and `blowup.py` sheared wind, `output/` what they printed.
