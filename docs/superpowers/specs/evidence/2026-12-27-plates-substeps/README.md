# Why the box between plates is unstable with acoustic sub-steps

Issue 113. The library is unchanged; the scripts here take the steps that it refuses. Two-dimensional slices, NumPy,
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

## Files

`plates.py` the step, `estimate.py` one wave, `waves.py` all waves with the coded sub-step, `modes.py` the model's matrix,
`runs.py` whole runs, accuracy and cost, `controls.py` the checks, `run_all.sh` everything (about 45 minutes on six
efficiency cores), `output/` what they printed.
