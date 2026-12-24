# What a face scheme takes from convection between plates

climt-fv moves winds and scalars with a choice of face values. This page measures what each choice takes out of the kinetic energy of convection
between two plates, in dry air and with rain, hydrostatic and not (`climt_fv.benard`). It needs no reference solution: the budgets of the model
are exact, so the scheme's part is computed like any other term.

**The answer.** Kinetic energy taken out by the scheme, in % of what viscosity takes out, on 24 levels. In brackets the range of the averages
over half of the time. A negative number means that the scheme puts energy in.

| scheme | dry, full | dry, hydrostatic | dilute, full | dilute, hydrostatic |
|---|---|---|---|---|
| centred2 | 0 | 0 | 0 | 0 |
| centred4 | 0.7 (0.6 to 0.8) | 1.1 (1.1 to 1.1) | 0.2 (0.1 to 0.2) | **−0.6** (−0.6 to −0.5) |
| upwind5 | 5.4 (5.2 to 5.5) | 18.0 (17.8 to 18.2) | 1.1 (1.0 to 1.1) | **−0.6** (−0.7 to −0.6) |
| weno5z | 9.2 (9.1 to 9.3) | 38.6 (38.6 to 38.6) | 1.3 (1.0 to 1.6) | 1.5 (1.4 to 1.6) |
| upwind3 | 10.8 (10.7 to 10.8) | 27.0 (26.9 to 27.2) | 1.6 (1.5 to 1.7) | 0.5 (0.1 to 1.8) |
| upwind3, monotone b and q | 11.1 (10.8 to 11.4) | 25.6 (25.4 to 25.9) | 1.6 (1.3 to 1.9) | 0.3 (−0.2 to 0.8) |

"Dilute" is moist air whose vapour has no weight and whose rain leaves at once. The dilute columns average three runs from different initial
noise, the dry ones hold one run each. Section 6 has every run.

**The picture.** The share of a scheme is a product:

    scheme / friction = (wind speed × cell size / viscosity) × (a number set by the pattern of the wind on the grid)

The first factor is 10 in the dry box and 1 in the rainy one. That is why the same faces matter in one and hardly in the other. The second is
what makes the hydrostatic model lose more in dry air. Section 3 shows both.

Statements below are marked *identity* (true by construction), *measured* or *conjecture*.

## 1. The laws

Lengths are in units of the depth, times in free-fall times, b is the buoyancy, z the height, γ the warming per unit of rain, ν and κ the
diffusivities of wind and heat, and Nu the heat flux over the conducted one. *Identities*, for any flow and any scheme:

    d/dt mean(b)            = flux of b through the plates + γ rain
    d/dt mean(b + γ q)      = flux of b + γ q through the plates
    d/dt potential energy   = what diffusion, plates and rain do to −mean(b z)  −  work of buoyancy
    d/dt kinetic energy     = work of buoyancy − friction − loss to the scheme

The work is the same number in the last two lines, because the force on w (or ∂p/∂z, if hydrostatic) uses the face value of b that the vertical
flux of b carries. For dry convection in a steady state they combine to

    κ (Nu − 1) = work of buoyancy = friction + loss to the scheme

so that Nu from the plate and Nu from the work agree, and Nu from friction falls short by the loss to the scheme. The null is `centred2`: its
face values take nothing out, and all three agree.

These hold for the rates of change. A time step adds its own error to the energies, not to heat and water. A few steps show all of it:

```python
import numpy as np

from climt_fv.benard import budget, cases, max_stable_dt, run, tendency

heights = ((np.arange(8) + 0.5) / 8)[:, None, None]
for hydrostatic in (False, True):
    for scheme in ("centred2", "upwind3", "weno5z"):
        for config, params, start in (cases.box(1e6, cells=8, scheme=scheme, hydrostatic=hydrostatic),
                                      cases.rainy(2e6, 0.38, levels=8, scheme=scheme, hydrostatic=hydrostatic)):
            dt = max_stable_dt(config, params, speed=4)
            state = run(start, config, params, dt, 10).state
            closed = budget(start, state, config, params, 10 * dt)
            assert abs(closed["unexplained_heat"]) < 1e-13 and abs(closed.get("unexplained_water", 0)) < 1e-13

            rate = tendency(state, config, params)
            terms = rate.ledger
            winds = "uv" if hydrostatic else "uvw"
            kinetic = sum(np.sum(getattr(state, wind) * getattr(rate, wind)) for wind in winds) / state.b.size
            assert abs(kinetic - (terms.work - terms.friction - terms.scheme_loss)) < 1e-13
            assert abs(-np.mean(rate.b * heights) - (terms.potential_source - terms.work)) < 1e-13

            # Twice the wind, the same pattern: twice the share (section 3).
            fast = tendency(state._replace(u=2 * state.u, v=2 * state.v, w=2 * state.w), config, params).ledger
            if scheme == "centred2":
                assert abs(terms.scheme_loss) < 1e-13 * terms.friction
            else:
                share = terms.scheme_loss / terms.friction
                assert abs(fast.scheme_loss / fast.friction - 2 * share) < 1e-9 * abs(share)
```

## 2. What the runs say

**The budgets close.** *Measured* over the 44 runs: heat to 1×10⁻¹⁴, water to 3×10⁻¹⁵. The energy that the time step leaves unexplained:

| | error over friction | halving the step divides it by |
|---|---|---|
| dry, all schemes | at most 9×10⁻⁶ | 7 to 26 |
| dilute, centred faces | at most 7×10⁻⁶ | 4.0 to 4.9 (1.5 and 1.8 in two runs with errors near 10⁻⁹) |
| dilute, the other faces | at most 3.4×10⁻⁴, but 3.0×10⁻³ in one run | 2.2 to 3.9 |

A second-order error is divided by 4, a first-order one by 2. So with upwind faces the rainy runs lie between the two. That fits a buoyancy force
that jumps where w changes sign (section 5), but that this is the cause here is a *conjecture*. The shares are sums of a computed term, not gaps,
so this error does not enter them.

**Scheme by scheme.** *Measured*, except where marked. A difference counts as real if it is clearly larger than the ranges in the table.

- `centred2` takes nothing out (*identity*). That does not make it the most accurate: a closed budget says nothing about the flow.
- `centred4` takes or gives about 1 % or less. It has no upwind part, and nothing fixes the sign of what it does.
- `upwind5` takes least of the upwind-biased schemes in all four columns, and in the hydrostatic rainy case it *puts in* 0.6 %, in all six
  halves.
- `weno5z` takes 1.7 times as much as `upwind5` in the full dry model and 2.1 times in the hydrostatic one, where it takes most of all. In the
  full rainy case it takes 1.3 % in each of three runs and `upwind5` 1.0 to 1.1 %, but the halves of the runs overlap.
- `upwind3` takes most in the full dry model. In the hydrostatic rainy one its share varies from 0.1 to 1.8 % from one half to another, so only
  "small" can be said.
- The monotone limiter makes no difference that these runs can establish. It acts on b and q, not on the winds. In dry air the share is 0.4
  points higher in the full model and 1.4 lower in the hydrostatic one, from one run each.

**A loss can be negative.** An upwind-biased face value is a centred one of higher order plus a part that damps. The centred part does work of
either sign ([design](superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md), §8, and `loss_sign.py` there). In the hydrostatic rainy
runs `centred4`, which has no damping part, and `upwind5` put in about the same, 0.6 %. The budgets close all the same.

**Closed budgets do not say which run is right.** In the full dry model Nu is 9.7 with both centred schemes and 11.1 to 11.4 with the others; in
the hydrostatic one 17.7 against 16.7 to 17.4. In each run the plate and the work of buoyancy give the same Nu to 0.1. Which value is nearer the
truth needs a resolved run, which is not here.

## 3. Wind speed and pattern

The loss to a scheme is cubic in the wind and friction is quadratic and proportional to ν. Upwinding looks only at the sign of the wind, and the
weights of `weno5z` do not change when the wind is multiplied by a number. So for a fixed pattern on the grid the share is proportional to speed
× cell size / ν. This is an *identity*, and the code above checks it: twice the wind, exactly twice the share.

It splits every difference in the table into two factors. Speed is √(2 × kinetic energy); the hydrostatic model's kinetic energy has no w².

| | speed | speed × cell size / ν | `upwind3`: share (%) | share over the column to its left |
|---|---|---|---|---|
| dry, full | 0.24 | 10.0 | 10.8 | 1.1 |
| dry, hydrostatic | 0.14 | 5.8 | 27.0 | 4.7 |
| dilute, full | 0.020 | 1.2 | 1.6 | 1.4 |
| dilute, hydrostatic | 0.019 | 1.1 | 0.5 | 0.4 |

- **Rain or not.** The full model loses 6.7 times less in the rainy case. The slower wind alone, at the same pattern, would make it 8.5 times
  less.
- **Hydrostatic or not, in dry air.** The larger loss does not come from faster winds. It comes from the pattern, which counts 4.3 times as much
  with `upwind3`, 5.8 with `upwind5` and 7.9 with `weno5z`.
- **The hydrostatic model is not always the harder test.** In the rainy case `upwind5` goes from taking 1.1 % to giving 0.6 %, `weno5z` stays the
  same within its range, and `upwind3` scatters too much to say.
- **Rayleigh number.** Four times Ra doubles 1/ν, so the same wind would double the share. In a cube with `upwind3`, full model, it grows faster,
  because the wind also gets rougher:

| Ra | share (%) | speed × cell size / ν | share over it | mean square gradient |
|---|---|---|---|---|
| 2.5×10⁵ | 3.4 (3.3 to 3.4) | 4.9 | 0.69 | 144 |
| 10⁶ | 10.1 (9.5 to 10.9) | 9.3 | 1.08 | 207 |
| 4×10⁶ | 26.5 (25.2 to 27.8) | 17.0 | 1.56 | 300 |

The last column is friction/(2 ν × kinetic energy), the mean of |∇(wind)|² over that of |wind|², per depth². It is what is left to explain.

**What is different in the pattern?** *Measured*, with `upwind3` in the dry box of section 2: the mean square gradient is 158 in the full model
and 640 in the hydrostatic one. The wind changes by its own size within 1.9 cells in one and within 0.95 in the other.

*Conjecture:* the hydrostatic model loses more because its winds vary on the scale of the grid, and they do so because w has no inertia, so that
short waves grow fastest (design, §8).

The first half can be checked in part. For smooth waves of wind u the damping part of `upwind3` takes |u| × cell size³ × (∂²u/∂x²)²/12, and
friction ν (∂u/∂x)². The share over the first factor should then grow with the mean square gradient. It does, roughly: from the full to the
hydrostatic model the gradient grows 4.0 times and the share over the first factor 4.3 times, and over the table above 2.1 and 2.2 times. But this
is agreement in a few runs, not a test of the cause, and it fails for `upwind5`. That one takes |u| × cell size⁵ × (∂³u/∂x³)²/60, so its share
should grow with the square of the mean square gradient, 19 times from the full to the hydrostatic model. It grows 5.8 times. So one length does
not explain the loss of every scheme. Why the winds are rougher was not tested here.

## 4. Why these are not the prototype's numbers

The [prototype](superpowers/specs/evidence/2026-12-23-benard-hierarchy/boussinesq_runs.py) gave 8 % in the full and 26 % in the hydrostatic
model, at Ra = 10⁶ with third-order upwind faces on 24³ cells. They are not targets. Its box was a cube, this one is twice as wide, and its faces
next to the plates were centred. Here `upwind3`, `upwind5` and `weno5z` drop to first order in the cell next to each plate when the flow leaves
it.

*Measured,* `upwind3` from the prototype's initial state:

| | full | hydrostatic |
|---|---|---|
| prototype, cube | 7.6 | 25.9 |
| climt-fv, cube | 10.1 (9.5 to 10.9) | 27.1 (27.0 to 27.2) |
| climt-fv, box twice as wide | 10.8 (10.7 to 10.8) | 27.0 (26.9 to 27.2) |

The shape of the box does not matter within these ranges. In the same cube climt-fv loses 2.5 and 1.2 points more than the prototype. Both solve
the same equations from the same initial state; they differ in the faces next to the plates and in the time step (0.010 against 0.015 and
0.0077). That the faces make the difference is a *conjecture*: they were not exchanged alone, and the prototype's values have no range.

## 5. What a closed budget does not show: weak flow below onset

Convection between no-slip plates starts at Ra = 1708. At Ra = 1600 a disturbance must die out. With centred faces it does. With upwind faces a
weak flow stays, and the budgets close all the same.

The cause is the first-order face next to the plate. While b is a straight line in z, every other face value is exact, whichever side it is taken
from. On the first face above the lower plate it is exact if the flow comes from above, but the value of the cell's centre, half a cell away, if
it comes from the cell at the plate. So the buoyancy force jumps when w changes sign, by the drop of b over half a cell, and *the jump does not
get smaller with w* (*identity*). The largest acceleration of w, for a roll of a given speed in the conducting state:

```python
def acceleration(scheme, speed):
    config, params, state = cases.rolls(1600, wavenumber=3.117, levels=16, scheme=scheme)
    moving = run(state, config, params, 0.01, 1).state
    factor = speed / np.max(moving.w)
    straight = state.b.mean(axis=-1, keepdims=True) + 0 * state.b
    weak = moving._replace(u=factor * moving.u, w=factor * moving.w, b=straight)
    return np.max(abs(tendency(weak, config, params).w))


assert acceleration("centred2", 1e-8) < 1.1e-4 * acceleration("centred2", 1e-4)         # follows the wind
for scheme in ("upwind3", "upwind5", "weno5z"):
    assert 0.006 < acceleration(scheme, 1e-4) < 0.008 and 0.006 < acceleration(scheme, 1e-8) < 0.008
```

*Measured* kinetic energy at t = 150, from a wave of 10⁻⁸ in b in the same rolls (too long to run here):

| levels | centred2 | upwind3 |
|---|---|---|
| 16 | 4×10⁻²⁰, dying out | 3.6×10⁻⁶ |
| 32 | 9×10⁻²¹, dying out | 7.9×10⁻⁹ |

The flow is weak and shrinks fast with the spacing. But the onset of convection is not defined with upwind faces at small amplitude: compare with
linear theory on centred ones.

## 6. Every run

The dry box has Ra = 10⁶ on 24 × 48 × 48 cells, twice as wide as deep, with 40 time units of spin-up and 40 of averages. The dilute one is the
two-dimensional Rainy-Bénard model of Vallis, Parker and Tobias (2019) at Ra = 2×10⁶ and γ = 0.38, on 24 × 96 cells, four times as long as deep,
with 150 and 100. Pr = 1, and all plates are no-slip.

If the wind outgrows the time step, a run starts again with half of it. Only the hydrostatic dry runs did: once, and twice for `centred4`. None
failed. "Start" numbers the initial noise. Shares are fractions here, not %. The energy error is that of 5 more time units from the end of the
averages, with the step dt and with dt/2, over the friction in that time. The smallest q is that of a snapshot in every time unit; the upper
plate holds 0.050.

Made with `climt_fv` at commit `316832c` and the script of the commit that added this page. One line of the table is one call, and the 24 of
start 0 took 73 minutes in all on a busy laptop:

```bash
PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --rung RUNG --scheme SCHEME [--limiter monotone] [--hydrostatic] [--start N]
PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --table
```

RUNG is `boussinesq-dry` or `boussinesq-dilute`. The numbers are kept in `debug_data/benard/results.jsonl`, which is not in the repository. The
cubes of sections 3 and 4 are `measure(*cases.box(ra, aspect=1), 65, 40, 40, 5)` with the script's `measure`, and with `hydrostatic=True` in
`box` and 130 steps per time unit for the hydrostatic one. The prototype's is `python boussinesq_runs.py cube full upwind 1e6 .01`, and `cube
hydrostatic`. The rolls of section 5 ran with 29 and 104 steps per time unit on 16 and 32 levels.

| rung | model | scheme | start | scheme/friction | its halves | Nu lower | Nu work | Nu friction | kinetic energy, halves | energy error/friction at dt, dt/2 | heat error | water error | smallest q | dt | restarts | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dry | full | centred2 | 0 | -0.0000 | -0.0000, -0.0000 | 9.703 | 9.791 | 9.780 | 2.69e-02, 2.80e-02 | -6.5e-06, -7.6e-07 | 1e-15 | – | – | 0.0154 | 0 | 227 |
| dry | full | centred4 | 0 | +0.0070 | +0.0078, +0.0063 | 9.670 | 9.648 | 9.641 | 2.89e-02, 2.76e-02 | -6.2e-06, -6.7e-07 | 1e-15 | – | – | 0.0154 | 0 | 236 |
| dry | full | upwind3 | 0 | +0.1076 | +0.1078, +0.1074 | 11.096 | 10.997 | 10.060 | 2.86e-02, 2.87e-02 | -5.2e-06, -7.3e-07 | -3e-15 | – | – | 0.0154 | 0 | 180 |
| dry | full | upwind3 monotone | 0 | +0.1111 | +0.1081, +0.1142 | 11.271 | 11.375 | 10.236 | 3.12e-02, 2.90e-02 | -4.7e-06, -4.8e-07 | 3e-15 | – | – | 0.0154 | 0 | 218 |
| dry | full | upwind5 | 0 | +0.0537 | +0.0522, +0.0551 | 11.106 | 11.190 | 10.599 | 3.02e-02, 3.09e-02 | -9.0e-06, -1.0e-06 | -3e-15 | – | – | 0.0154 | 0 | 226 |
| dry | full | weno5z | 0 | +0.0916 | +0.0906, +0.0925 | 11.440 | 11.336 | 10.545 | 3.33e-02, 3.39e-02 | -4.3e-06, -2.1e-07 | 1e-15 | – | – | 0.0154 | 0 | 349 |
| dry | hydrostatic | centred2 | 0 | +0.0000 | +0.0000, +0.0000 | 17.742 | 17.749 | 17.742 | 8.38e-03, 8.52e-03 | -3.3e-06, -4.1e-07 | 9e-16 | – | – | 0.0077 | 1 | 228 |
| dry | hydrostatic | centred4 | 0 | +0.0111 | +0.0110, +0.0113 | 17.738 | 17.735 | 17.543 | 8.41e-03, 8.21e-03 | -5.8e-07, -7.1e-08 | 1e-14 | – | – | 0.0038 | 2 | 566 |
| dry | hydrostatic | upwind3 | 0 | +0.2702 | +0.2687, +0.2718 | 16.677 | 16.673 | 13.350 | 9.60e-03, 9.70e-03 | -1.1e-06, -6.8e-08 | 4e-15 | – | – | 0.0077 | 1 | 323 |
| dry | hydrostatic | upwind3 monotone | 0 | +0.2565 | +0.2591, +0.2539 | 16.762 | 16.781 | 13.554 | 1.05e-02, 1.03e-02 | -8.2e-07, -5.7e-08 | -2e-15 | – | – | 0.0077 | 1 | 500 |
| dry | hydrostatic | upwind5 | 0 | +0.1798 | +0.1816, +0.1781 | 17.354 | 17.350 | 14.856 | 1.02e-02, 9.97e-03 | -3.0e-06, -3.3e-07 | 5e-16 | – | – | 0.0077 | 1 | 400 |
| dry | hydrostatic | weno5z | 0 | +0.3860 | +0.3859, +0.3860 | 16.742 | 16.721 | 12.359 | 9.60e-03, 9.74e-03 | -8.9e-07, -3.5e-08 | 5e-15 | – | – | 0.0077 | 1 | 657 |
| dilute | full | centred2 | 0 | -0.0000 | -0.0000, -0.0000 | 2.236 | – | – | 2.03e-04, 2.07e-04 | +1.4e-06, +3.6e-07 | -8e-17 | -7e-16 | 0.051 | 0.0233 | 0 | 18 |
| dilute | full | centred4 | 0 | +0.0015 | +0.0011, +0.0017 | 2.207 | – | – | 1.09e-04, 1.88e-04 | -4.1e-07, -8.2e-08 | -2e-17 | 2e-16 | 0.051 | 0.0233 | 0 | 19 |
| dilute | full | centred4 | 1 | +0.0019 | +0.0020, +0.0019 | 2.230 | – | – | 2.02e-04, 2.13e-04 | -7.5e-10, -5.1e-10 | 2e-16 | -4e-16 | 0.050 | 0.0233 | 0 | 26 |
| dilute | full | centred4 | 2 | +0.0020 | +0.0021, +0.0019 | 2.218 | – | – | 2.16e-04, 2.10e-04 | -1.1e-09, -5.9e-10 | 3e-16 | -8e-16 | 0.050 | 0.0233 | 0 | 26 |
| dilute | full | upwind3 | 0 | +0.0159 | +0.0171, +0.0148 | 2.198 | – | – | 1.77e-04, 1.95e-04 | +1.6e-05, +7.0e-06 | -6e-16 | 1e-15 | 0.050 | 0.0233 | 0 | 28 |
| dilute | full | upwind3 | 1 | +0.0160 | +0.0165, +0.0155 | 2.223 | – | – | 1.95e-04, 2.07e-04 | +9.7e-06, +4.3e-06 | 6e-16 | -2e-15 | 0.050 | 0.0233 | 0 | 25 |
| dilute | full | upwind3 | 2 | +0.0162 | +0.0168, +0.0156 | 2.211 | – | – | 2.07e-04, 2.06e-04 | +5.4e-05, +2.2e-05 | 1e-15 | -2e-15 | 0.050 | 0.0233 | 0 | 26 |
| dilute | full | upwind3 monotone | 0 | +0.0164 | +0.0131, +0.0189 | 2.219 | – | – | 1.38e-04, 1.69e-04 | +6.3e-05, +2.8e-05 | 4e-16 | -1e-15 | 0.050 | 0.0233 | 0 | 30 |
| dilute | full | upwind3 monotone | 1 | +0.0166 | +0.0164, +0.0168 | 2.228 | – | – | 2.03e-04, 2.40e-04 | +7.9e-05, +2.6e-05 | 9e-17 | -6e-17 | 0.050 | 0.0233 | 0 | 45 |
| dilute | full | upwind3 monotone | 2 | +0.0163 | +0.0181, +0.0144 | 2.189 | – | – | 2.01e-04, 1.84e-04 | +6.4e-06, +2.9e-06 | -8e-16 | 1e-15 | 0.050 | 0.0233 | 0 | 46 |
| dilute | full | upwind5 | 0 | +0.0110 | +0.0113, +0.0107 | 2.195 | – | – | 1.30e-04, 2.15e-04 | +9.7e-05, +4.2e-05 | -5e-17 | -4e-16 | 0.051 | 0.0233 | 0 | 23 |
| dilute | full | upwind5 | 1 | +0.0103 | +0.0105, +0.0101 | 2.224 | – | – | 1.99e-04, 2.09e-04 | +5.3e-05, +2.1e-05 | -2e-16 | -4e-16 | 0.050 | 0.0233 | 0 | 30 |
| dilute | full | upwind5 | 2 | +0.0104 | +0.0106, +0.0102 | 2.215 | – | – | 2.02e-04, 2.08e-04 | +5.8e-05, +2.6e-05 | 7e-17 | -2e-15 | 0.050 | 0.0233 | 0 | 30 |
| dilute | full | weno5z | 0 | +0.0129 | +0.0135, +0.0123 | 2.214 | – | – | 1.94e-04, 1.99e-04 | +8.1e-06, +3.7e-06 | -3e-16 | -4e-16 | 0.050 | 0.0233 | 0 | 44 |
| dilute | full | weno5z | 1 | +0.0134 | +0.0156, +0.0103 | 2.183 | – | – | 2.14e-04, 1.52e-04 | +3.1e-05, +1.4e-05 | 6e-17 | 3e-16 | 0.050 | 0.0233 | 0 | 67 |
| dilute | full | weno5z | 2 | +0.0130 | +0.0135, +0.0124 | 2.194 | – | – | 2.13e-04, 1.33e-04 | +3.3e-05, +1.4e-05 | 9e-16 | -4e-16 | 0.051 | 0.0233 | 0 | 59 |
| dilute | hydrostatic | centred2 | 0 | +0.0000 | +0.0000, +0.0000 | 2.344 | – | – | 1.61e-04, 1.62e-04 | -6.8e-06, -1.4e-06 | 1e-16 | 5e-16 | 0.051 | 0.0233 | 0 | 13 |
| dilute | hydrostatic | centred4 | 0 | -0.0055 | -0.0054, -0.0057 | 2.347 | – | – | 1.73e-04, 1.59e-04 | -1.7e-06, -4.1e-07 | -4e-16 | 3e-16 | 0.051 | 0.0233 | 0 | 13 |
| dilute | hydrostatic | centred4 | 1 | -0.0058 | -0.0051, -0.0063 | 2.368 | – | – | 1.41e-04, 2.03e-04 | -3.4e-07, -8.4e-08 | -3e-16 | 6e-16 | 0.051 | 0.0233 | 0 | 24 |
| dilute | hydrostatic | centred4 | 2 | -0.0053 | -0.0055, -0.0052 | 2.362 | – | – | 1.81e-04, 1.53e-04 | -5.5e-06, -1.2e-06 | 6e-16 | -1e-15 | 0.051 | 0.0233 | 0 | 23 |
| dilute | hydrostatic | upwind3 | 0 | +0.0030 | +0.0030, +0.0030 | 2.343 | – | – | 1.69e-04, 1.66e-04 | +1.9e-04, +7.7e-05 | -2e-16 | 1e-15 | 0.051 | 0.0233 | 0 | 13 |
| dilute | hydrostatic | upwind3 | 1 | +0.0014 | +0.0013, +0.0015 | 2.294 | – | – | 1.82e-04, 1.52e-04 | +3.4e-04, +1.2e-04 | -2e-16 | -9e-16 | 0.051 | 0.0233 | 0 | 26 |
| dilute | hydrostatic | upwind3 | 2 | +0.0101 | +0.0027, +0.0178 | 2.327 | – | – | 2.24e-04, 1.41e-04 | +9.0e-05, +3.8e-05 | -5e-16 | 8e-17 | 0.051 | 0.0233 | 0 | 23 |
| dilute | hydrostatic | upwind3 monotone | 0 | +0.0029 | +0.0028, +0.0029 | 2.347 | – | – | 1.71e-04, 1.67e-04 | +1.8e-04, +7.4e-05 | 4e-16 | -7e-16 | 0.051 | 0.0233 | 0 | 22 |
| dilute | hydrostatic | upwind3 monotone | 1 | +0.0030 | +0.0024, +0.0036 | 2.345 | – | – | 1.67e-04, 1.69e-04 | +1.4e-04, +5.8e-05 | 3e-17 | -3e-16 | 0.051 | 0.0233 | 0 | 46 |
| dilute | hydrostatic | upwind3 monotone | 2 | +0.0036 | +0.0085, -0.0017 | 2.243 | – | – | 1.83e-04, 1.86e-04 | +1.8e-04, +7.1e-05 | -3e-16 | 2e-15 | 0.051 | 0.0233 | 0 | 40 |
| dilute | hydrostatic | upwind5 | 0 | -0.0066 | -0.0072, -0.0061 | 2.336 | – | – | 1.58e-04, 1.75e-04 | +8.9e-05, +2.7e-05 | 9e-17 | 9e-18 | 0.051 | 0.0233 | 0 | 12 |
| dilute | hydrostatic | upwind5 | 1 | -0.0063 | -0.0065, -0.0061 | 2.342 | – | – | 1.67e-04, 1.66e-04 | +1.3e-04, +5.5e-05 | -5e-16 | 3e-15 | 0.051 | 0.0233 | 0 | 26 |
| dilute | hydrostatic | upwind5 | 2 | -0.0063 | -0.0070, -0.0055 | 2.358 | – | – | 2.06e-04, 1.49e-04 | +3.0e-03, +1.0e-03 | -2e-16 | -5e-16 | 0.051 | 0.0233 | 0 | 25 |
| dilute | hydrostatic | weno5z | 0 | +0.0148 | +0.0148, +0.0148 | 2.347 | – | – | 1.59e-04, 1.67e-04 | +1.6e-04, +4.2e-05 | -3e-16 | -1e-15 | 0.051 | 0.0233 | 0 | 29 |
| dilute | hydrostatic | weno5z | 1 | +0.0149 | +0.0139, +0.0158 | 2.352 | – | – | 1.74e-04, 1.51e-04 | +8.0e-05, +2.7e-05 | 2e-16 | 7e-16 | 0.051 | 0.0233 | 0 | 57 |
| dilute | hydrostatic | weno5z | 2 | +0.0142 | +0.0147, +0.0137 | 2.363 | – | – | 1.62e-04, 1.75e-04 | +1.5e-04, +5.0e-05 | -1e-16 | 3e-16 | 0.051 | 0.0233 | 0 | 53 |

## 7. What is not shown

- **Convergence with resolution.** Everything is on 24 levels. The shares belong to that grid, not to the schemes alone.
- **High Rayleigh number.** Nothing here goes beyond Ra = 4×10⁶, where viscosity still takes four times as much as `upwind3`.
- **Significance of small differences.** In dry air there is one run of 80 time units per entry, and its two halves are not independent of its
  initial state. The rainy cases show why that matters: the first run of `upwind3`, hydrostatic, gives 0.30 % in both halves, and another start
  gives 0.3 and 1.8 %.
- **Variance of b and q.** The faces, and the limiter above all, also remove or add variance of the scalars. The model does not record it.
- **Three-dimensional rain.** The rainy case is two-dimensional.
- **Geometry, rotation, compressibility and water that is not dilute.** The rungs that follow in the
  [design](superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md) add the last two.
