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
noise, except `centred2`, which has one; the dry ones hold one run each. Section 6 has every run.

**The picture.** The share of a scheme is a product:

    scheme / friction = (wind speed × cell size / viscosity) × (a number set by the pattern of the wind on the grid)

- In the full model the first factor is 10 in the dry box and 1.2 in the rainy one, and that is why the shares of the upwind-biased schemes are 5
  to 7 times smaller with rain. That holds for the total: along z and along x and y the pattern changes too, in opposite senses. In the
  hydrostatic model the slower wind is not enough even for the total.
- In dry air the hydrostatic model has a w four times faster than the full one, but that is not where its loss is. `upwind3` takes 26 of its 27 %
  while u and v are carried *along x and y*, by horizontal winds no faster than in the full model. Their pattern is rougher.

Section 3 shows both.

Statements below are marked *identity* (true by construction), *measured* or *conjecture*.

The model also carries any number of passive tracers (`BoussinesqState.tracers`), which diffuse as heat does and do not pass through the plates.
They act on nothing, so they change no number on this page.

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
that jumps where w changes sign (section 5). But the dry runs speak against that cause: their faces jump in the same way, and their error falls 7
to 26 times. It remains a *conjecture*. (Third order would give 8. More than that means that errors of opposite sign cancel, and two steps cannot
tell the one from the other.) The shares are sums of a computed term, not gaps, so this error does not enter them.

**Scheme by scheme.** *Measured*, except where marked. A difference counts as real if it is clearly larger than the ranges in the table.

- `centred2` takes nothing out (*identity*). That does not make it the most accurate: a closed budget says nothing about the flow.
- `centred4` takes or gives about 1 % or less. It has no upwind part, and nothing fixes the sign of what it does.
- `upwind5` takes least of the upwind-biased schemes in all four columns, and in the hydrostatic rainy case it *puts in* 0.6 %, in all six
  halves.
- `weno5z` takes 1.7 times as much as `upwind5` in the full dry model and 2.1 times in the hydrostatic one, where it takes most of all. In the
  full rainy case it takes 1.3 % in each of three runs and `upwind5` 1.0 to 1.1 %, but the halves of the runs overlap.
- `upwind3` takes most in the full dry model. In the hydrostatic rainy one its share varies from 0.1 to 1.8 % from one half to another, so only
  "small" can be said.
- With `upwind3` the monotone limiter makes no difference that these runs can establish. It acts on b and q, not on the winds. In dry air the
  share is 0.4 points higher in the full model and 1.4 lower in the hydrostatic one, from one run each.

**A loss can be negative.** An upwind-biased face value is a centred one of higher order plus a part that damps. The centred part does work of
either sign ([design](superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md), §8, and `loss_sign.py` there). In the hydrostatic rainy
runs `centred4`, which has no damping part, and `upwind5` put in about the same, 0.6 %. The budgets close all the same.

**Closed budgets do not say which run is right.** In the full dry model Nu is 9.7 with both centred schemes and 11.1 to 11.4 with the others; in
the hydrostatic one 17.7 against 16.7 to 17.4. In each run the plate and the work of buoyancy give the same Nu to 0.1. Which value is nearer the
truth needs a resolved run, which is not here. Section 4 has a series of finer grids in two dimensions.

## 3. Wind speed and pattern

The loss to a scheme is cubic in the wind and friction is quadratic and proportional to ν. Upwinding looks only at the sign of the wind, and the
weights of `weno5z` do not change when the wind is multiplied by a number. So for a fixed pattern on the grid the share is proportional to speed
× cell size / ν. This is an *identity*, and the code above checks it: twice the wind, exactly twice the share.

*Measured*, for `upwind3` (root mean squares, all three winds in both models; the kinetic energy of the hydrostatic model leaves w out):

| | u and v | w | all three | speed × cell size / ν | share (%) | share over the factor |
|---|---|---|---|---|---|---|
| dry, full | 0.173 | 0.166 | 0.239 | 10.0 | 10.8 | 1.1 |
| dry, hydrostatic | 0.139 | 0.735 | 0.748 | 31.2 | 27.0 | 0.9 |
| dilute, full | 0.017 | 0.011 | 0.020 | 1.2 | 1.6 | 1.4 |
| dilute, hydrostatic | 0.019 | 0.031 | 0.036 | 2.1 | 0.5 | 0.2 |

**Rain or not.**

- *Full model.* The wind is 12 times slower in the rainy case and ν 1.4 times smaller, so the first factor falls 8.5 times. The share of
  `upwind3` falls 6.7 times, that of `upwind5` 5.1 and that of `weno5z` 7.0. So the first factor alone more than accounts for the fall, and the
  pattern takes some of it back. That holds for the total only. For `upwind3`, w over ν falls 10.6 times but the part of the loss in z (next
  table) only 4.1 times; the speed of u and v over ν falls 7.4 times but the part in x and y 18 times. So relative to the wind that carries, the
  part in z is 2.6 times larger with rain and that in x and y 2.4 times smaller.
- *Hydrostatic model.* The first factor falls 15 times, but the share of `upwind3` 56 times and that of `weno5z` 26 times, and the share of
  `upwind5` changes sign. No speed can change a sign, so the pattern has its part.

**Hydrostatic or not, in dry air.** The last column seems to say that the fast w explains the larger loss. It does not, because one speed for all
directions hides where the loss is. The loss is a sum over faces, of the flux of wind × (the mean of the two neighbours − the face value) × (the
difference between them) / cell size. So it splits into what the scheme takes while winds are carried along z, and along x and y
(`loss_by_direction` in the script). The two parts add up to the loss in the ledger, to 10⁻¹² of friction in every snapshot of every run
(*identity*). *Measured*, in % of friction:

| scheme | dry, full: z | x and y | dry, hydrostatic: z | x and y | dilute, full: z | x and y | dilute, hydrostatic: z | x and y |
|---|---|---|---|---|---|---|---|---|
| centred4 | 0.5 | 0.2 | 0.0 | 1.1 | 0.3 | −0.1 | 0.0 | −0.7 |
| upwind5 | 3.6 | 1.8 | 0.9 | 17.1 | 1.1 | 0.0 | 0.9 | −1.6 |
| weno5z | 5.4 | 3.8 | 1.5 | 37.2 | 1.2 | 0.1 | 1.0 | 0.4 |
| upwind3 | 5.3 | 5.5 | 1.1 | 25.9 | 1.3 | 0.3 | 1.1 | −0.6 |
| upwind3, monotone b and q | 5.6 | 5.5 | 1.1 | 24.5 | 1.3 | 0.3 | 1.0 | −0.7 |

(From a snapshot per time unit, so the parts add up to the shares only within 0.2.)

- **The fast w takes out little.** In the hydrostatic model the part in z is proportional to w at a fixed pattern of u and v (*identity*). With w
  four times faster than in the full model, it is still at most 1.5 % of friction.
- **The loss is in x and y,** for every scheme, and there the winds that carry are u and v: 0.14 in the hydrostatic model, 0.17 in the full one.
  The part is four to ten times larger in the hydrostatic model. That does not compare like with like: loss and friction include those of w in
  the full model and not in the hydrostatic one. For u and v alone, this loss over their friction is proportional to their speed at a
  fixed pattern (*identity*), so it would not grow. In the cube of the next table it is 7 times larger, at the same speed of 0.14. So it is the
  pattern.
- **The energy put in, in the hydrostatic rainy case, also comes from x and y.** The part in z is positive for every scheme.

**What is different in the pattern?** *Measured*, in the cube of section 4 with `upwind3`: the mean square difference of u and v between
neighbouring cells, over their mean square. The value for x and y is the sum of two directions, that for z is one direction.

| | neighbours in x and y | neighbours in z | loss from u and v alone in x and y; in z (% of all friction) | the same (% of the friction of u and v) |
|---|---|---|---|---|
| full | 0.17 | 0.13 | 2.2; 2.9 | 3.6; 4.8 |
| hydrostatic | 0.76 | 0.04 | 26.0; 1.1 | 26.0; 1.1 |

In the full cube u and v carry 61.5 % of the friction and w the rest. The friction of the hydrostatic model has no part of w (*identity*), so only
the last column divides by the same thing in both rows: 26.0 against 3.6 is 7 times, where 26.0 against 2.2 would be 12.

The hydrostatic winds are 4.6 times rougher along x and y and 3.4 times smoother along z. The loss of an upwind-biased scheme grows with such
differences, and the two columns change in the same sense in both directions. *Conjecture:* this roughness is what makes the loss large, and it
is there because w has no inertia, so that short waves grow fastest (design, §8). The first half was not tested by changing the roughness alone,
and the second half was not tested here.

**The hydrostatic model is not always the harder test.** In the rainy case `upwind5` goes from taking 1.1 % to giving 0.6 %, `weno5z` stays the
same within its range, and `upwind3` scatters too much to say.

**Rayleigh number.** Four times Ra doubles 1/ν, so the same wind would double the share. *Measured*, in the cube with `upwind3`, full model, it
grows 3.0 and 2.6 times although the wind gets slightly slower. So the pattern changes too:

| Ra | share (%) | speed × cell size / ν | share over the factor |
|---|---|---|---|
| 2.5×10⁵ | 3.4 (3.3 to 3.4) | 4.9 | 0.7 |
| 10⁶ | 10.1 (9.5 to 10.9) | 9.3 | 1.1 |
| 4×10⁶ | 26.5 (25.2 to 27.8) | 17.0 | 1.6 |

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
0.0077).

**The faces next to the plates explain a part at most.** *Measured* in the full cube, with the values of b, of the winds or of both extrapolated
beyond the plates (`extrapolate` of the configuration, section 5). With `upwind3` that makes the first face next to a plate centred when the flow
leaves the plate (*identity*), as in the prototype. Shares in %, with those of the halves in brackets:

| extrapolated | start 0 | its part in z | start 1 | its part in z |
|---|---|---|---|---|
| nothing | 10.1 (9.5 to 10.9) | 4.7 | 8.8 (8.5 to 9.1) | 4.1 |
| b | 10.0 (9.9 to 10.1) | 4.8 | | |
| winds | 9.1 (8.9 to 9.3) | 3.9 | | |
| b and winds | 9.1 (8.8 to 9.3) | 3.6 | 8.3 (8.2 to 8.3) | 3.4 |

The faces of the winds matter and those of b do not. They take away 1.0 point from one start and 0.5 from the other, out of the 2.5 between the
two codes, and all of it from the part in z. Another start of the same model changes the share by 1.3. So one run of each does not show that the
two codes differ by more than their starts do. In the hydrostatic cube the share goes from 27.1 to 26.8, its part in z from 1.1 to 0.6.

The heat flux changes more. With b and the winds extrapolated, Nu at the lower plate falls from 12.3 to 11.6 and from 14.0 to 12.0 in the two
starts, and from 16.6 to 15.3 in the hydrostatic cube; with b alone from 12.3 to 11.1. That air leaves the plates with too much buoyancy
on the default faces would do this (*conjecture*).

**On a coarse grid the default faces make the heat flux too large, in two dimensions.** On fine grids all face values must give the same Nu, so
refining tells which is nearer on a coarse one. *Measured* at Ra = 10⁶ and Pr = 1 in a box twice as long as deep, Nu at the lower plate over 60 time
units after 60 of spin-up, with the range of its quarters:

| scheme, extrapolated | 24 levels | 48 levels | 96 levels |
|---|---|---|---|
| centred2, nothing | 7.9 (7.7 to 8.1) | 7.7 (7.5 to 7.8) | 8.3 (8.0 to 8.5) |
| upwind3, nothing | 11.0 (10.7 to 11.1) | 8.1 (8.1 to 8.2) | 7.9 (7.6 to 8.1) |
| upwind3, b | 8.7 (8.0 to 9.5) | 8.6 (8.5 to 8.7) | 7.8 (7.6 to 8.1) |
| upwind3, b and winds | 8.2 (7.6 to 8.9) | 7.8 (7.6 to 8.0) | 7.9 (7.6 to 8.1) |

On 96 levels the three choices with `upwind3` agree. On 24 the default is about 3 above that, and with b and the winds extrapolated `upwind3` is
within 0.4. This is one run each, and on 96 levels Nu still falls from the first quarter to the last, so a difference of about 0.5, such as that of
`centred2` on 96 levels, means nothing here. In three dimensions there is no such series. That the 11.1 of `upwind3` in section 2 is too large as
well is a *conjecture*.

## 5. What a closed budget does not show: weak flow below onset

Convection between no-slip plates starts at Ra = 1708. At Ra = 1600 a disturbance must die out. With centred faces and no limiter it does. With
upwind faces, or with the monotone limiter on centred ones, a weak flow stays, and the budgets close all the same.

**The jump** (*identity*, while b is a straight line in z). Centred face values are then exact. Those of the upwind-biased schemes are too,
whichever side they are taken from, except on two faces: the first above the lower plate and the first below the upper one. Air that enters the
cell at the plate through them brings the exact value. Air that leaves this cell carries the value of its centre, half a cell away: too warm at
the lower plate, where the air rises, and too cold at the upper one, where it sinks. So the buoyancy force on these faces has an extra part, the
drop of b over half a cell. It appears only when air leaves the plate, it always points along w, and it does not get smaller with w. The monotone
limiter gives centred faces the same jump: it makes b uniform in the cell next to the plate, so that the air leaves with the value of the centre.

**What it does** (*mechanism*, tested by exchange). A force along the motion that does not weaken with it can hold up a flow against friction,
however weak that flow is. *Measured* on 16 levels: with `centred2` for b and `upwind3` for the winds the flow dies out as with `centred2` for
both; with `upwind3` for b and `centred2` for the winds it reaches the same energy as with `upwind3` for both. So the faces of b keep it alive.
And of these it is the two next to the plates. Exchanged alone, for b alone, in the same rolls at t = 150:

| scheme | b on the two faces, where the air leaves the plate | kinetic energy |
|---|---|---|
| upwind3 | value of the cell (the default) | 3.6×10⁻⁶, growing |
| upwind3 | mean of the two neighbours | 7×10⁻²⁰, dying out |
| centred2 | mean of the two neighbours (the default) | 4×10⁻²⁰, dying out |
| centred2 | value of the cell | 2.9×10⁻⁶, growing |

**What removes it.** `BoussinesqConfig(extrapolate=("b",))` extrapolates b linearly beyond the plates and leaves the stencil as it is
(`walls="extrapolate"` of `climt_fv.face_value`). The values on these faces are then exact for a straight line, with the monotone limiter too.
*Measured* growth rates at Ra = 10⁴ on 32 levels, of a wave of 10⁻⁶ in b:

| | full | hydrostatic |
|---|---|---|
| linear theory | 0.338 | 1.187 |
| centred2 | 0.339 | 1.191 |
| upwind3, b extrapolated | 0.340 | 1.193 |
| upwind3 | 0.364 | none (−0.4): the weak flow has taken over |

**What it costs.** Next to the plates the limiter no longer holds its bounds, because a minimum there goes on beyond the plate and is not seen as one.
For b that is the price of the right buoyancy. For vapour, which must not become negative, keep the default. So the choice is made field by field, and
the default extrapolates nothing.

The largest acceleration of w, for a roll of a given speed in the conducting state:

```python
from dataclasses import replace


def acceleration(scheme, limiter, speed, extrapolate=()):
    config, params, state = cases.rolls(1600, wavenumber=3.117, levels=16, scheme=scheme)
    config = replace(config, limiter=limiter, extrapolate=extrapolate)
    moving = run(state, config, params, 0.01, 1).state
    factor = speed / np.max(moving.w)
    straight = state.b.mean(axis=-1, keepdims=True) + 0 * state.b
    weak = moving._replace(u=factor * moving.u, w=factor * moving.w, b=straight)
    return np.max(abs(tendency(weak, config, params).w))


assert acceleration("centred2", None, 1e-8) < 1.1e-4 * acceleration("centred2", None, 1e-4)  # follows the wind
for scheme, limiter in (("upwind3", None), ("upwind5", None), ("weno5z", None), ("centred2", "monotone")):
    for speed in (1e-4, 1e-8):
        assert 0.006 < acceleration(scheme, limiter, speed) < 0.008  # does not
    assert acceleration(scheme, limiter, 1e-8, ("b",)) < 1.1e-4 * acceleration(scheme, limiter, 1e-4, ("b",))  # does again
```

*Measured* kinetic energy, from a wave of 10⁻⁸ in b in the same rolls (too long to run here):

| levels | centred2, t = 150 | upwind3, t = 150 | later |
|---|---|---|---|
| 16 | 4×10⁻²⁰, dying out | 3.6×10⁻⁶, growing | 4.95×10⁻⁶ at t = 600, levelling off |
| 32 | 9×10⁻²¹, dying out | 7.9×10⁻⁹, growing | 8.98×10⁻⁹ at t = 400, levelling off |

On 16 levels `upwind5` and `weno5z` reach 3.6×10⁻⁶ at t = 150 too. With the monotone limiter `centred2` reaches 2.9×10⁻⁶ at t = 150
and `centred4` 3.6×10⁻⁶, both growing.

The flow is weak and, with `upwind3`, shrinks fast with the spacing. But the onset of convection is not defined at small amplitude with upwind faces
or with the monotone limiter, unless b is extrapolated: compare with linear theory on such faces, or on centred ones without a limiter.

## 6. Every run

The dry box has Ra = 10⁶ on 24 × 48 × 48 cells, twice as wide as deep, with 40 time units of spin-up and 40 of averages. The dilute one is the
two-dimensional Rainy-Bénard model of Vallis, Parker and Tobias (2019) at Ra = 2×10⁶ and γ = 0.38, on 24 × 96 cells, four times as long as deep,
with 150 and 100. Pr = 1, and all plates are no-slip.

If the wind outgrows the time step, a run starts again with half of it. Only the hydrostatic dry runs did: once, and twice for `centred4`. None
failed. "Start" numbers the initial noise. Shares are fractions here, not %. The energy error is that of 5 more time units from the end of the
averages, with the step dt and with dt/2, over the friction in that time. The smallest q is that of a snapshot in every time unit; the upper
plate holds 0.050.

Made at commit `83e2dcf`. One line of the table is one call. A dry run took 4 to 21 minutes and a dilute one 12 to 39 seconds, on a laptop that
was busy with other work:

```bash
PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --rung RUNG --scheme SCHEME [--limiter monotone] \
    [--hydrostatic] [--start N] [--extrapolate b winds]
PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --table
```

RUNG is `boussinesq-dry` or `boussinesq-dilute`. The numbers are kept in `debug_data/benard/results.jsonl`, which is not in the repository. The
cubes of sections 3 and 4 are `measure(*cases.box(ra, aspect=1), 65, 40, 40, 5)` with the script's `measure`, and with `hydrostatic=True` in
`box` and 130 steps per time unit for the hydrostatic one. Those with extrapolated values have `extrapolate` replaced in the configuration, and
start 1 is `seed=1` of `box`. The prototype's is `python boussinesq_runs.py cube full upwind 1e6 .01`, and `cube
hydrostatic`. The differences between neighbours are those of u and v in the snapshots of one more such run, and the loss from u and v alone is
`loss_by_direction` of them with `hydrostatic=True` in the configuration; their friction is that in the ledger of `tendency`, configured in the same
way. The series of finer grids in section 4 is
`scripts/experiments/benard_heat_flux.py LEVELS SCHEME [--extrapolate b winds]`. The rolls of section 5 ran with 29 and 104 steps per time unit on 16
and 32 levels.

| rung | model | scheme | cells | start | scheme/friction | its halves | Nu lower | Nu work | Nu friction | its parts in z, in x and y | rms u, v, w | kinetic energy, halves | energy error/friction at dt, dt/2 | heat error | water error | smallest q | dt | restarts | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dry | full | centred2 | 24 | 0 | -0.0000 | -0.0000, -0.0000 | 9.703 | 9.791 | 9.780 | +0.0000, +0.0000 | 0.0973, 0.14, 0.161 | 2.69e-02, 2.80e-02 | -6.5e-06, -7.6e-07 | 1e-15 | – | – | 0.0154 | 0 | 258 |
| dry | full | centred4 | 24 | 0 | +0.0070 | +0.0078, +0.0063 | 9.670 | 9.648 | 9.641 | +0.0050, +0.0020 | 0.138, 0.102, 0.164 | 2.89e-02, 2.76e-02 | -6.2e-06, -6.7e-07 | 1e-15 | – | – | 0.0154 | 0 | 275 |
| dry | full | upwind3 | 24 | 0 | +0.1076 | +0.1078, +0.1074 | 11.096 | 10.997 | 10.060 | +0.0528, +0.0548 | 0.124, 0.12, 0.166 | 2.86e-02, 2.87e-02 | -5.2e-06, -7.3e-07 | -3e-15 | – | – | 0.0154 | 0 | 254 |
| dry | full | upwind3 monotone | 24 | 0 | +0.1111 | +0.1081, +0.1142 | 11.271 | 11.375 | 10.236 | +0.0557, +0.0554 | 0.143, 0.106, 0.169 | 3.12e-02, 2.90e-02 | -4.7e-06, -4.8e-07 | 3e-15 | – | – | 0.0154 | 0 | 236 |
| dry | full | upwind5 | 24 | 0 | +0.0537 | +0.0522, +0.0551 | 11.106 | 11.190 | 10.599 | +0.0356, +0.0182 | 0.117, 0.136, 0.17 | 3.02e-02, 3.09e-02 | -9.0e-06, -1.0e-06 | -3e-15 | – | – | 0.0154 | 0 | 326 |
| dry | full | weno5z | 24 | 0 | +0.0916 | +0.0906, +0.0925 | 11.440 | 11.336 | 10.545 | +0.0539, +0.0377 | 0.108, 0.156, 0.177 | 3.33e-02, 3.39e-02 | -4.3e-06, -2.1e-07 | 1e-15 | – | – | 0.0154 | 0 | 477 |
| dry | hydrostatic | centred2 | 24 | 0 | +0.0000 | +0.0000, +0.0000 | 17.742 | 17.749 | 17.742 | +0.0000, +0.0000 | 0.0943, 0.0895, 0.882 | 8.38e-03, 8.52e-03 | -3.3e-06, -4.1e-07 | 9e-16 | – | – | 0.0077 | 1 | 715 |
| dry | hydrostatic | centred4 | 24 | 0 | +0.0111 | +0.0110, +0.0113 | 17.738 | 17.735 | 17.543 | +0.0003, +0.0111 | 0.0949, 0.0872, 0.879 | 8.41e-03, 8.21e-03 | -5.8e-07, -7.1e-08 | 1e-14 | – | – | 0.0038 | 2 | 1230 |
| dry | hydrostatic | upwind3 | 24 | 0 | +0.2702 | +0.2687, +0.2718 | 16.677 | 16.673 | 13.350 | +0.0107, +0.2592 | 0.0968, 0.0996, 0.735 | 9.60e-03, 9.70e-03 | -1.1e-06, -6.8e-08 | 4e-15 | – | – | 0.0077 | 1 | 534 |
| dry | hydrostatic | upwind3 monotone | 24 | 0 | +0.2565 | +0.2591, +0.2539 | 16.762 | 16.781 | 13.554 | +0.0110, +0.2446 | 0.104, 0.0998, 0.734 | 1.05e-02, 1.03e-02 | -8.2e-07, -5.7e-08 | -2e-15 | – | – | 0.0077 | 1 | 620 |
| dry | hydrostatic | upwind5 | 24 | 0 | +0.1798 | +0.1816, +0.1781 | 17.354 | 17.350 | 14.856 | +0.0087, +0.1712 | 0.0922, 0.108, 0.773 | 1.02e-02, 9.97e-03 | -3.0e-06, -3.3e-07 | 5e-16 | – | – | 0.0077 | 1 | 716 |
| dry | hydrostatic | weno5z | 24 | 0 | +0.3860 | +0.3859, +0.3860 | 16.742 | 16.721 | 12.359 | +0.0148, +0.3718 | 0.107, 0.0892, 0.689 | 9.60e-03, 9.74e-03 | -8.9e-07, -3.5e-08 | 5e-15 | – | – | 0.0077 | 1 | 1093 |
| dilute | full | centred2 | 24 | 0 | -0.0000 | -0.0000, -0.0000 | 2.236 | – | – | +0.0000, +0.0000 | 0.0164, 0, 0.0118 | 2.03e-04, 2.07e-04 | +1.4e-06, +3.6e-07 | -8e-17 | -7e-16 | 0.051 | 0.0233 | 0 | 20 |
| dilute | full | centred4 | 24 | 0 | +0.0015 | +0.0011, +0.0017 | 2.207 | – | – | +0.0031, -0.0016 | 0.0131, 0, 0.0112 | 1.09e-04, 1.88e-04 | -4.1e-07, -8.2e-08 | -2e-17 | 2e-16 | 0.051 | 0.0233 | 0 | 20 |
| dilute | full | centred4 | 24 | 1 | +0.0019 | +0.0020, +0.0019 | 2.230 | – | – | +0.0030, -0.0011 | 0.017, 0, 0.0113 | 2.02e-04, 2.13e-04 | -7.5e-10, -5.1e-10 | 2e-16 | -4e-16 | 0.050 | 0.0233 | 0 | 16 |
| dilute | full | centred4 | 24 | 2 | +0.0020 | +0.0021, +0.0019 | 2.218 | – | – | +0.0032, -0.0012 | 0.0171, 0, 0.0116 | 2.16e-04, 2.10e-04 | -1.1e-09, -5.9e-10 | 3e-16 | -8e-16 | 0.050 | 0.0233 | 0 | 14 |
| dilute | full | upwind3 | 24 | 0 | +0.0159 | +0.0171, +0.0148 | 2.198 | – | – | +0.0131, +0.0029 | 0.0161, 0, 0.0106 | 1.77e-04, 1.95e-04 | +1.6e-05, +7.0e-06 | -6e-16 | 1e-15 | 0.050 | 0.0233 | 0 | 19 |
| dilute | full | upwind3 | 24 | 1 | +0.0160 | +0.0165, +0.0155 | 2.223 | – | – | +0.0127, +0.0032 | 0.0167, 0, 0.0111 | 1.95e-04, 2.07e-04 | +9.7e-06, +4.3e-06 | 6e-16 | -2e-15 | 0.050 | 0.0233 | 0 | 14 |
| dilute | full | upwind3 | 24 | 2 | +0.0162 | +0.0168, +0.0156 | 2.211 | – | – | +0.0131, +0.0031 | 0.0169, 0, 0.0114 | 2.07e-04, 2.06e-04 | +5.4e-05, +2.2e-05 | 1e-15 | -2e-15 | 0.050 | 0.0233 | 0 | 14 |
| dilute | full | upwind3 monotone | 24 | 0 | +0.0164 | +0.0131, +0.0189 | 2.219 | – | – | +0.0130, +0.0034 | 0.0141, 0, 0.0104 | 1.38e-04, 1.69e-04 | +6.3e-05, +2.8e-05 | 4e-16 | -1e-15 | 0.050 | 0.0233 | 0 | 28 |
| dilute | full | upwind3 monotone | 24 | 1 | +0.0166 | +0.0164, +0.0168 | 2.228 | – | – | +0.0131, +0.0035 | 0.0178, 0, 0.0112 | 2.03e-04, 2.40e-04 | +7.9e-05, +2.6e-05 | 9e-17 | -6e-17 | 0.050 | 0.0233 | 0 | 38 |
| dilute | full | upwind3 monotone | 24 | 2 | +0.0163 | +0.0181, +0.0144 | 2.189 | – | – | +0.0135, +0.0028 | 0.0163, 0, 0.011 | 2.01e-04, 1.84e-04 | +6.4e-06, +2.9e-06 | -8e-16 | 1e-15 | 0.050 | 0.0233 | 0 | 22 |
| dilute | full | upwind5 | 24 | 0 | +0.0110 | +0.0113, +0.0107 | 2.195 | – | – | +0.0118, -0.0008 | 0.0151, 0, 0.0108 | 1.30e-04, 2.15e-04 | +9.7e-05, +4.2e-05 | -5e-17 | -4e-16 | 0.051 | 0.0233 | 0 | 18 |
| dilute | full | upwind5 | 24 | 1 | +0.0103 | +0.0105, +0.0101 | 2.224 | – | – | +0.0105, -0.0002 | 0.0168, 0, 0.0112 | 1.99e-04, 2.09e-04 | +5.3e-05, +2.1e-05 | -2e-16 | -4e-16 | 0.050 | 0.0233 | 0 | 27 |
| dilute | full | upwind5 | 24 | 2 | +0.0104 | +0.0106, +0.0102 | 2.215 | – | – | +0.0106, -0.0002 | 0.0168, 0, 0.0113 | 2.02e-04, 2.08e-04 | +5.8e-05, +2.6e-05 | 7e-17 | -2e-15 | 0.050 | 0.0233 | 0 | 16 |
| dilute | full | weno5z | 24 | 0 | +0.0129 | +0.0135, +0.0123 | 2.214 | – | – | +0.0118, +0.0011 | 0.0164, 0, 0.0112 | 1.94e-04, 1.99e-04 | +8.1e-06, +3.7e-06 | -3e-16 | -4e-16 | 0.050 | 0.0233 | 0 | 37 |
| dilute | full | weno5z | 24 | 1 | +0.0134 | +0.0156, +0.0103 | 2.183 | – | – | +0.0130, +0.0004 | 0.016, 0, 0.0105 | 2.14e-04, 1.52e-04 | +3.1e-05, +1.4e-05 | 6e-17 | 3e-16 | 0.050 | 0.0233 | 0 | 38 |
| dilute | full | weno5z | 24 | 2 | +0.0130 | +0.0135, +0.0124 | 2.194 | – | – | +0.0122, +0.0008 | 0.0147, 0, 0.0114 | 2.13e-04, 1.33e-04 | +3.3e-05, +1.4e-05 | 9e-16 | -4e-16 | 0.051 | 0.0233 | 0 | 31 |
| dilute | hydrostatic | centred2 | 24 | 0 | +0.0000 | +0.0000, +0.0000 | 2.344 | – | – | +0.0000, +0.0000 | 0.018, 0, 0.0294 | 1.61e-04, 1.62e-04 | -6.8e-06, -1.4e-06 | 1e-16 | 5e-16 | 0.051 | 0.0233 | 0 | 15 |
| dilute | hydrostatic | centred4 | 24 | 0 | -0.0055 | -0.0054, -0.0057 | 2.347 | – | – | +0.0005, -0.0075 | 0.0182, 0, 0.0303 | 1.73e-04, 1.59e-04 | -1.7e-06, -4.1e-07 | -4e-16 | 3e-16 | 0.051 | 0.0233 | 0 | 13 |
| dilute | hydrostatic | centred4 | 24 | 1 | -0.0058 | -0.0051, -0.0063 | 2.368 | – | – | +0.0005, -0.0059 | 0.0185, 0, 0.0298 | 1.41e-04, 2.03e-04 | -3.4e-07, -8.4e-08 | -3e-16 | 6e-16 | 0.051 | 0.0233 | 0 | 14 |
| dilute | hydrostatic | centred4 | 24 | 2 | -0.0053 | -0.0055, -0.0052 | 2.362 | – | – | +0.0004, -0.0068 | 0.0183, 0, 0.0301 | 1.81e-04, 1.53e-04 | -5.5e-06, -1.2e-06 | 6e-16 | -1e-15 | 0.051 | 0.0233 | 0 | 12 |
| dilute | hydrostatic | upwind3 | 24 | 0 | +0.0030 | +0.0030, +0.0030 | 2.343 | – | – | +0.0105, -0.0075 | 0.0183, 0, 0.0296 | 1.69e-04, 1.66e-04 | +1.9e-04, +7.7e-05 | -2e-16 | 1e-15 | 0.051 | 0.0233 | 0 | 15 |
| dilute | hydrostatic | upwind3 | 24 | 1 | +0.0014 | +0.0013, +0.0015 | 2.294 | – | – | +0.0108, -0.0096 | 0.0183, 0, 0.0319 | 1.82e-04, 1.52e-04 | +3.4e-04, +1.2e-04 | -2e-16 | -9e-16 | 0.051 | 0.0233 | 0 | 14 |
| dilute | hydrostatic | upwind3 | 24 | 2 | +0.0101 | +0.0027, +0.0178 | 2.327 | – | – | +0.0106, -0.0020 | 0.0191, 0, 0.0323 | 2.24e-04, 1.41e-04 | +9.0e-05, +3.8e-05 | -5e-16 | 8e-17 | 0.051 | 0.0233 | 0 | 12 |
| dilute | hydrostatic | upwind3 monotone | 24 | 0 | +0.0029 | +0.0028, +0.0029 | 2.347 | – | – | +0.0106, -0.0084 | 0.0184, 0, 0.0293 | 1.71e-04, 1.67e-04 | +1.8e-04, +7.4e-05 | 4e-16 | -7e-16 | 0.051 | 0.0233 | 0 | 26 |
| dilute | hydrostatic | upwind3 monotone | 24 | 1 | +0.0030 | +0.0024, +0.0036 | 2.345 | – | – | +0.0104, -0.0070 | 0.0183, 0, 0.029 | 1.67e-04, 1.69e-04 | +1.4e-04, +5.8e-05 | 3e-17 | -3e-16 | 0.051 | 0.0233 | 0 | 20 |
| dilute | hydrostatic | upwind3 monotone | 24 | 2 | +0.0036 | +0.0085, -0.0017 | 2.243 | – | – | +0.0103, -0.0067 | 0.0192, 0, 0.0272 | 1.83e-04, 1.86e-04 | +1.8e-04, +7.1e-05 | -3e-16 | 2e-15 | 0.051 | 0.0233 | 0 | 19 |
| dilute | hydrostatic | upwind5 | 24 | 0 | -0.0066 | -0.0072, -0.0061 | 2.336 | – | – | +0.0088, -0.0144 | 0.0182, 0, 0.0299 | 1.58e-04, 1.75e-04 | +8.9e-05, +2.7e-05 | 9e-17 | 9e-18 | 0.051 | 0.0233 | 0 | 17 |
| dilute | hydrostatic | upwind5 | 24 | 1 | -0.0063 | -0.0065, -0.0061 | 2.342 | – | – | +0.0089, -0.0154 | 0.0183, 0, 0.0295 | 1.67e-04, 1.66e-04 | +1.3e-04, +5.5e-05 | -5e-16 | 3e-15 | 0.051 | 0.0233 | 0 | 14 |
| dilute | hydrostatic | upwind5 | 24 | 2 | -0.0063 | -0.0070, -0.0055 | 2.358 | – | – | +0.0090, -0.0171 | 0.0188, 0, 0.0308 | 2.06e-04, 1.49e-04 | +3.0e-03, +1.0e-03 | -2e-16 | -5e-16 | 0.051 | 0.0233 | 0 | 14 |
| dilute | hydrostatic | weno5z | 24 | 0 | +0.0148 | +0.0148, +0.0148 | 2.347 | – | – | +0.0101, +0.0040 | 0.018, 0, 0.0299 | 1.59e-04, 1.67e-04 | +1.6e-04, +4.2e-05 | -3e-16 | -1e-15 | 0.051 | 0.0233 | 0 | 31 |
| dilute | hydrostatic | weno5z | 24 | 1 | +0.0149 | +0.0139, +0.0158 | 2.352 | – | – | +0.0103, +0.0049 | 0.018, 0, 0.0295 | 1.74e-04, 1.51e-04 | +8.0e-05, +2.7e-05 | 2e-16 | 7e-16 | 0.051 | 0.0233 | 0 | 28 |
| dilute | hydrostatic | weno5z | 24 | 2 | +0.0142 | +0.0147, +0.0137 | 2.363 | – | – | +0.0104, +0.0033 | 0.0184, 0, 0.0276 | 1.62e-04, 1.75e-04 | +1.5e-04, +5.0e-05 | -1e-16 | 3e-16 | 0.051 | 0.0233 | 0 | 23 |

## 7. What is not shown

- **Convergence with resolution.** Everything is on 24 levels. The shares belong to that grid, not to the schemes alone.
- **High Rayleigh number.** Nothing here goes beyond Ra = 4×10⁶, where viscosity still takes four times as much as `upwind3`.
- **Significance of small differences.** In dry air there is one run per entry, averaged over 40 time units, and its two halves are not
  independent of its initial state. The rainy cases show why that matters: the first run of `upwind3`, hydrostatic, gives 0.30 % in both halves,
  and another start gives 0.3 and 1.8 %.
- **Variance of b and q.** The faces, and the limiter above all, also remove or add variance of the scalars. The model does not record it.
- **Three-dimensional rain.** The rainy case is two-dimensional.
- **Geometry, rotation, compressibility and water that is not dilute.** The rungs that follow in the
  [design](superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md) add the last two.
