# Angular momentum on the sphere: the poles, the filter, noise and thin layers

[`horizontal_grids.md`](horizontal_grids.md) (section 5) and [`dycore_equations.md`](dycore_equations.md) (section 6) derive a scheme that
carries angular momentum and conserves it together with energy. Both leave the same things untested: the polar filter, long runs near
the grid scale, and which of their two treatments of the row next to the pole to use. This page tests them, in shallow water and in the 3-D
prototype.

**The answer.** The scheme is usable, with four conditions:

| Condition | If it is not met | Section |
|---|---|---|
| Next to the poles, balance v² with one **sum around the pole**, not with weights by edge length | false heating of ±8 K/day at 1° for 30 m/s over the pole, growing as W³/Δφ | 2 |
| Filter the momentum tendencies as **mass × acceleration**, and the **velocity** before it carries mass (chosen 2026-12-24) | a torque, or work that has to be returned as heat. What it costs: the time step falls as Δ², to 28 s at 1° for 60 m/s over the pole | 3 |
| Use **upwind-biased** face values, as the equation-set spec allows | grid-scale noise; a transonic layer empties, with or without the filter | 4 |
| In any vector-invariant model on the sphere, average h to corners **by area** | thin layers under a jet blow up in 20–30 days | 5 |

With all of them, the 3-D prototype keeps energy and angular momentum to round-off in space for all four models, with the filter on.

The code blocks run from top to bottom in one Python session (`tests/test_docs.py`; they need JAX). The tables come from
[`gate.py`](superpowers/specs/evidence/2026-12-23-sphere-gate/gate.py), and each caption names its command. The shallow-water schemes are in
[`sphere.py`](superpowers/specs/evidence/2026-12-23-sphere-gate/sphere.py), the 3-D one in
[`scheme.py`](superpowers/specs/evidence/2026-12-23-discrete-budgets/scheme.py).

```python
import sys

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sy

sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-23-sphere-gate")     # run from the repository root
import gate
import sphere


def zero(expression):
    return sy.simplify(sy.expand(expression)) == 0
```

## 1. Both budgets, with the filter

R = r cos φ is the distance from the axis, a = R(u + ΩR) the angular momentum per unit mass, M the mass of a cell, and S the polar filter. S is
symmetric along a row and keeps the row's sum. "Exact" means zero up to round-off on random numbers in every cell.

```python
def budgets(form, **options):
    model, y = gate.rough(form, **options)
    y_t = model.tendency(y)
    return abs(sphere.rate(model.energy, y, y_t)), abs(sphere.rate(model.angular_momentum, y, y_t))


assert max(budgets("am")) < 1e-13 and max(budgets("am", filtered="wind")) < 1e-13
energy, torque = budgets("am", filtered="flux")
assert torque < 1e-13 and energy > 1e-3                             # section 3 says where that energy goes
energy, torque = budgets("energy", filtered="flux")
assert energy < 1e-13 and torque > 1e-3                             # the vector-invariant form
```

## 2. Next to the pole: a sum around it, not weights

The two pages agree on two repairs, the face value of a and the zonal flux in the polar row. They differ on the third, for v². The outer edge of a
polar cell is twice as long as the cell is wide at its centre, and the edge at the pole has length zero.

- *Weights by edge length* (`dycore_equations.md`): the kinetic energy of a polar cell holds ½v₁², the full value.
- *A sum around the pole* (`horizontal_grids.md`): the cell holds ¼v₁², which leaves a spurious force ¼v₁² at each edge. It is replaced by
  v₁ Σ P·¼v₁² / Σ P v₁, with P the mass flux toward the pole and sums over longitude. That does the same work and vanishes for uniform flow.

*Changed on 2026-12-27.* With the polar filter the force is spread like the wind that carries the mass, w = P/m, with m the mass of the cell of v: it
is w Σ P·¼v₁² / Σ P w. Without the filter, w is v₁. With it, P is m times the filtered wind, and where mass and wind alternate from cell to cell
Σ P v₁ can pass through zero, for example for m ∝ 1 ± 0.6 and v₁ ∝ 1 ∓ 5. The force then had any size. Σ P w = Σ P²/m is a sum of squares. By the inequality of
Cauchy and Schwarz the force per mass is at most √(Σm/m) times the root of the mean of (¼v₁²)², weighted by mass, and the work is the same. In flow that is smooth
around the pole the two forces agree. The tables on this page were made with the old one.

**Weights leave a force with nowhere to go.** The advection of v along a row moves ¼v₁² per edge, but the weighted energy changes by ½v₁². The
difference, ¼ ∂(v₁²)/∂x, is a zonal force. It is not a difference of fluxes, so it is a torque. In the 3-D prototype the torque is replaced by a flux
form, and the work of the leftover force goes into the returned heat. For flow at speed W straight over the pole, u = −W sin λ and v = W cos λ in
a row at the distance a Δφ/2 from the axis, that heating is

```python
lam, W, radius, dphi = sy.symbols("lambda W a Delta", positive=True)
u, v = -W * sy.sin(lam), W * sy.cos(lam)
heating = u * sy.diff(v**2 / 4, lam) / (radius * dphi / 2)
assert zero(heating - W**3 * sy.sin(lam)**2 * sy.cos(lam) / (radius * dphi))
largest = heating.subs(lam, sy.atan(sy.sqrt(2)))                     # where its derivative vanishes
assert zero(sy.diff(heating, lam).subs(lam, sy.atan(sy.sqrt(2)))) and zero(largest - 2 * W**3 / (3 * sy.sqrt(3) * radius * dphi))
```

It averages to zero around the pole, but it is a local heat source of one sign at a fixed place, and **it doubles whenever the grid spacing is
halved**. The exact heating is zero. Steady flow at 30 m/s over the poles, 24 layers (`gate.py polar_heat`):

| | rows | largest ∂v/∂t (U²/a) | largest ∂u/∂t (U²/a) | false heating (K/day) | formula (K/day) |
|---|---|---|---|---|---|
| weights by edge length | 16 | 0.012 | 0.059 | 0.68 | 0.71 |
| | 32 | 0.009 | 0.031 | 1.41 | 1.43 |
| | 64 | 0.008 | 0.015 | 2.85 | 2.86 |
| sum around the pole | 16 | 0.023 | 0.070 | 0.0000 | |
| | 32 | 0.012 | 0.037 | 0.0000 | |
| | 64 | 0.008 | 0.019 | 0.0000 | |

The formula gives 8 K/day at 1° for 30 m/s, and 64 K/day for 60 m/s.

```python
def heat(weighted, repairs):
    p, U, g, (A, B, M, S, z, b) = gate.run3d.rigid(16, 3, weighted)
    t = gate.s3.tendencies(A, B, M, S, z, None, g, p, b, repairs=repairs)
    return float(abs(t["heat"] / M).max()) / float(largest.subs({W: U, radius: p.a, dphi: g.dphi}))


assert .9 < heat(True, "12") < 1.1 and heat(False, "123") < 1e-7
```

**Shallow water shows the same thing differently.** It has no heat to hide the leftover in. The only way to keep both budgets is to weight the mass
fluxes that carry v like its energy. Those are then 4/3 of the right value at the first edge, and the error that grows with resolution is back:

```python
R1, R2 = sy.Rational(1, 2), sy.Rational(3, 2)                        # rows next to the pole, in units of the edge's distance
assert (1 / R1 + 1 / R2) / 2 == sy.Rational(4, 3)
assert max(budgets("am", third="weighted")) < 1e-13                  # exact budgets do not make it accurate
assert gate.pole_errors(64, None)[1] < .6 * gate.pole_errors(32, None)[1]
assert gate.pole_errors(64, None, third="weighted")[1] > 1.9 * gate.pole_errors(32, None, third="weighted")[1] > 6
```

Largest and rms errors on the unit sphere (`gate.py accuracy`), 32 → 64 → 128 rows:

| | | ∂u/∂t, largest | ∂v/∂t, largest | ∂u/∂t, rms | ∂v/∂t, rms |
|---|---|---|---|---|---|
| Steady flow over the poles | sum around the pole | 0.037 → 0.019 → 0.009 | 0.013 → 0.007 → 0.003 | 2.4 → 0.6 → 0.2 ×10⁻³ | 1.2 → 0.4 → 0.1 ×10⁻³ |
| | weights | 0.030 → 0.015 → 0.008 | 3.4 → 6.8 → 14 | 2.0 → 0.5 → 0.1 ×10⁻³ | 0.21 → 0.21 → 0.21 |
| | vector-invariant | 0.017 → 0.009 → 0.005 | 0.012 → 0.006 → 0.003 | 1.5 → 0.4 → 0.1 ×10⁻³ | 1.1 → 0.3 → 0.1 ×10⁻³ |
| Random flows, rotation | sum around the pole | 1.4 → 1.3 → 1.1 | 0.27 → 0.24 → 0.23 | 0.038 → 0.017 → 0.008 | 0.016 → 0.006 → 0.003 |
| | vector-invariant | 1.7 → 1.6 → 1.6 | 0.29 → 0.27 → 0.26 | 0.052 → 0.024 → 0.012 | 0.016 → 0.006 → 0.003 |

In random flows the largest error, in the row next to the pole, is bounded and does not fall, as both pages say. In 3-D general flow
(`gate.py general 32`) the two treatments differ by less than 10 % in every error at 32 rows, on Earth and Titan.

**Use the sum around the pole in three dimensions too.** `scheme.tendencies(..., repairs="123")` with `Grid(..., weighted=False)` does. Its budgets are at
round-off in all 16 cases (`gate.py three_d`). The defaults of `scheme.py` are still the older choice, so that the tables of
`dycore_equations.md` stay reproducible.

## 3. The filter: three wishes that are not yet granted together

**Correction (2026-12-23).** An earlier version of this section said that three dimensions can have all three wishes below, by filtering the mass flux. That is wrong. It lengthens the
step for mass but not for entropy, which shallow water does not have. An [independent check](superpowers/specs/evidence/2026-12-23-polar-checks/README.md) found this.

The pages and the design give different rules for S. The question is what to multiply by the mass, before or after filtering.

1. **No torque.** The pressure force on a row must keep its sum: filter M δp, not δp alone.
2. **No work.** That force acts on u, so energy closes only if the mass flux is M S(u): Σ u S(M δp) = Σ M S(u) δp.
3. **A long time step.** A mass anomaly M′ in a wind W moves with the flux M′ S(W). Smooth flow over the pole passes S untouched, so this flux is not filtered
   at all, and the cells next to the pole set the time step. Only the flux S(M u) is capped.

Wishes 2 and 3 want different fluxes:

```python
k = np.random.default_rng(0)
waves = np.fft.rfft(np.eye(16), axis=0) * np.array([1., 1., .6, .4, .3, .2, .2, .1, .1])[:, None]
S = np.fft.irfft(waves, 16, axis=0)                                  # a filter on a row of 16 points
M, u_row, dp = 1 + .3 * k.random(16), k.standard_normal(16), k.standard_normal(16)
assert np.allclose(S, S.T) and np.isclose((S @ (M * dp)).sum(), (M * dp).sum())
assert np.isclose(u_row @ (S @ (M * dp)), (M * (S @ u_row)) @ dp)                    # wind filtered: work matches
assert not np.isclose(u_row @ (S @ (M * dp)), (S @ (M * u_row)) @ dp)                # flux filtered: it does not
```

Largest stable RK3 step in seconds, from the fastest eigenvalue about steady flow at speed W over the poles (`gate.py time_step Earth`, `HD`):

| | W (m/s) | 24 rows | 48 rows | 96 rows |
|---|---|---|---|---|
| Earth, waves of 300 m/s, wind filtered | 0 | 1462 | 718 | 355 |
| | 60 | 944 | 315 | **92** |
| Earth, flux filtered | 60 | 1343 | 652 | **318** |
| HD 209458b, waves of 2400 m/s, wind filtered | 0 | 2708 | 1330 | 657 |
| | 2000 | 677 | 176 | **44** |
| HD 209458b, flux filtered | 2000 | 1720 | 827 | **404** |
| √3 a Δφ Δλ / 2W, HD 209458b | 2000 | 700 | 175 | 44 |

In shallow water, with the wind filtered, the step is the one at which W crosses the first cell, √3 a Δφ Δλ / 2W. It falls as the **square** of the spacing. On Earth at 1°
with 60 m/s over the pole that is 28 s. With the flux filtered the step falls as the spacing, to about 170 s there if the table is extrapolated. On hot Jupiters, where
the day–night flow crosses the poles at km/s, the factor is 9 already at 96 rows. Filtering the advection as well but keeping M S(u) (`filtered="tendencies"`) gains almost
nothing: the limit is in the mass equation.

**Update (2026-12-27).** The hydrostatic model has the repair as `SphereConfig(polar_filter="fluxes")`: the fluxes of mass, of entropy and of all waters and tracers are filtered, and so is the acceleration. The heat is spread along each row
([`dycore_sphere.md`](dycore_sphere.md), "Two polar filters").

**In three dimensions heat can close the budget.** Filter the mass fluxes and the whole tendency of the two momenta. Each row keeps its sum,
so there is still no torque. The work that the filter withholds from each edge goes into the entropy of the two cells beside it, as the other
remainders already do. This grants wishes 1 and 2, and wish 3 for mass only. It is the option `polar` of `scheme.tendencies`:

```python
s3 = gate.s3
g, p = s3.Grid(12, 8, 5, weighted=False), s3.EARTH
A, B, M, E, z, b = s3.rough_state(g, p)
d = s3.derivatives(A, B, M, E, z, None, g, p)
t = s3.tendencies(A, B, M, E, z, None, g, p, b, repairs="123", polar=gate.longitude_filter(g))
work = [d[0] * t["A"], d[1] * t["B"], d[2] * t["M"], d[3] * t["S"]]
assert abs(sum(q.sum() for q in work)) < 1e-14 * sum(abs(q).sum() for q in work)
assert abs(t["MA"].sum() - t["mountain_torque"]) < 1e-14 * abs(t["MA"]).sum()
```

With the filter on, both budgets are at round-off in all 16 cases (`gate.py three_d`). The heat is small and shrinks with refinement. Smooth flow at
30 m/s over the poles with eddies of 10 m/s and 6 layers, in K/day (`gate.py filter_heat`):

| largest returned heat | row next to a pole: 16, 32, 64 rows | rest of the polar caps | rms over the globe |
|---|---|---|---|
| weights by edge length, no filter | 1.87, 3.60, 6.91 | 0.05 | 0.09 |
| sum around the pole, no filter | 0.08, 0.04, 0.02 | 0.03 → 0.01 | 0.004 → 0.001 |
| sum around the pole, filter | 0.64, 0.46, 0.35 | 0.03 → 0.01 | 0.027 → 0.003 |

In time (`gate.py run_3d`), five days of the same flow on 16 rows without damping:

| | step | energy drift | change in the winds' angular momentum |
|---|---|---|---|
| filter | 900 s | −3.7×10⁻² W m⁻² | 2×10⁻¹³ |
| filter | 450 s | −4.6×10⁻³ W m⁻² | −3×10⁻¹³ |
| no filter | 900 s | fails | fails |

At this resolution and wind the limit from crossing a cell is about 7000 s, so these runs only show that the filter slows gravity waves. Halving the step divides the drift by eight, as expected of RK3. At 900 s it is above the spec's bound of 0.01 W m⁻², at 450 s below it.

**But the long step is lost again, to entropy.** The flux filter carries σ with S(M u) σ. For a short wave in σ, S(M u) is the smooth mean flux over the pole, which passes the
filter. So σ is carried across the narrow cells unfiltered and meets the limit that mass just lost. Largest stable step in seconds:

| | 48 rows, 60 m/s | 96 rows, 60 m/s |
|---|---|---|
| √3 a Δφ Δλ / 2W | 394 | 98 |
| entropy alone, with no filter, the wind filtered or the flux filtered (`gate.py entropy_step`) | 407, 407, 407 | 100, 100, 100 |
| full model, wind filtered | 344 | 95 |
| full model, flux filtered | 334 | 85 |
| full model, flux filtered, σ held uniform | 688 | |
| full model, flux filtered, with the two changes below | 688 | 336 |

The full-model rows are from the [independent check](superpowers/specs/evidence/2026-12-23-polar-checks/README.md), and I reproduced them. Any other quantity carried by S(M u), such as vapour, should bring
the same limit.

**The returned heat also feeds disturbances.** The withheld work u S(F) − S(u) F, with F the force on a row, has a part linear in a disturbance of a smooth flow. It has no sign, so it can feed what
caused it: 1.7 e-foldings per day at 48 rows and 60 m/s, against 0.1 with the wind filtered and 0.0 with the heat left out.

**A repair, tested in the same check:** return the heat to the whole row in proportion to mass, and carry entropy with S(M u S(σ)). Both budgets stay at round-off and the step is that of gravity waves. Without
damping it is the least robust form, failing within 60 h with eddies of 10 m/s; with first-order upwind faces it runs five days. Not tested: third-order faces, and vapour, w and z.

**So two forms were left. The maintainer chose the velocity filter** (2026-12-24): it is exact without returned heat and needs nothing more. The other stays a candidate if the step becomes too costly:

| | velocity filtered (`smooth`) | mass flux filtered, repaired (`row` and `entropy` in the check) |
|---|---|---|
| budgets in space | exact | exact |
| returned heat | none | spread over each row |
| step at 60 m/s over the pole: 48, 96 rows | 344, 95 s | 688, 336 s |
| falls with the spacing as | its square | itself |
| needs | nothing more | the same treatment for vapour, w and z, and damping |

The mass flux filtered without the repair has no advantage left in three dimensions.

**A third form is in print,** and is not tested here. Tort, Dubos and Melvin (2015, eqs. 57–60) filter the *divergence* of the mass flux and of the flux of their heat variable, and the derivatives
of the energy H that make up the forces, all with the same symmetric S. With F the mass flux, Σ ∂H/∂M · S(div F) = Σ S(∂H/∂M) · div F, so energy is exact without returned heat, and the heat variable
is filtered like mass. Their pressure force is not in flux form. For exact angular momentum it would have to be replaced by the flux form and the difference returned as heat, as the spec's §6 does.
It is the first thing to try if the step has to be longer.

In shallow water there is no such reservoir. There one has to choose: M S(u) for exact energy, or S(M u) for the time step and a measured energy error.

## 4. Noise near the grid scale

An energy-conserving scheme has nothing that stops noise. The null is therefore that both forms accumulate it, and the question is whether the
angular-momentum form is worse. 100 days at 32 rows, 30 m/s of superrotation and eddies of 30 m/s eight cells long, one initial state. "Short waves"
is the share of the variance of u in zonal waves shorter than three cells (`gate.py noise 1 am flux 0`, and so on):

| | change of energy over the kinetic | of angular momentum | potential enstrophy | short waves | largest wind (m/s) |
|---|---|---|---|---|---|
| **Earth's rotation** | | | | | |
| angular momentum, filter on the wind | −0.9 % | 10⁻¹³ | × 3.7 | 0.16 | 124 |
| angular momentum, filter on the flux | **+25 %** | 10⁻¹³ | × 3.5 | 0.18 | 102 |
| the same, upwind faces | −25 % | 10⁻¹³ | × 0.95 | 0.000 | 54 |
| the same, a quarter of the upwind part | −16 % | 10⁻¹³ | × 0.96 | 0.000 | 61 |
| vector-invariant, energy | −1.1 % | −4×10⁻⁵ | × 2.7 | 0.18 | 102 |
| vector-invariant, enstrophy | −7.8 % | −1×10⁻² | × 1.01 | 0.011 | 82 |
| **1/16 of it** | | | | | |
| angular momentum, filter on the wind | −0.2 % | 10⁻¹⁴ | × 39 | 0.15 | 212 |
| angular momentum, filter on the flux | −8.3 % | 10⁻¹⁴ | × 11 | 0.16 | 73 |
| the same, upwind faces | −10 % | 10⁻¹⁴ | × 0.30 | 0.000 | 57 |
| vector-invariant, energy | −0.04 % | −6×10⁻⁴ | × 24 | 0.17 | 109 |
| vector-invariant, enstrophy | −8.7 % | −2×10⁻² | × 1.4 | 0.012 | 62 |

- Undamped, both energy-conserving forms fill up with noise, to a similar degree. Giving up enstrophy control costs little against the spec's fallback, which
  does not have it either.
- The enstrophy scheme controls the noise, and pays with 8–9 % of the energy and 1–2 % of the angular momentum.
- Third-order upwind faces remove the noise and leave angular momentum exact. The upwind part acts on the angular velocity u/R, so it leaves rigid rotation
  about the axis alone, but it is wrong next to the poles (below). A quarter of it is enough here.
- With the filter on the flux, shallow water *gained* 25 % in energy. That is the withheld work of section 3 with nowhere to go. It must not be used undamped.

These flows are chaotic, so the last digit of an undamped run means nothing.

### Next to the poles, upwind faces need another difference

*Found on 2026-12-25, after the tables above, which use the old term.* The upwind part of the flux of angular momentum between rows acted on the angular velocity u/R, so that
rigid rotation is not damped. But air that crosses the pole at speed W has u = −W sin λ in every row near it, and u/R = −W sin λ/R has no limit at the pole. Its third
difference is not small there. With rows at the distances (j + ½) a Δφ from the axis, j = 0, 1, …, the flux at the second edge (the first has centred faces) pushes on row 1 with

```python
third = lambda q: q[3] - q[0] - 3 * (q[2] - q[1])
x = [sy.Rational(2 * j + 1, 2) for j in range(5)]                    # distances of the rows from the axis, over a dphi
flux = x[1] * x[2] * third([1 / q for q in x]) / 12                  # over (mass of the edge) v x a dphi W sin(lambda)
push = -flux * (x[1] + x[2]) / 2 / x[1] / x[1]                       # mass of the edge over that of the row, over R
assert push == sy.Rational(16, 63)                                   # du/dt = 16/63 W^2 |cos| sin / (a dphi); |cos| sin <= 1/2
```

**The largest false ∂u/∂t is (8/63) W²/(a Δφ): it doubles whenever the spacing is halved.** At 1° and 30 m/s over the pole it is 90 m/s per day. The other three upwind parts, along the
rows and for v, do nothing here.

**The cure is a difference that leaves alone what should be left alone.** That is rigid rotation about *any* axis. Between rows its u varies as cos φ, sin φ or not at all, and for all three

```python
phi, d = sy.symbols("phi Delta")
difference = lambda q: (q(phi + 3 * d / 2) - q(phi - 3 * d / 2) - (1 + 2 * sy.cos(d)) * (q(phi + d / 2) - q(phi - d / 2)))
assert all(sy.simplify(sy.expand_trig(difference(q))) == 0 for q in (sy.sin, sy.cos, lambda q: sy.Integer(1)))
```

For small Δφ it is the usual third difference. It acts on u and is multiplied by the mean R of the two rows: `across="wind"` in `sphere.py`. It is still a flux, so angular momentum stays exact.
On random grid-scale winds it removes as much energy as the old one. Largest ∂u/∂t of steady flow over the poles, whose exact value is 0, in U²/a:

| rows | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| centred faces | 0.044 | 0.022 | 0.011 | 0.006 |
| upwind, u/R | 1.27 | 2.58 | 5.17 | 10.3 |
| (8/63)/Δφ | 1.29 | 2.59 | 5.17 | 10.3 |
| upwind, the new difference | 0.045 | 0.022 | 0.011 | 0.006 |

```python
def polar_push(rows, across):
    return gate.pole_errors(rows, None, upwind=1., across=across)[0]


assert abs(polar_push(32, "spin") * np.pi / 32 * 63 / 8 - 1) < .05
assert polar_push(32, "wind") < .06 and polar_push(64, "wind") < .6 * polar_push(32, "wind")
model, y = gate.rough("am", filtered="wind", upwind=1., across="wind")
assert abs(sphere.rate(model.angular_momentum, y, model.tendency(y))) < 1e-13
```

In runs, with the filter on the wind (`cases.py` in [`evidence/2026-12-25-shallow-water-sphere`](superpowers/specs/evidence/2026-12-25-shallow-water-sphere/cases.py), and `gate.py noise 1 am wind 1 wind`):

| | centred | upwind, u/R | upwind, the new difference |
|---|---|---|---|
| flow over the poles, 5 days: rms error of h, 32 → 64 rows (10⁻⁵) | 6.7 → 1.6 | 30 → 14 | 6.7 → 1.6 |
| the same, largest error (10⁻⁴) | 2.0 → 1.1 | 29 → 32 | 1.8 → 0.55 |
| Galewsky's jet, 64 rows, 6 days: largest vorticity (10⁻⁵ s⁻¹) | 26.8 | 13.0 | 13.4 |
| the same, energy over the kinetic | −2×10⁻⁵ | −4.1 % | −4.1 % |
| mountain, 64 rows, 15 days: energy | −3×10⁻⁵ | −1.1 % | −1.1 % |
| Rossby–Haurwitz wave, 14 days: energy, 32 → 64 rows | −10⁻⁵ → −3×10⁻⁶ | −15 → −2.6 % | −16 → −2.6 % |
| the noise test above, 100 days: energy; short waves | −0.9 %; 0.16 | −25 %; 0.000 | −30 %; 0.000 |

**The new difference takes more energy because the old one gave some back at the poles.** On the same winds, eddies on 30 m/s of superrotation at 32 rows, mean of 8 states, the upwind part
of the u-equation changes the kinetic energy by (% per day; `cases.py loss`)

| | wavenumber 4 | wavenumber 8 | poleward of 60°: wavenumber 4 | wavenumber 8 |
|---|---|---|---|---|
| u/R | +0.22 | −0.93 | +0.30 | +0.10 |
| the new difference | −0.13 | −1.28 | −0.02 | −0.14 |

**The hot-Jupiter failure.** `horizontal_grids.md` (section 6) reports that with eddies of 1500 m/s on HD 209458b the layer empties on every latitude–longitude run,
and suspects the filter. The same five initial states, 36 rows, 10 days (`gate.py hot_jupiter flux 1 1`, and so on):

| filter on | faces | step (s) | runs that finish |
|---|---|---|---|
| nothing | centred | 11 | 1 of 5 |
| wind | centred | 338 | 0 of 5 |
| flux | centred | 338, 85 | 1 of 5 |
| wind | upwind | 338, 85 | 3 of 5 |
| wind | upwind, the new difference | 338, 85 | 3 of 5 |
| **flux** | **upwind** | 338, 85 | **5 of 5** |

The runs without a filter fail too, so the filter is not the cause: undamped transonic flow is. Nor is the false push of the old upwind part at the poles: as many fail without it. But the filter's form matters once there is damping. The five
surviving runs lose 3–5 % of their kinetic energy, and one of them 20 %.

## 5. Thin layers under a jet

High vertical modes behave like thin layers. A layer of uniform depth in rigid rotation, u = U cos φ, held by sloping ground, is a state of rest in a turning
frame. It is neutral, so any growth is numerical. Largest growth rate per day at 24 rows, U = 30 m/s (`gate.py growth 24`):

| depth | 1000 m | 100 m | 10 m | 1 m |
|---|---|---|---|---|
| angular momentum | 10⁻¹³ | 10⁻¹³ | 10⁻¹³ | 10⁻¹³ |
| vector-invariant, energy, plain mean of h at corners | 10⁻¹³ | 0.15 | 0.60 | 1.3 |
| vector-invariant, energy, mean by area | 10⁻¹³ | 10⁻¹³ | 10⁻¹³ | 10⁻¹⁴ |
| vector-invariant, enstrophy, mean by area | 10⁻¹³ | 10⁻¹³ | 10⁻¹³ | 0.03 |

In a run, eddies of 0.1 m/s on 30 m/s, in a layer whose waves travel at 10 m/s, stay below 0.1 m/s for 60 days with the first and third schemes. With the plain mean the
run fails between days 20 and 30 (`gate.py thin`).

**The cause is the corner average, not the form.** The Coriolis force on v is −f × mean(h u) / (h at the corner). An anomaly h′ changes both means. With u = U cos φ
on the two rows and a plain mean at the corner, they do not cancel:

```python
h1, h2, c1, c2, U, H, f = sy.symbols("h1 h2 c1 c2 U H f")            # anomalies of h, cosines of the two rows
flux = (h1 * U * c1 + h2 * U * c2) / 2                               # anomaly of the mean mass flux
mean_wind = U * (c1 + c2) / 2
plain, by_area = (h1 + h2) / 2, (c1 * h1 + c2 * h2) / (c1 + c2)
assert zero(-f / H * (flux - plain * mean_wind) + f * U / (4 * H) * (h2 - h1) * (c2 - c1))
assert zero(flux - by_area * mean_wind)
```

With c₂ − c₁ = −sin φ Δφ, this is a force along the gradient of h that opposes the pressure force. Relative to it, the size is

$$\frac{\Omega U a \sin^2\!\varphi\, \Delta\varphi^2}{2\, g H} ,$$

which near a pole at 24 rows is 0.012 for the layer of 1000 m, where nothing grows, 0.12 for 100 m and 1.2 for 10 m. It falls with the square of the grid spacing, so finer
vertical modes need finer grids. The mean by area removes it exactly for rigid rotation.

*Who is affected.* `climt_fv.shallow_water` uses the plain mean. It is correct there, because that model has only Cartesian grids, on which the two are
the same. The planned shallow-water model on the sphere needs the mean by area. The 3-D prototypes have it already.

**Why the angular-momentum form must pass.** It conserves energy E and angular momentum L, so it conserves E − ωL for any ω. At rigid rotation, u = ωR, that
combination has a minimum:

```python
mass, u_, om, Om, R = sy.symbols("m u omega Omega R", positive=True)
combination = mass * u_**2 / 2 - om * mass * (R * u_ + Om * R**2)
assert zero(combination - mass * (u_ - om * R)**2 / 2 + mass * (om**2 / 2 + om * Om) * R**2)
```

The last term depends on the mass alone, and so does the potential energy, ½gh² plus the ground. They balance for the uniform layer, which leaves
½ m(u − ωR)² + ½ m v² + ½ g h′² per unit area. A sum of squares that cannot change bounds the disturbance for ever, at any amplitude that leaves h positive (Arnold's method). So **exact conservation of
both quantities means that superrotation cannot feed noise**. For the vector-invariant form by area I have the measurement and no such proof. The bound is for
centred faces, without time stepping, in shallow water.

```python
def growth(**options):
    return sphere.growth_rate(*sphere.thin_layer(12, 30., 10., **options))


assert growth() < 1e-9 and growth(form="energy") < 1e-9 and growth(form="energy", corner="plain") > .1
```

**In three dimensions** both forms are nearly neutral on a resting isothermal atmosphere in rigid rotation. Largest growth rate per day at 12 rows (`gate.py growth_3d 10 30`, and so on):

| | 10 layers, 30 m/s | 20 layers, 30 m/s | 20 layers, 60 m/s |
|---|---|---|---|
| angular momentum | 1.0×10⁻³ | 0.9×10⁻³ | 4.1×10⁻³ |
| vector-invariant, by area | 1.5×10⁻³ | 0.8×10⁻³ | 1.7×10⁻³ |

These are e-folding times of 240 days and more. I have not found their cause. The returned heat is a candidate, since it makes entropy change and the argument above does
not cover that. Thin layers give no reason to prefer one form over the other.

## 6. What this changes

| Where | It said | It says now |
|---|---|---|
| `dycore_equations.md`, section 6, repair 3; the spec, §6 | weight v² by edge length | sum around the pole, kinetic energy with plain means |
| `horizontal_grids.md`, section 8, "The polar filter" | filter the wind before multiplying by the mass | right for shallow water with an exact energy budget; it costs the time step |
| the spec, §7, "Rules that keep them" | the filter acts on the mass fluxes and the pressure force alike | on the *whole* tendency of both momenta, and on the velocity before it carries mass |
| the design, §8, "Energy" | a filtered flux or tendency gives no guarantee for the energy | true of the filter alone; with the heat returned, energy is exact |
| the design, phase 3 | `shallow_water` on the sphere through `cgrid` | the same, with h averaged to corners by area |
| `horizontal_grids.md`, section 6, "Strong flow" | the filter is a suspect | the runs fail without it too; upwind faces and the filter on the flux cure all five |

The documents were changed on 2026-12-23; `horizontal_grids.md` has notes that point here. The filter's form was chosen on 2026-12-24 (section 3).

## 7. Tried and dropped

- **Filtering the mass flux alone in three dimensions.** Entropy keeps the short step, and the returned heat feeds disturbances (section 3).
- **Weighting the mass fluxes of v like its energy**, to keep the weights by edge length in shallow water. Budgets exact, error growing with resolution (section 2).
- **Filtering the advection but keeping M S(u).** At 96 rows and 60 m/s the step went from 92 s to 95 s (`gate.py time_step Earth`).
- **Concluding from thin layers that the vector-invariant form is unstable.** The first control used the plain corner mean, and grew. The 3-D control did not. The
  difference was the corner mean, not the form.

## 8. What is not shown

- The time step with Tort et al.'s filter, and its angular momentum (section 3).
- The repaired flux filter with third-order faces, with vapour, or in the non-hydrostatic model (section 3).
- Upwind faces for v, and third-order ones for a, in the 3-D prototype, with their lost energy returned as heat. The runs with upwind faces are shallow water.
- Any 3-D run longer than five days, near the grid scale, or over mountains. No acoustic sub-steps.
- How much upwind damping is right. A quarter was enough at 32 rows for one initial state; the cost in energy at climate resolution is not measured.
- Jets other than rigid rotation in section 5. The mean by area cancels the force only for rigid rotation.
- The error of ∂u/∂t in the row next to the pole. It stays, at the size of the advection there.

## References

- Tort, Dubos and Melvin 2015, *Q. J. R. Meteorol. Soc.* 141, 3056, doi:10.1002/qj.2590.
- Wicker and Skamarock 2002, time-splitting with forward and third-order upwind fluxes, *Mon. Weather Rev.* 130, 2088. Known from the library's use of it.
- Hollingsworth, Kållberg, Renner and Burridge 1983, *Q. J. R. Meteorol. Soc.* 109, 417, doi:10.1002/qj.49710946012, and Bell, Peixoto and Thuburn 2017, *Q. J. R.
  Meteorol. Soc.* 143, 563, doi:10.1002/qj.2950: instabilities of vector-invariant forms in thin layers. **Not read.** Whether the corner average of section 5 is
  one of their cases has to be checked there.
