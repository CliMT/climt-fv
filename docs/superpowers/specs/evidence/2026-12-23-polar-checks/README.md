# The row next to the pole: a check of two claims

`docs/sphere_gate.md` (branch `design/sphere-gate`) disputes two choices of the second draft of the equation-set spec. This is an independent check
of both in the 3-D prototype, read from commit `01da64c`. Script: [`check.py`](check.py). Flow at speed W straight over both poles, shallow,
hydrostatic, 12 layers for heating and 3 otherwise, the library's polar filter from 45°.

**The test.** Every run starts from uniform entropy per unit mass, σ. Adiabatic flow then keeps σ uniform *whatever the winds do*, so any tendency
or change of σ is an error, and neither a reference run nor the scheme's own `heat` is needed.

| Claim | Verdict |
|---|---|
| A. Weighting v² by edge length heats the polar rows falsely, more as the grid is refined; a sum around the pole does not | **Confirmed** |
| B1. Filtering the velocity limits the time step to about √3 a Δφ Δλ/(2W) | **Confirmed** |
| B2. Filtering the mass flux instead removes that limit | **Only for mass. Not in 3-D as written:** entropy then sets the same limit, and the heat it returns makes disturbances grow |

## A. False heating

A polar cell has one edge with v on it. With weights its kinetic energy holds ½v², so the force along the row holds ½ ∂(v²)/∂x. The advection of v
returns only ¼ ∂(v²)/∂x. The other ¼ ∂(v²)/∂x does work on u and becomes heat. For u = −W sin λ, v = W cos λ at the distance a Δφ/2 from the axis:

    heating = u · ¼ ∂(v²)/∂x = (W³ / a Δφ) sin²λ cos λ,   at most 2W³ / (3√3 a Δφ).

Largest |T ∂σ/∂t|/c_p in the polar rows, K/day; the exact value is 0 (`check.py heating`):

| rows, W | formula | weights | sum | weights, with eddies of W/3 | sum, with eddies of W/3 |
|---|---|---|---|---|---|
| 16, 30 m/s | 0.71 | 0.68 | 0.0000 | 2.9 | 0.011 |
| 32, 30 m/s | 1.43 | 1.41 | 0.0000 | 5.3 | 0.006 |
| 64, 30 m/s | 2.86 | 2.85 | 0.0000 | 9.9 | 0.003 |
| 48, 60 m/s | 17.2 | 17.0 | 0.0000 | 61 | 0.008 |

**What it does to the temperature.** The rate doubles when Δφ is halved, but a parcel then crosses the cell in half the time. So I expected a temperature error that
does not depend on resolution, at most W²/4c_p = 0.22 K at 30 m/s. *Measured* after ten crossings: 0.52, 0.57 and 0.55 K at 16, 32 and 64 rows, against 0.04, 0.02 and 0.01 K with the
sum (`check.py warming`). The independence of resolution holds. The size does not: it is 2.4 times my estimate, which ignores what centred differences leave behind.
The error is therefore a fixed fraction of W²/c_p that never converges: half a degree at 30 m/s, and not small on a hot Jupiter, where W²/c_p is about 300 K at 2 km/s
(an extrapolation, not a run). Use the sum.

## B. The time step

**Mass.** A mass anomaly M′ is carried by the filtered wind, and a smooth wind passes the filter, so nothing slows M′ down in cells of width a Δφ Δλ/2. RK3 then needs a
step below √3 a Δφ Δλ/(2W). Filtering the flux S(M u) caps this. Claim B is right about that.

**Entropy.** The flux filter moves entropy with S(M u) σ. For a short wave in σ, S(M u) is the smooth mean flux, and nothing is filtered. So σ has the limit that M just lost. Shallow water has no entropy and cannot
show it. Largest stable RK3 step in s, from the fastest eigenvalue of the linearised 3-D model (`check.py fastest`):

| rows, W | √3 a Δφ Δλ/2W | velocity filtered | flux filtered | flux filtered, σ held uniform | flux filtered, both changes below |
|---|---|---|---|---|---|
| 24, 60 m/s | 1576 | 1052 | 1183 | | 1417 |
| 48, 60 m/s | 394 | **344** | **334** | 688 | 688 |
| 96, 60 m/s | 98 | **95** | **85** | | 336 |
| 48, 30 m/s | 788 | 526 | 591 | | 734 |

The page's shallow-water values at 60 m/s are 315 and 92 s for the velocity, which this confirms, and 652 and 318 s for the flux, which it does not. The nonlinear model agrees (`check.py run`, no eddies, 0.01 K of
noise, one day at 48 rows and half a day at 96). At 30 m/s the two filters are hard to tell apart, as the authors of the page expected.

| | runs at | fails at |
|---|---|---|
| velocity filtered, 48 rows | 330 s | 360 s (error × 7 in the last 3 h) |
| flux filtered, 48 rows | 330 s | 360 s |
| flux filtered, σ held uniform, 48 rows | 480 s | |
| velocity filtered, 96 rows | 75 s | 105 s |
| flux filtered, 96 rows | 75 s | 105 s |

**The returned heat.** The flux filter also returns the withheld work to the two cells beside each edge. With F the force on a row and û the filtered wind, that work is u S(F) − û F. For a
disturbance u′, F′ of a smooth flow u₀, F₀ it is

    u₀ (S − 1) F′ + (u′ − û′) F₀.

This is *linear* in the disturbance, so it has no sign and can feed the disturbance instead of damping it. Growth of a random disturbance of steady flow at 60 m/s, e-foldings per day, at stable steps (`check.py growth`):

| rows | velocity filtered | flux filtered | flux filtered, heat spread over the row |
|---|---|---|---|
| 24 | | 0.2 | |
| 48 | 0.1 | 1.7 | 0.1 |
| 96 | 0.4 | 4.9 | |

Without the returned heat the growth is 0.0 at 48 rows, so the heat is its cause. The velocity filter withholds no work, so it has no such term.

**A repair that works in the prototype.** Two changes to the flux filter, options `row` and `entropy`:

1. *Spread the filter's heat over its row, in proportion to mass.* S is symmetric and passes u₀ and F₀, so both terms above add up to zero along a row. What remains is second order.
2. *Filter the entropy flux too:* S(M u S(σ)) in place of S(M u) σ. A uniform σ stays uniform and each row keeps its entropy.

The step is then the one of gravity waves, 688 and 336 s; the growth is 0.2 and 0.3 per day at 48 and 96 rows; energy and angular momentum are at round-off in all 16 cases (`check.py budgets`: below 10⁻¹⁵). It runs at 480 s
on 48 rows and at 240 s on 96. The second change needs the first: with the heat left beside the edges, disturbances grow by 9 e-foldings a day at 48 rows and 46 at 96.

**Damping is still needed.** Five days at 48 rows with eddies of 10 m/s:

| | undamped | first-order upwind faces for σ and angular momentum |
|---|---|---|
| velocity filtered, 200 s | runs, errors up to 9 K | runs, up to 1.8 K |
| flux filtered, 200 s | not run beyond 2 days: 28 K by then | runs, up to 1.8 K |
| flux filtered, both changes, 200 s | **fails** between 45 and 60 h | runs, up to 2.0 K |
| flux filtered, both changes, 480 s | | runs, up to 2.0 K |

Undamped, the repaired form is the less robust one. With damping, 480 s gives the same errors as 200 s.

## What follows for the spec

- v²: the sum around the pole.
- The filter: neither form gives the long step as now written. The spec's rule, "if the velocity filter runs at the longer step, take it", is not met, but the flux filter does not meet it either.
  - The velocity filter with the sum around the pole is simple, exact, free of returned heat and neutral. Its step falls as the square of the spacing: 28 s at 1° for 60 m/s, from the formula.
  - The flux filter is worth its complexity only with both changes.
- Whatever carries q, w and z must not bring the limit back. By the same argument S(M u) q has it. I did not test this. The library's `flux.py` accepts Courant numbers above 1, so its transport is another way to carry σ
  and q, but its place in the energy budget would have to be worked out.

## Not shown

Third-order upwind faces, which the spec now names, in place of first-order ones, which damp far more. The non-hydrostatic model in time. More than 3 layers in time, terrain, or runs beyond five days. A monotone σ or
q: a filtered flux is not monotone. Earth's rotation in the final form.
