# Shallow water on the sphere: design

**Status: approved by the maintainer, 2026-12-25,** with the angular-momentum form and the change to §6 of the equation set. The 128-row run of test 5 comes later.
Plan: [`2026-12-25-shallow-water-sphere.md`](../plans/2026-12-25-shallow-water-sphere.md). It replaces the scope line of phase 3 in [`2026-12-23-compressible-dycore-design.md`](2026-12-23-compressible-dycore-design.md) (§10), which has the vector-invariant form.

## 1. Why, and what for

This model is the last test of the horizontal scheme before three dimensions. The 3-D dycore will carry angular momentum in flux form (equation set, §6). Everything that
can go wrong with that at the poles, in the filter and near the grid scale can be found here with one layer, in minutes instead of hours. It already has: the upwind faces
that the equation set prescribes push falsely on air that crosses a pole, by (8/63) W²/(aΔφ), 90 m/s per day at 1° for 30 m/s
([`sphere_gate.md`](../../sphere_gate.md), section 4).

- **Goal 1:** `climt_fv` operators for mass and momentum on latitude–longitude rows that the 3-D model calls unchanged, one layer or many.
- **Goal 2:** a shallow-water model on a rotating sphere with ground, tested on the published cases, for NumPy and JAX.
- **Not in this phase:** forcing, drag, tracers, a rotation axis tilted against the grid, other samplings than "dh", HEALPix, sub-steps for gravity waves.
- **It would have failed if** 3-D had to write its own horizontal operators, or if a case passed because its bar was set after seeing the result without saying so.

## 2. Ways to build it

| | For | Against |
|---|---|---|
| **1. Angular-momentum form** (recommended) | angular momentum exact; 3-D uses the same operators, so they are tested first in 2-D | the planet must turn about the grid's axis; test 2 along the equator is exact by construction and says nothing about accuracy |
| 2. Vector-invariant form, as phase 3 says now | operators exist in `cgrid`; any axis | angular momentum drifts (−9×10⁻⁵ to −1×10⁻³ in 14 days of the Rossby–Haurwitz wave at 64 rows); 3-D would reuse nothing |
| 3. Both, with a switch | the comparison stays in the library | twice the code. The prototype in `docs/` keeps the comparison already |

On the published cases the two forms are about equally accurate (`evidence/2026-12-25-shallow-water-sphere/results/`). So reuse decides, not accuracy.

## 3. Equations

a = R(u + ΩR) is the angular momentum per unit mass, R = r cos φ the distance from the axis, h the depth and b the height of the ground.

    ∂h/∂t       = −∇·(h u⃗)
    ∂(h a)/∂t   = −∇·(h a u⃗) − g h ∂(h + b)/∂λ
    ∂v/∂t       = −u⃗·∇v − (u² tan φ)/r − 2Ω u sin φ − (g/r) ∂(h + b)/∂φ

The state holds h, the depth of a u-cell times a, and v on the inner row edges. In words: the zonal wind can change the total angular momentum only through the ground, because
everything else in its equation is a flux or a pressure difference that sums to zero.

## 4. Scheme

All of it is in the prototype [`sphere.py`](evidence/2026-12-23-sphere-gate/sphere.py), options `form="am", filtered="wind", third="ring", across="wind"`. **The library must give the prototype's
tendencies to round-off on random states.** That is the first test.

1. **C grid, rows "dh".** Second-order means carry h, a and v. The curvature and Coriolis force on v is the one whose work cancels that of advection.
2. **At the poles:** the face value R₁R₂(ū/R̄ + Ω) of a; a zonal flux in the polar row that does no work; one sum around the pole for v² (`sphere_gate.md`, section 2).
3. **Filter:** `polar_filter` on the velocity before it carries mass, and on mass × acceleration. This is the choice of 2026-12-24 for 3-D. The step then falls as Δφ², √3 a Δφ Δλ/(2W).
4. **Upwind part, on by default,** at full strength, with a static factor `upwind` from 0 (centred) to 1:
   - along rows, third differences of u and v;
   - between rows, for v the third difference, for u the difference that vanishes for rigid rotation about any axis,
     u₄ − u₁ − (1 + 2 cos Δφ)(u₃ − u₂), times the mean R of the two rows;
   - centred at the edges next to a pole.
5. **The energy that the upwind part removes is returned as a number**, per cell, by the operators. Shallow water has no heat to put it in and reports it. 3-D returns it as heat.
6. **Time:** `integrate.ws_rk3`, the integrator of the 3-D model.

## 5. Where the code goes

| File | Holds |
|---|---|
| `climt_fv/angular_momentum.py` (new) | the operators, for arrays (…, ny, nx): the metrics of the rows with a traced radius; mass fluxes from filtered winds; advection of a and v with the matching force; the upwind parts with the energy they remove |
| `climt_fv/shallow_water/sphere.py` (new) | `SphereConfig` (static: rows, columns, `upwind`, `lat_cut`), `SphereState`, `from_winds` and `winds`, `tendency`, `step`, `max_stable_dt`, `run` through `climt_fv.driver`, and the diagnostics energy, angular momentum, potential enstrophy |
| `climt_fv/shallow_water/cases.py` (new) | the initial states and exact solutions of section 6 |
| `tests/test_sphere_*.py` | the gates of section 6; long runs marked slow |
| `docs/shallow_water_sphere.md` | the model, its cases with their numbers, and one runnable example |

- Radius, rotation and gravity come from `climt_fv.planet.Planet` and are traced. The ground b is an array, traced too.
- The step returns its mass flux, as the dycore's does, so tracers can ride on it later.
- The flat model, `cgrid` and `climt_fv/dycore` don't change.

## 6. Gates

Bars marked † come from runs of the prototype with the new upwind term (`sphere_gate.md`, section 4), so they guard against getting worse. The others follow from the equations or from a publication.

| Test | Bar |
|---|---|
| Tendencies on random states | the prototype's, to 10⁻¹² of the largest |
| Budgets of the tendency on random states, ground and filter on | torque other than the ground's, and energy other than the reported loss, below 10⁻¹³ of the sum of sizes |
| Steady flow over the poles, Ω = 0, 32 → 64 → 128 rows, upwind 0 and 1 | largest ∂u/∂t and ∂v/∂t fall by at least 1.8 per doubling |
| The same after 5 days, 32 → 64 rows | rms error of h of second order (ratio above 3.5); largest error falls |
| Williamson test 2 along the equator | unchanged to 10⁻¹³ after 5 days. It shows exactness, not accuracy |
| Test 5, the mountain, 15 days | rms error against our own fine run falls by more than 3 per doubling once the grid resolves the cone; printed beside Table 7 of Thuburn et al. (2014) |
| Galewsky's jet without its bump, 64 rows, 5 days | rms error of h below 4×10⁻⁴ † |
| The same with the bump, 6 days | no grid-scale noise: short waves in u below 10⁻⁴ of the variance †; largest vorticity printed beside the 13.9×10⁻⁵ s⁻¹ of Thuburn et al. |
| Test 6, the Rossby–Haurwitz wave, 14 days | angular momentum to 10⁻¹²; 99.9 % of the waves of h still in wavenumbers 4, 8, 12, … |
| 100 days near the grid scale, 32 rows | short waves below 10⁻³ of the variance † |
| NumPy against JAX; restart; gradient with respect to the initial depth | round-off; bit for bit; finite and equal to a central difference |

Test 5 needs a run at 128 rows or more, to be started when the machine is free.

## 7. What this changes elsewhere

- **Equation set, §6, "Face values":** it said that for A the upwind part acts on the angular velocity. It now says that between rows it acts on u, with the difference above (approved 2026-12-25).
- **The 3-D prototype** (`evidence/2026-12-23-discrete-budgets/scheme.py`) differences u/R between rows too, to first order. It has the same flaw. It stays as it is, as evidence. The 3-D model must not copy it.
- **Dycore design, §10, phase 3:** points here. Its note on h at corners by area concerns the vector-invariant form only.

## 8. What stays open

- The upwind part takes energy from the flow, and in one layer it is lost: 4 % of the kinetic energy in 6 days of the unstable jet at 64 rows, 30 % in 100 days near the grid scale at 32 rows. How much of it climate runs need is not known.
- Fifth-order upwind faces on the sphere are untested.
- Hot Jupiters at 1500 m/s: with the filter on the velocity and the old upwind term 3 of 5 runs finished. With the flux filtered, 5 of 5. The new upwind term does not change that: 3 of 5, the same two failing with a step of 338 s and of 85 s. The cause is not known.
- The error of ∂u/∂t in the polar row in general flow stays bounded and does not shrink (`sphere_gate.md`, section 8).
