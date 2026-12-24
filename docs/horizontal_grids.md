# Which horizontal grid can conserve energy and angular momentum?

climt-fv works on latitude–longitude grids. This page works out what that grid, a hexagonal one and a cubed sphere can each conserve. It uses
the shallow-water equations, where every horizontal difficulty already appears, and section 7 adds layers.

**The answer.**

| | Latitude–longitude | Hexagons (icosahedral) | Cubed sphere |
|---|---|---|---|
| Energy, in space | exact | exact | exact, but the transport of wind between layers needs a linear solve |
| Angular momentum, in space | **exact** in the form of section 5 | exact for the pressure force; second-order error from rotation and advection | the same, after adjusting one matrix |
| Closing the rest | not needed | exact global sum with a correction that does no work (section 4) | the same |
| Angular momentum over a run | exact at any time step | error of the time stepping only | the same |
| Price | polar filter; special treatment of the row next to each pole | wind along the edges stays wrong by up to 0.7 % at any resolution | wider stencil, largest spurious torques |

"Exact" means zero up to round-off for any flow, however rough.

**What follows from it.** Latitude–longitude is the only one of the three that conserves both by construction, so it is the right grid to start
on when the angular-momentum budget is the result, as for superrotation. Among quasi-uniform grids, hexagons are the better second grid. But
carrying angular momentum with plain averages on a latitude–longitude grid fails at the poles. Section 5 shows why and repairs it.

The code blocks run from top to bottom in one Python session, and `tests/test_docs.py` runs them. The tables come from
[`measure.py` and `columns.py`](superpowers/specs/evidence/2026-12-23-horizontal-grids/).

```python
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-23-horizontal-grids")     # run from the repository root
import columns
from cgrid_meshes import CGrid, ShallowWater, cubed_sphere, icosahedral
from latlon_schemes import AngularMomentumForm, VectorInvariant, rates
from measure import pole_errors, turning_error


def zero(expression):
    return sp.simplify(sp.expand_trig(sp.expand(expression))) == 0
```

## 1. The two budgets

For thickness h, wind **u**, gravity g and rotation rate Ω, on a sphere of radius r with distance R = r cos φ from the axis:

$$E = \int \tfrac12 h|\mathbf u|^2 + \tfrac12 g h^2 \, dA, \qquad M = \int h\,(uR + \Omega R^2)\, dA .$$

Without friction or mountains both are constant. A discrete model can fail in two ways: its forces do work that nothing pays for, or they exert
a torque that nothing feels. The second is easy to miss. The wind can look right while a torque of the wrong sign spins the jet up or down.

## 2. Energy: three conditions, on any grid

Take any polygonal grid with staggered winds. The unknowns are h_i in cell i and U_e, the wind along the line between two cell centres times
its length. Three operators describe the grid:

- **D**, the net outflow of a cell. Its transpose gives differences along edges: δB = −DᵀB.
- **M_i**, a matrix for each cell, with kinetic energy ½ h_i UᵀM_iU. If the lines between centres cross the edges at right angles, as on
  latitude–longitude and hexagonal grids, it is diagonal: ½ × edge length / distance.
- **N**, which turns the mass fluxes by 90° and multiplies them by potential vorticity q = (ζ + f)/h.

The mass fluxes are the derivative of the energy with respect to the wind, Φ = Σ_i h_i M_i U, and the model is

$$A\,\frac{dh}{dt} = -D\Phi, \qquad \frac{dU}{dt} = N\Phi - \delta B, \qquad B_i = \tfrac12 U^T M_i U / A_i + g h_i .$$

**Energy is exact if each M_i is symmetric, N is antisymmetric and δ = −Dᵀ.** For general matrices:

```python
h = sp.Matrix(sp.symbols("h1 h2"))
A = sp.symbols("A1 A2")
U = sp.Matrix(sp.symbols("U1:4"))
g = sp.Symbol("g")
D = sp.Matrix(2, 3, sp.symbols("D1:7"))
M_i = [sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"m{cell}{min(i, j)}{max(i, j)}")) for cell in (1, 2)]
n1, n2, n3 = sp.symbols("n1 n2 n3")
N = sp.Matrix([[0, n1, n2], [-n1, 0, n3], [-n2, -n3, 0]])

E = sum(h[i] * (U.T * M_i[i] * U)[0] / 2 + g * A[i] * h[i]**2 / 2 for i in range(2))
Phi = sum((h[i] * M_i[i] * U for i in range(2)), sp.zeros(3, 1))
assert all(zero(sp.diff(E, U[e]) - Phi[e]) for e in range(3))
B = sp.Matrix([(U.T * M_i[i] * U)[0] / (2 * A[i]) + g * h[i] for i in range(2)])
dh = sp.Matrix([-(D * Phi)[i] / A[i] for i in range(2)])
dU = N * Phi + D.T * B
assert zero(sum(sp.diff(E, h[i]) * dh[i] for i in range(2)) + sum(sp.diff(E, U[e]) * dU[e] for e in range(3)))
```

The antisymmetric N of Thuburn et al. (2009) and Ringler et al. (2010) exists for any polygons: N_ef = w_ef S_ef, with geometric weights
w_ef = −w_fe and **any** symmetric S_ef, usually the mean of q over the two edges. That freedom in S is used in section 4.

On the cubed sphere the lines do not cross at right angles. A symmetric M_i that is exact for a uniform wind still exists, but it is full: each
flux depends on the winds of both neighbouring cells. So a cubed sphere can conserve energy as exactly as the others.

```python
rng = np.random.default_rng(0)


def rough(grid):
    return 1 + .3 * rng.random(grid.n_cells), rng.standard_normal(grid.n_edges) * grid.d


hexagons, cube = CGrid(*icosahedral(2)), CGrid(*cubed_sphere(6))
assert hexagons.orthogonal and not cube.orthogonal
for grid in (hexagons, cube):
    assert abs(ShallowWater(grid, omega=1., g=1.).energy_rate(*rough(grid))) < 1e-15
```

## 3. Angular momentum: three torques

Let X_e be the U of a unit rigid rotation about the axis and L_e its flux through edge e. L_e depends only on the heights z of the edge's two
ends: L = r²(z₂ − z₁). It therefore sums to zero around every cell, exactly. The discrete angular momentum is
M = Σ_e X_e Φ_e + Ω Σ_i A_i h_i R_i². Its rate of change has three parts, each zero in the exact equations.

**Pressure.** If M_i X = ½L on the edges of each cell, an edge feels the force −gδh with the lever L × (mean h). That product is a difference of
½h², so the sum over the globe is ½g Σ_i h_i² (DL)_i = 0:

```python
L, h1, h2 = sp.symbols("L h1 h2")
assert zero(L * (h1 + h2) / 2 * (h2 - h1) - (L * h2**2 / 2 - L * h1**2 / 2))
```

On a grid whose lines cross at right angles this holds by itself: X = L × distance / length. On the cubed sphere it does not, but the smallest
symmetric change of M_i that makes M_i X = ½L restores it. Energy conservation is not affected, since M_i stays symmetric.

**Rotation.** The Coriolis force on the mass fluxes should have no net torque once the change of ΩR² is counted. On latitude–longitude this can be
made exact: average h to the corners with the weights (length × R) of the two rows, and define R² at the cell centres by summing the discrete
Coriolis force. `climt_fv.shallow_water` uses a plain average, so it has a small torque here. On polygons I found no exact form for variable h.

**Advection.** The vorticity flux and the gradient of kinetic energy cancel in the integral but not in the sum. This error is present on every
grid, even a uniform Cartesian one.

```python
def torques(grid):
    model, state = ShallowWater(grid, omega=1., g=1.), rough(grid)
    forces = model.parts(*state)[1]
    lever = np.abs(grid.flux(state[0], grid.rotation))
    return {name: abs(T) / (lever @ np.abs(forces[name])) for name, T in model.torques(*state).items()}


for grid in (hexagons, cube):
    T = torques(grid)
    assert T["pressure"] < 1e-15 and T["planetary"] > 1e-6 and T["advection"] > 1e-6
assert torques(CGrid(*cubed_sphere(6), balanced=False))["pressure"] > 1e-6          # M_i not adjusted

latlon = VectorInvariant(24, 48, 1., 1., 1.)
v = rng.standard_normal((25, 48))
v[[0, -1]] = 0.
rough_latlon = 1 + .3 * rng.random((24, 48)), rng.standard_normal((24, 48)), v
T = latlon.torques(*rough_latlon)
assert max(abs(T["pressure"]), abs(T["planetary"])) < 1e-13 < 1e-4 < abs(T["advection"])
```

**How large they are.** The spurious torque in smooth random flow, divided by the angular momentum of the winds, per Earth day. Root mean square
over 8 flows, about 10 000 cells (1.8°–2°):

| | Earth | Titan | HD 209458b |
|---|---|---|---|
| Hexagons | 7.7×10⁻⁵ | 1.0×10⁻⁵ | 4.5×10⁻⁵ |
| Cubed sphere | 1.4×10⁻⁴ | 8.6×10⁻⁵ | 3.9×10⁻⁴ |
| the same, M_i not adjusted | 9.6×10⁻⁴ | 1.7×10⁻⁴ | 2.7×10⁻⁴ |
| Latitude–longitude, vorticity form, weighted h | 3.8×10⁻⁶ | 5.2×10⁻⁶ | 2.6×10⁻⁵ |
| the same, plain h as in `shallow_water` | 2.6×10⁻⁵ | 5.1×10⁻⁶ | 2.7×10⁻⁵ |

When the grid spacing is halved these fall by about four, and by 2.4 to 3.7 on the cubed sphere. A torque of 10⁻⁵ per day acts over about
270 Earth years. That matters where the real torques are as weak. Flow with structure near the grid scale has larger
errors than these smooth flows.

**The known weakness of hexagons.** The wind along an edge, which N reconstructs, does not converge at every point. For rigid rotation about a tilted
axis its largest error stays between 0.6 % and 0.7 % of the wind from 642 to 40 962 cells, while the root mean square falls from 2.8×10⁻³ to 2.7×10⁻⁴.

```python
(_, largest3, rms3), (_, largest4, rms4) = turning_error(3), turning_error(4)
assert .005 < min(largest3, largest4) and max(largest3, largest4) < .008 and rms4 < .4 * rms3
```

## 4. Closing the angular momentum budget without doing work

On any grid the remaining torque T can be cancelled by changing only the symmetric factor S. A change dS_p on the pair of edges p = (e, f) adds the
torque dS_p c_p, with c_p = w_p (Y_e Φ_f − Y_f Φ_e) and Y = Σ_i h_i M_i X. The smallest change that cancels T is

$$dS_p = -\,T\, c_p \Big/ \sum_p c_p^2 .$$

N stays antisymmetric, so this does no work, whatever T is:

```python
for grid in (hexagons, cube):
    model, state = ShallowWater(grid, omega=1., g=1., correct=True), rough(grid)
    energy_rate, momentum_rate = rates(model, state)
    assert abs(energy_rate) < 1e-9 and abs(momentum_rate) < 1e-9
    Phi_e = grid.flux(*state)
    push = grid.turn(model.correction(*state), Phi_e)
    assert abs(Phi_e @ push) < 1e-14 * (np.abs(Phi_e) @ np.abs(push))
```

In the flows of the table it changes the potential-vorticity factors by 2×10⁻⁵ of their size on hexagons and by up to 2×10⁻⁴ on the cubed sphere.

It has a limit that should be stated wherever it is used. It makes the **global sum** right with one number per step. It does not make the torque
right at each latitude, and it would hide a local error. Use it to stop a slow drift, not as evidence that the transport is accurate, and always
report T.

## 5. Latitude–longitude: carrying angular momentum, and the poles

On this grid cell edges follow latitude circles, so angular momentum can be carried like a tracer. Let a = R(u + ΩR), let Φ be the mass fluxes between
the cells of u, and step mass × a. Advection only moves it from cell to cell, and the pressure torque is a difference along each row. The total is
exact, for any value â of a at the edges between rows. Hexagon edges do not follow latitude circles, so there is no such form on that grid.

**Energy then fixes the force on v.** When mass crosses from row 1 to row 2 carrying â, the kinetic energy of u changes by
−F per unit mass, with F as below. The energy closes if v receives exactly F: this *is* the discrete curvature and Coriolis force. So a choice of
â is a choice of that force.

```python
u1, u2, R1, R2, Om = sp.symbols("u1 u2 R1 R2 Omega", positive=True)


def matching_force(a_edge):
    return (u2**2 - u1**2) / 2 + Om * (u2 * R2 - u1 * R1) - a_edge * (u2 / R2 - u1 / R1)


plain = (R1 * (u1 + Om * R1) + R2 * (u2 + Om * R2)) / 2
assert zero(matching_force(plain) - (R2**2 - R1**2) * (u1 * u2 / (R1 * R2) + Om * (u1 / R1 + u2 / R2)) / 2)

u_mean, R_mean = (u1 + u2) / 2, (R1 + R2) / 2
chosen = R1 * R2 * (u_mean / R_mean + Om)
assert zero(matching_force(chosen) - (R2 - R1) * (u_mean**2 / R_mean + 2 * Om * u_mean))
```

**Why the plain average fails.** Let air flow straight over the pole at speed W. Near the pole the sphere is flat. Rows lie at distances (j − ½)Δ and their
edges at jΔ. With λ the longitude, the wind away from the pole is v = W cos λ and the wind along the rows is u = −W sin λ, at every distance. The
curvature force must be u²/(jΔ), because it has to cancel the advection of v. The plain average gives more:

```python
j, Dl, W, lam = sp.symbols("j Delta W lambda", positive=True)
uniform = {u1: -W * sp.sin(lam), u2: -W * sp.sin(lam), R1: (j - sp.Rational(1, 2)) * Dl, R2: (j + sp.Rational(1, 2)) * Dl, Om: 0}
exact = W**2 * sp.sin(lam)**2 / (j * Dl)
assert zero(matching_force(plain).subs(uniform) / Dl - exact / (1 - 1 / (4 * j**2)))
assert zero(matching_force(chosen).subs(uniform) / Dl - exact)
```

At the first edge, j = 1, it is 4/3 of the right value. The error is a third of W²/Δ: **it doubles whenever the grid spacing is halved**. Flow along
latitude circles does not show it, so a test with a zonal jet passes.

**The repair has three parts.** The first is the edge value `chosen` above. Its force is the familiar metric term and is exact here. Two terms
at the pole remain.

*The row next to the pole.* With the chosen edge value the equation of u is exact in every row but the first. There the air that comes across the pole
is missing, because the pole has no edge to carry it. What is missing is a difference along the row, −R²∂(u²/2)/∂λ, so it can be added
as a flux G between neighbours in the row. As a flux it has no torque. Written with G = R²(u₁² + u₁u₂ + u₂²)/6 it does no work either:

```python
def imbalance(row):
    """Rate of change of mass times a in a row, per unit h and longitude, that is left in uniform flow over the pole."""
    u, v = -W * sp.sin(lam), W * sp.cos(lam)
    centre = (row - sp.Rational(1, 2)) * Dl
    outer, inner = [edge * Dl * v * chosen.subs({**uniform, j: edge}) if edge != 0 else 0 for edge in (row, row - 1)]
    return -Dl * sp.diff(centre * u**2, lam) - (outer - inner)


assert zero(imbalance(sp.Symbol("k", positive=True) + 1))                             # every row but the first
assert zero(imbalance(1) + (Dl / 2)**2 * sp.diff(W**2 * sp.sin(lam)**2 / 2, lam))      # cancelled by the added flux
G = (u1**2 + u1 * u2 + u2**2) / 6
assert zero(G * (u2 - u1) - (u2**3 - u1**3) / 6)                                      # its work is a difference too
```

*The first edge of v.* The advection of v there contains a difference v − v_pole, multiplied by the mass flux P toward the pole. Setting
v_pole = 0 leaves an error v²/(4Δ). It cannot simply be dropped, because its total work Σ P v² has to be balanced. Replace it by

$$P\,(v - v_\text{pole}) \;\to\; v\,\frac{\sum P v^2}{\sum v^2}, \qquad \text{sums over longitude.}$$

The total work is the same. For flow over the pole the sum is an integral of cos³λ, which is zero. For air converging on the pole
from all sides it gives back v_pole = 0, as it should.

**Both budgets stay exact.** On rough random states, with and without the polar filter:

```python
for filtered in (False, True):
    for polar in (False, True):
        model = AngularMomentumForm(24, 48, 1., 1., 1., filtered=filtered, polar=polar)
        assert max(abs(rate) for rate in rates(model, rough_latlon)) < 1e-9
```

**And the poles are right.** The plain form is the negative control: it conserves both quantities and still fails.

```python
def worst(n, **options):
    return max(pole_errors(AngularMomentumForm, n, None, **options)[:2])


assert worst(64) < .6 * worst(32) < .05
assert worst(64, polar=False) > 1.9 * worst(32, polar=False) > 5
```

Largest error of the tendency of the wind, in units of W²/r for the steady flow over the poles, and of order one for random flows with rotation
(root mean square over 4 flows):

| Rows | | 32 | 64 | 128 |
|---|---|---|---|---|
| Flow over the poles, largest | plain | 3.3 | 6.7 | 14 |
| | **repaired** | 3.4×10⁻² | 1.8×10⁻² | 8.9×10⁻³ |
| | vorticity form (`climt_fv.cgrid`) | 1.7×10⁻² | 8.8×10⁻³ | 4.5×10⁻³ |
| Random flows, rms error of u | plain | 1.1×10⁻¹ | 5.4×10⁻² | 2.7×10⁻² |
| | **repaired** | 3.8×10⁻² | 1.7×10⁻² | 8.2×10⁻³ |
| | vorticity form | 5.2×10⁻² | 2.4×10⁻² | 1.2×10⁻² |
| Random flows, rms error of v | plain | 2.2×10⁻¹ | 2.3×10⁻¹ | 2.3×10⁻¹ |
| | **repaired** | 1.6×10⁻² | 5.8×10⁻³ | 2.5×10⁻³ |
| | vorticity form | 1.6×10⁻² | 6.3×10⁻³ | 2.8×10⁻³ |

In random flows the largest error, in the row next to the pole, is about 1 for the repaired form and 1.6 for the vorticity form at every resolution.
It is bounded but does not fall, on either scheme.

## 6. Runs

These budgets are exact in space. Time stepping adds its own error. The repaired form steps mass × a itself, and every tendency of it is a
difference of fluxes, so Runge–Kutta steps conserve the total exactly. Everything else drifts at the order of the scheme. Ten days
of RK3 with about 2500 cells and no dissipation. HD 209458b has eddies of 500 m/s on a rotation of 1500 m/s:

| Change of angular momentum over that of the winds | Earth | Titan | HD 209458b |
|---|---|---|---|
| Hexagons | −4×10⁻⁵ | −2×10⁻⁵ | −1×10⁻⁴ |
| Hexagons, corrected | 1×10⁻⁶ | −2×10⁻⁷ | −2×10⁻⁶ |
| Cubed sphere | −3×10⁻⁴ | 4×10⁻⁵ | −3×10⁻⁴ |
| Cubed sphere, corrected | 1×10⁻⁶ | −3×10⁻⁷ | 6×10⁻⁶ |
| Latitude–longitude, vorticity form | 8×10⁻⁷ | −5×10⁻⁷ | −7×10⁻⁶ |
| **Latitude–longitude, section 5** | 10⁻¹⁴ | 10⁻¹⁶ | 10⁻¹⁶ |

Energy changes by the same amount on all grids to within a factor of two on Earth and HD 209458b: −6 to −7×10⁻⁴ and −2 to −4×10⁻⁵ of the initial kinetic
energy. On Titan it is −4×10⁻⁶, and −2×10⁻⁵ on the cubed sphere. With half the time step the drift on Earth is eight times smaller, as expected
of a third-order scheme.

**Strong flow.** With eddies of 1500 m/s on HD 209458b the flow is close to the speed of gravity waves, and without dissipation the layer can empty.
In ten days it did so in 1 of 5 runs on hexagons and in 5 of 5 on latitude–longitude, with either form. Five coarse runs do not settle why. The polar
filter is a suspect: it slows waves but not advection next to the poles. One of the cases that failed (vorticity form, day 1.5) ran past that time
without the filter at 1/30 of the time step, while with the filter a quarter of the time step did not help. **This is the main open question for hot Jupiters on a latitude–longitude grid.**
*Found since:* runs without the filter fail too. With upwind faces and the filter on the mass flux all five finish ([`sphere_gate.md`](sphere_gate.md), section 4).

## 7. With layers

Take a mass coordinate, and let a layer have mass m, pressure p, geopotential Φ and thickness ΔΦ = mα. The pressure torque
on an edge, summed over layers, is again a difference between the two columns, plus the torque of the mountains:

```python
K = 3
P1, P2, F1, F2 = [sp.symbols(f"{name}0:{K + 1}") for name in ("P", "Q", "F", "H")]     # pressure, geopotential at interfaces


def mid(q, k):
    return (q[k] + q[k + 1]) / 2


edge = sum((P1[k + 1] - P1[k] + P2[k + 1] - P2[k]) / 2 * (mid(F2, k) - mid(F1, k))
           + (F1[k] - F1[k + 1] + F2[k] - F2[k + 1]) / 2 * (mid(P2, k) - mid(P1, k)) for k in range(K))
column = [sum(mid(P, k) * (F[k] - F[k + 1]) for k in range(K)) for P, F in ((P1, F1), (P2, F2))]
ground, top = [(P1[k] + P2[k]) / 2 * (F2[k] - F1[k]) for k in (K, 0)]
assert zero(edge - (column[1] - column[0]) - ground + top)
```

The top has constant pressure, so its term is a difference as well. The sum used only one edge and the two columns beside it, so **it holds
on hexagons as it does on latitude–longitude**. The force takes this form if the potential temperature at an edge is θ̂ = mean(mα) δp / (mean(m) δΠ), with Π
the Exner function. With the same θ̂ in the heat flux, energy is exact too. On random rough states over mountains:

```python
for grid in (hexagons, cube):
    energy_rate, torque, vertical = columns.check(grid, crossing=0.)
    assert abs(energy_rate) < 1e-9 and abs(torque) < 1e-15
energy_rate, torque, vertical = columns.check(hexagons)                               # with mass crossing the layers
assert max(abs(energy_rate), abs(torque), abs(vertical)) < 1e-9
assert abs(columns.check(hexagons, consistent=False)[1]) > 1e-7                       # plain mean of theta
assert abs(columns.check(cube)[0]) > 1e-6
```

The last line is a further cost of the cubed sphere. With a full matrix M_i, wind carried between layers conserves energy only if a linear system
is solved over the whole layer. I have not built that.

The vertical coordinate, the true radius and the choice of heat variable belong to the page on the dycore's equations.

## 8. What breaks this in a real model

- **The polar filter.** Both forms stay exact if the filter S acts on the wind *before* it is multiplied by the mass, and on the force *after*:
  Φ = m S(u), du/dt = S(m × force)/m. The work Σ m S(u) × force is then the same on both sides, and each row keeps its total force. The design
  document filters the mass fluxes and the velocity tendencies instead. That conserves energy as well, if the filtered fluxes are used in both
  the mass equation and the vorticity flux, but it changes the angular momentum.
  *Found since:* that rule leaves the mass flux of a smooth wind over the pole unfiltered, so the time step falls as the square of the spacing. With layers the
  mass fluxes can be filtered and the withheld work returned as heat, but entropy then keeps the short step unless it is filtered too. The dycore's spec therefore keeps the rule above:
  [`sphere_gate.md`](sphere_gate.md), section 3.
- **Limiters and upwinding.** In section 5 they do not affect angular momentum. The energy they remove has to be returned as heat.
- **Viscosity.** It is free of torque only if it leaves rigid rotation alone. The vector Laplacian of `climt_fv.cgrid` damps it at the rate 2ν/r².

## 9. What is not shown

- Long or turbulent runs, and the growth of noise near the grid scale. Exact energy does not prevent it.
- Any of this in three dimensions beyond the budgets of section 7: no vertical modes, no acoustic steps, no deep geometry.
- The repaired form of section 5 with upwind values, and with rows other than those of the `dh` sampling (the pole half a spacing from the first row).
- Potential enstrophy. The vorticity form can be made to control it; the angular-momentum form cannot.
- Cost on a GPU, or tracer transport on hexagons.

## References

I have read only the abstracts of these papers. The derivations above are my own, checked by the code on this page.

- Dubos et al. 2015, DYNAMICO, an icosahedral hydrostatic dynamical core, GMD 8, 3131, doi:10.5194/gmd-8-3131-2015
- Ringler, Thuburn, Klemp & Skamarock 2010, energy and potential vorticity on arbitrary C-grids, JCP 229, 3065, doi:10.1016/j.jcp.2009.12.007
- Sadourny 1975, the energy- and enstrophy-conserving schemes used in `climt_fv.cgrid`, JAS 32, 680
- Tadmor 1987, fluxes that conserve energy (the form of G), Math. Comp. 49, 91
- Thuburn, Cotter & Dubos 2014, a hexagonal grid against a cubed sphere, GMD 7, 909, doi:10.5194/gmd-7-909-2014
- Thuburn, Ringler, Skamarock & Klemp 2009, the weights w_ef, JCP 228, 8321, doi:10.1016/j.jcp.2009.08.006
- Toniazzo et al. 2020, enforcing angular momentum in CAM's finite-volume core, GMD 13, 685, doi:10.5194/gmd-13-685-2020
- Weller 2014, non-orthogonal C-grids, GMD 7, 779, doi:10.5194/gmd-7-779-2014
