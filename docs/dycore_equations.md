# The dycore's equations, derived and checked

This page builds the equations of the planned compressible dycore from the published deep-atmosphere equations and justifies
its two main choices:

1. **The true radius.** r = a + z, with z the actual height of a level. A fixed radius per level was the alternative.
2. **Angular momentum as the variable carried**, in place of the zonal wind.

The reasons, in the order they matter for climate and giant-planet runs:

| | True radius, carrying angular momentum | Fixed radius per level |
|---|---|---|
| Continuous equations | conserve mass, energy, angular momentum, potential vorticity (section 4) | the same (section 7) |
| Discrete model | energy and angular momentum both exact in space, for all four models (section 6) | not worked out |
| Accuracy | exactly the published equations (section 3) | its deep-atmosphere terms miss part of the vertical motion: 26 % on Earth at 1/k = 1000 km (section 7) |
| Cost | r is a three-dimensional factor that changes in time; no extra equation (section 5) | constant factors, but an extra column integral |

**Why both conservation laws matter.** Superrotation and jets grow from small differences between large torques. A Titan model on
a finite-volume core could not build up angular momentum because the core's numerical torques cancelled the friction ([Lora et
al. 2015](https://arxiv.org/abs/1412.7995)). CAM's finite-volume core has a numerical sink of 15–30 % of the physical sources
([Toniazzo et al. 2020](https://doi.org/10.5194/gmd-13-685-2020)). A hot-Jupiter run lost 3 % of its angular momentum in 1000 days
to a filter acting on velocity ([Christie et al. 2024](https://arxiv.org/abs/2406.02231)).

The code blocks run from top to bottom in one Python session, and `tests/test_docs.py` runs them. Every field is an arbitrary
function of longitude, latitude, level and time, so an expression that simplifies to zero is zero for any flow. More tests are in
`tests/test_dycore_equations.py`; the design choices are in the
[equation-set spec](superpowers/specs/2026-12-23-dycore-equation-set.md).

## 1. The picture

Rotation and curvature push a moving parcel upward with the acceleration Γ = (u² + v²)/r + 2Ω cos φ u. That push is the rate at
which kinetic energy falls as r grows **at fixed angular momentum**, like a skater extending their arms. So if the model carries
angular momentum, the winds, the upward push and the energy budget all follow from one function, the total energy. Nothing has
to be arranged term by term, and when a level moves up or down its new radius changes the wind, while the air keeps its angular momentum.

## 2. Notation

The vertical coordinate η runs from 0 at the top to 1 at the surface. "Per unit area" always means the area of a reference
sphere of radius a.

| Symbol | Code | Meaning |
|---|---|---|
| $u, v, w$ | `u, v, w` | eastward, northward and upward velocity |
| $\dot\eta$ | `etadot` | velocity across levels |
| $z, p$ | `z, p` | height, pressure |
| $m$ | `m` | mass per unit area per unit η |
| $V(z)$ | `V` | volume below z per unit area, $((a+z)^3-a^3)/3a^2$ |
| $\alpha = -(\partial V/\partial\eta)/m$ | `alpha` | specific volume |
| $\Phi = g_0 a z/(a+z)$, $g = d\Phi/dz$ | `Phi`, `g` | geopotential, gravity |
| $\Gamma = (u^2+v^2)/r + 2\Omega\cos\varphi\,u$ | `Gamma` | upward acceleration by rotation and curvature |
| $C$ | `C` | mass lost to condensation, per unit mass of air per second |

```python
import sympy as sp

lam, phi, eta, t = X = sp.symbols("lam phi eta t", real=True)
a, Om, g0 = sp.symbols("a Omega g0", positive=True)
u, v, w, z, m, p, etadot, C, PhiHat = [
    sp.Function(name)(*X) for name in ("u", "v", "w", "z", "m", "p", "etadot", "C", "PhiHat")]
c, s = sp.cos(phi), sp.sin(phi)
D = sp.diff


def zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


V = ((a + z)**3 - a**3) / (3 * a**2)
Vz = ((a + z) / a)**2                      # dV/dz
Phi = g0 * a * z / (a + z)
g = g0 * a**2 / (a + z)**2
alpha = -D(V, eta) / m
```

The operators need a radius `r`, so they are written once and used for both options:

```python
class Operators:
    def __init__(self, r):
        self.r = r
        self.lamdot, self.phidot = u / (r * c), v / r
        self.Gamma = (u**2 + v**2) / r + 2 * Om * c * u

    def grad(self, q):
        """Horizontal gradient along levels."""
        return D(q, lam) / (self.r * c), D(q, phi) / self.r

    def advect(self, q):
        return self.lamdot * D(q, lam) + self.phidot * D(q, phi) + etadot * D(q, eta)

    def div(self, q):
        """Divergence of the flux of q, per unit area and unit eta."""
        return D(q * self.lamdot, lam) + D(c * q * self.phidot, phi) / c + D(q * etadot, eta)

    def horizontal_forces(self, rdot):
        """Du/Dt and Dv/Dt. rdot is the parcel's Dr/Dt."""
        r = self.r
        pressure = [-alpha * dp - D(p, eta) / m * dV for dp, dV in zip(self.grad(p), self.grad(V))]
        du = u * v * s / (r * c) + 2 * Om * s * v - (2 * Om * c + u / r) * rdot + pressure[0]
        dv = -u**2 * s / (r * c) - 2 * Om * s * u - v / r * rdot + pressure[1]
        return du, dv
```

## 3. The true radius gives the published deep equations

With r = a + z, a parcel's distance from the centre changes at the rate Dr/Dt = w, and

$$\delta\,\frac{Dw}{Dt} = -g + \frac{1}{m}\frac{\partial p}{\partial\eta}\frac{dV}{dz} + \Gamma ,\qquad \frac{Dz}{Dt} = w ,$$

with δ = 1 for the non-hydrostatic model and δ = 0 for the quasi-hydrostatic one. These are equations (2.17)–(2.19) of White
et al. (2005), written on levels instead of at constant height:

```python
true = Operators(a + z)
du, dv = true.horizontal_forces(rdot=w)
vertical = -g + D(p, eta) * Vz / m + true.Gamma

r = a + z
p_z = D(p, eta) / D(z, eta)                # gradients at constant height
p_lam, p_phi = D(p, lam) - p_z * D(z, lam), D(p, phi) - p_z * D(z, phi)

assert zero(du - (-u*w/r + u*v*s/(r*c) + 2*Om*v*s - 2*Om*w*c - alpha * p_lam / (r*c)))
assert zero(dv - (-v*w/r - u**2*s/(r*c) - 2*Om*u*s - alpha * p_phi / r))
assert zero(vertical - ((u**2 + v**2)/r + 2*Om*u*c - g - alpha * p_z))
```

## 4. The true radius conserves angular momentum and energy

**Angular momentum.** Following a parcel, r cos φ (u + Ω r cos φ) changes only through the divergence of a pressure torque:

```python
W = w * c - r * s * true.phidot            # D(r cos phi)/Dt
dA = r * c * du + (u + 2 * Om * r * c) * W
torque = D(p * D(V, eta), lam) - D(p * D(V, lam), eta)
assert zero(m * dA - torque)
```

**Energy.** Kinetic, potential and internal energy change only through a divergence and the condensate that leaves. The first
law gives the internal energy, with condensate leaving at enthalpy h_c. In the quasi-hydrostatic model w²/2 is not part of
the kinetic energy, and hydrostatic balance replaces the equation for w.

```python
e, h_c = sp.symbols("e h_c")


def energy_residual(ops, du, dv, vertical_work):
    """m D(K + Phi + e)/Dt, less the divergence of the pressure work and the enthalpy lost with the condensate."""
    V_t = Vz * (w - ops.advect(z))
    m_dalpha = -(D(V_t, eta) + ops.div(D(V, eta))) + m * alpha * C
    m_de = -p * m_dalpha + m * C * (e + p * alpha - h_c)
    pressure_work = ops.div(p * D(V, eta)) + D(p * V_t, eta)
    return m * (u * du + v * dv + vertical_work) + m_de - pressure_work - m * C * (e - h_c)


assert zero(energy_residual(true, du, dv, w * (vertical + g)))                              # non-hydrostatic
assert zero(energy_residual(true, du, dv, w * (D(p, eta) * Vz / m + true.Gamma)))           # quasi-hydrostatic
```

This holds for the non-hydrostatic and the quasi-hydrostatic model, provided the w in the horizontal equations is the rate at which
parcels really rise, Dz/Dt. The quasi-hydrostatic model has no equation for w, so that looks like a difficulty. It isn't.

## 5. Carrying angular momentum removes w from the wind equations

Carry these two in place of u and v:

$$A = r\cos\varphi\,(u + \Omega r\cos\varphi), \qquad B = r v .$$

A is the axial angular momentum per unit mass. Their equations contain neither w nor the rate at which levels move:

$$\frac{DA}{Dt} = -\alpha\frac{\partial p}{\partial\lambda} - \frac{1}{m}\frac{\partial p}{\partial\eta}\frac{\partial V}{\partial\lambda},
\qquad
\frac{DB}{Dt} = -\tan\varphi\,(u^2 + 2\Omega r\cos\varphi\,u) - \alpha\frac{\partial p}{\partial\varphi}
- \frac{1}{m}\frac{\partial p}{\partial\eta}\frac{\partial V}{\partial\varphi}$$

```python
def pressure_force(x):
    return -alpha * D(p, x) - D(p, eta) / m * D(V, x)


assert zero(dA - pressure_force(lam))
dB = r * dv + v * w                        # D(r v)/Dt
assert zero(dB + s / c * (u**2 + 2 * Om * r * c * u) - pressure_force(phi))
```

The winds are recovered from A, B and the heights. Γ is then minus the derivative of the kinetic energy with respect to r, at fixed A
and B:

```python
A_, B_, r_ = sp.symbols("A B r", positive=True)
kinetic = ((A_ / (r_ * c) - Om * r_ * c)**2 + (B_ / r_)**2) / 2
winds = {A_: r_ * c * (u + Om * r_ * c), B_: r_ * v}
assert zero(-D(kinetic, r_).subs(winds) - ((u**2 + v**2) / r_ + 2 * Om * c * u))
assert zero(D(kinetic, r_, 2) - (3 * A_**2 / (r_**4 * c**2) + Om**2 * c**2 + 3 * B_**2 / r_**4))      # never negative
```

**Hydrostatic heights.** Gravity, Γ and the vertical pressure force are together minus ∂(energy)/∂z at fixed A, B, mass and entropy. So
hydrostatic balance is the statement that the heights make the energy stationary, and it is solved in each column with a symmetric
tridiagonal matrix. The last line above says that rotation and curvature only stabilise that problem. In resting isothermal columns
of 3 and 10 scale heights the lowest eigenvalue of the matrix is 0.36–1.08 g/H on Earth, Titan and HD 209458b
([`run.py column`](superpowers/specs/evidence/2026-12-23-discrete-budgets/run.py)), so the stationary point is a minimum.

*Whose idea this is.* Carrying the absolute momentum and defining hydrostatic balance by the energy's derivative is Dubos and Tort's
(2014; Tort et al. 2015), for exactly these quasi-hydrostatic equations, and it is how DYNAMICO works (Dubos et al. 2015).

## 6. A discrete model can conserve both

The principle is Simmons and Burridge's (1981, §3d–e): choose the pressure force so that angular momentum is conserved, then the thermodynamic equation so that energy is. They did it for the vertical differences of
the shallow hydrostatic equations, with temperature as the variable. Here it covers the horizontal too, and the deep and non-hydrostatic equations, with entropy as the variable.

Dubos and co-workers obtain energy conservation on a grid this way, and say that the discrete angular-momentum budget still has to be
checked. This section adds that budget. Each statement below is about the discrete model in space, with time continuous.

**Step 1: advection.** Let mass cross the face between two momentum cells at the rate *flux*. Each cell feels half of flux × (difference of
A). With the mass equation this is a flux of A with the mean face value, so what one cell loses the other gains:

```python
flux, A1, A2 = sp.symbols("flux A1 A2")
M_dA = -flux * (A2 - A1) / 2                         # M dA/dt in each of the two cells; dM/dt is -flux and +flux
assert zero((M_dA - A1 * flux) + flux * (A1 + A2) / 2)
assert zero((M_dA + A2 * flux) - flux * (A1 + A2) / 2)
```

**Step 2: the work this does.** The kinetic energy the two cells gain is minus *work*. It vanishes when they are at the same distance from
the axis. Otherwise it is the work of the centrifugal and Coriolis forces on a parcel that crosses the face:

```python
l1, l2, R1, R2, dl, dR = sp.symbols("l1 l2 R1 R2 dl dR")        # angular velocity, distance from the axis


def ang(l, R):
    return (l + Om) * R**2


def kin(l, R):
    return l**2 * R**2 / 2


work = flux * ((l1 + l2) / 2 * (ang(l2, R2) - ang(l1, R1)) - (kin(l2, R2) - kin(l1, R1)))
gained = (l1 + l2) * M_dA.subs({A1: ang(l1, R1), A2: ang(l2, R2)}) - flux * kin(l1, R1) + flux * kin(l2, R2)
assert zero(gained + work)
assert zero(work.subs(R2, R1))
small = work.subs({l2: l1 + dl, R2: R1 + dR})
first_order = D(small, dl).subs({dl: 0, dR: 0}) * dl + D(small, dR).subs({dl: 0, dR: 0}) * dR
assert zero(first_order - flux * (l1**2 + 2 * Om * l1) * R1 * dR)
```

So the energy closes if that same expression, not some other approximation to it, is used as the force in the equation of the
velocity that carries the flux. For the meridional velocity this **is** the discrete Coriolis and curvature force. The pressure
force follows in the same way from the derivatives of the energy with respect to mass and entropy, with the same face value of entropy that the
transport uses, limited or not.

**Step 3: the pressure torque.** Written with face values of pressure, the torque on a cell is a difference of p ΔV between its ends plus a
difference of p ∂V/∂λ between its top and bottom. Summed over the globe, only the mountain torque is left. This is not identical to the
force in step 2. The two differ by terms of third order in the grid differences.

**Step 4: return the difference as heat.** Use the torque of step 3 in the equation for A. The work it fails to do, and a similar third-order
remainder in the vertical transport, go into the entropy equation of the cell where they arise, as remainder/T. T is never zero, so this is
always defined, and it is within the truncation error of the terms it corrects.

**The result.** For any flow, over any terrain, with the true radius:

- total angular momentum changes only by the mountain torque, whatever face values of A are used, upwind or limited included;
- total energy, with the work against the lid, is constant, if the kinetic energy lost to an upwind face value is also returned as heat.

A prototype in float64 on random, rough states over terrain ([`scheme.py` and
`run.py`](superpowers/specs/evidence/2026-12-23-discrete-budgets/)) confirms it for all four models, deep or shallow, hydrostatic or not, on
Earth and Titan, with centred and with upwind fluxes:

| Relative to the sum of absolute terms | All 16 cases |
|---|---|
| energy tendency | below 10⁻¹⁶ |
| angular momentum tendency minus mountain torque | below 10⁻¹⁶ |
| energy tendency if the returned heat is left out | up to 10⁻² |

**A correction (2026-12-24).** Over hills that prototype takes a wrong pressure at the ground, which counts the pressure of the lowest layer twice. The budgets in the table close for any pressure there, so they stand, but the force on the air over a slope was wrong
([The vertical slice](vertical_slice.md), section 2). The runs below are over flat ground and are not affected.

**In time.** M × A is what the model steps, and every tendency is a difference of fluxes. A Runge–Kutta step is a linear combination of such
tendencies, so it conserves the sum exactly at any time step. Energy is not linear, so it drifts at the order of the scheme. Over
one day with RK3 (24 × 12 × 8 cells, quasi-hydrostatic, no filter or damping):

| | time step | energy drift | change in the winds' angular momentum |
|---|---|---|---|
| Earth | 240 s | −7.5×10⁻⁴ W m⁻² | round-off (10⁻¹³) |
| Earth | 120 s | −9.4×10⁻⁵ W m⁻² | round-off |
| Earth, upwind A | 120 s | −1.3×10⁻⁴ W m⁻² | round-off |
| Titan | 120 s | −5.2×10⁻³ W m⁻² | round-off |
| Earth, the energy's own pressure force, no returned heat | 120 s | −1.7×10⁻² W m⁻² | −4×10⁻⁴ of it |

**How large the correction is.** In smooth waves of 10 m/s on a jet, its rms is a small and second-order fraction of the adiabatic heating:

| | 32 × 16 × 15 | 64 × 32 × 30 | 128 × 64 × 60 |
|---|---|---|---|
| returned heat over adiabatic term, Earth | 0.8 % | 0.2 % | 0.06 % |
| the same, Titan | 0.7 % | 0.2 % | 0.05 % |
| spurious global torque of the vector-invariant form, Earth (N m⁻²) | 3.0×10⁻⁴ | 8.1×10⁻⁵ | 2.1×10⁻⁵ |
| the same, Titan (N m⁻²) | 3.6×10⁻³ | 1.0×10⁻³ | 2.6×10⁻⁴ |

The vector-invariant form (vorticity flux and gradient of kinetic energy) is what the spec first chose. It conserves energy equally well, but
its torque has no reason to sum to zero. In flow this smooth the error is small. In a real model it need not be: Toniazzo et al. trace most of
CAM's sink to the kinetic-energy gradient of this form. The flux form for
A has no such term.

**What this gives up, and what can still break it.**

- The vector-invariant form's control of vorticity and potential enstrophy. This form does not have it.
- Entropy is no longer exactly conserved without heating: it receives the remainder of step 4.
- Damping must act on the tendency of M × A and keep its zonal mean, never on the stored velocity. Its energy loss has to be returned as heat.
  The polar filter is treated below.
- Not tested: long runs in three dimensions, an atmosphere at rest over mountains, and acoustic sub-steps. Noise near the grid scale is tested in shallow water
  ([`sphere_gate.md`](sphere_gate.md), section 4): it needs upwind-biased face values, which the spec takes as the default.

**Flow across the poles.** Exact budgets do not make a scheme accurate. In steps 1 and 2 as written, the error next to each pole doubles
when the grid is refined, for any flow that crosses the pole. Zonal jets do not show it. The parallel work on horizontal grids found this,
and the first two of the three repairs below. It derives them in shallow water ([`horizontal_grids.md`](horizontal_grids.md), section 5). There is room for them because the budgets are exact for *any* face value of A and *any*
formula for the energy.

*Repair 1: the face value of A.* With the mean, the curvature force is 4/3 of the right value where R goes from half a row to one and a half rows.
Take the face value R₁R₂(ū/R̄ + Ω) instead, with ū and R̄ the means of u and R. The force is then exactly the metric term
(R₂ − R₁)(ū²/R̄ + 2Ωū):

```python
def force(face):                                     # the work per unit flux, less the change of kinetic energy
    return l1 * (face - ang(l1, R1)) + l2 * (ang(l2, R2) - face) - (kin(l2, R2) - kin(l1, R1))


R_mean, u_mean = (R1 + R2) / 2, (l1 * R1 + l2 * R2) / 2
metric_term = (R2 - R1) * (u_mean**2 / R_mean + 2 * Om * u_mean)
face = R1 * R2 * (u_mean / R_mean + Om)
assert zero(force((ang(l1, R1) + ang(l2, R2)) / 2) - work / flux)                # step 2 again
assert zero(force(face) - metric_term)
uniform = (work / flux / metric_term).subs({Om: 0, l1: 1 / R1, l2: 1 / R2})      # u = 1 on both rows
assert uniform.subs({R1: sp.Rational(1, 2), R2: sp.Rational(3, 2)}) == sp.Rational(4, 3)
```

*Repair 2: a zonal flux in the polar row.* That face value is too small, by the same amount on every row edge near the pole, because R₁R₂ is
R̄² − (R₂ − R₁)²/4. The missing flux cancels between the two edges of a row, except in the polar row, which has only one. A zonal flux
of A in that row, proportional to (ω₁² + ω₁ω₂ + ω₂²)/6 with ω the angular velocity, makes up for it. It telescopes, so it exerts no torque. Its
work is a difference of ω³/6, so it does none:

```python
assert zero(R1 * R2 - (R_mean**2 - (R2 - R1)**2 / 4))
assert zero((l1**2 + l1 * l2 + l2**2) / 6 * (l2 - l1) - (l2**3 - l1**3) / 6)
```

*Repair 3: the kinetic energy of v.* The edge at the pole has length zero, so a plain mean of v² gives the polar cell half of what it should have.
There are two ways to make up for it.

- **A sum around the pole, which the spec uses.** Keep the plain mean, and replace the spurious force it leaves by one sum over longitude that does the same work
  (`repairs="123"` with `weighted=False` in the prototype). [`sphere_gate.md`](sphere_gate.md), section 2, derives and tests it.
- *Weights by edge length,* which this page first chose: cos φ at the edge over cos φ at the centre, as in `cgrid.kinetic_energy`. This only changes the formula for the energy, and
  everything else follows from its derivatives. The budgets are exact and the winds as accurate, but **the returned heat is wrong**: W³/(a Δφ) sin²λ cos λ
  in the polar row for flow at speed W over the pole, which doubles when the grid is refined.

The tables below are with the weights. The sum has nearly the same errors in the winds, and no false heating.

All 16 cases above include the repairs. For steady flow over the poles (rigid rotation about an equatorial axis, no planetary rotation) the exact tendency is
zero. The largest errors on 24 layers, in units of U²/a (`run.py pole`):

| rows | ∂v/∂t, before | ∂v/∂t, repaired | ∂u/∂t, repaired |
|---|---|---|---|
| 16 | 1.5 | 0.012 | 0.059 |
| 32 | 3.3 | 0.009 | 0.030 |
| 64 | 6.7 | 0.008 | 0.015 |

The part of the ∂v/∂t error that stays comes from the layers: it is 0.045 with 3 of them. Run in time on 16 rows without filter or damping, v is wrong by 62 % of U after one day before the
repair. After it, the largest error is 1.9 %, and it is 0.7 % on day 5 (`run.py crossing`).

For general smooth flow across the poles, with divergence and vertical motion, the exact answer is the limit of the scheme at infinite horizontal resolution, found by automatic
differentiation ([`horizontal_limit.py`](superpowers/specs/evidence/2026-12-23-discrete-budgets/horizontal_limit.py)). Errors in 10⁻⁴ m s⁻², largest and (in brackets) rms, for winds of about
12 m/s without planetary rotation, where the rms of ∂v/∂t itself is 2.4:

| | ∂u/∂t, 32 rows | ∂u/∂t, 64 rows | ∂v/∂t, 32 rows | ∂v/∂t, 64 rows |
|---|---|---|---|---|
| before | 3.5 (0.087) | 3.6 (0.042) | 8.7 (0.30) | 17.7 (0.31) |
| repaired | 1.6 (0.037) | 1.6 (0.016) | 0.85 (0.037) | 0.50 (0.011) |
| repaired, with the velocity filtered | 0.83 (0.028) | 0.80 (0.010) | 0.79 (0.037) | 0.44 (0.011) |
| `cgrid`'s vector-invariant operators | 3.0 (0.075) | 2.8 (0.037) | 0.86 (0.035) | 0.77 (0.014) |

Leaving out any one of the three brings back an error that grows, in u or in v. The same holds for the deep model, on Earth and Titan.
**One error remains:** in the row next to the pole, ∂u/∂t has an error that does not shrink. It is of the size of the advection itself there, about half of that of the library's
operators. It covers an area that shrinks as the square of the row spacing, so the rms converges.

**The polar filter can keep both budgets exact in two ways.** Let S be the filter: a symmetric linear map of each row that keeps the row's sum. Both ways apply it to
mass × acceleration at the end. They differ in the mass flux.

*On the velocity.* Apply S to the velocity before that carries mass, so the mass flux is M S(ω):

$$M\frac{dA}{dt} = S(X) \qquad\text{in place of}\qquad M\frac{dA}{dt} = X .$$

The work is then Σ ω S(X) = Σ S(ω) X, which is the work that the unfiltered scheme already balances with the flux M S(ω). The torque Σ S(X) = Σ X is unchanged. So nothing is
lost, and no heat has to be returned. This comes from the parallel work. In the prototype, with the library's own `polar_filter`, both budgets stay below 10⁻¹⁶ in the same 16 cases.
The flow over the poles on 16 rows runs with a time step of 480 s, where the unfiltered scheme blows up, and with the same error as at 120 s (0.6 % of U at most).

*On the mass flux.* Use the flux S(M ω). The torque is still Σ X, but the work no longer matches, and the difference has to be returned as heat, like the other remainders.
Both budgets are then as exact.

**The spec takes the first** (the maintainer's choice, 2026-12-24). Its price is the time step. S passes a smooth wind W over the pole untouched. With the velocity filtered, that wind carries mass anomalies across the narrow polar cells
unfiltered, so the step is limited to √3 a Δφ Δλ/(2W), which falls as the square of the spacing. That is 7000 s for the run above, but 98 s at 96 rows and 60 m/s. Filtering the mass
flux lifts this limit for mass. Entropy is then still carried by the smooth mean flux and has the same limit, so nothing is gained unless entropy is filtered as well.
[`sphere_gate.md`](sphere_gate.md), section 3, compares the forms, with a third one from Tort et al. (2015).

A third way, S on the mass flux and on the *acceleration*, conserves energy but not angular momentum.

I have not found this combination published for these equations. Schemes that conserve momentum and kinetic energy together through
the average of the flux and advective forms are established in computational fluid dynamics (Morinishi 2010, not read).

## 7. The alternative: a fixed radius per level

With r = R(η) the metric factors never change during a run. Conservation then forces two substitutions:

1. Dr/Dt is R′η̇, not w, because a parcel's radius changes only when it crosses levels.
2. Γ leaves the vertical equation. It acts on the horizontal one as −∇Φ̂, with ∂Φ̂/∂η = R′Γ.

```python
R = sp.Function("R")(eta)
profile = Operators(R)
rdot = D(R, eta) * etadot


def profile_forces(rdot):
    du, dv = profile.horizontal_forces(rdot)
    return du - profile.grad(PhiHat)[0], dv - profile.grad(PhiHat)[1]


def angular_momentum_residual(du):
    dA = R * c * du + (u + 2 * Om * R * c) * (rdot * c - R * s * profile.phidot)
    return m * dA - torque + D(m * PhiHat, lam) - PhiHat * D(m, lam)


du_p, dv_p = profile_forces(rdot)
assert zero(angular_momentum_residual(du_p))

m_t = -profile.div(m)                      # plus the sink, which the residual already holds
residual = energy_residual(profile, du_p, dv_p, w * D(p, eta) * Vz / m)
residual += profile.div(m * PhiHat) + PhiHat * m_t
assert zero(residual.subs(D(PhiHat, eta), D(R, eta) * profile.Gamma))
```

The terms Φ̂ ∂m/∂λ and Φ̂ ∂m/∂t that are left over vanish when summed over a column, if m = A′p₀ + B′π_s and

$$\hat\Phi(\eta) = \int_0^1 B\,R'\Gamma\,d\eta - \int_\eta^1 R'\Gamma\,d\eta .$$

```python
b, k0, k1, k2, x = sp.symbols("b k0 k1 k2 x")
B = b * eta + (1 - b) * eta**2             # any B with B(0) = 0, B(1) = 1
G = k0 + k1 * eta + k2 * eta**2            # R' Gamma
below = -sp.integrate(G.subs(eta, x), (x, eta, 1))
constant = sp.integrate(B * G, (eta, 0, 1))
assert zero(sp.integrate(D(B, eta) * (constant + below), (eta, 0, 1)))
```

So the continuous equations conserve both. (Two mistakes to avoid if this system is ever used: w in place of R′η̇, and the fixed radius in the
cell volumes. Both break conservation or the atmosphere at rest; see `tests/test_dycore_equations.py`.)

**What it leaves out, for any flow.** Hamilton's principle needs only the Lagrangian per unit mass. Its derivative with respect to r at fixed
angular velocities is Γ:

```python
ldot, pdot = sp.symbols("ldot pdot")
lagrangian = r_**2 * (c**2 * ldot**2 + pdot**2) / 2 + Om * r_**2 * c**2 * ldot
assert zero(D(lagrangian, r_).subs({ldot: u / (r_ * c), pdot: v / r_}) - ((u**2 + v**2) / r_ + 2 * Om * c * u))
```

So replacing the height z of a level by its fixed value Z drops (z − Z)Γ from the Lagrangian. It is of first order in Γ, the same order as
the deep-atmosphere effect itself. In the wind equation, a parcel's eastward wind should change by −(2Ω cos φ + u/r)w as it rises. The
fixed radius keeps only the part of w that crosses levels. The part that moves with them, D(z − Z)/Dt, is lost.

**How big that part is in slow flow.** In geostrophic balance, waves with wind U and length scale L tilt levels by fUL/g, which moves them at fU²/g.
Vertical motion across levels is of order U²H/(fL²). Their ratio is

$$\frac{f^2L^2}{gH} = \left(\frac{L}{\sqrt{gH}/f}\right)^2 ,$$

so the lost share grows with scale and is of order one at the external deformation radius √(gH)/f. A linear f-plane model with slowly moving
heating ([`slow_flow.py`](superpowers/specs/evidence/2026-12-23-radius-choice/slow_flow.py)) gives this rms share of w carried by the levels:

| | √(gH)/f | L = 0.1 of it | 0.2 | 0.4 | 0.8 | 1.6 |
|---|---|---|---|---|---|---|
| Earth, 45° N | 2600 km | 3 % | 9 % | 26 % | 59 % | 86 % |
| Titan, in its jet | 2400 km | 2 % | 9 % | 26 % | 59 % | 86 % |
| HD 209458b | 17 000 km | 3 % | 6 % | 25 % | 59 % | 86 % |

L is 1/k. Synoptic waves on Earth sit near 0.3, planetary waves above 0.8. On Titan and on hot Jupiters the main waves and the day–night flow are planetary in
scale.

**In fast waves.** Take exp(ikx − iωt) on an isothermal atmosphere at rest at the equator, with F = 2Ω, scale height H and κ = R_g/c_p. The
vertical structure is e^{z/2H} times a sinusoid of vertical wavenumber μ, with μ² + 1/4H² given by a determinant. First the exact equations, in
height coordinates, so with no level or profile at all:

```python
k, om, F, H, g_, kap = sp.symbols("k omega F H g kappa", positive=True)
N2, inv_c2 = kap * g_ / H, (1 - kap) / (g_ * H)              # buoyancy frequency^2, 1/sound speed^2
U, buoy, P, W_, P_z, W_z = sp.symbols("U buoy P W P_z W_z")


def determinant(equations, eliminate, slopes, unknowns):
    sol = sp.solve(equations, eliminate + slopes, dict=True)[0]
    return sp.Matrix([[D(sp.expand(sol[y]), x) for x in unknowns] for y in slopes]).det()


exact = determinant([
    -sp.I*om*U + sp.I*k*P + F*W_,                            # zonal wind; P is p'/rho
    P_z - N2/g_*P - buoy - F*U,                              # hydrostatic balance with Gamma = F u
    -sp.I*om*buoy + N2*W_,                                   # buoyancy
    W_z - g_*inv_c2*W_ + sp.I*k*U - sp.I*om*inv_c2*P,        # continuity
], [U, buoy], [P_z, W_z], [P, W_])
assert zero(exact - (N2*k**2/om**2 + (1 - 2*kap)*F*k/(H*om) - F**2*inv_c2))
```

Then the fixed radius, in s = −ln p, with ψ = Φ + Φ̂ and W = Ds/Dt:

```python
fixed = determinant([
    -sp.I*om*U + sp.I*k*P + F*H*W_,                          # P stands for psi
    P_z - buoy - H*F*U,                                      # d(Phi)/ds = R_g T', d(PhiHat)/ds = H F u; buoy is R_g T'
    -sp.I*om*buoy + N2*H**2*W_,
    W_z - W_ + sp.I*k*U,
], [U, buoy], [P_z, W_z], [P, W_]) / H**2
assert zero(fixed - (N2*k**2/om**2 + F*k/(H*om)))
```

The coefficient of the term linear in F is **(1 − 2κ)/H exactly, and 1/H with the fixed radius**: 2.3 times too large for a diatomic gas
(κ = 2/7). For these waves it is less accurate than leaving the cos φ terms out. Relative change of wave speed caused by F, for westward
waves, 480 levels, lid at 1/1000 of the surface pressure
([`slice.py`](superpowers/specs/evidence/2026-12-23-radius-choice/slice.py)):

| | mode | height coordinates | true radius | fixed radius |
|---|---|---|---|---|
| Earth | external | +0.035 % | +0.035 % | −0.14 % |
| Earth | first internal | −0.19 % | −0.19 % | −0.46 % |
| Titan | external | +0.09 % | +0.09 % | −0.38 % |
| Titan | first internal | −0.59 % | −0.59 % | −1.4 % |
| HD 209458b | external | +0.28 % | +0.28 % | −1.1 % |
| HD 209458b | first internal | −1.7 % | −1.7 % | −4.1 % |

F here includes the curvature of a mean wind, 2Ω + 2U/a, with U = 30 m/s on Earth, 100 m/s on Titan and 5 km/s on HD 209458b.

These are linear results for an isothermal atmosphere at rest. The statement about the Lagrangian is general.

## 8. The energy variable

The air is dry air, vapour (mass fraction q) and condensate (mass fraction r_c). The condensate is part of the mass, has a heat capacity and no
volume. The model carries

$$\sigma = c_p\ln\frac{T}{T_0} - R\ln\frac{p}{p_0},\qquad c_p = (1-q-r_c)\,c_{pd} + q\,c_{pv} + r_c\,c_c,\qquad R = (1-q-r_c)R_d + q R_v$$

At fixed composition σ plays the part of entropy, and it gives pressure without iteration. Both hold with condensate as without:

```python
T0, p0, cpd, cpv, cc, Rd, Rv, L0, T, P, q, rc = sp.symbols(
    "T0 p0 c_pd c_pv c_c R_d R_v L_0 T P q r_c", positive=True)


def cp(q, rc=0):
    return (1 - q - rc) * cpd + q * cpv + rc * cc


def Rg(q, rc=0):
    return (1 - q - rc) * Rd + q * Rv


def sigma(T, P, q, rc=0):
    return cp(q, rc) * sp.log(T / T0) - Rg(q, rc) * sp.log(P / p0)


internal, volume = (cp(q, rc) - Rg(q, rc)) * T, Rg(q, rc) * T / P
for y in (T, P):                                             # de = T d(sigma) - p d(alpha)
    assert sp.simplify(D(internal, y) - T * D(sigma(T, P, q, rc), y) + P * D(volume, y)) == 0

log_p = (sigma(T, P, q, rc) + cp(q, rc) * sp.log(Rg(q, rc) * T0 / (p0 * volume))) / (cp(q, rc) - Rg(q, rc))
assert sp.simplify(sp.expand_log(log_p - sp.log(P / p0), force=True)) == 0
```

## 9. What a process brings, and what heats the layer

Rain falls, vapour rises from the ground, vapour condenses. Each brings mass to a layer or takes it away, and the question is always how much the layer
warms. Writing a heating for each process by hand is where energy gets lost. There is a shorter way.

**Step 1: the species.** Each has an enthalpy and a share of σ. The latent heat is the difference of two enthalpies, so its variation with temperature is
fixed by the heat capacities:

$$h_d = c_{pd}T,\quad h_v = c_{pv}T,\quad h_c = h_v - L(T),\qquad L(T) = L_0 + (c_{pv}-c_c)(T-T_0),\qquad
\sigma_i = c_i\ln\frac{T}{T_0} - R_i\ln\frac{p}{p_0}$$

```python
def species(T, P):
    """Enthalpy and share of sigma of dry air, vapour and condensate, and the latent heat."""
    latent = L0 + (cpv - cc) * (T - T0)
    share = [ci * sp.log(T / T0) - Ri * sp.log(P / p0) for ci, Ri in ((cpd, Rd), (cpv, Rv), (cc, 0))]
    return (cpd * T, cpv * T, cpv * T - latent), share, latent


def weighted(x, q, rc):
    return (1 - q - rc) * x[0] + q * x[1] + rc * x[2]


assert sp.expand(weighted(species(T, P)[1], q, rc) - sigma(T, P, q, rc)) == 0
```

**Step 2: the energy of a cell.** A cell of fixed volume W holds the mass M, of which Q is vapour and N condensate, and S = Mσ. Its internal energy changes
by

$$dE = T\,dS + g_d\,dM + (g_v-g_d)\,dQ + (g_c-g_d)\,dN,\qquad g_i = h_i - T\sigma_i$$

In words: each kilogram of species i adds g_i at fixed S. The four derivatives are checked here at one state, to 24 digits:

```python
M_, S_, Q_, N_, W_ = sp.symbols("M S Q N W", positive=True)
c_mix, R_mix = cp(Q_ / M_, N_ / M_), Rg(Q_ / M_, N_ / M_)
pressure = p0 * sp.exp((S_ / M_ + c_mix * sp.log(R_mix * T0 * M_ / (p0 * W_))) / (c_mix - R_mix))
temperature = pressure * W_ / (M_ * R_mix)
cell = M_ * (c_mix - R_mix) * temperature - N_ * (L0 - (cpv - cc) * T0)              # h_c = c_c T - (L0 - (c_pv - c_c) T0)

h, share, latent = species(T, P)
gibbs = [hi - T * si for hi, si in zip(h, share)]
at_T_P = {S_: M_ * sigma(T, P, Q_ / M_, N_ / M_), W_: M_ * R_mix * T / P}
numbers = {T0: 273, p0: 10**5, cpd: 1004, cpv: 1860, cc: 4186, Rd: 287, Rv: 461, L0: 2500000, M_: 1000, Q_: 130, N_: 40,
           T: 291, P: 83000}
for y, expected in ((S_, T), (M_, gibbs[0]), (Q_, gibbs[1] - gibbs[0]), (N_, gibbs[2] - gibbs[0])):
    difference = D(cell, y).subs(at_T_P, simultaneous=True) - expected
    assert abs(difference.subs(numbers).evalf(30)) < 1e-24 * abs(expected.subs(numbers).evalf(30))
```

**Step 3: the rule.** Let a process bring the masses Ṁ_i and the energy Ė to a layer at rest. For the layer's energy to change by exactly Ė, S has to change by

$$T\,\dot S = \dot E - \sum_i \dot M_i\,(h_i - T\sigma_i)$$

That is an identity. What it says about temperature is the useful part. The σ_i cancel, and

$$M c_p\frac{DT}{Dt} = \dot E - \sum_i \dot M_i h_i + M\alpha\frac{Dp}{Dt}$$

**The layer warms by the energy brought, less the energy that mass would have at the layer's own temperature.** Mass that arrives as the layer already is
changes no temperature.

```python
M_t, T_t, P_t, q_t, r_t = [sp.Function(name, positive=True)(t) for name in ("M", "T", "P", "q", "r_c")]
Edot, M_d, M_v, M_c = sp.symbols("Edot Mdot_d Mdot_v Mdot_c")
brought, total = (M_d, M_v, M_c), M_d + M_v + M_c
h_t, share_t, latent_t = species(T_t, P_t)
S_dot = (Edot - sum(x * (hi - T_t * si) for x, hi, si in zip(brought, h_t, share_t))) / T_t
rates = {D(M_t, t): total, D(q_t, t): (M_v - q_t * total) / M_t, D(r_t, t): (M_c - r_t * total) / M_t}
S_now = M_t * weighted(share_t, q_t, r_t)
T_rate = sp.solve(sp.expand(D(S_now, t)).subs(rates) - S_dot, D(T_t, t))[0]
heating = sp.simplify(M_t * cp(q_t, r_t) * T_rate - M_t * Rg(q_t, r_t) * T_t / P_t * D(P_t, t))
assert sp.simplify(heating - Edot + sum(x * hi for x, hi in zip(brought, h_t))) == 0
```

**Step 4: the processes.** Each now needs only its masses and its energy.

| Process, at the rate G per unit area | Ṁ_v | Ṁ_c | Ė | the layer warms by |
|---|---|---|---|---|
| condensation, condensate stays | −G | +G | 0 | L G |
| condensation, condensate leaves at once | −G | 0 | −G h_c | L G |
| evaporation from the ground at T_s | +G | 0 | G c_pv T_s | G c_pv (T_s − T) |

```python
G, T_s = sp.symbols("G T_s", positive=True)
for masses, energy_in, warming in (((0, -G, G), 0, G * latent_t),
                                   ((0, -G, 0), -G * h_t[2], G * latent_t),
                                   ((0, G, 0), G * cpv * T_s, G * cpv * (T_s - T_t))):
    case = dict(zip(brought, masses)) | {Edot: energy_in}
    assert sp.simplify(heating.subs(case, simultaneous=True) - warming) == 0
```

So nothing is counted twice when the condensate leaves: the air that stays warms by L G in both cases. In the second one the rule for S is the mass
sink of the earlier drafts, T Ṡ = G (L − T σ_v):

```python
S_sink = (-G * h_t[2] + G * (h_t[1] - T_t * share_t[1])) / T_t
assert sp.simplify(S_sink - G * latent_t / T_t + G * share_t[1]) == 0
```

**Step 5: falling rain.** Rain crosses the top of a layer at the rate J₁, coming from a layer at T_up, and leaves through the bottom at the rate J₂. It brings
its enthalpy and the geopotential of the interface it crosses. With heights measured from the bottom of the layer, the middle being at Φ_mid
and the top at Φ_top, the layer warms by

$$J_1 c_c (T_{up} - T) + J_1(\Phi_{top} - \Phi_{mid}) + J_2\,\Phi_{mid}$$

The first term is the rain's own heat. The other two are the heat of its drag, g J for every metre it falls. Nobody had to write
that term down: it is what the rule leaves over.

```python
J1, J2, T_up, Phi_top, Phi_mid = sp.symbols("J_1 J_2 T_up Phi_top Phi_mid", positive=True)
energy_in = J1 * (h_t[2].subs(T_t, T_up) + Phi_top) - J2 * h_t[2]
case = {M_d: 0, M_v: 0, M_c: J1 - J2, Edot: energy_in - (J1 - J2) * Phi_mid}              # less Phi of what stays
warming = J1 * cc * (T_up - T_t) + J1 * (Phi_top - Phi_mid) + J2 * Phi_mid
assert sp.simplify(heating.subs(case, simultaneous=True) - warming) == 0
```

**Step 6: moving air.** The mass also brings momentum. At a fixed radius the kinetic energy K depends on A and B with the derivatives

$$\frac{\partial K}{\partial A} = \frac{u}{r\cos\varphi} = \dot\lambda,\qquad \frac{\partial K}{\partial B} = \frac{v}{r} = \dot\varphi$$

so a process that brings Ȧ and Ḃ changes the kinetic energy of the layer by Ṁ K + λ̇(Ȧ − ṀA) + φ̇(Ḃ − ṀB). With Φ, which each kilogram also adds, the rule becomes

$$T\,\dot S = \dot E - \sum_i\dot M_i\,(h_i - T\sigma_i + K + \Phi) - \dot\lambda\,(\dot A - \dot M A) - \dot\varphi\,(\dot B - \dot M B)$$

```python
A_, B_, r_ = sp.symbols("A B r", positive=True)
K_AB = (A_ / (r_ * c) - Om * r_ * c)**2 / 2 + (B_ / r_)**2 / 2
assert zero(D(K_AB, A_) - (A_ / (r_ * c) - Om * r_ * c) / (r_ * c))
assert zero(D(K_AB, B_) - B_ / r_**2)
```

Mass that leaves takes its angular momentum with it, and vapour that leaves the ground at rest brings Ω r_s² cos²φ, because the ground turns. The budget of
section 6 gains these terms.

## 10. The pressure force with vapour and condensate

Section 6 takes the pressure force from the derivatives of the energy, with the same face value of entropy that the transport uses. Vapour and
condensate change the energy too, so their face values must enter in the same way. Along a level

$$\nabla\Phi + \alpha\nabla p = \nabla(\Phi + g_d) + \sigma\nabla T + q\,\nabla(g_v - g_d) + r_c\nabla(g_c - g_d)$$

where σ, q and r_c, standing outside the gradients, are the face values. Without the last two terms the right side is not the pressure force at all:

```python
x = sp.Symbol("x", real=True)
T_x, P_x, q_x, r_x = [sp.Function(name, positive=True)(x) for name in ("T", "P", "q", "r_c")]
h_x, share_x, _ = species(T_x, P_x)
g_d, g_v, g_c = [hi - T_x * si for hi, si in zip(h_x, share_x)]
entropy_only = D(g_d, x) + weighted(share_x, q_x, r_x) * D(T_x, x)
whole = entropy_only + q_x * D(g_v - g_d, x) + r_x * D(g_c - g_d, x)
alpha_grad_p = Rg(q_x, r_x) * T_x / P_x * D(P_x, x)
assert sp.simplify(sp.expand(whole - alpha_grad_p)) == 0
assert sp.simplify(sp.expand(entropy_only - alpha_grad_p)) != 0
```

So vapour and condensate have to be transported together with σ, and hand their face values to the force. A tracer that enters neither R nor c_p has no such term
and can be moved separately.

## References

Read: White et al. (2005), *Q. J. R. Meteorol. Soc.* 131, 2081–2107. Dubos et al. (2015), DYNAMICO, *Geosci. Model Dev. Discuss.* 8, 1749–1800.
Taylor et al. (2020), an energy-consistent discretization for HOMME, preprint [arXiv:1908.04430](https://arxiv.org/abs/1908.04430), in part.
Wood and Staniforth (2003), *Q. J. R. Meteorol. Soc.* 129, 1289–1300: the mass coordinate used here. Tort, Dubos and Melvin (2015), Energy-conserving
finite-difference schemes for quasi-hydrostatic equations, *Q. J. R. Meteorol. Soc.* 141, 3056–3075: **the closest work to section 6.** It has the same variables, coordinate
and energy. Its curl form conserves energy exactly, and angular momentum for axisymmetric flow with uniform surface mass (appendix B1).

Quoted from the passages that concern angular momentum only: Toniazzo et al. (2020), Lora et al. (2015), Christie et al. (2024).

Dubos and Tort (2014), *Mon. Weather Rev.* 142, 3860–3880 (§§5, 7 and the appendices). Simmons and Burridge (1981), *Mon. Weather Rev.* 109, 758–766 (§§1–3).

Not read: Morinishi (2010), *J. Comput. Phys.*, known by title.
