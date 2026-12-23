# The dycore's equations, derived and checked

This page builds the equations of the planned compressible dycore from the published deep-atmosphere equations and checks
each step with sympy. Every field is an arbitrary function of longitude, latitude, level and time, so an expression that
simplifies to zero is zero for any flow.

The question it answers is **which radius the model should use**. On a mass coordinate the height of a level moves, so its
distance r from the planet's centre moves too. There are two ways to handle that:

- **True radius:** r = a + z, with z the level's actual height. This is the exact system.
- **Fixed profile:** r = R(η), one radius per level, constant in time. Volume and gravity still use the actual height.

Both conserve mass, energy, axial angular momentum and potential vorticity. They differ in the effect of the cos φ
Coriolis force on waves, where only the true radius is right (section 6). **The choice between them is still open.**

The code blocks run from top to bottom in one Python session; `tests/test_docs.py` runs them. The fuller test set is
`tests/test_dycore_equations.py`, and the design choices are in the
[equation-set spec](superpowers/specs/2026-12-23-dycore-equation-set.md).

## 1. Notation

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

## 2. The true radius gives the published deep equations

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

## 3. The true radius conserves angular momentum and energy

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

So the true radius conserves both in **both** models, provided the w in the horizontal equations is the rate at which parcels
really rise, Dz/Dt.

## 4. Where w comes from in the quasi-hydrostatic model

That model has no equation for w. It isn't needed as a new unknown: in the form that a C-grid model discretises, only
∂z/∂t at a fixed level appears.

```python
K = (u**2 + v**2) / 2
grad_K, grad_z, grad_p, grad_V = true.grad(K), true.grad(z), true.grad(p), true.grad(V)
absolute = u + Om * r * c
zeta = (D(r * v, lam) - D(c * r * absolute, phi)) / (r**2 * c)      # absolute vorticity

u_t = (zeta * v - grad_K[0] - etadot / r * D(r * absolute, eta) - (2 * Om * c + u / r) * D(z, t)
       - true.Gamma * grad_z[0] - alpha * grad_p[0] - D(p, eta) / m * grad_V[0])
v_t = (-zeta * u - grad_K[1] - etadot / r * D(r * v, eta) - v / r * D(z, t)
       - true.Gamma * grad_z[1] - alpha * grad_p[1] - D(p, eta) / m * grad_V[1])

rise = D(z, t) + true.advect(z)            # w = Dz/Dt
assert zero(u_t - (du - true.advect(u)).subs(w, rise))
assert zero(v_t - (dv - true.advect(v)).subs(w, rise))
```

The heights follow from hydrostatic balance, a tridiagonal problem in each column that the model solves anyway. The time
derivative of that same balance gives ∂z/∂t from the tendencies of mass, entropy and wind, with the same matrix. ∂u/∂t in turn
depends on ∂z/∂t, but weakly, so the two are iterated. In a linear slice each pass cuts the error by the factor below.

| | contraction per pass | relative frequency error after 1 pass | after 2 passes |
|---|---|---|---|
| Earth | 3×10⁻⁵ | 2×10⁻⁸ | 8×10⁻¹³ |
| Titan | 3×10⁻⁴ | 7×10⁻⁷ | 2×10⁻¹⁰ |
| HD 209458b | 3×10⁻³ | 2×10⁻⁵ | 5×10⁻⁸ |

These numbers, and those in section 6, come from [`slice.py`](superpowers/specs/evidence/2026-12-23-radius-choice/slice.py).
They are for a linear, isothermal, resting atmosphere at the equator, not for the full model.

## 5. What the fixed profile changes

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

**Two mistakes this rules out.** Keeping w in place of R′η̇ leaves a torque:

```python
wrong = angular_momentum_residual(profile_forces(w)[0])
assert zero(wrong + m * R * c * (2 * Om * c + u / R) * (w - rdot))
assert not zero(wrong)
```

Using the profile for cell volumes as well leaves one of two errors, depending on how the pressure force is written. Either
pressure exerts a torque p ∂z/∂λ ∂(R²/a²)/∂η, or an isothermal atmosphere at rest accelerates at −2R_gT/r. With actual volumes
the atmosphere at rest stays at rest:

```python
RT, ps = sp.symbols("RT p_s", positive=True)
p_rest = ps * sp.exp(-Phi / RT)
m_rest = -p_rest / RT * D(V, eta)
assert zero(-g + D(p_rest, eta) * Vz / m_rest)

wrong = -g + D(Vz * p_rest, eta) / m_rest          # the torque-free form with the profile's volumes, where z is on it
assert zero(wrong + 2 * RT / (a + z))
```

## 6. What the fixed profile gets wrong

It leaves out the movement of the levels themselves, both from the Coriolis force and from the weight of the air. To see the size of that, take waves
exp(ikx − iωt) on an isothermal atmosphere at rest at the equator, with F = 2Ω, scale height H and κ = R_g/c_p. In both
systems the vertical structure is e^{z/2H} times a sinusoid of vertical wavenumber μ, with μ² + 1/4H² given by a determinant.

First the exact equations, in height coordinates, so with no level or profile at all:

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

Then the profile system, in s = −ln p, with ψ = Φ + Φ̂ and W = Ds/Dt:

```python
fixed = determinant([
    -sp.I*om*U + sp.I*k*P + F*H*W_,                          # P stands for psi
    P_z - buoy - H*F*U,                                      # d(Phi)/ds = R_g T', d(PhiHat)/ds = H F u; buoy is R_g T'
    -sp.I*om*buoy + N2*H**2*W_,
    W_z - W_ + sp.I*k*U,
], [U, buoy], [P_z, W_z], [P, W_]) / H**2
assert zero(fixed - (N2*k**2/om**2 + F*k/(H*om)))
```

The term linear in F is the leading effect of the cos φ Coriolis force. Its coefficient is **(1 − 2κ)/H exactly, and 1/H with the
profile**: 2.3 times too large for a diatomic gas (κ = 2/7). The error is of first order in F, so it does not become small
on a slow or cool planet relative to the effect it distorts. For these waves the profile is further from the exact answer than
leaving the cos φ terms out.

Relative change of wave speed caused by F, for westward waves, 480 levels, lid at 1/1000 of the surface pressure:

| | mode | height coordinates | true radius | fixed profile |
|---|---|---|---|---|
| Earth | external | +0.035 % | +0.035 % | −0.14 % |
| Earth | first internal | −0.19 % | −0.19 % | −0.46 % |
| Titan | external | +0.09 % | +0.09 % | −0.38 % |
| Titan | first internal | −0.59 % | −0.59 % | −1.4 % |
| HD 209458b | external | +0.28 % | +0.28 % | −1.1 % |
| HD 209458b | first internal | −1.7 % | −1.7 % | −4.1 % |

F here includes the curvature of a mean wind, 2Ω + 2U/a, with U = 30 m/s on Earth, 100 m/s on Titan and
5 km/s on HD 209458b. The comparison says
nothing about slow, balanced flow, which was not tested.

## 7. The energy variable

The model carries σ = c_p(q) ln(T/T₀) − R_g(q) ln(p/p₀), where q is the condensible's mass fraction and c_p and R_g are mass-weighted
means of the dry and vapour values. At fixed composition it plays the part of entropy, and it gives pressure without iteration:

```python
T0, p0, cpd, cpv, Rd, Rv, T, P, q = sp.symbols("T0 p0 c_pd c_pv R_d R_v T P q", positive=True)


def cp(q):
    return (1 - q) * cpd + q * cpv


def Rg(q):
    return (1 - q) * Rd + q * Rv


def sigma(T, P, q):
    return cp(q) * sp.log(T / T0) - Rg(q) * sp.log(P / p0)


energy, volume = (cp(q) - Rg(q)) * T, Rg(q) * T / P
for y in (T, P):                                             # de = T d(sigma) - p d(alpha)
    assert sp.simplify(D(energy, y) - T * D(sigma(T, P, q), y) + P * D(volume, y)) == 0

log_p = (sigma(T, P, q) + cp(q) * sp.log(Rg(q) * T0 / (p0 * volume))) / (cp(q) - Rg(q))
assert sp.simplify(sp.expand_log(log_p - sp.log(P / p0), force=True)) == 0
```

## 8. Condensation removes mass

Condensation removes vapour at the rate C and releases latent heat L. The vapour takes its own share of σ with it,
σ_v = c_pv ln(T/T₀) − R_v ln(p/p₀). The air that stays then warms by the latent heat and by compression, and by nothing else:

$$c_p\frac{DT}{Dt} = L\,C + \alpha\frac{Dp}{Dt}$$

```python
C_, L = sp.symbols("C_ L", positive=True)
T_, P_, q_ = [sp.Function(name, positive=True)(t) for name in ("T", "P", "q")]
q_t = -C_ * (1 - q_)                                         # C is per unit mass of air, not of vapour
sigma_v = cpv * sp.log(T_ / T0) - Rv * sp.log(P_ / p0)
sigma_t = L * C_ / T_ - C_ * sigma_v + C_ * sigma(T_, P_, q_)
T_t = sp.solve(sp.expand(D(sigma(T_, P_, q_), t)).subs(D(q_, t), q_t) - sigma_t, D(T_, t))[0]
assert sp.simplify(cp(q_) * T_t - L * C_ - Rg(q_) * T_ / P_ * D(P_, t)) == 0
```

## References

White, A. A., B. J. Hoskins, I. Roulstone and A. Staniforth (2005), Consistent approximate models of the global atmosphere:
shallow, deep, hydrostatic, quasi-hydrostatic and non-hydrostatic, *Q. J. R. Meteorol. Soc.* 131, 2081–2107.
