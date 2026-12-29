# The vertical slice: a linear reference, and air at rest over a mountain

The dycore's first model code is a box with periodic sides, on flat ground or over hills. Before the plan for it was written, the box prototype of the
Rayleigh–Bénard hierarchy was run as an x–z slice against references, to know what a correct model scores. This page has the reference for
waves, the scores, and an error that the runs exposed in two prototypes.

The code is in [`evidence/2026-12-24-slice/`](superpowers/specs/evidence/2026-12-24-slice/); each file's docstring gives its command. The blocks below run
in order in one Python session (`tests/test_docs.py`).

## 1. Waves in an isothermal atmosphere under a lid of constant pressure

**Why a new reference.** The usual test is Skamarock and Klemp's (1994) wave in a channel, for which [Baldauf and Brdar
(2013)](https://doi.org/10.1002/qj.2105) give an exact compressible solution. I have read its abstract only. A channel has a rigid lid. This model has a lid of constant pressure that moves with
the air, so its waves are different, and it needs its own solution.

**The obvious route fails.** Writing the linear equations for u, w, ρ′ and p′ on nodes in height and imposing the two boundary conditions gave false
growing modes (e-folding in seconds to minutes). A scheme that starts from the energy cannot do that.

**Step 1: displacements.** Let a parcel at (x, c) at rest move to (x + ξ, c + ζ). Its volume changes by the factor J, and its internal energy by

$$e = e_0 - \frac{p_0}{\rho_0}(J-1) + \frac{\gamma p_0}{2\rho_0}(J-1)^2,\qquad J = (1+\xi_x)(1+\zeta_c) - \xi_c\zeta_x$$

```python
import sympy as sp

x, c, k, g, eps, gamma, R, T0, cv, p_star = sp.symbols("x c k g epsilon gamma R T0 c_v p_star", positive=True)
D = sp.diff
rho0, alpha, sigma = sp.symbols("rho0 alpha sigma", positive=True)
p_of = p_star * sp.exp(sigma / cv) * alpha**(-gamma)                       # the equation of state at fixed entropy sigma
assert sp.simplify(D(p_of, alpha) * alpha + gamma * p_of) == 0             # d2e/dalpha2 = -dp/dalpha = gamma p/alpha
assert sp.simplify(D(p_of, sigma) - p_of / cv) == 0                        # used in step 3
```

**Step 2: the energy to second order.** Put ξ = X(c) sin kx and ζ = Z(c) cos kx, with Z = 0 at the ground, and average over x. The energy of a column is internal +
potential energy, plus p_top times the volume under the lid. The first-order terms cancel because the air is in balance. The second-order ones are

$$\tfrac12\int\Big[\tfrac12\gamma p_0\,(kX+Z')^2 - \rho_0 g\,k X Z\Big]dc$$

The lid contributes p_top kXZ/2 at the top. An integration by parts of the term in p₀ gives the same with the opposite sign. **So the lid leaves no term, and it needs no
boundary condition:** the solution finds it by itself.

```python
X, Z, p0 = [sp.Function(name)(c) for name in ("X", "Z", "p0")]
xi, zeta = eps * X * sp.sin(k * x), eps * Z * sp.cos(k * x)
J = (1 + D(xi, x)) * (1 + D(zeta, c)) - D(xi, c) * D(zeta, x)
density = -p0 * (J - 1) + gamma * p0 / 2 * (J - 1)**2 - D(p0, c) * zeta     # rho0 g = -dp0/dc
second = sp.expand(density).coeff(eps, 2)
mean = sp.integrate(second, (x, 0, 2 * sp.pi / k)) * k / (2 * sp.pi)
lid = sp.integrate(zeta * D(xi, x), (x, 0, 2 * sp.pi / k)).subs(eps, 1) * k / (2 * sp.pi)     # volume under the lid
claimed = gamma * p0 * (k * X + D(Z, c))**2 / 4 + D(p0, c) * k * X * Z / 2
assert sp.simplify(lid - k * X * Z / 2) == 0
assert sp.simplify(mean + D(p0 * lid, c) - claimed) == 0                   # p_top * lid is the integral of d(p0 lid)/dc
```

**Step 3: a warm bubble.** A parcel with a disturbance σ′ of its entropy pushes with the extra pressure p₀σ′/c_v, which adds −(p₀/c_v) σ′ (kX + Z′) to the
bracket. The start is a temperature disturbance T′ in hydrostatic balance with the mass of every layer undisturbed: σ′ = c_p T′/T₀ and Z′ = T′/T₀.

**Step 4: solve.** With polynomials in c for X and Z the energy is a symmetric matrix K, and M q″ = −K q − f. Its frequencies come from a symmetric eigenproblem, so nothing can
grow that does not grow in the atmosphere. Setting the mass of Z to zero gives the hydrostatic model. Because the background temperature is uniform, T′, u and w
do not depend, to first order, on the coordinate surface they are taken on, and the model's layers can be compared with it directly.

*Checks* (`linear_waves.py`): the lowest squared frequency is not below zero; the fastest hydrostatic wave has 246.537 m/s, the same as from an independent solution in
pressure coordinates; and the fields change by 6×10⁻⁴ or less from 24 to 40 polynomials (10⁻⁷ in the hydrostatic model).

## 2. The pressure at the ground

The torque and the force along x are written with the pressure on each interface. At the ground there is no layer below to average with. The energy says what to take. For
the lowest layer, of mass M and between the heights z_above and z_ground,

$$\frac{\partial H}{\partial z_{ground}} = p + \tfrac12 g M$$

the pressure in the middle of the layer and the weight of its lower half. That is the pressure at the ground.

```python
M, z_a, z_g = sp.symbols("M z_a z_g", positive=True)
thickness = z_a - z_g
layer = M * (cv * p_of.subs(alpha, thickness / M) * thickness / M / R + g * (z_a + z_g) / 2)
p_layer = p_of.subs(alpha, thickness / M)
slope = D(layer, z_g).subs(gamma, 1 + R / cv)
assert sp.simplify(slope - p_layer.subs(gamma, 1 + R / cv) - g * M / 2) == 0
```

**Two prototypes had it wrong.** The convection box took p alone. On its flat ground that makes no difference. The sphere prototype (`evidence/2026-12-23-discrete-budgets/scheme.py`) took p +
∂H/∂z_ground, which counts the pressure twice. *Measured* there for isothermal air at rest over a hill of 1000 m (`rest_sphere.py`):

| | 32 × 16 × 8 | 64 × 32 × 16 |
|---|---|---|
| g times the steepest slope | 2.4×10⁻³ m/s² | 2.6×10⁻³ |
| acceleration, flux form with that ground pressure | 2.0×10⁻² | 4.5×10⁻² |
| acceleration, the energy's own force | 1.3×10⁻⁴ | 6.3×10⁻⁵ |

**The budgets did not show it, and could not:** energy and angular momentum close for any value of the pressure at the faces. What those runs say about
budgets over hills stands, and so do all runs over flat ground. The lesson for the plan is that exact budgets need a test of the force beside them, and air at rest over a hill is the simplest one.

## 3. The exchange of mass between layers must not disturb the balance

**The symptom.** The box prototype at rest over a hill, non-hydrostatic, ran quietly for half an hour and then ran away: 42 m/s after an hour with 10 layers. Half the time step, centred
faces and a hill of 100 m made no difference. The hydrostatic model was fine.

**It is a growing mode of the discrete equations,** not a matter of the time step. Air at rest in stable stratification has none. The eigenvalues of the linearised model (`eigen.py`) have:

| layers, spacing, lid at 200 hPa | e-foldings per hour |
|---|---|
| 10 of equal mass, 2 km | 17 |
| 20 of equal mass, 500 m | 5.1 |
| 10 of equal depth, 500 m | 21 |
| 20 of equal depth, 500 m | 9.2 |
| the same four, hydrostatic model or no exchange between layers | 0 (10⁻¹¹) |
| cells of 4 km and more | 0 |

**Three explanations, two of them wrong.**
1. *The work that the flux form of the pressure force fails to do.* No: with the energy's own force the growth is the same.
2. *Undamped sound, to be cured by a little damping.* No: a bulk viscosity, which sees nothing but sound, slows the growth when small and speeds it up in proportion when larger.
3. *The exchange of mass between layers.* Yes: without it the growth is gone.

**The mechanism.** Mass W (positive downward) crosses an interface to keep the layers on the coordinate. No air moves; only the labels do. The prototype moved the interface by +W/ρ: up, while W crosses it downward. The layers' mass
and entropy change by their own differences, and the depth those need for balance is not quite the depth that +W/ρ gives. So relabelling leaves the
column slightly out of balance, and W, which is a sum over the divergence of the whole column, drives sound. The hydrostatic model works out z from the balance and cannot make this error.
That it is this mismatch, and not something else in the exchange, is what the next step tests.

**The repair.** Let the exchange change each layer's depth as in a balanced column. For a layer of depth δz = M R T/p, and with the changes Ṁ, σ̇, Ṙ, ċ_p that the exchange makes, and ṗ = −½g(W_above + W_below), the
change of the weight above the middle of the layer,

$$\frac{1}{\delta z}\frac{d\,\delta z}{dt} = \frac{\dot M}{M} + \frac{\dot R}{R} + \frac{\dot\sigma + \dot R\ln(p/p_0) - \dot c_p\ln(T/T_0)}{c_p} - \frac{c_v}{c_p}\frac{\dot p}{p}$$

```python
tau = sp.Symbol("t", real=True)
M_t, s_t, R_t, c_t, p_t = [sp.Function(name, positive=True)(tau) for name in ("M", "sigma", "R", "c_p", "p")]
p_ref = sp.Symbol("p_ref", positive=True)
T_t = T0 * sp.exp((s_t + R_t * sp.log(p_t / p_ref)) / c_t)
depth = M_t * R_t * T_t / p_t
rate = (D(M_t, tau) / M_t + D(R_t, tau) / R_t - (c_t - R_t) / c_t * D(p_t, tau) / p_t
        + (D(s_t, tau) + D(R_t, tau) * sp.log(p_t / p_ref) - D(c_t, tau) * sp.log(T_t / T0)) / c_t)
assert sp.simplify(sp.expand_log(D(depth, tau) / depth - rate, force=True)) == 0
```

**Out of balance this ṗ is not right.** Relabelling moves no air, so the pressure in the middle of a layer changes by −½(W_above + W_below) ∂p/∂m, with m the mass above. That is
−½g(W_above + W_below) in balance only. Otherwise ∂p/∂m = g − (∂H/∂z)/m_i, with ∂H/∂z the derivative of the energy with the height of an interface of mass m_i (−∂H/∂z is the upward force on it), so the package (`climt_fv/dycore/motion.py`) replaces g by g minus the mean of
(∂H/∂z)/m_i over the layer's two interfaces. With g alone z would drift from the air it belongs to by a relative (∂H/∂z)/(g m_i), however thin the layers. At rest the derivative is zero and the
two agree, so the growth rates here hold for both. The prototype's scores in section 4 were made with the balanced form.

The interfaces follow by adding up from the ground. The energy that this adds, compared with +W/ρ, is ∂H/∂z times the difference. It vanishes in balance, and goes with the returned heat, so
the energy budget stays exact: *measured* 4×10⁻¹⁷ of its terms on squares and 2×10⁻¹⁷ on hexagons, over hills (`damping_energy.py`).

With it, **and with the lid at 200 hPa, no mode grows in any of eight configurations**, with or without viscosity (at most 3×10⁻¹¹ per hour).

### Layers of uneven thickness, and a known limitation

The first scan is a set of measurements made **before the cure below**, and it varied only the lid. The non-hydrostatic package is linearised as in
`tests/test_dycore_stability.py`: isothermal air of 288 K at rest over flat ground, a slice of 8 columns, `centred2` faces, no time step. The scan has 10 and 20 layers of equal mass or
equal depth, cells of 250 m, 500 m, 1 km and 2 km, and 13 lid pressures from 400 to 10 hPa. **From 400 to 150 hPa nothing grows.** Under higher lids two families of waves do:

| | sound waves at the grid scale | gravity waves |
|---|---|---|
| frequency | 0.24 to 2.7 rad/s; in most cases 2c/Δx, that of the shortest sound wave along the layers | 0.018 rad/s, the buoyancy frequency g/√(c_p T) |
| layers of equal mass | from 130 hPa (10 layers) and 115 hPa (20) | from 20 hPa (10 layers; none at 50) and 50 hPa (20; none at 70) |
| layers of equal depth | from 50 hPa (10 layers) and 20 hPa (20) | none found down to 10 hPa |
| pattern | islands: with 10 layers of equal mass and cells of 1 km there is growth at 100 hPa and none at 70 | at 20 and 10 hPa for all cells of 250 m to 1 km; none for 2 km |
| Runge–Kutta step of `max_stable_dt` | damps every one in the scan | damps none |

E-foldings per hour, for example:

| layers | lid | cells | growth | family |
|---|---|---|---|---|
| 10 of equal mass | 100 hPa | 500 m, 1 km | 1.65, 1.82 | sound |
| 10 of equal mass | 50 hPa | 2 km | 1.12 | sound |
| 10, 20 of equal mass | 10 hPa | 1 km | 0.29, 0.40 | gravity |
| 10, 20 of equal mass | 0 | 500 m | 1.12, 0.91 | sound |
| 10 of equal depth | 10 hPa, 1 hPa | 500 m | 6.6, 19.5 | sound |

**Why the time step tells them apart.** In one step Δt the scheme multiplies a neutral wave of frequency ω by about 1 − (ωΔt)⁴/24. For the sound wave of 0.48 rad/s (10 layers of equal mass, 100 hPa,
1 km) and Δt = 1.3 s this removes about 16 e-foldings per hour, more than the 1.8 it grows. For the gravity wave it removes 4×10⁻⁵ per hour, against 0.29. So **a shorter step makes it worse**: at a half or a
quarter of the default step some of the sound waves grow again.

*Runs* from rest with noise of 10⁻³ m/s in w, 10 layers of equal mass, cells of 1 km, default step, lid at 10 hPa unless stated; largest |w|:

| | |
|---|---|
| `centred2`, slice, dry | 28 m/s after 36 h |
| `centred2`, hexagons, dry | 24 m/s after 36 h |
| `centred2`, slice, moist | 11 m/s after 36 h |
| `upwind3` (the default), slice | stays near 10⁻³ m/s for 36 h |
| `upwind3`, hexagons, 4 × 4 cells | rises to 0.13 m/s by 84 h, then 0.05 at 120 h |
| `upwind3`, squares, 4 × 4 cells | peaks at 0.07 m/s |
| `upwind3`, hexagons, lid at 200 hPa | at or below 10⁻³ m/s for 120 h |

So the growth that these runs show is that of the gravity waves. With these layers the hydrostatic model never grew, nor did cells of 20 and 100 km. The rejected rule, +W/ρ, is no way out: at 10 hPa with layers of equal mass and cells up to 1 km it
grows by 6.6 to 10 per hour.

**It is not the lid but jumps in the thickness of the layers.** A second scan split one layer into 4 of equal depth. E-foldings per hour, `centred2`, cells of 1 km, the non-hydrostatic ones after the damping by the default time step:

| layers | lid | non-hydrostatic | hydrostatic |
|---|---|---|---|
| 10 of equal mass | 10 hPa | 0.29, gravity | 0 |
| the same, top layer split | 10 hPa | 0.45, sound (5.2 in cells of 500 m) | 0 |
| the same, lowest layer split | 10 hPa | 2.4 | 2.9 |
| 10 of equal mass, lowest layer split | 200 hPa | 2.0 | 2.3 |
| the same, split into 2 | 200 hPa | 0 | 0 |
| 20, depth × 0.9, 1.05 or 1.1 from each to the one above | 10 hPa | 0 | – |
| the same, × 1.2 | 10 hPa | 11.7, sound | – |

The hydrostatic rate is exactly proportional to 1/spacing: 2.3, 0.11 and 0.023 per hour in cells of 1, 20 and 100 km. *Runs* from noise of 10⁻³ m/s in u, lowest layer split, lid at 200 hPa: in cells of 1 km `upwind3` reaches 1.7 (non-hydrostatic)
and 2.0 m/s (hydrostatic) within 12 h, `centred2` 72 and 180 m/s; in cells of 20 km hydrostatic `upwind3` reaches 2.0 m/s within 240 h. Layers of equal depth stayed below 5×10⁻³ m/s for 12 h (cells of 500 m; lids at 200 and 10 hPa).

**The cause is the pressure between two layers.** The force along x is written with the pressure on each interface, p_i, times the slope of the interface. The package took the plain mean of the two layers' pressures. In balance the pressure
in the middle of a layer of mass M is that of its upper interface plus ½gM, so

    ½(p_above + p_below) = p_i + ¼ g (M_below − M_above)

The mean is exact between equal layers and wrong where the thickness jumps: for layers of 80 and 20 hPa beside an interface at 920 hPa it gives 905. The force on a sloping interface is then not the one that the energy asks for. As at the ground
(section 2), the budgets do not show it: momentum and energy close for any p_i. The value that is linear in mass is exact in balance,

    p_i = (M_below p_above + M_above p_below) / (M_above + M_below)

*How it was found.* For the hydrostatic model the growth is that of a column problem: a wave of wavenumber k has the speeds c with c² an eigenvalue of one matrix, and grows by k |Im c|. With the lowest layer split into 4 the two slowest waves have
c² = complex conjugates, |c| = 0.82 m/s and |Im c| = 0.31 m/s, which is why the growth goes as 1/spacing. Changing one term at a time: without the returned heat |Im c| stays 0.31; with the entropy between layers linear in mass it is 0.22; with p_i linear in mass it is
**0**, and the slow waves have 0.41 and 1.14 m/s, the same as with the energy's own force in place of the flux form.

E-foldings per hour with p_i linear in mass, `centred2`, cells of 1 km, after the damping by the default time step (before it in brackets):

| layers | lid | non-hydrostatic | hydrostatic |
|---|---|---|---|
| 10 of equal mass, lowest split into 4 or 10 | 200 hPa | 0 (2.0, 1.4) | 0 (2.3, 1.7) |
| the same, split into 4 | 10 hPa | 0.42, gravity (2.4) | 0 (2.9) |
| the same, second layer split into 4 | 10 hPa | 0 (13.9) | 0 (0) |
| the same, top layer split into 4 | 10 hPa | 0 (0.45) | 0 (0) |
| 28 of `climt.get_grid` | 0.2 hPa | 0.21, gravity (6.9, sound) | 0 (0) |
| 10, 20 of equal mass | 10 hPa | 0.29, 0.40, gravity (the same) | 0 (0) |

*Runs* of the non-hydrostatic model with climt's 28 layers, cells of 1 km, from noise of 10⁻³ m/s in u, for 12 h: `upwind3` reached 100 m/s before and stays below 5×10⁻³ m/s now, `centred2` 59 and 6×10⁻³ m/s.

**The gravity wave below a deep top layer.** With p_i cured, gravity waves near the buoyancy frequency still grew in the non-hydrostatic model, in cells of 2 km or less. Three things together caused it.

1. *A push that is not mutual.* For small waves the winds obey d²(u, w)/dt² = −C (u, w). If (mass × C) is symmetric, the energy of the waves is conserved and none can grow. Every term of the package is symmetric except the exchange of mass between
   layers, which keeps each layer's share of its column. *Test:* with the exchange switched off, so that the layers move freely, the asymmetry is 0 and so is the growth, for 10 and 20 layers of equal mass and climt's 28.
2. *Nearly equal frequencies.* In small cells all gravity waves with little vertical structure have frequencies near N. The two highest with climt's layers are 0.018259 and 0.018203 rad/s. A weak asymmetry can then lock two of them together.
   *Test:* the growth has a threshold. With 0, ¼ and ½ of the asymmetry the layers of equal mass do not grow; with all of it, by 0.24 and 0.40 per hour.
3. *A uniform temperature,* which gives N the same value at every height. In a troposphere of 300 K at the ground with 6.5 K/km and 210 K above, no grid of the scan below grew even before the cure.

**The cure** gives the two things that cross with the mass their natural weights. Both were shared evenly.

- The *entropy* at an interface is interpolated by height between the middles of the two layers, of depths d: (d_below s_above + d_above s_below)/(d_above + d_below). The plain mean is right only between layers of equal depth.
- The *heat* that closes the energy budget of the exchange goes to the two layers in proportion to their masses, so that each kilogram is warmed alike.

This does not make C symmetric. It lowers the asymmetry below the threshold, so it is not a proof for all grids. Largest growth per hour after the damping by the default time step, cells of 0.5, 1 and 2 km, isothermal, `centred2`:

| layers | before | entropy only | both |
|---|---|---|---|
| 20, 28, 40 of `climt.get_grid`, lid at 0.2 hPa | 0.31, 0.21, 0.15 | 0 | 0 |
| 10, 20 of equal mass, lid at 10 hPa | 0.57, 0.42 | 0 | 0 |
| 10 of equal mass, a middle or the lowest layer split into 4, lid at 10 hPa | 0.70, 0.66 | 0 | 0 |
| the same, top layer split into 4 | 0 | 0.13 | 0 |

A wider scan had 22 grids, 8 of them with random thicknesses, and cells of 250 m, 1 km and 4 km. Before, 9 grids grew in isothermal air and 3 below a warm stratosphere; now 1 does, in both. Weights by ln p instead of height, or by mass, left growth on several grids.
Damping w is no way out: it has to act everywhere with a time scale of about an hour.

*Runs* from noise of 10⁻³ m/s in u, cells of 1 km, isothermal; largest |w| at the end:

| layers | scheme | evenly shared | now |
|---|---|---|---|
| 10 of equal mass, lid at 10 hPa, 24 h | `centred2` | 2.4×10⁻² m/s, rising | 8×10⁻⁴ |
| the same, top layer split into 4, 12 h | `centred2` | – | 9×10⁻⁴ |
| 28 of `climt.get_grid`, 12 h | `centred2` | 9×10⁻⁴ | 1.3×10⁻³ |
| the same | `upwind3` | – | 1.8×10⁻³ |

With climt's layers 12 h, 2.5 e-foldings of the old growth, are too short to show the difference.

**Known limitation: extremely uneven layers.** The grid that still grows has 14 random layers and the lid at 2 hPa; one layer of 127 hPa lies on one of 11 hPa. The wave is another one, faster than gravity waves. In isothermal air it grew only in
cells of 1 km and only with a length of three cells, by 0.4 per hour; below a warm stratosphere at several lengths in cells of 2 km or less, by up to 7.6 (35 before). Its cause was not looked for.

## 4. Scores

With the ground pressure of section 2, the exchange of section 3, and one more repair: next to the lid and the ground, third-order vertical face values need values beyond the boundary. The box prototype repeated the last layer, which is a first-order
error. Linear extrapolation restores second order. All runs have upwind-biased faces, no viscosity unless stated and explicit time steps (`slice_runs.py`, `rest_growth.py`).

**Waves** after 1200 s in a wind of 20 m/s, against section 1. Rms error over rms value; cells of 1000 m, 500 m and 250 m along x and 10, 20, 40 layers:

| | T′ | u | w |
|---|---|---|---|
| hydrostatic | 0.104, 0.030, 0.0075 | 0.137, 0.042, 0.011 | – |
| non-hydrostatic | 0.085, 0.026, 0.0071 | 0.115, 0.040, 0.011 | 0.275, 0.116, 0.032 |
| non-hydrostatic, without the two repairs | 0.157, 0.060, 0.021 | 0.079, 0.031, 0.009 | 0.225, 0.086, 0.029 |

With the repairs every error falls by 3.6 to 4.0 at the last halving, and the finest T′ error is a third of what it was. The errors of u and w are 8 to 45 % larger than without them, least on the finest grid; I did not look for the reason.

**Air at rest over a hill** of 1000 m with a half-width of 10 km, lid at 200 hPa, for 10, 20 and 40 layers of equal mass:

| | |
|---|---|
| largest false acceleration, isothermal | 1.05×10⁻², 3.4×10⁻³, 9.6×10⁻⁴ m/s² |
| the same with 6.5 K/km | 6.7×10⁻³, 2.1×10⁻³, 5.9×10⁻⁴ m/s² |
| largest wind after 1 and 3 hours, 10 layers, hydrostatic | 0.82, 0.63 m/s |
| the same, non-hydrostatic | 0.56, 0.51 m/s (without the repairs 42 m/s after 1 hour) |

**Density current** of Straka et al. (1993), viscosity 75 m² s⁻¹, after 900 s:

| | 400 m | 200 m |
|---|---|---|
| front, where θ′ = −1 K in the lowest layer | 15 119 m | 15 289 m |
| without the repairs | 14 693 m | 15 103 m |
| lowest θ′ | −8.56 K | −9.28 K |

The models of Straka et al. put the front between 14 533 and 17 070 m, as quoted by later papers ([arXiv:2302.04836](https://arxiv.org/abs/2302.04836) and its follow-ups); I have not read the original. Those models have a rigid lid at 6.4 km. The two halves are mirror images to 10⁻¹² K.

### The package beside the prototype

The package (`climt_fv/dycore`, `tests/test_dycore_gates.py`; `-s` prints the scores) is not the prototype: its advection of momentum and w uses the whole third-order
face value, and its balanced exchange uses, in place of g, g minus the mean of (∂H/∂z)/m_i over the layer's two
interfaces (section 3).

**Waves,** same grids as above:

| | T′ | u | w |
|---|---|---|---|
| hydrostatic | 0.131, 0.036, 0.0089 | 0.164, 0.047, 0.012 | – |
| the same, plain mean of the pressure | 0.100, 0.028, 0.0068 | 0.133, 0.039, 0.010 | – |
| non-hydrostatic | 0.091, 0.027, 0.0072 | 0.129, 0.048, 0.013 | 0.275, 0.137, 0.038 |
| the same, plain mean of the pressure | 0.078, 0.023, 0.0064 | 0.113, 0.039, 0.011 | 0.256, 0.111, 0.030 |

*Why the cure of section 3 makes these errors larger.* The waves travel too slowly, and the plain mean hid part of it. Temperature sits in the middle of the layers, and the force on them needs it on the interfaces, so it is averaged. A
hydrostatic wave with vertical wavenumber m, whose speed is about N/m, then has about the speed (N Δz/2)/tan(m Δz/2) ≈ (N/m)(1 − (m Δz)²/12). In layers of equal depth, whose mass grows downward, the plain mean of the pressure is a little
too large everywhere. That stiffens the air and speeds up every wave by nearly the same fraction, which also falls as Δz². Speeds of the discretised column against the exact ones, hydrostatic, 10 layers of equal depth:

| exact speed | 59.6 m/s | 31.1 m/s | 20.9 m/s |
|---|---|---|---|
| −(m Δz)²/12 | −0.8 % | −3.3 % | −7.4 % |
| with the cure | −0.96 % | −3.45 % | −7.64 % |
| plain mean | −0.54 % | −3.03 % | −7.25 % |

*Check:* the exact solution with nothing changed but these speeds has rms errors in T′ of 0.097 with the cure and 0.058 with the plain mean; runs with 10 layers and cells of 250 m gave 0.096 and 0.061. In layers of equal mass, where the two are the
same, runs in cells of 1000 m gave 0.160 with either. The plain mean was a second error that happened to have the opposite sign in this test, not a more accurate force. The bars of `tests/test_dycore_gates.py` are 1.25 times the
prototype's errors, which had the plain mean; that of T′ in the hydrostatic model with 10 layers was raised for this reason from 0.130 to 0.14.

**Air at rest** over the same hill, 10 layers, largest wind after 1 and 3 hours: 0.82, 0.65 m/s hydrostatic; 0.50, 0.54 m/s non-hydrostatic (0.63 and 0.56, 0.51 with the entropy and heat shared evenly).

**Density current,** after 900 s. The face value of a momentum component u on a face, upwind of which the flux F points, can be written as

    package:            u_face = (u₋₁ + u₀)/2 + (fourth-order mean − second-order mean) + sign(F) (u₁ − 3u₀ + 3u₋₁ − u₋₂)/12
    dissipative only:   u_face = (u₋₁ + u₀)/2 + sign(F) (u₁ − 3u₀ + 3u₋₁ − u₋₂)/12

with u₋₁, u₀ the cells on the two sides of the face. The first is third-order upwind; the second, the prototype's, keeps only its damping part on top of the plain mean.
The second column of each pair was run by patching it into the package in a scratch script (not committed). The package's fronts at 400 and 200 m are with the two cures of section 3, which moved them by 27 and 5 m;
the rest of the table is from before it.

| spacing | front, package | front, dissipative only | lowest θ′, package | lowest θ′, dissipative only |
|---|---|---|---|---|
| 400 m | 15 406 m | 15 131 m | −9.74 K | −8.50 K |
| 200 m | 15 474 m | 15 289 m | −10.36 K | −9.24 K |
| 100 m | 15 345 m | 15 289 m | −9.69 K | −9.38 K |
| 50 m | 15 278 m | 15 265 m | −9.59 K | −9.53 K |

*Shows:* the two forms approach each other (fronts 302, 190, 56, 13 m apart), so their gap at 200 m is a truncation error, not two limits, as far as these grids go.
*Does not show:* a converged front (the package still moves by 67 m from 100 to 50 m, and neither sequence is monotone), or that either form is more accurate on coarse grids (at
200 m the dissipative one is nearer the 50 m values, and why was not looked into). The lid is a surface of constant pressure, where the published one is rigid, and the
time-step error was not separated. So the prototype's front is no bar for the package: the tests hold the published range, and the package's own front to 20 m.

**Condensation at a prescribed rate** (warm bubble, 600 s): mass and vapour lost equal the sink to round-off. The energy not accounted for by what the process stated is
−1.75 and −0.39 J/m² (rain to the ground, at the full and half step; ratio 4.5) and −1.59 and −0.32 J/m² (vapour that leaves; ratio 5.1), against 3.7×10⁶ and 3.8×10⁶ J/m² stated. The sources are held over a step, so this part of the
error is first order, and the ratio tends to 2 at short steps. The bar is therefore more than twofold.

**Hexagons and squares** of equal cell area (warm bubble, 300 s): largest w 12.15 and 12.08 m/s.

### Schemes and limiters

`scripts/experiments/dycore_schemes.py` runs six cases with `upwind3` and `upwind5` for scalars and winds, each with no limiter, with `monotone` for entropy and water, and with `colella_sekora` for entropy and `monotone` for water. *Measured*, in
the two cases where the choice matters:

| scheme | limiter on entropy | front, 200 m | front, 100 m | lowest θ′, 200 m | lowest θ′, 100 m | bubble, largest θ′ |
|---|---|---|---|---|---|---|
| `upwind3` | none | 15 474 m | 15 344 m | −10.35 K | −9.68 K | 2.38 K |
| `upwind3` | `monotone` | 15 275 m | 15 269 m | −8.55 K | −9.37 K | 1.85 K |
| `upwind3` | `colella_sekora` (the default) | 15 282 m | 15 279 m | −8.63 K | −9.37 K | 1.93 K |
| `upwind5` | none | 15 526 m | 15 335 m | −11.09 K | −9.59 K | 2.61 K |
| `upwind5` | `monotone` | 15 337 m | 15 307 m | −9.08 K | −9.53 K | 1.92 K |
| `upwind5` | `colella_sekora` | 15 325 m | 15 306 m | −9.09 K | −9.54 K | 2.01 K |

- **Without a limiter the warm bubble gets warmer than it started.** It starts with 2.13 K, and nothing heats it: the overshoot is 0.24 K with `upwind3` and 0.48 K with `upwind5`. No run with a limiter exceeds 2.13 K.
- **With a limiter the front depends less on the grid:** between cells of 200 and 100 m it moves by 3 to 30 m, against 130 and 191 m without. Without a limiter cells of 50 m give 15 278 m and −9.59 K (table above).
- **A limiter costs cold air on coarse cells:** at 200 m the lowest θ′ is 0.5 K (`upwind5`) to 1 K (`upwind3`) above the −9.59 K at 50 m; without a limiter it is 0.8 K below that at 200 m. At 400 m the default has −7.2 K, against −9.7 K without a limiter.
- **Nothing changes in the other three:** the errors of the linear wave agree to 4 % (2.6–2.7 % for T′, 4.8 % for u, 14 % for w), the wind over the hill is 0.246 m/s, and noise in air at rest does not grow in 12 h with any of the six.
  Uniform water stays uniform to round-off, and the energy changes by 0.40 J/m² in every bubble.

- **`colella_sekora` can jump:** rounding tips a switch in it, so the two halves of the current differ from the first minutes on, by 10⁻⁵ to 2×10⁻³ K at the end and not the same on every machine. With `monotone` or no limiter they agree to 10⁻¹² K.

So `colella_sekora` for entropy and `monotone` for water have been the defaults of `DycoreConfig` since these runs. The other results on this page are without a limiter.

*Does not show:* anything on rain, on three dimensions or on the sphere, or the time a limiter costs, because other programs shared the machine. The 50 m front was run without a limiter, so it is not an independent reference.

## 5. What this does not show

- The linear analysis is for air at rest over flat ground, in two dimensions, with 8 or 12 columns, and isothermal except where stated. Growth in a sheared or moving flow is untested.
- **With extremely uneven layers the non-hydrostatic model can still grow at rest** (section 3), and why was not looked for. The cure lowers the asymmetry of the exchange; it does not remove it.
- Three hours is the longest run over a hill. The convection box and the sphere prototype have the old exchange in their non-hydrostatic form, so their longer non-hydrostatic runs are suspect until they are repeated. Their hydrostatic runs are not affected.
- Moist air: the budgets hold (section 3); waves and rest were run dry.
- The mechanism in section 3 is an inference from what the repair cures, not a derivation of the growth rate.
