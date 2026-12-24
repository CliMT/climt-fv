# A Rayleigh–Bénard hierarchy to stress test mass and energy conservation: design

**Status:** second draft, 2026-12-24. The maintainer accepted the nine choices of §2 and the equation-set changes of §10 on
2026-12-24; `climt_fv/dycore` is built by the dycore work, and the Boussinesq rungs come first. **Changed after the maintainer's comments:** squares or hexagons (choice 2), rain that falls and evaporates (4), no
cube by default (7), no prescribed viscosity in the box (8), and an entropy budget to compare with Pauluis & Held (2002)
(9; §6.1). Plans: `../plans/2026-12-23-benard-boussinesq.md`, then `../plans/2026-12-23-benard-box.md`. Evidence:
`evidence/2026-12-23-benard-hierarchy/`. Numbers marked *measured* come from there.

## 1. Why, and the idea

The maintainer asked for models that stress test the energy and mass conservation of climt-fv's schemes: doubly periodic
Cartesian boxes that solve the Rayleigh–Bénard equations, hydrostatic or not, then with a condensible, dilute and
non-dilute, with a parameterised surface flux.

**The idea.** Convection between plates has integral laws that hold for *any* flow, laminar or turbulent. A scheme that
exchanges energy consistently keeps them exactly in discrete form, so whatever is missing from the law is the scheme's
own error, in W m⁻², at every step. No reference solution is needed. Each rung adds one new way to lose mass or energy.

**The null.** An inconsistent scheme leaves a gap that a smaller time step does not remove. An honest time-stepping
error does shrink. Halving Δt tells the two apart.

**A second law.** Entropy closes too, process by process, and unlike energy it says *how* the convection works: how much
goes into lifting rain, into turbulence and into moistening dry air. Pauluis & Held (2002) tabulated it for a model that
lost 2 to 5 W m⁻² of energy and had to infer the largest term from the latent heat flux. Here every term is computed.

**The payoff.** One table: each reconstruction scheme × each rung × hydrostatic or not, giving energy dissipated by the
scheme against energy dissipated by viscosity, and energy, mass and water not accounted for. It answers which schemes
the dycore can use before any 3-D code on the sphere depends on them.

## 2. Choices I made, for you to accept or change

1. **Two models, five rungs.** A small Boussinesq model (dry, dilute) and the dycore's own equations in a box (dry,
   dilute, non-dilute). Non-dilute cannot be Boussinesq: the gas loses mass. §4 has the alternatives.
2. **The box is the first part of the dycore's "vertical slice and Cartesian box" phase**, with plain explicit time
   steps. The acoustic sub-steps and the gravity-wave tests stay in that phase, and then run these same cases. **It runs
   on squares or hexagons with one code** (§6.2).
3. **Both dilute versions stay.** The Boussinesq one has published reference values. The box one is a switch, and shows
   what the dilute approximation itself costs.
4. **Rain falls at a finite speed and evaporates on the way** in the non-dilute box. It is part of the mass, so its weight
   slows updrafts, and the heat of its drag appears in the air it falls through. The dilute rungs keep rain that leaves
   at once: that is how the published Boussinesq model is defined.
5. **The surface is a slab** with its own energy and water, so air plus slab is a closed system. Fixed plates and a
   fixed surface temperature are options.
6. **Evaporation** = transfer velocity × (saturation vapour pressure at the surface − vapour pressure of the air)/(R_v
   T), after Pierrehumbert & Ding (2016). It stays valid up to boiling. The vapour leaves the ground at rest and at the
   slab's temperature.
7. **Each case has the shape its reference needs, and none is a cube.** One critical wavelength, 2.016 depths, for onset
   and rolls; 4 depths for statistics; a rhombus with sides of 2.33 depths on hexagons, which holds one hexagonal
   convection cell exactly; two dimensions, 640 km wide, for Pauluis & Held. In a cube no wave longer than the side fits,
   and no-slip onset is at Ra = 3784 instead of 1708.
8. **The box prescribes no viscosity: the scheme decides,** and the budgets say how much it dissipated and where. The
   Boussinesq rungs do prescribe ν and κ, because there Ra and Pr *are* the problem and the published numbers depend on
   them. §6.3 says why molecular values are out of reach.
9. **The entropy budget is an exact law of rungs 3 and 5,** with every process named (§6.1). Pauluis & Held's dry and moist
   experiments are the reference cases. The dilute rungs cannot close it; what is missing there is a result.

## 3. The five rungs

| Rung | What it adds | Exact law it must keep | What a mistake looks like |
|---|---|---|---|
| 1. Boussinesq, dry | advection, buoyancy work | work of buoyancy = κ(Nu − 1) = friction + loss to the scheme | potential energy lost ≠ kinetic energy gained |
| 2. Boussinesq, dilute | vapour, latent heat, surface flux | mean of b + γq changes only through the plates | rain warms by more or less than γ × rain |
| 3. Box, dry | mass, pressure, internal energy, sound | energy of the air changes only through the plates | kinetic energy lost by the scheme disappears |
| 4. Box, dilute | vapour and latent heat, no mass | the same, with L₀q in the energy; air mass constant | as rung 2 |
| 5. Box, non-dilute | rain and evaporation move mass, R and c_p vary, rain falls and evaporates | energy, mass and water of air + slab constant; entropy changes by the named processes only | the terms in §7's last table |

Every rung runs hydrostatic and non-hydrostatic.

**Goals.** The laws above to round-off in space for every scheme; an energy change in time that shrinks with Δt;
agreement with the reference values in §7; one script that prints the table.

**Not goals.** High Rayleigh number, spherical geometry, rotation, ice, cloud water that does not fall, realistic surface
layers, a subgrid turbulence closure, speed records, swept-flux (FFSL) transport of the energy variable.

**Anti-goals.** A correction step that hides the gap. A gap reported only as "small". A second copy of the dycore's
equations. A reference number quoted from memory.

## 4. Approaches

| | Approach | For | Against |
|---|---|---|---|
| **A (chosen)** | Boussinesq model + the dycore's box | Exact and published answers at low cost first; then the scheme that will be used | Two sets of kernels |
| B | The box only, with a thin, weakly heated layer as the Boussinesq limit | One code | Sound limits the step: that limit costs thousands of steps per overturning. No published moist onset. |
| C | One stand-alone convection code for all rungs | Free of the dycore's schedule | Tests a scheme nobody will use; breaks "one of each" |

B survives as a test: the box must approach the Boussinesq Nusselt number (§7).

## 5. Rungs 1 and 2: the Boussinesq model

Units: depth H, free-fall time, temperature difference between the plates. ν = √(Pr/Ra), κ = 1/√(Ra Pr).

    δ Dw/Dt = −∂p/∂z + b + ν∇²w      D(u, v)/Dt = −∇p + ν∇²(u, v)      ∇·u = 0
    Db/Dt = γC + κ∇²b                Dq/Dt = −C + κ∇²q
    C = (q − q_s)/τ where q > q_s, else 0        q_s = exp(α(b − βz))

δ = 0 is hydrostatic. With q this is the Rainy–Bénard model of Vallis, Parker & Tobias (2019). Plates: no-slip or
free-slip, each separately; b and q fixed, or a bulk flux V(b_s − b₁), V(q_s − q₁) at the lower one.

**Discretisation.** C grid, b, q, p at centres, w on interfaces, level 0 at the bottom.
- *Transport.* Flux form for everything, face values from `climt_fv.reconstruct`, any scheme except `weno5js` (it needs
  an `eps` that the configuration does not hold). Limiters act on b and q, not on the winds, and "positive" on q only,
  because b has no sign.
- *Buoyancy.* **The force on w uses the face value of b that the vertical flux of b uses.** Then buoyancy's work equals
  the potential energy lost with any scheme. *Measured* with third-order upwind faces: if the force uses the plain mean
  instead, energy goes missing: 41 % of the scheme's own dissipation in the full model, 3 % in the hydrostatic one.
  Halving Δt does not change it.
- *Pressure.* Projection, solved exactly for the discrete operators (Fourier in x, y, cosine transform in z; one 2-D
  solve if hydrostatic). No iteration, so no tolerance enters the budgets.
- *Time.* `ws_rk3`. Its last-stage fluxes advance b and q exactly, so their budgets close to round-off at any Δt.

**The dry law, discretely.** Summing the heat flux over the interfaces gives, for the mean over a statistically steady
flow,

    κ(Nu − 1) = ⟨w b_face⟩ = ⟨friction⟩ + ⟨loss to the scheme⟩

This is the first of Shraiman & Siggia's (1990) relations, kept to round-off. Three Nusselt numbers, from the plate,
from the work and from friction, must agree, and the third misses exactly what the scheme dissipates.

## 6. Rungs 3 to 5: the dycore's box

**Equations.** Those of `2026-12-23-dycore-equation-set.md` on a plane: r = a, no curvature, no rotation. Total-mass
coordinate with fixed shares, constant pressure at the top, level 0 at the top. Per layer and unit area: mass M,
entropy-like S = Mσ, water Q = Mq; u, v on faces; z (and w) on interfaces. On a plane that document's momentum scheme is
the plain flux form for u and v alike, so both momenta are exact and the sphere's metric terms are the only part of it
not tested here.

**One energy function.** H(u, v, M, S, Q, z, w) is the energy plus the work against the lid. Its derivatives are closed
forms:

    ∂H/∂S = T        ∂H/∂Q = μ = (c_pv − c_pd)T − T(σ_v − σ_d)        ∂H/∂M = K + Φ + c_p T − Tσ − qμ
    ∂H/∂z_k = g m_k + p_(k−1) − p_k

with σ_v − σ_d = (c_pv − c_pd) ln(T/T₀) − (R_v − R_d) ln(p/p₀), m_k the mass around interface k, p_(−1) = p_top.
*Measured:* equal to automatic differentiation to 10⁻¹⁴. Dilute: R and c_p of dry air, μ = L₀, and L₀q added to ∂H/∂M's
enthalpy.

**Motion** moves S and Q with the mass fluxes; the pressure force is in flux form; the work it fails to do, that of
vertical transport and what upwind faces dissipate are returned to the same cells as heat. **q is not a passive tracer
here:** its face value enters the pressure force through μ. Whatever scheme moves q must hand its face values to that
force, or the remainder must be computed from them. The design's plan to move tracers once per step with FFSL needs this
added for the condensible.

**Sources.** The rule that makes the non-dilute version safe: *every process states the mass, water, momentum and energy
it brings to a cell; one function turns them into a change of S.*

    T dS/dt = E − (∂H/∂M) S_M − (∂H/∂Q) S_Q − (work of the forces on the winds)

| Process | mass S_M | water S_Q | energy E |
|---|---|---|---|
| condensation, with rain carried (rung 5) | 0 | −C M | 0 |
| condensation, rain leaving at once | −C M | −C M | −C M (h_c + K + Φ) |
| falling rain, flux J through an interface at height z | J in − J out | 0 | J (h_c + K of the layer it leaves + gz), in − out |
| rain evaporating | 0 | +E_r | 0 |
| evaporation from the ground | +E_v | +E_v | +E_v h_v(T_s) |
| vapour diffusion, flux J | 0 | −∇·J | −∇·[(c_pv − c_pd) T J] |
| conduction, sensible heat | 0 | 0 | −∇·(heat flux) |
| viscosity, drag | 0 | 0 | 0 (what friction takes from the winds stays as heat) |
| radiation (reference cases of §6.1) | 0 | 0 | −c_p M (T − 200 K)/40 days |

With rain carried, the condensate r is part of the mass: R = (1 − q − r)R_d + qR_v, c_p = (1 − q − r)c_pd + qc_pv + rc_c, and
the equation of state keeps its form. J = ρ r V with a fall speed V. **The heat of the rain's drag, g J per metre, needs
no term of its own:** it is what the energy rule leaves over.

For rain that leaves at once this reproduces the equation set's c_p DT/Dt = L C + α Dp/Dt. For evaporation it *differs* from that document's
§5, which has vapour arrive with the air's velocity, temperature and height. Here it leaves the ground at rest at T_s.
*Measured* in a vigorous case (381 mm day⁻¹): the difference is −106 W m⁻² for the temperature and 14 W m⁻² for the
height. **Dilute:** S_M = 0, rain carries no energy, evaporation brings L₀E_v.

Rates, all arguments: C = (q − q_s)₊/τ with τ ≥ Δt; rain falls and evaporates as single drops do, averaged over a Marshall–Palmer
spectrum (N₀ = 8×10⁶ m⁻⁴). The physics is climt's (`docs/user-guide/rain_earth_titan.qmd` and `scripts/experiments/rain_evaporation_physics.py` there):
drag balance and drop shape from Loftus & Wordsworth (2021), evaporation limited by conduction of heat (F_k) and diffusion of vapour (F_d), with
ventilation. `drops.py` tabulates it from the ground to 300 hPa for 0.1 to 100 mm h⁻¹ and fits it, with ρr the rain and ρ the air in kg m⁻³:

    V = 21.93 (ρr)^0.191 ρ^−0.380 m s⁻¹                                  within 8 %
    evaporation = (1 − H)₊ 4.42×10³ (ρr)^0.674 ρ^0.194/(F_k + F_d) kg m⁻³ s⁻¹     within 3 %

At 850 hPa and 10 mm h⁻¹: 5.3 m s⁻¹, and 0.6 % of the rain per second in dry air; light rain evaporates faster per unit mass (2 % at 0.1 mm h⁻¹). The
first prototype runs used 5 m s⁻¹ and 0.1 % per second, 5 to 13 times too slow for 1 to 10 mm h⁻¹ below 700 hPa. Emanuel's formula gives 2.5 times the physical
rate before his factor for the share of rain that meets dry air. V Δt must stay below the thinnest layer. Ice is not treated. For another planet the script's drops are recomputed and refitted. Evaporation in one step never exceeds the slab's water. The slab holds energy E_s = c_s
T_s + W_s h_c(T_s) and water W_s, both prognostic, and receives the opposite of every surface term.

**Time.** `ws_rk3`, explicit, sources held at their values at the start of the step, as the dycore's design has it.
*Measured:* re-evaluating the heating at each stage is no better at usable steps, so the simpler rule stays.

### 6.1 The entropy budget

The entropy of a layer is S plus what S leaves out, the mixing of the gases and the vapour's constant. Each process changes
it by what the source table says, so for every process

    change of entropy = entropy brought from outside + production

The left side is computed, and so is what comes from outside. The production follows, and must agree with the formula for
that process. In Pauluis & Held's (2002) numbering, H being relative humidity:

| Process | Production | Prototype against formula |
|---|---|---|
| condensation; rain evaporating (19) | (C − E_r) R_v ln H | equal to all 7 digits printed |
| evaporation from the ground (19) | −E_v R_v ln H, and warming the vapour to the air's temperature | equal |
| falling rain (6, 12) | g J dz/T, and the heat that rain and air exchange | equal at rest; kinetic energy adds to it otherwise |
| sensible heat (17) | Q (1/T_air − 1/T_s) | equal |
| diffusion of heat and vapour (16, 20) | flux × gradient | computed from the discrete fluxes |
| **scheme:** kinetic energy it dissipates, returned as heat | heat/T | computed |
| **scheme:** mixing of vapour and rain by the face values | the part of transport that changes the entropy | computed; can have either sign |

The sum over processes equals the rate of change of the total to 10⁻¹⁵ of the terms (`lattice_runs.py entropy`). The two
scheme terms take the place of a subgrid closure's: they are the model's own irreversibility, and a scheme for which
their sum is negative violates the second law.

**Reference cases.** Pauluis & Held (2002, Part I, §3): two dimensions, 320 columns 2 km apart, ground at 298.15 K, relaxation
to 200 K in 40 days, equilibrium after 40–60 days (moist) or 20 (dry). Entropy production times 281.3 K, and heat
fluxes, in W m⁻²:

| | sensible | latent | moistening (19 + 20) | rain's drag | turbulence | diffusion of heat | total |
|---|---|---|---|---|---|---|---|
| moist | 16.5 | 143.3 | 8.3 | 3.7 | 1.0 | 0.6 | 13.8 |
| dry (× 298.15 K) | 111.7 | – | – | – | 4.8 from buoyancy, 3.2 from the imposed shear | 3.0 | 8.0 |

These are a comparison and not a test to round-off. Their microphysics has cloud water and snow, their wind has an imposed shear, their
model lost 4.8 (dry) and 1.7 W m⁻² (moist), and they inferred the moistening term from the latent heat flux (their 21).

*Measured, dry* (`lattice_runs.py equilibrium 40 20 0 1 128 40 4 upwind out.npz`: hydrostatic, 128 columns, no imposed shear), mean of days 20–40, entropy
production × 298.15 K as in the table: sensible heat 108.9 W m⁻², radiation −111.6; production by the scheme's returned heat 9.3, by the ground warming the
air 3.5, by friction 0.2, in all 12.9. On day 40 sensible heat (109.4) and radiation (−111.2) still differ by 1.8 W m⁻², so the run is close to
equilibrium but not at it. The sensible heat is within 3 % of Pauluis & Held's 111.7. The production terms do not map one to one: theirs has an imposed shear and a
subgrid diffusion of heat, ours has the scheme in place of both.

*Measured, moist* (`lattice_runs.py equilibrium 60 20 1 1 128 40 4 upwind out.npz`: the same, with rain that falls and evaporates), mean of days 40–60, × 281.3 K: sensible heat
20.8 W m⁻², latent 132.6, radiation −158.3; production by moistening 8.3, by falling rain 2.4, by the scheme's returned heat 1.7, by the ground warming the air 0.1, in all
12.5. The run is **not at equilibrium**: the ground supplies 5 W m⁻² less than radiation takes, and the gap was not closing over the last 20 days. The moistening term equals
Pauluis & Held's 8.3, which they inferred and this computes; their rain's drag is larger (3.7), as is their latent heat flux (143.3). With other microphysics and no equilibrium, one equal
number is not a confirmation.

Both runs are hydrostatic, so the growing sound mode of §8.1's warning is absent; but their third-order faces were first order next to the ground and the lid
(`docs/vertical_slice.md` on branch `feature/dycore-box`), which adds to what the scheme dissipates and mixes there.

### 6.2 Squares or hexagons

On a plane both grids are lattices: a cell's neighbours lie in two or three fixed directions, and each is a shift of the array.
Every operator is a sum over directions, with the wind along each direction on the faces. So one code serves both
(`lattice.py`), third-order faces included, because cell centres line up along each direction.

- *Budgets.* Energy, mass, water and the momentum along every direction are exact on hexagons as on squares: below 4×10⁻¹⁶ of the terms in all four versions on each grid (hydrostatic or not, centred or upwind) (`lattice_runs.py budgets`).
- *For hexagons.* Waves four cells long travel at 0.913–0.915 of their speed in every direction, against 0.900–0.949 on
  squares of the same area (`isotropy`), so patterns are not pulled towards the axes. The price is three wind components
  instead of two.
- *What it does not show.* The three fixed directions make each wind component move like a tracer, which is why momentum is
  exact. A sphere has no such directions. An icosahedral dycore would share this box's transport, pressure force, vertical
  part, thermodynamics and sources, but not its momentum scheme; there the vector-invariant form is the known choice, and
  its momentum error on hexagons is second order (`docs/horizontal_grids.md`). Running that form in this box is the
  cheap rehearsal for it, and is left for when that grid is taken up.

The Boussinesq rungs stay on squares: their references are rolls.

### 6.3 Why no viscosity in the box

The smallest eddies have the size (ν³/ε)^¼. For air, with ν = 1.5×10⁻⁵ m² s⁻¹ and 1 W m⁻² dissipated in 10⁴ kg m⁻², that is 2 mm. Cells of
2 km are a million times larger. A constant viscosity large enough for such cells is a model of turbulence, and a poor one.
Three options remain:

| | What dissipates | Used |
|---|---|---|
| resolved | ν and κ of the problem. Cells of twice the smallest eddy, (Ra (Nu − 1))^(−¼) of the depth at Pr = 1, need about 25 levels at Ra = 10⁶ and 120 at 10⁸ (Nu about 8 and 32), and more near the plates | rungs 1 and 2 |
| **the scheme** | upwind-biased faces for every quantity, w included | rungs 3 to 5 |
| a closure | an eddy viscosity from the resolved flow | not now; it would enter as one more process |

The scheme's part is measured, not assumed: kinetic energy that the faces remove is returned as heat, and appears as its own line in
the energy and the entropy budget. Constant ν stays available in the box, for the one comparison with the Boussinesq model.

## 7. Checks


**Space** (random, unbalanced states). Energy, mass, water and x-momentum: rate of change below 10⁻¹⁴ of the summed
terms. *Measured:* 7×10⁻¹⁷ at most over 24 versions (dry, dilute, non-dilute × hydrostatic or not × plate or slab ×
centred or upwind).

**Time.** Mass and water to 10⁻¹² over a run. Energy not accounted for must shrink with Δt. *Measured,* 12³ cells,
non-dilute, about 5400 W m⁻² leaving through the lid:

| step | 1 s | ½ s | ¼ s |
|---|---|---|---|
| hydrostatic | −0.34 | −0.025 | +0.009 W m⁻² |
| non-hydrostatic | −1.8 | −0.24 | −0.022 W m⁻² |

**References.** All computed independently of the finite-volume code (`onset.py`, `steady.py`), and checked against
published values where I have them.

| Quantity | Reference | Prototype |
|---|---|---|
| critical Ra, free-slip / no-slip | 657.511 / 1707.762 (textbook, reproduced) | – |
| critical Ra in a cube, no-slip, full / hydrostatic | 3784.3 / 1236.5 | – |
| growth rate at Ra = 10⁴, Pr = 1, cube, full / hydrostatic | 0.33756 / 1.18668 | 0.33915 / 1.19134 at 32² |
| Nu, Pr = 0.71, k = 3.117, Ra = 5×10³, 10⁴, 5×10⁴ | 2.11026, 2.65250, 4.1577 | 2.1103, 2.6525, 4.1577 extrapolated |
| Nu, Pr = 1, k = 2π, full Ra = 10⁴ / hydrostatic Ra = 2×10³ | 2.26563 / 1.61238 | 2.2751 / 1.6175 at 48² |
| the same from the *box*, density contrast 0.1, 24² | same | 2.319 / 1.658 |
| moist critical Ra, α = 3, γ = 0.19, β = 1.1, upper plate free-slip | 1.56×10⁴ (Oishi & Brown 2025, reproduced: 15599) | 15430, 15557 at 12, 24 levels, extrapolated 15600, from `climt_fv.benard` (see the last two traps) |
| state at rest with rain: b + γq is a straight line | exact | 10⁻¹⁴ |
| dilute − non-dilute, temperature | ∝ q | 104–123 K × q over q = 3×10⁻⁴ to 0.02 |

Four traps found on the way:
- *Vallis et al.'s case γ = 0.19, β = 1.2 is stable with the plates as printed.* Oishi & Brown (2025, appendix B) found,
  with the authors, that the published runs were effectively at γ = 0.293. The prototype stays at rest at 0.19, as it
  should, and convects at 0.38.
- *Oishi & Brown call their plates "standard" without naming them in the parts I read.* Their value needs a no-slip
  lower and a free-slip upper plate; with two no-slip plates it is 2.53×10⁴.
- *Rain limits the step more than 2.5 τ says.* Rain at the rate (q − q_s)/τ also warms the air and so raises q_s, and the excess decays at (1 + αγq_s)/τ. The limit
  is 2.5 τ/(1 + αγq_s): 1.6 τ for γ = 0.19 and 1.2 τ for γ = 0.38 at q_s = 1. Above it q jumps across saturation at every step but stays bounded, so neither the
  budgets nor a check for infinities shows it. Diffusion damps in the same way, so the two rates add: Δt ≤ 2.5/(4 max(ν, κ)(1/Δx² + 1/Δy² + 1/Δz²) + (1 + αγq_s)/τ). The prototype's onset runs used 2 τ, so the
  values first printed here, 1.543×10⁴ and 1.556×10⁴, came from an unstable step.
- *The growth rate is curved in Ra.* Its zero, found on a straight line between Ra = 1.4×10⁴ and 1.8×10⁴, lies 181 too high, by linear theory (`onset.py`). With stable steps
  that put the model at 15609 and 15738 for 12 and 24 levels, moving away from the reference as the grid was refined. Between 1.5×10⁴ and 1.65×10⁴ the error is 26. The values in the
  table are corrected for it, and both brackets give them within 2. The condensation time, 10⁻³ here and 0 in the linear theory, does not matter: from 5×10⁻⁴ to 4×10⁻³
  the onset moves by less than 0.1 %.

**Negative controls.** Each must fail the test that the model passes. *Measured* cost in the non-dilute box, with 161 mm
day⁻¹ of rain:

| Left out | Error, W m⁻² |
|---|---|
| heat returned by the scheme | −126 |
| potential energy of the rain | 156 |
| variation of L with temperature | 110 |
| vapour arrives at the slab's temperature, not the air's | −106 |
| vapour comes from the ground, not from the layer's height | 14 |
| kinetic energy of the rain | 0.1 |

## 8. What the prototypes already say about schemes

- Third-order upwind faces at Ra = 10⁶ on 24³ cells dissipate 8 % as much as viscosity in the full model, but 26 % in
  the hydrostatic one. Hydrostatic convection grows fastest at short waves (free-slip, Ra = 10⁴: the third wave across
  the box, against the first in the full model), so it always works at the grid scale. The hydrostatic rung is the
  harder test of a scheme. That holds in dry air. In the rainy case of `docs/benard_hierarchy.md` it does not: fifth-order
  upwind faces go from taking 1.1 % of friction to giving 0.6 %, and weno5z takes about the same in both models.
- **The loss to the scheme can be negative.** On grid noise every upwind-biased scheme takes energy out (40 of 40 random
  states each). In smooth flow the higher-order part of a face value does work of either sign, up to 0.6 % of the
  exchange for `upwind5` and `weno5z`. In the steady rolls `upwind3` adds 0.08 % of friction at Ra = 5×10⁴ on 32 levels.
  The budgets still close, because the term is computed, not assumed. The table must show it with its sign, and in the
  box the heat returned can cool a cell slightly (`loss_sign.py`).
- With nearly pure vapour (q up to 0.6) mass and water still close to round-off, but a violent start costs the
  non-hydrostatic model 740 W m⁻² of 3950 at a step of ½ s and 50 at ⅛ s. The hydrostatic one loses 33 and 0.8. I think
  sound waves damped by the Runge–Kutta scheme carry it, but have not tested that. It is the first thing the acoustic
  sub-steps should be tried on.
- The dilute approximation's error does not become small *relative to* the latent heating when q does: both are
  proportional to q, and their ratio in temperature tends to 4 %.

### 8.1 Could the box teach climt's convection scheme?

climt-research's `emanuel-enhancements` gives Emanuel's updraft core an entrainment rate c/z and wants c learned as a function of humidity and height. Its
design asks for the learning test to be "repeated with cloud-resolving output instead of the scheme's own" before the learned law moves to climt.

**What the box offers.** Its heating and drying close exactly, so there is no residual for a network to absorb; that matters, because with wrong switches in
the scheme their learned law was off by 0.52 while c itself runs from 0.15 to about 1. And c can be read off directly, not only inferred from
heating: dh_core/dz = −(c/z)(h_core − h_around), h being moist static energy (`entrainment.py`).

**What stands in the way.**

| | Why | Remedy |
|---|---|---|
| The runs of §6.1 are the wrong experiment | Equilibrium has one humidity profile. Their own test found one constant "nearly enough" there; the law matters where humidity varies | Runs pulled towards prescribed humidity, after Derbyshire et al. (2004): hours, not weeks. Keep equilibrium and Herman & Kuang's (2013) warm and moist layers as tests |
| **Entrainment may belong to the grid** | At 2 km, entrainment into updrafts differs by more than ten times between subgrid mixing schemes (Tompkins & Semie 2017); squall lines entrain too little at 500 m and coarser (Lebo & Morrison 2015) and are not converged at 125 m (Bryan et al. 2003). In this box the faces do the mixing | 250 m or finer, in three dimensions, and the test below at each spacing |
| No cloud water | All condensate falls as rain, but Emanuel's core keeps up to 1.1 g/kg. The box cannot teach that threshold, nor what detrained cloud does | A cloud-water species before any training run |
| No ice | climt's scheme switches to snow below freezing | Leave the levels above freezing out, or add ice |
| Cost | 32 km square at 250 m with 40 levels: about 14 hours for 10 hours of model time at the prototype's speed, a week for 12 cases | The dycore's acoustic sub-steps, or a GPU |

**The test that decides** (`entrainment.py`; two dimensions, three members, 5 hours). *Prediction, written before the results:* c changes more between 2 km and 500 m
than between 40 % and 80 % humidity. If so, data at these spacings teach the grid's mixing and not the atmosphere's. The box is usable where the change on halving the spacing is well below the change with humidity.

**Warning, 2026-12-24: these results are in doubt.** The dycore work found that the prototype's non-hydrostatic form has a growing sound mode, even at rest: with cells of 2 km
and less, 5 to 21 e-foldings per hour in four of its set-ups, while every budget stays exact (`docs/vertical_slice.md`, section 3, on branch `feature/dycore-box`). The runs below are
non-hydrostatic, last 5 hours and use 2 km, 1 km and 500 m. The growth depends on the grid spacing, which is just what the test varies, so the change of c with spacing may come from
the mode and not from entrainment. Nobody has looked for the mode in these runs. Repeat them with the repaired prototype before using any number or conclusion of this section.

*Results.* c, the range over the three members, and the height the core reaches:

| Humidity | 2 km | 1 km | 500 m |
|---|---|---|---|
| 40 % | 0.70 (0.50–1.32), 3.8 km | 0.73 (0.07–1.12), 3.8 km | 0.16 (0.12–0.26), 12.0 km |
| 80 % | 0.67 (0.50–1.03), 12.9 km | 0.57 (0.44–0.75), 12.9 km | 0.65 (0.59–0.73), 12.9 km |

The prediction holds in dry air, where c changes by 0.54 with spacing, and fails in moist air, where it changes by 0.02. In dry air even the outcome changes: shallow
convection at 2 km, deep at 500 m, though with little mass flux aloft. At 2 km c does not depend on humidity at all, so 2 km data cannot teach that law. 500 m is not shown to be converged. At
500 m c is *smaller* in dry air, the opposite of the law assumed in climt-research's test. That may come from the diagnosis: only the least diluted air is still rising
aloft, and in dry air that selects more strongly (conjecture). A passive tracer would settle it. In dry air 1 km behaves like 2 km, so the change to deep
convection comes between 1 km and 500 m. In moist air c stays within 0.57–0.67 at all three spacings, inside the scatter of the members.

## 9. Where the code goes

```
climt_fv/planet.py               Planet: constants, passed in (the dycore's design already names it)
climt_fv/flux.py                 + upwind_value, the face value inside upwind_flux
climt_fv/dycore/                 thermo, vertical, energy, motion, sources, model — the box part of the dycore
climt_fv/benard/                 boussinesq, pressure, physics, box, cases — a new app, on the dycore's public API
scripts/experiments/benard_stress_test.py    the table of §1; output in debug_data/benard/
docs/benard_hierarchy.md         the page: laws, table, how to run
```

Condensation, molecular fluxes and the surface live in `benard.physics`, not in `dycore`: the dycore's design keeps
moist physics out and takes sources. Runs carry a ledger of everything that crossed a boundary as part of the state,
because the shared run loop returns only the last step's flux.

**Cost** (*measured,* prototype, JAX on 11 CPU cores): about 7 ms a step at 16³ and 30 ms at 32³. An 8 km box at 32³
needs steps of about 0.3 s, so one simulated hour takes about six minutes. The table is made at 24³, where each run
takes one to two minutes.

## 10. What this changes elsewhere

If you accept this design, the equation set should adopt: vapour from the ground at rest and at T_s (§5 there); the rule
that sources state energy, not heating (§5); and that the condensible's face values enter the pressure force (§6). Its sink term keeps the same meaning for condensate that leaves at once. Rain that falls through the air needs more: the
condensate as part of the mixture (§4 there, R and c_p with r), and a falling flux in place of the sink (§5 there, which
now excludes the drag of falling condensate). The dycore design's phase list gains "Rayleigh–Bénard box" before the acoustic
sub-steps.

## 11. Limits

- Everything measured comes from short runs of prototypes at low resolution. Long statistics in a cube have not been
  run beyond 120 free-fall times.
- In the box, z is advected with centred faces whatever the scheme. In `box.py` w is too; `lattice.py` has upwind faces for w,
  with the energy they remove returned as heat.
- Diffusive fluxes run along the layers, which tilt with temperature. They conserve everything, but at large density
  contrast they are not isotropic.
- The box's Nusselt number is within 0.7 % (full) and 1.6 % (hydrostatic) of the Boussinesq model's at the same
  resolution, at density contrast 0.1. I did not trace the remainder.
- The moist reference covers saturated air at rest only. There is no published benchmark for the non-dilute box that I
  know of; its test is the closed budget and the reduction to the dilute one.

## 12. Sources

Read (relevant sections): Pauluis & Held (2002, J. Atmos. Sci. 59, 125), Part I, sections 1–3 (Part II, p. 140, not yet); Vallis, Parker & Tobias (2019, JFM 862, doi:10.1017/jfm.2018.954); Oishi & Brown (2025, JFM
1007, A60, arXiv:2408.17374); Pierrehumbert & Ding (2016, Proc. R. Soc. A 472, doi:10.1098/rspa.2016.0107); Ding &
Pierrehumbert (2016, ApJ 822, 24), whose scheme already tracks the enthalpy and potential energy of rain and whose slab
receives them. Abstracts only: Tompkins & Semie (2017, JAMES 9, 1046), Lebo & Morrison (2015, MWR 143, 4355), Bryan et al. (2003, MWR 131,
2394). As climt-research cites them: Derbyshire et al. (2004), Herman & Kuang (2013). Known but not read: Shraiman & Siggia (1990, Phys. Rev. A 42, 3650); Clever & Busse (1974, JFM 65, 625).
The often-quoted Nusselt numbers of the latter are from memory slightly higher than mine (4.245 against 4.158 at Ra =
5×10⁴), so the tests use my spectral values and nothing from that table.
