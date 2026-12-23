# A Rayleigh–Bénard hierarchy to stress test mass and energy conservation: design

**Status:** draft for review, 2026-12-23. The maintainer asked for the hierarchy and left the choices to me; §2 lists
them. Plans: `../plans/2026-12-23-benard-boussinesq.md`, then `../plans/2026-12-23-benard-box.md`. Evidence:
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

**The payoff.** One table: each reconstruction scheme × each rung × hydrostatic or not, giving energy dissipated by the
scheme against energy dissipated by viscosity, and energy, mass and water not accounted for. It answers which schemes
the dycore can use before any 3-D code on the sphere depends on them.

## 2. Choices I made, for you to accept or change

1. **Two models, five rungs.** A small Boussinesq model (dry, dilute) and the dycore's own equations in a box (dry,
   dilute, non-dilute). Non-dilute cannot be Boussinesq: the gas loses mass. §4 has the alternatives.
2. **The box is the first part of the dycore's "vertical slice and Cartesian box" phase**, with plain explicit time
   steps. The acoustic sub-steps and the gravity-wave tests stay in that phase, and then run these same cases.
3. **Both dilute versions stay.** The Boussinesq one has published reference values. The box one is a switch, and shows
   what the dilute approximation itself costs.
4. **Rain falls out at once**, without re-evaporating. Its enthalpy, kinetic and potential energy go to the surface.
5. **The surface is a slab** with its own energy and water, so air plus slab is a closed system. Fixed plates and a
   fixed surface temperature are options.
6. **Evaporation** = transfer velocity × (saturation vapour pressure at the surface − vapour pressure of the air)/(R_v
   T), after Pierrehumbert & Ding (2016). It stays valid up to boiling. The vapour leaves the ground at rest and at the
   slab's temperature.
7. **The cube is the default.** It is not where convection starts most easily: no wave longer than the side fits, so
   no-slip onset is at Ra = 3784 instead of 1708. Wider boxes are an argument.
8. **One diffusivity** for heat and vapour, constant viscosity and Prandtl number.

## 3. The five rungs

| Rung | What it adds | Exact law it must keep | What a mistake looks like |
|---|---|---|---|
| 1. Boussinesq, dry | advection, buoyancy work | work of buoyancy = κ(Nu − 1) = friction + loss to the scheme | potential energy lost ≠ kinetic energy gained |
| 2. Boussinesq, dilute | vapour, latent heat, surface flux | mean of b + γq changes only through the plates | rain warms by more or less than γ × rain |
| 3. Box, dry | mass, pressure, internal energy, sound | energy of the air changes only through the plates | kinetic energy lost by the scheme disappears |
| 4. Box, dilute | vapour and latent heat, no mass | the same, with L₀q in the energy; air mass constant | as rung 2 |
| 5. Box, non-dilute | rain and evaporation move mass, R and c_p vary | energy, mass and water of air + slab constant | the terms in §7's last table |

Every rung runs hydrostatic and non-hydrostatic.

**Goals.** The laws above to round-off in space for every scheme; an energy change in time that shrinks with Δt;
agreement with the reference values in §7; one script that prints the table.

**Not goals.** High Rayleigh number, spherical geometry, rotation, clouds or re-evaporation, realistic surface layers,
speed records, swept-flux (FFSL) transport of the energy variable.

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
- *Transport.* Flux form for everything, face values from `climt_fv.reconstruct`, any scheme and limiter.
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
| rain | −C M | −C M | −C M (h_c + K + Φ) |
| evaporation | +E_v | +E_v | +E_v h_v(T_s) |
| vapour diffusion, flux J | 0 | −∇·J | −∇·[(c_pv − c_pd) T J] |
| conduction, sensible heat | 0 | 0 | −∇·(heat flux) |
| viscosity, drag | 0 | 0 | 0 (what friction takes from the winds stays as heat) |

For rain this reproduces the equation set's c_p DT/Dt = L C + α Dp/Dt. For evaporation it *differs* from that document's
§5, which has vapour arrive with the air's velocity, temperature and height. Here it leaves the ground at rest at T_s.
*Measured* in a vigorous case (381 mm day⁻¹): the difference is −106 W m⁻² for the temperature and 14 W m⁻² for the
height. **Dilute:** S_M = 0, rain carries no energy, evaporation brings L₀E_v.

C = (q − q_s)₊/τ with τ ≥ Δt. Evaporation in one step never exceeds the slab's water. The slab holds energy E_s = c_s
T_s + W_s h_c(T_s) and water W_s, both prognostic, and receives the opposite of every surface term.

**Time.** `ws_rk3`, explicit, sources held at their values at the start of the step, as the dycore's design has it.
*Measured:* re-evaluating the heating at each stage is no better at usable steps, so the simpler rule stays.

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
| moist critical Ra, α = 3, γ = 0.19, β = 1.1, upper plate free-slip | 1.56×10⁴ (Oishi & Brown 2025, reproduced) | 1.543×10⁴, 1.556×10⁴ at 12, 24 levels |
| state at rest with rain: b + γq is a straight line | exact | 10⁻¹⁴ |
| dilute − non-dilute, temperature | ∝ q | 104–123 K × q over q = 3×10⁻⁴ to 0.02 |

Two traps found on the way:
- *Vallis et al.'s case γ = 0.19, β = 1.2 is stable with the plates as printed.* Oishi & Brown (2025, appendix B) found,
  with the authors, that the published runs were effectively at γ = 0.293. The prototype stays at rest at 0.19, as it
  should, and convects at 0.38.
- *Oishi & Brown call their plates "standard" without naming them in the parts I read.* Their value needs a no-slip
  lower and a free-slip upper plate; with two no-slip plates it is 2.53×10⁴.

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
  harder test of a scheme.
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
that sources state energy, not heating (§5); and that the condensible's face values enter the pressure force (§6). Its
sink term keeps the same meaning. The dycore design's phase list gains "Rayleigh–Bénard box" before the acoustic
sub-steps.

## 11. Limits

- Everything measured comes from short runs of two prototypes at low resolution. Long statistics in a cube have not been
  run beyond 120 free-fall times.
- In the box, w and z are advected with centred faces whatever the scheme. Viscosity alone controls their grid noise.
- Diffusive fluxes run along the layers, which tilt with temperature. They conserve everything, but at large density
  contrast they are not isotropic.
- The box's Nusselt number is within 0.7 % (full) and 1.6 % (hydrostatic) of the Boussinesq model's at the same
  resolution, at density contrast 0.1. I did not trace the remainder.
- The moist reference covers saturated air at rest only. There is no published benchmark for the non-dilute box that I
  know of; its test is the closed budget and the reduction to the dilute one.

## 12. Sources

Read (relevant sections): Vallis, Parker & Tobias (2019, JFM 862, doi:10.1017/jfm.2018.954); Oishi & Brown (2025, JFM
1007, A60, arXiv:2408.17374); Pierrehumbert & Ding (2016, Proc. R. Soc. A 472, doi:10.1098/rspa.2016.0107); Ding &
Pierrehumbert (2016, ApJ 822, 24), whose scheme already tracks the enthalpy and potential energy of rain and whose slab
receives them. Known but not read: Shraiman & Siggia (1990, Phys. Rev. A 42, 3650); Clever & Busse (1974, JFM 65, 625).
The often-quoted Nusselt numbers of the latter are from memory slightly higher than mine (4.245 against 4.158 at Ra =
5×10⁴), so the tests use my spectral values and nothing from that table.
