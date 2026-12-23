# The dycore's equations: four models, one system

**Status:** draft for the maintainer's approval, 2026-12-23. This is the equation-set phase of the compressible-dycore
design (`2026-12-23-compressible-dycore-design.md`, "the design" below; its §5 lists what this document must decide).
No model code is written before it is approved.

**The choice of radius is open again (2026-12-23).** Two statements in the first draft that favoured the fixed profile were wrong
and are corrected in §3.2 and §9: the profile does not reproduce the cos φ Coriolis effect on waves to first order, and the
true radius does not need separate code for the quasi-hydrostatic model. The rest of this document still describes the profile
system. `docs/dycore_equations.md` derives both options and has the evidence.

**Checked by:** `tests/test_dycore_equations.py`, 23 sympy tests on arbitrary flows (2 s). Test names are given in
brackets. Nine deliberate errors in the equations (a wrong factor, sign or gas constant, a dropped term) each made at
least one test fail. *Measured* marks a number from a small prototype.

## 1. The result in short

The design fixed a radius profile r(η) for the metric terms. That is consistent only if the profile is used for
**motion** and the true height for **volume and weight**:

- *Motion* (horizontal gradients and divergence, kinetic energy, Coriolis and metric terms) uses the fixed profile R(η).
- *Volume and weight* (cell volume, density, gravity, the vertical pressure force) use the actual height z of each surface.

With that split, mass, energy, axial angular momentum and potential vorticity are all conserved exactly by the
continuous equations, for any flow and any terrain. Two things follow from the profile and are easy to get wrong:

1. Where the exact equations have the vertical velocity w = Dr/Dt in the Coriolis and metric terms, ours have R′η̇.
2. The upward centrifugal and Coriolis acceleration Γ = (u² + v²)/R + 2Ω cos φ u does not enter the vertical momentum
   equation. It enters the horizontal one, as the gradient of a potential Φ̂ with ∂Φ̂/∂η = R′Γ.

Using the profile for the cell volumes as well, which is the obvious reading of the design, fails one way or the other.
With the pressure force written as (R²/a²) ∂p/∂η, pressure exerts a spurious torque p ∂z/∂λ ∂(R²/a²)/∂η
[`profile_volumes_have_a_spurious_torque`]. Written as ∂(R²p/a²)/∂η the torque goes, but an isothermal atmosphere at rest
accelerates downward at 2R_gT/r [`atmosphere_at_rest`]. Either error is of relative size 2H/r (H the scale height), the same
order as the deep-atmosphere effects themselves.

| | H | 2H/r: error if volumes use the profile | Γ/g at the equator | (Γ/g)²: error in thickness, not in waves (§3.2) |
|---|---|---|---|---|
| Earth (250 K, u = 30 m/s) | 7.3 km | 0.2 % | 0.05 % | 2×10⁻⁷ |
| Titan (130 K, u = 100 m/s) | 28 km | 2 % | 0.4 % | 1×10⁻⁵ |
| HD 209458b (1500 K, u = 5 km/s) | 730 km | 1.5 % | 5 % | 2×10⁻³ |

The last column is relative to the hydrostatic thickness. The profile adds one more error, of relative size (z − Z)/r
in the deep terms, where Z is the profile's height.

## 2. Notation

η increases downward from 0 at the top to 1 at the surface. All "per area" quantities are per unit area of the
**reference sphere** of radius a, so no cell area ever depends on height.

| Symbol | Meaning |
|---|---|
| m(λ, φ, η, t) | mass of air per unit reference area per unit η, positive; the design's μ is g₀m |
| z | height of a coordinate surface |
| V(z) | volume below z per unit reference area: ((a + z)³ − a³)/(3a²) if `deep`, else z |
| Φ(z) | geopotential: g₀ a z/(a + z) if `deep`, else g₀z; g = dΦ/dz |
| R(η) | fixed radius profile a + Z(η) if `deep`, else a; R′ = dR/dη |
| α = −(∂V/∂η)/m | specific volume. The density is the cell's mass over its true volume |
| λ̇ = u/(R cos φ), φ̇ = v/R | horizontal velocity in angle |
| ∇ | gradient along η surfaces, (1/(R cos φ) ∂/∂λ, 1/R ∂/∂φ) |
| C | rate at which condensation removes mass, per unit mass of air (s⁻¹) |
| q, σ | condensible's mass fraction; energy variable (§4) |

"True" height means z as the model evolves it, or diagnoses it in the hydrostatic models.

## 3. The system

### 3.1 Equations

    D/Dt = ∂/∂t + λ̇ ∂/∂λ + φ̇ ∂/∂φ + η̇ ∂/∂η

    ∂m/∂t + ∇·(m u) + ∂(m η̇)/∂η = −m C                                                         (1)

    Du/Dt = (uv/R) tan φ + 2Ω sin φ v − (2Ω cos φ + u/R) R′η̇
            − α ∇_λ p − (1/m)(∂p/∂η) ∇_λ V − ∇_λ Φ̂                                              (2)

    Dv/Dt = −(u²/R) tan φ − 2Ω sin φ u − (v/R) R′η̇
            − α ∇_φ p − (1/m)(∂p/∂η) ∇_φ V − ∇_φ Φ̂                                              (3)

    δ Dw/Dt = −g(z) + (1/m)(∂p/∂η) dV/dz                                                        (4)

    Dz/Dt = w                                                                                   (5)

    ∂(mσ)/∂t + ∇·(m u σ) + ∂(m η̇ σ)/∂η = m (Q + L C)/T − m C σ_v                                 (6)

    ∂(mq)/∂t + ∇·(m u q) + ∂(m η̇ q)/∂η = −m C       (other tracers: −m C × 0)                   (7)

    p = p(α, σ, q), explicit (§4)                                                               (8)

∇·(m u) in (1) is (1/(R cos φ)) [∂(m u)/∂λ + ∂(m v cos φ)/∂φ]: the unit-sphere divergence of m u/R.

**The switches.** `nonhydrostatic` is δ. `deep` selects V, Φ and R in the table above; with `deep=False`, R′ = 0, so Γ's
effects, the metric terms and the cos φ Coriolis terms vanish by themselves. There is no second code path.

| `deep` | `nonhydrostatic` | model | test |
|---|---|---|---|
| no | no | hydrostatic primitive equations, White et al. (2005) eqs. 3.8–3.10 | `shallow_is_the_shallow_model` |
| no | yes | shallow non-hydrostatic, their eq. 3.26 | same |
| yes | no | quasi-hydrostatic (their eqs. 2.17, 2.18, 3.34) with the profile | §3.2 |
| yes | yes | deep non-hydrostatic (their eqs. 2.17–2.19) with the profile | §3.2 |

The shallow models are exact. Continuity (1) is White et al.'s (2.6) times (r/a)²|∂z/∂η| with nothing dropped
[`continuity_in_the_mass_coordinate_is_exact`].

### 3.2 How far the deep models are from White et al.'s

With r = a + z in place of R(η), w in place of R′η̇, and Γ in (4) instead of Φ̂ in (2)–(3), the system *is* their deep
non-hydrostatic model [`true_radius_is_the_deep_nonhydrostatic_model`]. So the profile is the only approximation. Where
surfaces sit still at the profile's heights, the two differ only in where Γ acts
[`profile_differs_from_the_true_radius_only_in_the_centrifugal_term`]. For the thickness of a layer of given pressure and
temperature that makes no difference to first order in Γ/g: −α g/(g − Γ) per unit pressure in their quasi-hydrostatic model,
−α(1 + Γ/g) in ours [`centrifugal_term_agrees_to_first_order`].

*Corrected 2026-12-23.* That agreement does not extend to waves, where the surfaces move. The cos φ Coriolis force shifts the
speed of hydrostatic waves on an isothermal atmosphere by an amount proportional to (1 − 2κ)/H in the exact equations and to
1/H here, 2.3 times too much for a diatomic gas (`docs/dycore_equations.md`, §6). The error is of the same order as the effect.

### 3.3 Why Γ moves to the horizontal equation

A parcel displaced vertically, keeping its place in the column, has the same mass above it. So its η does not change,
its R does not change, and it feels no centrifugal force upward. A parcel displaced horizontally changes the mass above
its neighbours, which moves them to other η and other R. The work done on them by Γ comes back as a horizontal force on
the parcel, and that force is −∇Φ̂.

The Met Office's former Unified Model is the precedent for a radius that depends only on pressure: White et al. (§4)
say it was adopted to keep the conservation properties and to get vertical motion from continuity. We need it for the
same reason. The quasi-hydrostatic model has no equation for w, and with the profile it needs none: η̇ comes from (1).

The form to discretise is vector-invariant [`vector_invariant_form`], with the vertical advection of absolute angular
momentum, which holds all the cos φ terms:

    ∂u/∂t = ζ_a v − ∇_λ ½(u² + v²) − (η̇/R) ∂/∂η[R(u + ΩR cos φ)] − α∇_λ p − (1/m)(∂p/∂η)∇_λ V − ∇_λ Φ̂
    ∂v/∂t = −ζ_a u − ∇_φ ½(u² + v²) − (η̇/R) ∂(Rv)/∂η − α∇_φ p − (1/m)(∂p/∂η)∇_φ V − ∇_φ Φ̂

with ζ_a = 2Ω sin φ + (1/(R cos φ)) [∂v/∂λ − ∂(u cos φ)/∂φ].

### 3.4 The potential Φ̂, η̇ and the boundaries

The coordinate is climt's hybrid one, on total mass: g₀ ∫₀^η m dη = π − π_top, with π = A(η) + B(η)π_s, B(0) = 0, B(1) = 1.
Integrating (1) over the column gives π_s, then η̇, both including the sink. Then

    Φ̂(η) = ∫₀¹ B R′Γ dη − ∫_η¹ R′Γ dη

The first term is a function of position only. It is needed: energy and angular momentum each leave a residual
Φ̂ ∂m/∂t or Φ̂ ∂m/∂λ, and it is what makes the column integral of Φ̂ dB/dη zero [`hybrid_closure`; leaving it out fails].

- *Top:* η̇ = 0 and p = p_top, constant (an elastic lid). Then the conserved energy is E + p_top V(z_top), the invariant
  Staniforth & Wood describe for a constant-pressure lid, and the lid exerts no torque. Hughes et al. (2026) rescale p_top by
  r⁻² at the lid; with V(z) that is not needed.
- *Surface:* η̇ = 0 and z = z_s; w follows from (5).
- *π is not pressure.* In a deep atmosphere at rest ∂p/∂η = g₀ m (a/r)⁴, so π_s exceeds the surface pressure, by about 4H/a
  (4 % on Titan). The climt adapter must report p as pressure, never π, and convert layer mass to local area with (a/r)².

## 4. Thermodynamics

Dry air and the condensible are ideal gases with constant heat capacities; R_g(q) = (1 − q)R_d + qR_v, c_p(q) likewise,
c_v = c_p − R_g. The energy variable is

    σ = c_p(q) ln(T/T₀) − R_g(q) ln(p/p₀)

**Chosen: mσ, over total energy and θ.**
- σ is conserved by a parcel whose composition doesn't change, even though c_p and R_g differ between parcels. θ with one κ is not.
- It is the entropy without the mixing term. That term depends on q alone, so dropping it leaves de = T dσ − p dα at fixed
  composition [`sigma_is_the_conjugate_of_temperature`] and keeps ln q out of dry air.
- The equation of state needs no iteration [`equation_of_state_is_explicit`]:
  ln(p/p₀) = [σ + c_p ln(R_g T₀/(p₀α))]/c_v.
- For q = 0 it is c_pd ln(θ/T₀) [`dry_limit_is_potential_temperature`].
- Total energy would conserve energy exactly, but T would be a small residual of large kinetic and potential terms, and the
  acoustic step would couple every variable.

What it costs: energy is not conserved by the numerical mixing in transport, so its drift has to be measured (§7).
σ can have either sign, so its transport needs a monotone limiter, not a positivity one.

## 5. The mass sink

The condensation component reports C and the latent heating L C, with L = h_v − h_c at the local temperature. The dycore
removes the mass with everything it carries:

| Budget | What leaves, per unit mass removed |
|---|---|
| momentum | u, v, w of the air: in flux form −m C u, so the velocity of the air that stays is unchanged |
| energy variable | σ_v = c_pv ln(T/T₀) − R_v ln(p/p₀) |
| energy | h_c + ½(u² + v² + δw²) + Φ + Φ̂ |

The air that stays then obeys **c_p(q) DT/Dt = L C + α Dp/Dt** [`sink_heats_the_air_that_stays`], which is exactly the first
law for a layer that loses condensate with enthalpy h_c [`sink_first_law`]. So the component supplies L C/c_p and nothing else.
Removing the mass changes no temperature by itself, and nothing is counted twice. Melting and freezing enter through
h_c, both ways.

- *Units of C.* Per unit mass of **air**, so ∂q/∂t = −(1 − q)C, not −C.
- *Evaporation into the air* is C < 0 with the same terms. If the vapour arrives at another temperature, its component
  supplies the difference as heating. Surface evaporation is C < 0 in the lowest layer.
- *Not included:* the drag of falling condensate and the heat it dissipates. The energy budget shows it as Φ leaving
  the layer. The Φ̂ part of the energy is of size Γ/g times Φ and comes from the profile, not from physics.

## 6. Discretisation choices

**Vertical staggering: Lorenz.** m, u, v, σ, q and p at layer centres; w, z, η̇ and R at interfaces.
- *For:* T and q sit together, as climt's physics expects and as the sink needs (mass, heat and vapour leave the same
  cell). σ and q are transported by the same fluxes. The energy-conserving vertical differences are known (Simmons & Burridge 1981).
  Both published deep mass-coordinate models I read use it (GMCORE, HOMME).
- *Against:* it has a computational mode in temperature that Charney–Phillips does not. The vertical-slice phase tests for it.

**Momentum: vector-invariant**, with `cgrid`'s operators. PV flux and kinetic energy then exchange no energy, to round-off
(measured in the groundwork phase). Angular momentum is not conserved exactly by this form (§7). The flux form would
conserve it better but would give up the operators already built and tested.

**Prognostic height.** The non-hydrostatic models carry z, where the design had the geopotential. V, Φ and g are all closed
functions of z, and the energy argument needs V. climt gets Φ(z) as a diagnostic.

**Metrics stay two-dimensional.** Since R depends on η only, the unit-sphere metrics of `cgrid` serve every level: divide
velocities by R in transports, multiply by R in circulations. Nothing is rebuilt during a run.

**Acoustic step.** Linearised about the stage's state (WRF's choice), and carrying departures from it:

    p″ = (p/c_v) { [(mσ)″ − σ m″]/m + c_p m″/m − c_p (∂V/∂η)″/(∂V/∂η) }        [`linearised_pressure`]

Horizontal: forward–backward on u, v and the mass fluxes. Vertical: implicit in w and z, one tridiagonal solve per
column, off-centred. Everything with Γ, Φ̂, ζ_a, advection and the sink is slow. The state is linearised with no reference
atmosphere, so there is none to choose per planet.

**Hydrostatic height.** With δ = 0, (4) and (8) together fix z.
- *Shallow:* explicit. p by summing g₀m downward, then z by summing α m upward.
- *Deep:* g depends on z, so p and z are solved together by Newton's method on (4), with the same tridiagonal matrix structure
  as the implicit step. *Measured* from the profile's heights, 60 layers, temperature 20 K (400 K on the hot Jupiter) off the profile: the
  error reaches round-off in 4 iterations on Earth, 5 on Titan and 6 on HD 209458b. Fixed-point iteration gains only a factor of
  about 6 per pass on Titan. The count is a fixed number in the configuration, so a restart is bit for bit.

**The profile Z(η)** is the hydrostatic height of a resting reference column, computed once from a temperature profile in the
configuration and stored with the run.

## 7. What is conserved, and the bounds

| | Continuous equations | Discrete model | Bound |
|---|---|---|---|
| air mass, tracer mass | exact | exact per cell | round-off: 10⁻¹² relative over a run |
| uniform tracer | stays uniform | exact | round-off |
| ∫ mσ | exact without heating | exact | round-off |
| energy: PV flux; mass flux with K | exact | exact in space | 10⁻¹² of the summed terms |
| energy: all else | exact | measured | drift ≤ 0.1 W m⁻² on Earth without filter or damping; elsewhere ≤ 10⁻³ of the absorbed flux. Filter and damping losses reported separately |
| axial angular momentum | exact but for the mountain torque | measured | mean spurious torque ≤ 1/10 of the negative control's, in the same run |
| potential vorticity | exact for uniform composition | not targeted | none |

These bounds are my calls, not published ones. The angular-momentum bound is set by what it must do: tell the four consistent models from the
control. **Negative control:** (2)–(3) with w in place of R′η̇, whose spurious torque is known in closed form,
−m R cos φ (2Ω cos φ + u/R)(w − R′η̇) [`angular_momentum_needs_etadot_not_w`]. It replaces nothing in the design; the shallow model with
cos φ Coriolis terms stays as the second control.

## 8. Comparators

| Model | Compare with |
|---|---|
| shallow non-hydrostatic, plane | Skamarock & Klemp (1994) linear gravity wave; Straka et al. (1993) |
| hydrostatic, sphere | Jablonowski & Williamson (2006); Held–Suarez against CAM-FV and climt's GFS core |
| shallow non-hydrostatic, sphere | DCMIP 2012 test 3-1; the hydrostatic model at large scales |
| quasi-hydrostatic | the deep non-hydrostatic model at large scales; Ullrich et al. (2014) deep steady state |
| deep non-hydrostatic | Ullrich et al. (2014) at a/20; HOMME (Hughes et al. 2026) and GMCORE (Cui et al. 2026), both in this coordinate |

## 9. Alternatives rejected

- **The true radius r = a + z everywhere**, as GMCORE and HOMME do. It is exactly White et al.'s deep model, and it is cheap here (a factor on
  the fluxes, not new metrics, which corrects the design's risk 6). The first draft rejected it because the
  quasi-hydrostatic model then needs w from a diagnostic equation that White et al. call "much more complicated".
  *Corrected 2026-12-23:* only ∂z/∂t is needed, and it comes from the matrix that already solves for the heights, in one
  or two passes (`docs/dycore_equations.md`, §4; shown in a linear slice). So this is a live option for all four models.
- **The profile in the cell volumes too:** §1.
- **g from the profile**, as the design has it. g(z) costs nothing and keeps the atmosphere at rest balanced on any surfaces
  [`atmosphere_at_rest`].

## 10. Sources, and what I could not read

Read: White et al. (2005); Hughes et al. (2026, egusphere-2026-4425), §2; Cui et al. (2026, GMD 19, 10533), §2; Staniforth
& Wood's ECMWF review, §2.2–2.3; parts of Pierrehumbert & Ding (2016).

**Not read: Wood & Staniforth (2003).** It is not in the maintainer's library and I found no open copy. The design's gate asks
for it in full and for a test against its equations. In its place, the mass coordinate is derived here from White et al.'s
height-coordinate equations and proved equivalent to them, and the definition ∂π/∂z = −ρg₀(r/a)² agrees with the one Cui et al.
and Hughes et al. attribute to that paper. A read of the original should still happen before the deep phase. **Thuburn (2017)** was
not readable either; §4 does not rely on it.

The profile system (§3.3, with Φ̂) is derived here. I have not seen it published, but the original of White & Bromley
(1995), who did the same in pressure coordinates, should be read before claiming it is new.

## 11. Changes to the design

1. g and cell volumes use the true height; the profile is for motion only (design §5, decision of 2026-12-23).
2. z is the prognostic, not the geopotential.
3. Risk 1 is smaller than stated: GMCORE is a deep non-hydrostatic model on a latitude–longitude C grid in this
   coordinate, with Runge–Kutta stages and an implicit vertical solve. I found no acoustic sub-stepping in it.
4. Risk 6: a radius that evolves costs a factor on the fluxes, not new metrics.

## 12. Left to the next phases

The discrete vertical pairings that make the pressure and geopotential terms exchange energy exactly (vertical slice);
off-centring, divergence damping and sub-step count (vertical slice); the discrete Φ̂ (deep phase); terrain.
