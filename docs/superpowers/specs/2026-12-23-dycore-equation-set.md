# The dycore's equations: four models, one system

**Status:** approved by the maintainer, 2026-12-24 (fourth draft). This is the equation-set phase of the compressible-dycore
design (`2026-12-23-compressible-dycore-design.md`, "the design" below; its §5 lists what this document must decide).
Model code follows it; a change to it goes back to the maintainer.

**What changed from the first draft.** The first draft used a fixed radius per level for motion. This one uses the true radius
everywhere, which the maintainer leans towards, and carries angular momentum instead of the zonal wind, so that a
discrete model can conserve energy and angular momentum together. **The change of momentum variable and form (§6) is new and has not been
discussed.**

**What changed from the second draft,** all in §6, after the tests in `docs/sphere_gate.md`: v² next to the poles is balanced by a sum around the pole,
not weighted by edge length; the polar filter acts on the whole momentum tendency and on the velocity before it carries mass; face
values are upwind-biased by default.

**What changed from the third draft,** after the convection-box prototypes: condensate is part of the mass (§4); every process states the mass, momentum and energy it
brings, and one rule turns that into heating (§5); condensate can fall through the air, and vapour from the ground arrives at rest at the ground's temperature (§5); the
face values of vapour and condensate enter the pressure force, so the condensible is transported with σ in every stage (§6).

**Justified in:** `docs/dycore_equations.md`, which derives the system, the discrete budgets and the case against the fixed radius, and `docs/sphere_gate.md`, which
tests §6 at the poles, with the filter and near the grid scale. This
document records the decisions.
**Checked by:** `tests/test_dycore_equations.py` (sympy; test names in brackets), `tests/test_docs.py`, and the prototypes in
`evidence/2026-12-23-discrete-budgets/` and `evidence/2026-12-23-radius-choice/`. *Measured* marks a number from a prototype.

## 1. The result in short

- **Radius:** r = a + z everywhere, with z the actual height of the level. The system is then White et al. (2005)'s, with no approximation of ours.
- **Momentum:** the model carries A = r cos φ (u + Ω r cos φ), the axial angular momentum per unit mass, and B = r v.
- **Conservation:** in the continuous equations mass, energy, angular momentum and potential vorticity (for uniform composition). In
  the discrete model, mass, energy and angular momentum together, exactly in space, for all four models. Angular momentum is also exact in time.
- **One system:** two switches give the four models, with no second code path. The quasi-hydrostatic model needs no equation for w.

## 2. Notation

η increases downward from 0 at the top to 1 at the surface. All "per area" quantities are per unit area of the
**reference sphere** of radius a, so no cell area ever depends on height.

| Symbol | Meaning |
|---|---|
| m(λ, φ, η, t) | mass of air per unit reference area per unit η, positive; the design's μ is g₀m |
| z | height of a coordinate surface |
| r | a + z if `deep`, else a |
| V(z) | volume below z per unit reference area: ((a + z)³ − a³)/(3a²) if `deep`, else z |
| Φ(z) | geopotential: g₀ a z/(a + z) if `deep`, else g₀z; g = dΦ/dz |
| α = −(∂V/∂η)/m | specific volume. The density is the cell's mass over its true volume |
| λ̇ = u/(r cos φ), φ̇ = v/r | horizontal velocity in angle |
| A, B | r cos φ (u + Ω r cos φ), r v |
| Γ | (u² + v²)/r + 2Ω cos φ u if `deep`, else 0 |
| q, r_c, σ | mass fractions of vapour and of condensate, per unit mass of everything; energy variable (§4) |
| Ṁ, Q̇, Ṅ | total mass, vapour and condensate that processes bring, per unit area, η and time (§5) |
| Ȧ, Ḃ, Ė, Ṡ | A, B, energy and mσ that come with it (§5) |
| C | rate of condensation per unit mass of everything (s⁻¹) |

## 3. The system

### 3.1 Equations

    D/Dt = ∂/∂t + λ̇ ∂/∂λ + φ̇ ∂/∂φ + η̇ ∂/∂η
    ∇·(m X) = ∂(m λ̇ X)/∂λ + (1/cos φ) ∂(m φ̇ cos φ X)/∂φ

    ∂m/∂t + ∇·m + ∂(m η̇)/∂η = Ṁ                                                                (1)

    DA/Dt = −α ∂p/∂λ − (1/m)(∂p/∂η) ∂V/∂λ + (Ȧ − Ṁ A)/m                                         (2)

    DB/Dt = −tan φ (u² + 2Ω r cos φ u) − α ∂p/∂φ − (1/m)(∂p/∂η) ∂V/∂φ + (Ḃ − Ṁ B)/m             (3)

    δ Dw/Dt = −g(z) + (1/m)(∂p/∂η) dV/dz + Γ                                                    (4)

    Dz/Dt = w                                                                                   (5)

    ∂(mσ)/∂t + ∇·(m σ) + ∂(m η̇ σ)/∂η = Ṡ                                                        (6)

    ∂(mq)/∂t + ∇·(m q) + ∂(m η̇ q)/∂η = Q̇       (the same for r_c with Ṅ; other tracers: 0)      (7)

    p = p(α, σ, q, r_c), explicit (§4)                                                          (8)

u and v in (3), (4) and λ̇ are recovered from A, B and r. They are the winds of air and condensate together. Condensate that falls does so relative to
them, through Ṁ and Ṅ. Mass that arrives takes the w it finds.

**The switches.** `nonhydrostatic` is δ. `deep` selects r, V, Φ and Γ in the table above.

| `deep` | `nonhydrostatic` | model | test |
|---|---|---|---|
| no | no | hydrostatic primitive equations, White et al. (2005) eqs. 3.8–3.10 | `shallow_is_the_shallow_model` |
| no | yes | shallow non-hydrostatic, their eq. 3.26 | same |
| yes | no | quasi-hydrostatic, their eqs. 2.17, 2.18, 3.34 | `true_radius_is_the_deep_nonhydrostatic_model` without Dw/Dt |
| yes | yes | deep non-hydrostatic, their eqs. 2.17–2.19 | `true_radius_is_the_deep_nonhydrostatic_model` |

All four are exact. Continuity (1) is White et al.'s (2.6) times (r/a)²|∂z/∂η| with nothing dropped
[`continuity_in_the_mass_coordinate_is_exact`]. Energy, angular momentum and potential vorticity close
[`energy_is_conserved_and_the_sink_carries_enthalpy`, `angular_momentum_is_conserved`, `potential_vorticity_is_conserved`].

### 3.2 Coordinate and boundaries

The coordinate is climt's hybrid one, on total mass: g₀ ∫₀^η m dη = π − π_top, with π = A_h(η) + B_h(η)π_s, B_h(0) = 0, B_h(1) = 1.
Integrating (1) over the column gives π_s, then η̇, both including the sources. π counts the condensate.

- *Top:* η̇ = 0 and p = p_top, constant (an elastic lid). Then the conserved energy is E + p_top V(z_top), the invariant
  Staniforth & Wood describe for a constant-pressure lid, and the lid exerts no torque. Tort et al. (2015, eq. 18) carry the same term. Wood & Staniforth (2003, §5) count E alone, and so find that such a lid
  does not conserve energy. Hughes et al. (2026) rescale p_top by r⁻² at the lid; with V(z) that is not needed.
- *Surface:* η̇ = 0 and z = z_s; w follows from (5).
- *π is not pressure.* In a deep atmosphere at rest ∂p/∂η = g₀ m (a/r)⁴, so π_s exceeds the surface pressure, by about 4H/a
  (4 % on Titan). π is Wood & Staniforth's Π: their (4.4)–(4.6), (4.9), (4.11) and (4.13) are the deep models here
  [`true_radius_in_wood_and_staniforths_mass_coordinate`]. The climt adapter must report p as pressure, never π, and convert layer mass to local area with (a/r)².

### 3.3 Why A and B

- (2) and (3) contain neither w nor ∂z/∂t [`equations_for_the_carried_momentum`]. The quasi-hydrostatic model therefore needs no diagnostic
  equation for w, which White et al. call "much more complicated".
- *What r does.* Air that rises keeps A, and r changes its wind: u = A/(r cos φ) − Ω r cos φ falls by 2Ω cos φ + u/r per unit of height, −1.5 m/s for
  10 km at the equator from rest. If u were carried and held while its level moved, A would change by (u + 2Ω r cos φ) cos φ per unit of height, and an extra term, differenced to match, would
  have to undo that. With A carried there is no such term. A changes only by the pressure on sloping surfaces and by exchange with other air.
- Γ = −∂K/∂r at fixed A and B [`centrifugal_term_is_the_derivative_of_kinetic_energy`]. So hydrostatic balance, deep or shallow, is
  ∂(energy)/∂z = 0. One energy function defines the pressure force, the balance and the budgets.
- This is Dubos and Tort's formulation (2014; Tort et al. 2015), used in DYNAMICO (Dubos et al. 2015). In quasi-hydrostatic balance (2) and (3) are
  Tort et al.'s (14) and (15) [`carried_momentum_in_tort_et_als_curl_form`].

## 4. Thermodynamics

Dry air and vapour are ideal gases with constant heat capacities. The condensate has the heat capacity c_c and no volume, and is part of the mass:

    R = (1 − q − r_c) R_d + q R_v        c_p = (1 − q − r_c) c_pd + q c_pv + r_c c_c        c_v = c_p − R

    h_d = c_pd T        h_v = c_pv T        h_c = h_v − L(T)        L(T) = L₀ + (c_pv − c_c)(T − T₀)

L then varies with temperature as the heat capacities require. A second condensate (ice) adds one term to each sum. The energy variable is

    σ = c_p ln(T/T₀) − R ln(p/p₀) = (1 − q − r_c) σ_d + q σ_v + r_c σ_c        σ_i = c_i ln(T/T₀) − R_i ln(p/p₀),  R_c = 0

**Chosen: mσ, over total energy and θ.**
- σ is conserved by a parcel whose composition doesn't change, even though c_p and R differ between parcels. θ with one κ is not.
- It is the entropy without the mixing terms and the constants. Those depend on q and r_c alone, so dropping them leaves de = T dσ − p dα at fixed
  composition [`sigma_is_the_conjugate_of_temperature`, `condensate_keeps_the_equation_of_state_and_the_conjugate`] and keeps ln q out of dry air.
- The equation of state needs no iteration [`equation_of_state_is_explicit`; with condensate, the test above]:
  ln(p/p₀) = [σ + c_p ln(R T₀/(p₀α))]/c_v.
- For q = r_c = 0 it is c_pd ln(θ/T₀) [`dry_limit_is_potential_temperature`].
- Total energy would conserve energy exactly, but T would be a small residual of large kinetic and potential terms, and the
  acoustic step would couple every variable.

What it costs: energy is not conserved by itself when transport mixes numerically; the correction in §6 restores it.
σ can have either sign, so its transport needs a monotone limiter, not a positivity one.

*Why condensate counts.* Its weight slows updrafts, its heat capacity slows their cooling, and the energy and momentum of falling rain have to belong to some cell
on the way down. It is a prognostic only where a process keeps condensate in the air. A run whose condensate never stays has r_c = 0 and does not carry it.

## 5. Sources: what a process brings, and what heats the layer

**The rule.** A process states the masses Ṁ_i it brings to a layer (dry air, vapour, condensate), the momenta Ȧ and Ḃ, and the energy Ė. It states no heating. K is ½(u² + v² + δw²). The layer
then warms by *the energy brought, less the energy that mass would have at the layer's own temperature, wind and height, less the work done on the winds:*

    m c_p DT/Dt = Ė − Σ_i Ṁ_i (h_i + K + Φ) − [λ̇ (Ȧ − Ṁ A) + φ̇ (Ḃ − Ṁ B)] + m α Dp/Dt              (9)

In the variable carried, the same rule is [`source_rule_gives_the_temperature`, `carried_momentum_does_the_work_of_the_winds`]

    T Ṡ = Ė − Σ_i Ṁ_i (h_i − Tσ_i + K + Φ) − [λ̇ (Ȧ − Ṁ A) + φ̇ (Ḃ − Ṁ B)]                          (10)

h_i − Tσ_i + K + Φ is the derivative of the layer's energy with respect to the mass of species i at fixed mσ [`energy_derivatives_are_gibbs_functions`], so (10) makes the energy of the
layer change by exactly Ė. That is an identity, for any process, and one function does it for all of them.

| Process | Ṁ | Q̇ | Ṅ | momentum | Ė | what (9) then gives |
|---|---|---|---|---|---|---|
| condensation, condensate stays | 0 | −mC | +mC | 0 | 0 | L C |
| evaporation of condensate | 0 | + | − | 0 | 0 | −L × rate |
| condensate falling with flux J, in at the top and out at the bottom | J_in − J_out | 0 | the same | J × (A, B) of the layer it leaves, in − out | J (h_c + K of the layer it leaves + Φ at the interface), in − out | the heat of its drag, g J per metre, and its own heat |
| condensation, condensate leaves at once | −mC | −mC | 0 | −mC (A, B) | −mC (h_c + K + Φ) | L C |
| evaporation from the ground, E_v | +E_v | +E_v | 0 | E_v (Ω r_s² cos²φ, 0) | E_v (h_v(T_s) + Φ_s) | E_v c_pv (T_s − T), and small terms |
| conduction, radiation | 0 | 0 | 0 | 0 | the heat | the heat |
| friction | 0 | 0 | 0 | the stress | its work at the layer's faces | the heat of friction |

- *Falling condensate.* J is what crosses an interface, not a sink. Its potential energy warms the layers it falls through, and no term has to be written for that:
  it is what (9) leaves over. What reaches the ground carries h_c, K, momentum and mass to the surface. Fall speed and evaporation rate come from climt's drop physics (design of the Rayleigh–Bénard
  hierarchy, §6; on `design/benard-hierarchy`). The fall speed's own kinetic energy is left out.
- *Three ways to treat condensate,* all with this table:
  1. it stays, and falls at a finite speed: J = ρ r_c V. An explicit fall needs V Δt below the thinnest layer: 5 m/s and 300 s is 1500 m. A model with thin layers and long steps must sub-step it or
     solve it implicitly down the column;
  2. it falls to the ground within the step: r_c = 0 and J at an interface is all that condensed above it, less what evaporated. It warms the air by its drag like the first and has no limit on the step. **New here,
     untested;** climt's convection and condensation report rain at the ground, so they assume this. J by level has to come from them;
  3. it leaves its layer with everything it has: the third draft's sink. (10) is then T Ṡ = m C (L − T σ_v) [`removal_at_once_is_the_old_sink`]. For condensation onto the ground itself, as CO₂ on Mars.
     Used for rain it takes the heat of the drag out of the air.
- *Vapour from the ground* arrives at rest at the ground's temperature. The third draft gave it the air's own temperature, wind and height. *Measured* in a vigorous case in the box, 381 mm of
  evaporation per day, that is wrong by 106 W m⁻² for the temperature and 14 W m⁻² for the height. At rest means turning with the planet, so it brings A = Ω r_s² cos²φ, not 0. The budget of angular momentum has this term and the
  one for rain, and the surface receives the opposite of both.
- *Units of C.* Per unit mass of everything. Condensation that leaves at once gives ∂q/∂t = −(1 − q)C; if the condensate stays, −C.
- *climt's physics* reports tendencies of T, q and condensate at constant pressure. The adapter turns them into Ė by (9) read backwards. A condensation scheme with this L(T)
  then has Ė = 0; one with a constant L has not. The adapter reports that difference as its own budget line and does not correct it.

*What was checked.* The table is tested with sympy for a layer at rest. In the box prototypes, on a plane, energy, mass, water and momentum close to 3×10⁻¹⁶ of their terms with the first
and third treatments, evaporation from the ground, radiation and drag (`lattice.py`, `box.py`, in `evidence/2026-12-23-benard-hierarchy/` on `design/benard-hierarchy`). On the sphere with moisture nothing has been run.

## 6. Discretisation choices

**Vertical staggering: Lorenz.** m, A, B, σ, q and p at layer centres; w, z and η̇ at interfaces.
- *For:* T and q sit together, as climt's physics expects and as the sink needs (mass, heat and vapour leave the same
  cell). σ and q are transported by the same fluxes. Both published deep mass-coordinate models I read use it (GMCORE, HOMME).
- *Against:* it has a computational mode in temperature that Charney–Phillips does not. The vertical-slice phase tests for it.

**Momentum: flux form for m A, its energy-conserving partner for B.** (The first draft had the vector-invariant form.)
- A is advected by the average of the flux and advective forms, so the sum of m A changes only by the mountain torque.
- The Coriolis and curvature force on B is the one that makes the work of that advection vanish. It is not chosen separately.
- The pressure torque on A is a difference of face values. The work it fails to do, a third-order remainder, is returned to the same cell as heat,
  with the similar remainder of vertical transport.
- The energy's own pressure force uses the face values that transport σ, q and r_c. Along a level, with overbars for face values,

      ∇Φ + α∇p = ∇(Φ + g_d) + σ̄ ∇T + q̄ ∇(g_v − g_d) + r̄_c ∇(g_c − g_d),    g_i = h_i − Tσ_i        [`pressure_force_in_the_energys_derivatives`]

  This is the force on B, and what the remainder for A is measured against. Without the last two terms vapour's transport does work that nothing pays for.
- *Three rules found while testing the slice* (added 2026-12-24 after the approval; `docs/vertical_slice.md`). None changes a budget, and no budget shows their absence.
  - The pressure at the ground is ∂H/∂z there: the lowest layer's pressure and the weight of its lower half. The sphere prototype counted the pressure twice, so its force over hills was wrong; its budgets and its runs over flat ground stand.
  - Non-hydrostatic: when layers exchange mass to stay on the coordinate, each layer's depth changes with the mass, entropy and water that the exchange brings and with the pressure, not by +W/ρ (W positive downward: the interface would move up while W crosses it downward).
    Relabelling moves no air, so the pressure in the middle of a layer changes by −(g₀ − (∂H/∂z)/m_i) per unit mass that crosses downward, with (∂H/∂z)/m_i the mean over the layer's two interfaces, m_i their mass. At rest ∂H/∂z = 0, and the depth changes as that of a
    balanced column does. *Measured:* with +W/ρ sound grows by 2–21 e-foldings per hour in air at rest, for cells of 2 km and less; with the rule no mode grew in eight configurations with the lid at 200 hPa. That holds for the equations in space, and with the explicit step, which only damps; another time stepping needs its own test. It is not a proof for all layers: with extremely uneven ones a wave still
    grows (`docs/vertical_slice.md` §3). *(Reworded 2026-12-25, with the maintainer's approval; it said "as the depth of a balanced column does" without the condition, −W/ρ, and "no mode grows".)*
  - Vertical face values next to the lid and the ground use values extrapolated linearly beyond them.
- So **q and r_c move with σ:** in every stage, with the same fluxes and the same face values as the force. Once per step with swept fluxes, as the design has it for tracers, is right only for tracers that do not
  enter R and c_p.
- Third-order faces make q slightly negative in very dry air. The budgets do not mind. A process must not divide by q or by relative humidity: a box run went to infinity that way.
- *For:* angular momentum is exact with any face value of A, limited or upwind, and at any time step. Energy is exact in space. Both hold for all four
  models (*measured*: below 10⁻¹⁶ of the summed terms, on random states over terrain).
- *Against:* it does not control potential enstrophy, as the vector-invariant form can. `cgrid` needs these operators; the
  existing Sadourny ones stay for the shallow-water model. Long 3-D runs and rest over mountains are untested.
- *Next to the poles* the plain averages are wrong for flow that crosses a pole, by an error that grows as 1/Δφ. Three changes repair it and leave both budgets exact:
  the face value R₁R₂(ū/R̄ + Ω) for A; a zonal flux of A in the polar row that does no work; and one sum around the pole for v². The energy keeps the plain mean of v²,
  which gives the polar cell half of what it should have and so leaves a spurious force ¼v₁² at the first edge from the pole, v₁ being v there. That force is taken out, and
  v₁ Σ P·¼v₁² / Σ P v₁ takes its place, with P the mass flux toward the pole and the sums over longitude. It does the same work around the pole, so energy stays exact, and it
  vanishes for uniform flow over the pole.
  *Measured* in the 3-D prototype for smooth flow across the poles: the ∂v/∂t error falls with resolution. The ∂u/∂t error in the polar row is bounded but does not
  shrink, at about half that of `cgrid`'s vector-invariant operators.
  - *Not v² weighted by edge length,* the second draft's choice. Its budgets are as exact and its errors in the winds as small, but wind at speed W over the pole heats the polar row falsely by
    up to 2W³/(3√3 a Δφ). *Measured* at 30 m/s: 0.68, 1.41 and 2.85 K/day at 16, 32 and 64 rows, against 0.0000 with the sum.
- *Polar filter* (the maintainer's choice, 2026-12-24): a symmetric linear map S of each row that keeps the row's sum, applied in two places. It acts on the velocity before that carries anything, so
  the mass flux is M S(u), with M the mass at the edge, and every tracer moves with that flux. And it acts on the whole tendency, mass × acceleration, of m A and m B. Then there is no torque, the work
  of the forces matches without returning heat, and both budgets are exact in space (*measured* in all 16 cases).
  - *What it costs.* A smooth wind W over the pole passes S untouched, so the step is limited by W crossing the polar cells, √3 a Δφ Δλ/(2W). That falls as the square of the spacing.
    *Measured* in 3-D with 60 m/s over the pole: 344 s at 48 rows, 95 s at 96. The formula gives 28 s at 1°.
  - *When to look again.* If that step costs too much (fine grids, hot Jupiters), or if hot-Jupiter runs fail: in shallow water with upwind faces 3 of 5 finished, against 5 of 5 with the mass flux filtered.
    Two candidates, neither ready. The mass flux filtered, with entropy carried by S(M u S(σ)) and the withheld work returned to the whole row as heat: 688 and 336 s, but it needs damping, and the
    same treatment for q, w and z is untested. Or Tort et al.'s (2015, eqs. 57–60): filter the *divergence* of the fluxes of mass and of the heat variable, and the energy's derivatives in the
    forces. Energy is exact without returned heat, and heat is filtered like mass. Its step, and whether it works with the flux form of the torque, are untested here.
  - *Not the mass flux alone,* which this draft first took. *Measured:* entropy then sets the same limit, 334 and 85 s, and the heat returned beside each edge makes disturbances grow by 1.7
    e-foldings per day at 48 rows. Evidence: `docs/sphere_gate.md`, section 3, and `evidence/2026-12-23-polar-checks/`.
- *Face values: third-order upwind-biased by default,* for σ, q, A and B. For A the upwind part acts along rows on the angular velocity
  and between rows on the wind, through u₄ − u₁ − (1 + 2 cos Δφ)(u₃ − u₂) times the mean R of the two rows, so rigid rotation about any axis is untouched. *Changed 2026-12-25, approved by the
  maintainer:* between rows it acted on the angular velocity too, which has no limit at a pole that air crosses. The false push there was (8/63) W²/(aΔφ) and doubled with each halving of the spacing
  (`docs/sphere_gate.md`, section 4). The 3-D prototype still has the old term. The kinetic energy the upwind part removes is returned as heat. *Measured* in shallow water: centred faces fill with grid-scale noise, upwind-biased ones do not, with angular momentum exact. On HD 209458b, with the flux
  filtered, 5 of 5 runs finish against 1 of 5 with centred faces.
- **Gate.** Passed in shallow water on the sphere, and for the space budgets in 3-D (`docs/sphere_gate.md`). Still open before 3-D model code depends on it: upwind-biased faces
  for B, and third-order ones for A, in the 3-D prototype; and long 3-D runs, with both budgets at round-off in space.
- *Fallback:* the vector-invariant form in A and B keeps everything else in this document and conserves energy. Its spurious torque is
  second order in smooth flow: *measured* 8×10⁻⁵ N m⁻² on Earth and 1×10⁻³ N m⁻² on Titan at 64 × 32 × 30.

**Prognostic height.** The non-hydrostatic models carry z, where the design had the geopotential. V, Φ, g and r are all closed
functions of z, and the energy argument needs V. climt gets Φ(z) as a diagnostic.

**Metrics.** Each cell uses one radius, from the mean height of its two interfaces, for the winds on its edges. The unit-sphere metrics of
`cgrid` serve every level, and r enters as a three-dimensional factor when λ̇ and φ̇ are computed. Nothing else is rebuilt during a run.

**Acoustic step.** Linearised about the stage's state (WRF's choice), and carrying departures from it:

    p″ = (p/c_v) { [(mσ)″ − σ m″]/m + c_p m″/m − c_p (∂V/∂η)″/(∂V/∂η) }        [`linearised_pressure`]

Horizontal: forward–backward on m A, m B and the mass fluxes. Vertical: implicit in w and z, one tridiagonal solve per
column, off-centred. Γ, curvature, advection and the sources are slow, and r is held during the sub-steps. The torque in the sub-steps
must have the flux form too. There is no reference atmosphere, so there is none to choose per planet.

**Hydrostatic heights.** With δ = 0, (4) and (8) together fix z at given A, B, m and mσ.
- *Shallow:* explicit. p by summing g₀m downward, then z by summing α m upward.
- *Deep:* Newton's method on ∂(energy)/∂z = 0, a symmetric tridiagonal system per column. The solution is a minimum of the energy (*measured* for resting
  columns up to 10 scale heights deep). In the first draft's column prototype, without Γ, the error reached round-off in 4 iterations on Earth,
  5 on Titan and 6 on HD 209458b. Tort et al. also needed at most 5 on Titan. In the time-stepping prototype 2 per stage, from the previous heights, are enough. The count is a
  fixed number in the configuration, so a restart is bit for bit.

## 7. What is conserved, and the bounds

| | Continuous equations | Discrete model | Bound |
|---|---|---|---|
| mass, water, tracer mass | exact | exact per cell, sources counted | round-off: 10⁻¹² relative over a run |
| uniform tracer | stays uniform | exact | round-off |
| axial angular momentum | exact but for the mountain torque | exact in space and time | round-off: 10⁻¹² of the winds' part over a run, after the mountain torque and the sources |
| energy, space | exact | exact, sources included: each process adds its Ė | 10⁻¹² of the summed terms |
| energy, time stepping | exact | order of the scheme | drift ≤ 0.01 W m⁻² on Earth without filter or damping; *measured* 10⁻⁴ over one day at 120 s, 24 × 12 × 8. With the filter, over 5 days on 32 × 16 × 6 cells: 4.6×10⁻³ at 450 s, but 3.7×10⁻² at 900 s |
| ∫ mσ without heating | exact | changes by the returned heat | rms returned heat ≤ 1 % of the adiabatic term; *measured* 0.2 % at 64 × 32 × 30 |
| potential vorticity | exact for uniform composition | not targeted | none |

These bounds are my calls, not published ones.

**Rules that keep them.** The polar filter, damping and any sponge act on tendencies of m A, never on the stored velocity. The filter also acts on the velocity that carries mass (§6), and those
fluxes carry everything. The filter and damping keep the zonal mean, and any energy they take from the winds is returned as heat.
A sponge that drags the wind towards zero is an external torque and is reported as one.

**Negative controls.** Replacing the flux-form torque by the energy's own force must show a spurious torque, and leaving out the returned heat
must show an energy drift (both do in the prototype). Leaving q and r_c out of the pressure force, or giving vapour from the ground the air's temperature, must open the energy budget. The shallow model with cos φ Coriolis terms stays as the design has it.

## 8. Comparators

| Model | Compare with |
|---|---|
| shallow non-hydrostatic, plane | Skamarock & Klemp (1994) linear gravity wave; Straka et al. (1993) |
| hydrostatic, sphere | Jablonowski & Williamson (2006); Held–Suarez against CAM-FV and climt's GFS core |
| shallow non-hydrostatic, sphere | DCMIP 2012 test 3-1; the hydrostatic model at large scales |
| quasi-hydrostatic | the deep non-hydrostatic model at large scales; Ullrich et al. (2014) deep steady state |
| deep non-hydrostatic | Ullrich et al. (2014) at a/20; HOMME (Hughes et al. 2026) and GMCORE (Cui et al. 2026), both in this coordinate |

## 9. Alternatives rejected

- **A fixed radius per level, for motion only** (the first draft). It conserves the same quantities in the continuous equations, but it drops (z − Z)Γ
  from the Lagrangian, Z being the level's fixed height. That is of first order in the deep-atmosphere terms. It exaggerates the effect of the cos φ Coriolis force on hydrostatic waves
  by 1/(1 − 2κ), 2.3 for a diatomic gas. In slow flow it misses a share of the vertical motion that grows as the square of
  the scale over √(gH)/f: 26 % at 0.4 of that length, 59 % at 0.8. It also needs a column integral that the true radius does not.
  [`profile_differs_from_the_true_radius_only_in_the_centrifugal_term`, `hybrid_closure`, `angular_momentum_needs_etadot_not_w`]
- **The fixed radius in the cell volumes too.** Either pressure exerts a spurious torque [`profile_volumes_have_a_spurious_torque`] or an
  isothermal atmosphere at rest accelerates downward at 2R_gT/r [`atmosphere_at_rest`].
- **u and v as the variables, with the true radius**, as GMCORE and HOMME do. Then −(2Ω cos φ + u/r)w is in the u equation, the quasi-hydrostatic model
  has to diagnose w, and angular momentum depends on how that term is differenced in time. Hughes et al. say HOMME does not conserve
  discrete angular momentum.

## 10. Sources, and what I could not read

Read: White et al. (2005); Dubos et al. (2015, GMDD 8, 1749); Hughes et al. (2026, egusphere-2026-4425), §2; Cui et al. (2026, GMD 19, 10533), §2;
Staniforth & Wood's ECMWF review, §2.2–2.3; parts of Taylor et al. (2020) and of Pierrehumbert & Ding (2016). Since 2026-12-24 also the two this
section used to list as missing:
- **Wood & Staniforth (2003), QJ 129, 1289.** Their coordinate, ∂Π/∂r = −ρG(r/a)² (3.2), is this one, and their equations are the deep models of §3 (tested, §3.2).
- **Tort, Dubos & Melvin (2015), QJ 141, 3056.** The closest work to §6: the same A and B, mass coordinate, staggering and energy, with a symmetric zonal filter. What differs is the momentum form.
  Theirs is the curl form with Sadourny's energy-conserving Coriolis term. Energy is exact in space. Angular momentum is shown to be exact for axisymmetric flow with uniform surface mass only
  (their appendix B1). They absorb the remainder of vertical transport by adjusting the Bernoulli function (68, 69) where §6 returns it as heat. Leaving it out cost them about 0.1 mW m⁻².

- **Simmons & Burridge (1981), MWR 109, 758,** §3. Hydrostatic, shallow, dry, with temperature as the variable; the scheme is for the vertical. They find the pressure-gradient term by
  requiring that the column's pressure torque be the surface's only (3.7, 3.8), and then the energy-conversion term κTω/p by requiring that total energy be conserved (3.11–3.13).
  On a grid, (3.14) gives the zonal pressure gradient that keeps the first property. **So the principle of §6, a force that conserves angular momentum and a thermodynamic equation
  that takes up whatever work it does, is theirs.** Vertical advection is the centred form of our step 1 (3.4). They leave horizontal advection open.
- **Dubos & Tort (2014), MWR 142, 3860,** §§5 and 7 and the appendices. Continuous equations only. Hydrostatic balance as the energy being stationary in height (50) and the lid's work added to the
  energy (appendix A) are theirs. For numerics they suggest discretising the bracket and the energy (§7d), which gives energy. They give no scheme, and do not discuss angular momentum on a grid.

Not read: Thuburn (2017), on which §4 does not rely.

**What may be claimed.** Not the principle. What §6 adds to Simmons & Burridge, and what I have not seen in the papers above: the deep and the non-hydrostatic equations; horizontal as well as vertical
transport, with angular momentum exact for any flow and any face values, limited ones included; entropy as the variable, so that the energy correction is a visible heating and not part of κTω/p; and water that
changes the mass. This is a statement about the papers listed here, not a search of the literature. One is needed before it is written in a paper.

## 11. Changes to the design

1. r = a + z everywhere, in place of the fixed profile (design §5, decision of 2026-12-23, and risk 6).
2. A = r cos φ (u + Ω r cos φ) and B = r v are carried, in flux form, in place of the vector-invariant form for u and v. `cgrid` gains the operators.
3. z is the prognostic, not the geopotential.
4. Risk 1 is smaller than stated: GMCORE is a deep non-hydrostatic model on a latitude–longitude C grid in this
   coordinate, with Runge–Kutta stages and an implicit vertical solve. I found no acoustic sub-stepping in it.
5. Risk 6 goes: a radius that evolves costs a factor on the winds, not new metrics.
6. The polar filter takes mass × acceleration, not the acceleration or the pressure gradient alone, and acts on the velocity before that carries mass (design §8; see §6).
7. The condensible is transported in every stage with σ, not once per step with the other tracers (design §8; see §6).
8. The mass sink becomes the source rule of §5, and `dycore/sink.py` becomes `sources.py`. A process reports masses, momenta and energy, not a sink and a heating.
   The planet's constants gain c_c and L₀.

Changes 7 and 8 are derived in `docs/dycore_equations.md`, sections 8 to 10. The design's §8 has them.

## 12. Left to the next phases

The open items of §6's gate; the area-weighted depth at corners for vector-invariant shallow water (`docs/sphere_gate.md`, section 5); the torque inside the
acoustic sub-steps, off-centring, divergence damping and sub-step count (vertical slice); rest over mountains (vertical slice).
