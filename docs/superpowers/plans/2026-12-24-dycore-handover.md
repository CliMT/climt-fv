# Dycore: handover

> **Overtaken on 2026-12-24.** The maintainer approved the equation set with the five changes below, and this work builds `climt_fv/dycore`. It continues on branch `feature/dycore-box` in the same worktree, with the plan `2026-12-24-dycore-box.md`.

Written 2026-12-24, to restart from a cleared context. Read this first, then the two specs named below.

## Where

| | |
|---|---|
| Work here | `/Users/joymonteiro/github/climt-fv-dycore-next`, branch `design/sphere-gate`. 15 commits ahead of `origin/main` before this page; nothing of it is pushed |
| Design, all phases | `../specs/2026-12-23-compressible-dycore-design.md` |
| Equations | `../specs/2026-12-23-dycore-equation-set.md`; derivations in `docs/dycore_equations.md`, sphere tests in `docs/sphere_gate.md` |
| Prototypes | `../specs/evidence/2026-12-23-*`; all are kept, and plans start from them |
| Python | `/Users/joymonteiro/miniconda3/envs/climt-dev/bin/python` with `PYTHONPATH` set to the worktree |
| Papers | Wood & Staniforth (2003) and Tort et al. (2015): `qj.02.153.pdf`, `qj.2590.pdf` in `climt-fv-sphere-gate`. Publishers' copies: never commit |
| Not this work's | `climt-fv-validation` has uncommitted changes by another session. The Rayleigh–Bénard hierarchy, branch `design/benard-hierarchy` in `climt-fv-sphere-gate`, went to another session on 2026-12-24 |

## State

- **Groundwork:** built and merged to `main` (pull request 1).
- **Equation set:** third draft. The maintainer said it "looks fine" overall (relayed by another session) and chose the velocity polar filter. **Formal approval has not been given, and the spec
  says no model code before it.**
- **Next phase:** vertical slice and Cartesian box (design §10). It has no plan yet.

## First steps

1. **Settle who builds `climt_fv/dycore`.** The Rayleigh–Bénard box (rungs 3 to 5) is the first part of the slice-and-box phase and needs the same `thermo`, `vertical`, `energy`,
   `motion` and `sources`. Recommended: this work builds `climt_fv/dycore`; the other session builds the Boussinesq model now and later runs its box cases on the
   dycore's public API. Ask the maintainer.
2. **Put the five changes below into the equation set and ask for approval.** They were shown to the maintainer on 2026-12-24 and not objected to, but not
   explicitly accepted either. They are not in the spec yet.
3. **Write the plan** for the slice and box, starting from `lattice.py` and `box.py` on `design/benard-hierarchy`
   (`docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/`).

## The five proposed changes to the equation set

1. **Condensate is part of the mass** (§4). With q vapour and r condensate, R = (1 − q − r)R_d + qR_v and c_p = (1 − q − r)c_pd + qc_pv + rc_c. The equation of state keeps its form.
2. **Rain falls through the air** (§5, which now removes it at once and leaves out its drag). Flux J = ρrV through an interface at height z: mass and condensate J, energy
   J(h_c + K of the layer it leaves + gz), momentum J times that layer's wind. The heat of its drag needs no term: the energy rule leaves it over. Removal at once stays as an option.
   Fall speed and evaporation come from climt's drop physics (design of the hierarchy, §6).
3. **Vapour from the ground arrives at rest at the ground's temperature** (§5). The spec gives it the air's own properties; *measured,* that is wrong by 106 W m⁻² in a vigorous case.
4. **Every process states the mass, water, momentum and energy it brings,** not a heating (§5). One function of the energy's derivatives turns that into dS/dt.
5. **The face values of vapour and condensate enter the pressure force** (§6), because they change R and c_p.

Changes 1, 2, 4 and 5 also set how climt's moist physics connects.

## What the box prototypes showed, for the dycore

- Energy, mass, water and momentum close to 3×10⁻¹⁶ of their terms, on squares and hexagons, hydrostatic or not, centred or upwind. The entropy budget closes process by process.
- Third-order faces make q slightly negative in very dry air. Microphysics must not divide by q or by relative humidity; one run went to infinity that way.
- Explicit sound limits the non-hydrostatic step to about 1 s for 400 m layers. This is what the acoustic sub-steps are for.
- With nearly pure vapour (q up to 0.6) and a violent start, the non-hydrostatic energy error is 740 W m⁻² of 3950 at a step of ½ s. Probably damped sound waves; untested. Try the acoustic
  sub-steps on it first.

## Open before three-dimensional code on the sphere

- Upwind-biased faces for B and third-order ones for A in the 3-D prototype, and long 3-D runs (equation set §6, gate).
- A short test of Tort et al.'s filter (their eqs. 57–60), if the velocity filter's step proves too short.
- Rest over mountains, off-centring, divergence damping and the number of sub-steps: slice phase.
- Before claiming the momentum scheme is new: read Dubos & Tort (2014) and Simmons & Burridge (1981).
- The validation suite's merge and the split-step drift, before the first GCM rung.

## Rules

Commit locally only; no push or pull request without the maintainer's word; never to `main`. Document every prototype with its code.
