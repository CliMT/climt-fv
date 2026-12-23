# Rayleigh–Bénard hierarchy: handover

For the session that takes this work forward. Written 2026-12-24. Everything is committed locally; nothing is pushed.

## Where

- Branch `design/benard-hierarchy`, stacked on `design/sphere-gate`, which holds the dycore's equation set. Start a new branch from it. The equation-set
  spec is edited on `design/sphere-gate` only.
- Design: `../specs/2026-12-23-rayleigh-benard-hierarchy-design.md`. Read §2 (choices), §6 (box), §6.1–6.3 (entropy, hexagons, viscosity), §7 (checks).

## What is decided, and what is not

- **Not confirmed by the maintainer:** the nine choices of §2 in their revised form, and the start of either plan. Ask before writing model code.
- The equation set's text was called fine overall. Formal approval has not been given, and that comment did not cover the changes in the design's §10.
- No push and no pull request without the maintainer's word.
- The maintainer wants every prototype kept. Cleaning up, testing and improving them is the plan's job.

## What to do

1. **Boussinesq rungs:** `2026-12-23-benard-boussinesq.md`, 6 tasks. Ready to execute once confirmed. It does not depend on the equation set.
2. **Box rungs:** `2026-12-23-benard-box.md` is out of date and says so. Rewrite it for the design's choices 2, 4, 7, 8 and 9, starting from `lattice.py`. Most
   of its interfaces for thermodynamics, energy, motion and sources survive; the wind gains a direction axis, and the mixture gains condensate.

## The prototypes

All in `../specs/evidence/2026-12-23-benard-hierarchy/`; each file's docstring gives its commands. They need JAX.

| File | What it is | What it lacks |
|---|---|---|
| `boussinesq.py`, `boussinesq_runs.py` | rungs 1 and 2 | NumPy path, other schemes |
| `onset.py`, `steady.py` | reference values, independent of the models | – |
| `box.py`, `box_runs.py` | rungs 3 to 5 on squares: plates, slab, dilute switch, viscosity, rain that leaves at once | hexagons, falling rain, entropy |
| `lattice.py`, `lattice_runs.py` | non-dilute and dry box on squares, hexagons or a slab in x–z: falling and evaporating rain, radiation, no viscosity needed, entropy by process | plates, slab ground, dilute switch: take them from `box.py` |
| `drops.py` | fall speed and evaporation of rain from climt's drop physics, fitted for the box (`Setup(drops=True)`); needs a climt checkout | ice, other planets |
| `entrainment.py` | how much the box's updraft cores entrain, by humidity and grid spacing: whether it can supply data for climt's Emanuel scheme (design §8.1) | cloud water, three dimensions |
| `loss_sign.py` | sign of the energy lost to each reconstruction | – |

## Not tested yet

- Pauluis & Held's cases to equilibrium. Two runs of `lattice_runs.py equilibrium` (moist, 60 days; dry, 40 days; hydrostatic, 128 columns 2 km apart, 40 layers) were
  started on 2026-12-24 and take about two hours. They write to `/private/tmp/claude-501/s/734257811533/scratchpad/runs/moist.txt` and `dry.txt` there, a line per 5 days, which a reboot can
  clear; `lattice_runs.py equilibrium 60 20 1 1 128 40 4 upwind out.npz` repeats the moist one, `40 20 0 1 ...` the dry one. The dry run at day 20: sensible 106.2, radiation −112.8, production
  11.67 W m⁻² (× 281.3 K), not yet in balance. The entrainment runs at 1 km write to `ent/dry.txt` and `ent/moist.txt` beside them (§8.1). Their results belong in the design's §6.1. A run is at equilibrium when sensible + latent
  heat balance radiation.
- The non-hydrostatic box without viscosity, beyond 80 minutes of simulated time. Explicit sound limits its step to about 1 s for layers of 400 m.
- Third-order faces make q and r slightly negative where the air is very dry. The budgets do not mind, but the microphysics did: saturation computed as q/H
  sent a run to infinity after 28 minutes. It is now computed from T and p. A limiter is the remedy at the source, and its mixing then shows in the
  entropy budget.
- Pauluis & Held's relation (21) between the moistening term and the latent heat flux, as a check at equilibrium.
- Part II of that paper is not read.
