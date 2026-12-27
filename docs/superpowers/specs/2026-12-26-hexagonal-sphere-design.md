# The hydrostatic model on hexagons: design

**Status: second draft of 2026-12-26, not approved.** The first was reviewed by an independent agent on the same day; section 8 says what that changed. It concerns phase 9 of [`2026-12-23-compressible-dycore-design.md`](2026-12-23-compressible-dycore-design.md) (§4.2), the quasi-uniform grid. Scripts and output: [`evidence/2026-12-26-hexagonal-sphere/`](evidence/2026-12-26-hexagonal-sphere/).

**Recommendation (27 December, after the two tests of stage 0): don't build it now.** Hexagons allow about 1.6 times today's step at 2.8° and twice at 1.4°. The repaired latitude–longitude core gives the longer step too (2 steps per 600 s at 2.8° and 4 at 1.4°, as many as hexagons), passed every mark, and keeps angular momentum exact. On hexagons, noise in a whole column grows at 0.4 to 0.5 per day at 10 242 cells with the usual filter. Results: [`evidence/2026-12-27-which-grid/`](evidence/2026-12-27-which-grid/README.md).

## 1. Why, and what for

**The picture.** On latitude–longitude the cells next to the poles are narrow, and what the wind carries crosses them quickly. That limits the time step, and the limit falls as the *square* of the spacing. On hexagons no cell is narrow, and the limit falls as the spacing.

| Longest explicit RK3 step (`limits.py`, estimates) | Cells | Spacing | Waves alone | With wind |
|---|---|---|---|---|
| Latitude–longitude, 64 rows | 8 192 | 313 km, 7.7 km at the poles | 460 s | 247 s with 25 m/s over a pole |
| Hexagons, level 5 | 10 242 | 199 to 255 km | 435 s | 390 s with 70 m/s anywhere |
| Latitude–longitude, 128 rows | 32 768 | 156 km, 1.9 km at the poles | 230 s | 84 s with 25 m/s over a pole |
| Hexagons, level 6 | 40 962 | about 120 km | 218 s | 195 s (half of level 5, not computed) |

- **At 2.8° the gain is small.** With climt's physics every 600 s and the safety factor of 0.8 hexagons take 2 steps between physics calls and latitude–longitude 4, but hexagons have 25 % more columns. With the repair of section 2 latitude–longitude takes 2 as well. Its estimate with today's filter is also cautious: 64 rows once stayed stable at 306 s where it said 236 s.
- **At 1.4° the step is about twice as long,** and the factor doubles with each halving.
- **The first AMIP year did not fail because of the grid alone.** Narrow cells made it possible, but the cause was that physics was added after the dynamics instead of before (climt-research, `fv-amip/FINDINGS.md`).

**Goals,** if it is built: the model of `climt_fv.dycore.sphere` on an icosahedral mesh, NumPy and JAX, with mass and water exact, energy exact in space, and no torque from the pressure force but the ground's; scores no worse than latitude–longitude at equal numbers of cells; then climt's AMIP physics for a year.
**Not in this design:** sub-steps for the fast waves, w, the deep atmosphere, local refinement, the Codron ocean on hexagons, any replacement of the latitude–longitude core.
**It would have failed if** a steady flow shows the twelve pentagons, or if it runs only with a filter so strong that the storms weaken.
**What it does not give:** exact angular momentum (section 4.5). Superrotation and other slow budgets stay on latitude–longitude.

## 2. Ways to longer steps

| | For | Against |
|---|---|---|
| **0. Repair latitude–longitude** ([`sphere_gate.md`](../../sphere_gate.md), section 3): filter the mass flux, carry entropy with the filtered flux of filtered σ, return the withheld work as heat along the row | tested in a prototype: 688 and 336 s at 48 and 96 rows with 60 m/s over the pole, against 344 and 95 s; the step falls as the spacing; angular momentum and energy exact; climt's analyses work unchanged. With third-order faces and vapour: 710 and 344 s (stage 0) | the least robust form without damping; the water limiter has to work by row near the poles; narrow cells stay |
| 0b. The filter of Tort, Dubos and Melvin (2015) | energy exact without returned heat; that page calls it the first thing to try | not tested here; its pressure force would have to be replaced |
| **1. Hexagons with the wind across each edge** | no narrow cells, no filter at the poles; lines between centres cross edges at right angles, so the pressure force needs two cells; energy-exact operators exist and are tested ([`horizontal_grids.md`](../../horizontal_grids.md)) | the instability of section 3; angular momentum only approximate; larger errors near pentagons; three winds per cell, not two |
| 2. Hexagons with the whole wind in the cells | the global angular momentum could be exact (my conjecture; the pressure torque was checked) | two cells sit on the poles, where the wind cannot be recovered from angular momentum; the pressure force does not see a checkerboard; energy not worked out |
| 3. Triangles with the wind across each edge | | from memory: a checkerboard in the divergence that has to be filtered |
| 4. HEALPix as 12 panels, or a cubed sphere | regular arrays; HEALPix has rows of equal latitude | lines do not cross edges at right angles, so wind carried between layers needs a linear solve to conserve energy |

Among quasi-uniform grids hexagons are the best supported: Weller, Thuburn and Cotter (2012) compared five of them with this kind of scheme (abstract; the ranking is the reviewer's reading). The real choice is between 0 and 1.

## 3. The main risk of hexagons: a known instability

**A test without a reference solution.** Air in rigid rotation is at rest for an observer who turns with it, so nothing can grow on it. `growth.py` puts small noise on it, in one vertical mode with waves of speed c, and measures the growth of the disturbance's energy. The rates are linearised about rigid rotation held exactly steady. Peixoto, Thuburn and Bell (2018) proposed shallow-water tests at small depths for the same purpose.

**Which form.** In this model a layer keeps a fixed share of its column's mass. A slow mode moves mass between layers without changing the column, so it leaves the layers' masses alone, and the vorticity flux is (ζ + f) times the wind. The table is for that form. Growth per day; the exact answer is 0:

| Wind, c = 2 m/s | Cells | No filter | Filter of 6 h on the shortest wave | 3 h |
|---|---|---|---|---|
| 20 m/s | 2 562 | 0.1 | −0.1 | −0.1 |
| 40 | 2 562 | 0.3 | 0.0 | −0.1 |
| 70 | 2 562 | 0.7 | 0.1 | −0.1 |
| 20 | 10 242 | 0.4 | 0.1 | 0.0 |
| **40** | **10 242** | **0.7** | **0.3** | **0.15** |

(The 3 h column is with 3/8 of the kinetic energy from the corners, which hardly matters where a filter acts.)

- **It gets worse with resolution.** Halving the spacing about doubles the growth. The filter must act faster on a finer grid, as DYNAMICO's does (6 h at 280 km, 3 h at 140 km).
- **Why** (abstract of Bell, Peixoto and Thuburn 2017): in this form of the momentum equation the vorticity flux and the gradient of kinetic energy should cancel for a uniform wind, and in the sum they do not. They find it for layers at fixed heights and not for layers that move with the air, and stronger on the Lorenz staggering, which this model uses.
- **The usual remedy does not help here.** MPAS takes 3/8 of a cell's kinetic energy from its corners (its code; its technical note, equation 4.20, has the weights the other way round). In the table's form that changes growth by less than ±50 %, in either direction, and 5/8 doubles it. So the design keeps the plain kinetic energy.
- **How much matters is open.** At the target size, with DYNAMICO's 6 h filter, noise doubles in 2 days at 40 m/s in the slowest modes. DYNAMICO has the plain kinetic energy, the same 10 242 cells and that filter, and ran Held and Suarez's climate for 1200 days. So this growth need not spoil a run, but it says nothing about small signals.
- **climt's 28 levels have slower modes still:** about half are below 5 m/s and the slowest near 0.1 m/s (the reviewer's calculation). The whole column at 40 m/s grows faster than the table: 0.4 per day at 2 562 cells and 1.0 at 10 242 without a filter, 0.05 and 0.4 to 0.5 with the 6 h filter (stage 0).

## 4. Scheme

Symbols: m is the mass of a layer per unit area, F the mass flux through an edge, σ the entropy variable, U the wind across an edge times the distance d between the two centres.

1. **Mesh.** The Voronoi cells of a subdivided icosahedron, centres moved to the centroids: 10·4ⁿ + 2 cells. m, σ and water in the cells, U on the edges, vorticity on the corners. Tables of neighbours with 6 places per cell; a pentagon's sixth has weight 0. Kernels only gather, never scatter.
2. **Column.** Pressure, temperature, height and the thermodynamics are the sphere core's own functions. The exchange of mass between layers is too, once its divergence is taken out of it.
3. **Winds.** U changes by the vorticity flux, the gradient of kinetic energy, the pressure force and the exchange between layers. The operator that turns fluxes is antisymmetric, so potential vorticity may be taken upstream at no cost in energy. That is on by default: three winds per cell allow false modes of vorticity, and Weller, Thuburn and Cotter (2012) control them this way.
4. **Pressure force and energy.** The force is the core's: a difference of cell values and the push of the layers' slopes, divided by the mean mass of the two cells. What the fluxes climb and it does not pay for goes back as heat. *Checked* (`closure.py`, 6 dry layers without filter, random states, ground up to 2000 m): energy to 3×10⁻¹¹ of the work of the pressure force, 2×10⁻² without the returned heat; the only torque is the ground's, to 10⁻¹⁷. *Not checked:* water, and the filter's heat.
5. **Angular momentum.** Rotation and advection leave a spurious torque: 8×10⁻⁵ of the winds' angular momentum per day for smooth flow on Earth at 10⁴ cells ([`horizontal_grids.md`](../../horizontal_grids.md), section 3). The run reports it. The correction of section 4 there is an option, off by default, because it makes the global sum right and can hide a local error.
6. **Entropy and water.** Third-order faces from the second derivatives of a fitted parabola in the two cells (Skamarock and Gassmann 2011; equation 4.7 of the MPAS note). Defaults as in the sphere core.
7. **Filter.** Biharmonic, on divergence and vorticity, damping the shortest wave in 6 h at level 5 or faster if stage 0 asks for it. The energy it takes goes back as heat.
8. **Time.** RK3, explicit, as now. DYNAMICO takes 600 s at 10 242 cells with four stages, so a four-stage scheme is worth a look.

**Closest prior work.** *ICON-IAP* (Gassmann 2013): hexagons, the same placement of the wind, built to conserve energy, designed to avoid the instability of section 3, and with the heat of its diffusion returned. *DYNAMICO* (Dubos et al. 2015): the same mesh, turning operator and mass coordinate, energy exact but for the exchange between layers. What I have not seen in either, going by a summary and an abstract, is the pressure force whose only torque is the ground's together with exact energy. DYNAMICO's grid imprint is the bar: more than 0.5 hPa in the quiet hemisphere of the baroclinic wave from day 9 at level 5 and day 11 at level 6.

## 5. Where the code goes

| File | Holds |
|---|---|
| `climt_fv/grids/icosahedral.py` (new) | the mesh and its tables, from `cgrid_meshes.py` of the evidence; radius 1 |
| `climt_fv/polygons.py` (new, models layer) | divergence, turning operator, curl, means, kinetic energy, filter |
| `climt_fv/dycore/icosphere.py` (new; the box already has a lattice called "hexagons") | configuration, state, `tendency`, `step`, `max_stable_dt`, `run`, `totals`, with the names and meanings of `dycore/sphere.py` |
| `climt_fv/dycore/column.py` (new) | what the two cores share of the column, moved out of `sphere.py`; golden fixtures unchanged |
| `climt_fv/dycore/cases/` | the initial states, evaluated on cells |

`AGENTS.md`: a row for the polygon operators, and the row of the hydrostatic column names `dycore/column.py`.

**Coupling to climt.** The reviewer ran the frozen AMIP's components for 6 steps with cells as `lat` and `lon` = 1 and a stand-in for the dynamics: they run and stay finite but for the surface-closure diagnostics. Four things need work:

- **Global means are silently wrong.** `climt/io/steps.py:208` weights by cos(latitude), but the cells have nearly equal areas: 292.2 K for a true 289.9 K. Weights must come from `cell_area`; `coupled_surface.py:462` uses that already if it is there.
- **ω.** `LagrangianPressureTendency` takes differences along rows. The core must report ω, and `gcm_jax.py:57` has a fixed list of what the dynamics return. SimCloud reads ω and silently keeps the default if nobody writes it.
- **Start and topography.** Both use the Gaussian grid's weights and a spectral filter.
- **Analyses** see remapped fields, so budgets computed from them do not close. Sea ice, sea surface temperature and land mask need conservative weights the other way.

## 6. Order of work and gates

**Stage 0, which grid.** Two tests, neither of which adds library code:

- *Hexagons:* section 3 as a whole column, rigid rotation of stratified air on 28 levels at 2 562 and 10 242 cells. **Bar:** no faster growth than DYNAMICO's choices give in the same test (plain kinetic energy, filter of 6 h at level 5), and with the filter chosen the baroclinic wave's first mode keeps its growth to 5 %.
- *Latitude–longitude:* way 0 with third-order faces and vapour. **Bar:** at 96 rows with 60 m/s over the pole a step above 300 s, both budgets at round-off, and 10 days of the baroclinic wave without failure.

**Result, 27 December** ([`evidence/2026-12-27-which-grid/`](evidence/2026-12-27-which-grid/README.md)). *Way 0 passes all three marks:* 344 s, both budgets at round-off, 10 days of the wave with vapour and dry. *Hexagons* were run with DYNAMICO's plain kinetic energy and filter of 6 h: 0.4 to 0.5 per day at 10 242 cells. Three defaults of section 4 were left out: potential vorticity taken upstream, third-order faces, and the filter's heat. These, a faster filter, and what it does to the wave were not tested, so their mark is open.

If way 0 passes, it is the cheaper way to 1.4° and hexagons wait. If it fails and hexagons pass, go on:

1. **Shallow water:** steady flow, also tilted by 45°, second order in the rms; **the largest error near pentagons reported and bounded**; a mountain and a breaking jet against `climt_fv.shallow_water`.
2. **Layers, dry:** the budgets of section 4.4 as tests with negative controls, filter included; NumPy against JAX to 10⁻¹². Baroclinic wave no further from the spectral core than 64 rows is (0.46 hPa on day 7, 1.94 on day 9); imprint below DYNAMICO's.
3. **Climate, dry:** Held and Suarez at 10 242 cells, wind within 3 m/s rms of the spectral core. Jets within one row beyond the sampling error of the mean, which has to be estimated first. The same for wavenumber 5.
4. **Water:** budgets and the moist tests of the sphere core.
5. **AMIP:** one year beside the latitude–longitude year.

## 7. What stays open

1. **Which use comes first?** Earth's climate at 1.4° and finer speaks for hexagons or way 0. Angular momentum speaks for way 0 alone.
2. **Cost per step.** 30 720 winds against 16 384 per level, and tables in place of shifts. Not measured.
3. **Errors at the pentagons grow.** For steady rotation the largest false acceleration is 3.8, 5.0 and 9.6 m/s per day at 642, 2 562 and 10 242 cells, always within a cell or so of a pentagon (the reviewer's calculation). The rms error after 5 days still falls at second order, from 1.32 to 0.36 m of depth.
4. **Growth in the slowest modes** with storms, mixing and a boundary layer is not known.

## 8. What the review changed

- **The stability test was wrong.** The first draft ran a nonlinear layer 0.4 m deep. The scheme's own small imbalance emptied it, so its "blow-ups" were not the instability. It also used the form in which the mode is the mass of a layer, which is not this model's. Both are replaced, and the reviewer's rates were reproduced with separate code and a second noise seed.
- **The modified kinetic energy is gone.** It helped in the wrong form only.
- **The step's advantage at 2.8° is small,** and way 0 is in. (Corrected on 27 December: `limits.py` counted the wind on hexagons twice, which gave 354 s for 390 s and no advantage at all. Found by the code review of that day.)
- **Prior work:** ICON-IAP, Peixoto et al. and Weller et al. were missing, and the claims of novelty were too strong.

## References

*Read:* a, abstract only; s, a summary of the full text; p, in part.

- Bell, Peixoto & Thuburn 2017, QJRMS 143, 563, [doi:10.1002/qj.2950](https://doi.org/10.1002/qj.2950) (a)
- Dubos et al. 2015, GMD 8, 3131, [doi:10.5194/gmd-8-3131-2015](https://doi.org/10.5194/gmd-8-3131-2015) (s)
- Gassmann 2013, QJRMS 139, 152, [doi:10.1002/qj.1960](https://doi.org/10.1002/qj.1960) (a)
- MPAS-Atmosphere technical note, [NCAR](https://www2.mmm.ucar.edu/projects/mpas/mpas_website_linked_files/MPAS-A_tech_note.pdf) (p), and `mpas_atm_time_integration.F` of its code, `ke_fact` (p)
- Peixoto, Thuburn & Bell 2018, QJRMS 144, 156, [doi:10.1002/qj.3191](https://doi.org/10.1002/qj.3191) (a)
- Skamarock & Gassmann 2011, MWR 139, 2962, [doi:10.1175/MWR-D-10-05056.1](https://doi.org/10.1175/MWR-D-10-05056.1) (a)
- Tort, Dubos & Melvin 2015: as cited in [`sphere_gate.md`](../../sphere_gate.md)
- Weller, Thuburn & Cotter 2012, MWR 140, 2734, [doi:10.1175/MWR-D-11-00193.1](https://doi.org/10.1175/MWR-D-11-00193.1) (a)
