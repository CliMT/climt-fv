# The hydrostatic model on hexagons: design

**Status: draft of 2026-12-26, not approved.** It moves the quasi-uniform grid forward from phase 9 of [`2026-12-23-compressible-dycore-design.md`](2026-12-23-compressible-dycore-design.md) (§4.2). Scripts and their output are in [`evidence/2026-12-26-hexagonal-sphere/`](evidence/2026-12-26-hexagonal-sphere/).

## 1. Why, and what for

**The picture.** On latitude–longitude the cells next to the poles are narrow, and everything that moves crosses them quickly. That sets the time step, needs a polar filter, and broke the first year of climt's physics on this core: at 64 rows a 25 m/s wind carried noise a third of its wavelength between the boundary layer's look at it and its damping. On hexagons no cell is special, so all three go away.

| Longest explicit RK3 step (`limits.py`) | Cells | Spacing | Waves alone | With wind |
|---|---|---|---|---|
| Latitude–longitude, 64 rows | 8 192 | 313 km, 7.7 km at the poles | 460 s | 247 s with 25 m/s over a pole |
| **Hexagons, level 5** | 10 242 | 199 to 255 km | 435 s | 354 s with 70 m/s anywhere |
| Latitude–longitude, 128 rows | 32 768 | 156 km, 1.9 km at the poles | 230 s | 84 s with 25 m/s over a pole |

The latitude–longitude limit from wind over a pole falls as the square of the spacing, that of hexagons as the spacing. These are estimates from the operators, not from runs of a model.

- **Goal 1:** the hydrostatic model of `climt_fv.dycore.sphere` on an icosahedral mesh, NumPy and JAX: mass and water exact, energy exact in space, no torque but the ground's from the pressure force.
- **Goal 2:** scores on the baroclinic wave and Held and Suarez's climate no worse than the latitude–longitude core's at equal numbers of cells.
- **Goal 3:** climt's AMIP physics on it, for a year.
- **Not in this design:** sub-steps for the fast waves, w, the deep atmosphere, local refinement, the Codron ocean on hexagons, any replacement of the latitude–longitude core.
- **It would have failed if** a steady flow shows the twelve pentagons, or if it runs only with a filter so strong that the storms weaken.

**What it does not give.** Angular momentum is no longer exact (section 4.5). Superrotation and other slow budgets stay on latitude–longitude.

## 2. Ways to build it

| | For | Against |
|---|---|---|
| **1. Hexagons with the wind across each edge** (recommended) | lines between centres cross edges at right angles, so the pressure force needs two cells and M_i is diagonal; the energy-exact operators exist and are tested in [`horizontal_grids.md`](../../horizontal_grids.md) | an instability in slow vertical modes (section 3); the wind along edges stays wrong by up to 0.7 %; three winds per cell, not two |
| 2. Hexagons with the whole wind in the cells | angular momentum could be carried as a tracer, exact at any step (my conjecture); no instability of section 3 | the pressure force does not see a checkerboard, so it lives on strong diffusion; nothing here to start from |
| 3. HEALPix as 12 panels | rows of equal latitude; planned for tracers | lines do not cross edges at right angles: a full M_i, and wind carried between layers needs a linear solve to conserve energy |
| 4. Cubed sphere | regular arrays | the same, and the largest spurious torques of the three |

Way 2 is the fallback if gate 1 of section 6 fails.

## 3. The main risk: the known instability of this kind of scheme

**A test without a reference solution.** Air in rigid rotation is at rest for an observer who turns with it. Nothing can grow on it. So noise that grows on rigid rotation belongs to the grid. `rest_in_another_frame.py` does this for one vertical mode, a layer of depth c²/g over a ground that balances the wind.

**What it shows** on 2 562 cells, noise after 5 days over its first size:

| | wind 40, c = 5 m/s | wind 40, c = 2 | wind 20, c = 2 |
|---|---|---|---|
| Plain energy-exact scheme | 2.5 | **blows up** | 2.0 |
| Kinetic energy with the share 3/8 from the corners | 1.9 | 3.0 | 1.7 |
| Plain, with a filter of 6 h on the shortest wave | 1.3 | **blows up** | 1.1 |
| Share 3/8 and the filter | 1.0 | 2.4 | 1.0 |
| The same, and vorticity from half a step upstream | 0.7 | 1.9 | 0.8 |

Without wind nothing grows, and at c = 50 m/s and above nothing grows with wind either.

- **Why (from the abstract of Bell, Peixoto and Thuburn 2017; I have not read the paper):** in the vector-invariant form the vorticity flux and the gradient of kinetic energy should cancel for a uniform wind, and in the sum they do not. They show it for rectangular grids in height coordinates, and find schemes in isopycnal ones neutral.
- **The remedy** takes part of the kinetic energy of a cell from its corners. MPAS does this (technical note, equations 4.17 to 4.20, with 5/8 from the corners), after noise in baroclinic waves. Here the mass at an edge changes with it, so that the flux stays the derivative of the energy and **energy stays exact**. On this test shares from 1/4 to 1/2 are alike, and 5/8 fails at c = 2 m/s without a filter.
- **It is a mitigation, not a cure.** In the slowest mode noise still doubles in 5 days. An atmosphere with 28 levels has modes this slow. Whether that matters in a run with storms, mixing and a boundary layer is not known.
- **Second remedy to try:** Gassmann (2018) takes the vorticity flux from the four rhombi beside an edge and reports no sign of the instability in the baroclinic wave (abstract only).

## 4. Scheme

1. **Mesh.** The Voronoi cells of a subdivided icosahedron, centres moved to the centroids: 10·4ⁿ + 2 cells. Mass, σ and water in the cells, U = wind × distance on the edges, vorticity on the corners. Tables of neighbours with 6 places per cell; the pentagons' sixth has weight 0. Kernels only gather, never scatter.
2. **Column.** Pressure, temperature, height, the exchange ṁ between layers and the thermodynamics are the sphere core's own functions. They do not know the grid.
3. **Winds.** ∂U/∂t = N(q)F − δ(K) − pressure force × distance − exchange between layers. N is antisymmetric, so q may be taken upstream at no cost in energy. K and the edge mass m̂ come from section 3.
4. **Pressure force and energy.** The force is the core's: a difference of cell values and the push of the layers' slopes, divided by m̂. What the fluxes climb and it does not pay for goes back as heat. *Checked* (`closure.py`, 6 dry layers, random states, ground up to 2000 m): energy to 2×10⁻¹⁰ of the work of the pressure force, and 10⁻² without the returned heat; the only torque is the ground's, to 10⁻¹⁷. Both hold with the corner share 0 and 3/8.
5. **Angular momentum.** Rotation and advection leave a spurious torque: 8×10⁻⁵ of the winds' angular momentum per day for smooth flow on Earth at 10⁴ cells ([`horizontal_grids.md`](../../horizontal_grids.md), section 3), measured with the plain K. The run reports it. The correction of section 4 there, which does no work, is an option and off by default, because it makes the global sum right and can hide a local error.
6. **Entropy and water.** Faces of third order from the second derivatives of a fitted parabola in the two cells (Skamarock and Gassmann 2011, as in equation 4.7 of the MPAS note). Defaults as in the sphere core: entropy unlimited, water monotone, outflow capped by content.
7. **Filter.** Biharmonic, on divergence and vorticity, damping the shortest wave in 6 h at 240 km. DYNAMICO uses 6 h at 280 km and 3 h at 140 km for Held and Suarez. The energy it takes goes back as heat, which DYNAMICO leaves out. It takes 10⁻⁶ of a rigid rotation per day at 480 km.
8. **Time.** RK3, explicit, as now. The step comes from the table of section 1.

**Closest prior work: DYNAMICO** (Dubos et al. 2015). It has the same mesh, the same N and mass coordinate, and energy exact but for the exchange between layers. New here: energy exact with that exchange, with upwind faces and with the filter; the edge mass that goes with the corner share. Its grid imprint is the bar to compare with: more than 0.5 hPa in the quiet hemisphere of the baroclinic wave from day 9 at 280 km, 11 at 140 km.

## 5. Where the code goes

| File | Holds |
|---|---|
| `climt_fv/grids/icosahedral.py` (new) | the mesh and its tables, from `cgrid_meshes.py` of the evidence; radius 1 |
| `climt_fv/polygons.py` (new, models layer) | D, N, curl, corner and edge means, K and m̂, filter |
| `climt_fv/dycore/hexagons.py` (new) | `HexConfig`, `HexState`, `tendency`, `step`, `max_stable_dt`, `run`, `totals`, with the names and meanings of `dycore/sphere.py` |
| `climt_fv/dycore/column.py` (new) | `air`, `interface_pressure`, the exchange: moved out of `sphere.py`, used by both, golden fixtures unchanged |

`AGENTS.md` gets a row for the polygon operators. The two cores stay two modules: their winds, faces and poles differ, and a common one would branch in every function.

**Coupling to climt** starts as in climt-research's `fv-amip`, by replacing four functions of `build_gcm`. Physics is added to the state it was computed from, before the dynamics. Three things differ:

- **Shape.** Cells go in as `lat` = cells, `lon` = 1, with latitude and longitude per cell. That the AMIP components accept this is **not checked**. `LagrangianPressureTendency` takes differences along rows and columns, so it cannot work; the core reports ω instead.
- **Winds.** Cell winds by a least-squares fit to the edges, tendencies back by projecting the two cells' vectors on each edge.
- **Output and input** go through conservative weights to and from latitude–longitude. Sea ice, sea surface temperature, land mask and topography need this too.

## 6. Order of work and gates

Each gate decides whether the next stage starts. Bars marked † are choices to be confirmed.

1. **Stability, before any layers.** Rigid rotation of 20, 40 and 70 m/s, c from 2 to 340 m/s, 2 562 and 10 242 cells, 10 days, with the filter: noise never above its first size †. Today's best fails it at c = 2 m/s. Remedies in order: Gassmann's flux, a stronger filter in slow modes only if the storms of gate 3 bear it, then way 2 of section 2.
2. **Shallow water:** the standard steady flow, tilted by 45° too, converging at second order in the rms; flow over a mountain and a breaking jet against `climt_fv.shallow_water` at equal numbers of cells.
3. **Layers, dry:** the budgets of section 4.4 as tests, with their negative controls; NumPy against JAX to 10⁻¹². Balanced jets for 5 days below 0.5 hPa. The baroclinic wave no further from the spectral core than 64 rows is (0.46 hPa on day 7, 1.94 on day 9), and the imprint on the quiet hemisphere below DYNAMICO's.
4. **Climate, dry:** Held and Suarez at 10 242 cells, within the bars of 64 rows: jets within 3°, wind within 3 m/s rms. No wavenumber 5 in the time mean above that of the latitude–longitude run †.
5. **Water:** the moist tests of the sphere core.
6. **AMIP:** one year with the components of the frozen atmosphere, beside the latitude–longitude year.

Stages 1 and 2 need no JAX and no new thermodynamics, so the main risk is settled with the least code.

## 7. What stays open

1. **Which use comes first?** For Earth's climate and resolutions finer than 2° hexagons win on the time step. For angular momentum latitude–longitude does.
2. **Cost per step.** 30 720 winds against 16 384 per level, and gathers through tables in place of shifts. Not measured. If a step costs more than 1.4 times one at 64 rows, the longer step gains nothing at this size.
3. **The 0.7 % error of the wind along edges** does not fall with resolution. The steady flow of section 3 is off by 0.2 to 0.7 m/s after 5 days in slow modes at 2 562 cells.
4. **The analyses of climt** (streamfunction, zonal means, eddy fluxes) would see remapped fields, so budgets computed from them do not close.

## References

- Bell, Peixoto & Thuburn 2017, QJRMS 143, 563, [doi:10.1002/qj.2950](https://doi.org/10.1002/qj.2950). *Abstract only.*
- Dubos et al. 2015, GMD 8, 3131, [doi:10.5194/gmd-8-3131-2015](https://doi.org/10.5194/gmd-8-3131-2015). *Read through a summary of the full text.*
- Gassmann 2018, QJRMS 144, 2038, [doi:10.1002/qj.3294](https://doi.org/10.1002/qj.3294). *Abstract only.*
- MPAS-Atmosphere technical note, [NCAR](https://www2.mmm.ucar.edu/projects/mpas/mpas_website_linked_files/MPAS-A_tech_note.pdf). *Sections 4.2 to 5.3 read in part.*
- Skamarock & Gassmann 2011, MWR 139, 2962, [doi:10.1175/MWR-D-10-05056.1](https://doi.org/10.1175/MWR-D-10-05056.1). *Abstract only; the formula is from the MPAS note.*
