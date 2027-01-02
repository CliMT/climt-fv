=======
History
=======

Unreleased
----------

* **Added** — ``climt_fv.stable_jump``, a fifth-order jump on the faces that has
  the sign of the plain difference and is no larger, and the scheme "stable2"
  of ``Transport``: upwind of a flux the value at a face is the mean of the two
  cells less half that jump. It is of second order at most and, carrying
  velocities, can only take kinetic energy. The shallow-water model on a plane,
  the dycore on a lattice and the Boussinesq box take it; the spheres and
  ``layered_transport`` refuse it.
* **Added** — ``momentum.momentum_tendency`` takes ``thin``, a thickness below
  which velocities go upwind, towards first order as a cell runs dry.
* **Added** — ``positivity.outflow_shares``, the factor on each face by which
  ``renormalise_outflow`` multiplies the flux. No result of what there was
  changes.
* **Changed** — Python 3.11 to 3.15, as climt. Python 3.10 is no longer supported.
* **Fixed** — jaxlib 0.10.1 and 0.11.0 (probably 0.10.2 too, not tested) compile
  some loops for the CPU into programs that give wrong numbers, without an error.
  ``climt_fv.driver.run``, and with it every model, now compiles its loop without
  the part of XLA that does so (``xla_cpu_use_fusion_emitters``), in a plain call
  and under ``jax.vmap`` and ``jax.jvp``. Under ``jax.grad`` and ``jax.jit`` JAX
  0.10 does not let it: set ``XLA_FLAGS=--xla_cpu_use_fusion_emitters=false``
  there, as the README says. Results can change by rounding. From 0.11.1 on XLA
  does not have the option, ``run`` compiles as before, and the variable stops
  Python, so remove it when you upgrade. With jaxlib 0.12.2 no wrong numbers were
  seen; that does not show that the error is fixed in XLA.
* **Added** — ``climt_fv.elliptic``: ``solve`` gives the x of a x − ∇·(c ∇x) = r
  on a Cartesian C grid with coasts and coefficients that vary, as the implicit
  free surface and the rigid lid of an ocean need, by conjugate gradients with a
  multigrid V-cycle. It returns a ``Solution`` with the iterations and the
  residual. With a = 0 it takes the labels that ``basins`` makes, one for every
  set of wet cells that open faces connect. One source for NumPy and JAX: under
  JAX it works with ``jit`` and ``vmap`` and has gradients with respect to r and
  c, each the cost of one more solve.
* **Added** — coasts on a Cartesian grid. ``CartesianGrid(shape, spacing,
  periodic, wet=mask)`` and ``cgrid.CGridMetrics.cartesian(dx, dy, periodic_x,
  periodic_y, wet=mask)`` take a mask that is True where a cell is wet. Faces
  beside land are closed: the stencils of the transport stop there as at a wall,
  and the C-grid operators take nothing from land. The slip condition of
  ``corner_vorticity`` and ``laplacian_vector`` holds at coasts too. A layer may
  have no thickness on land. ``walls="extrapolate"`` is refused on a bounded axis
  of a grid with coasts. ``stencil.check_wet`` and ``stencil.open_faces`` turn a
  mask into open faces. Without a mask nothing changes. ``LatLonGrid`` does not take one yet.
* **Added** — ``cgrid.close_faces``, which sets what stands on closed faces to 0,
  such as a stress, and ``cgrid.to_corners``, the mean of the wet cells around a
  corner.
* **Added** — ``climt_fv.namespace``, ``climt_fv.tree_map`` and
  ``climt_fv.is_jax_array``, for models built on climt-fv that run on NumPy and
  JAX from one source.
* **Fixed** — the limiter "colella_sekora" read values from beyond a closed face
  inside a grid. ``apply_limiter`` and ``colella_sekora`` take the
  ``open_cells`` of ``edge_pairs``. No grid of climt-fv had such faces, so no
  result changes.
* **Added** — ``climt_fv.momentum``: velocities on a Cartesian C grid carried
  by the volume fluxes that carry the layer, h̄u in the cell around each face,
  with walls and coasts. ``momentum_tendency`` takes a ``Transport``;
  ``to_momentum`` and ``to_velocity`` go between the velocities and h̄u, so that
  ``ssp_rk3`` can step (h, h̄u, h̄v). With the limiter "monotone" no velocity
  leaves the range of those around it, however thin the layer, dry cells
  included. The vector-invariant operators of ``cgrid`` have no such bound where
  the thickness jumps.
* **Added** — ``adams_bashforth``, one step of order 1 to 5 from the tendencies
  of the steps before, which it takes and returns.

0.6.0
-----

* **Added** — ``settle_column`` (it returns a ``Settled``): rain that falls
  through the layers of a column in one implicit step of any length, with a
  speed that is a power of the content. What it gains and loses on the way is an
  argument, a function that returns amounts, so there is no cloud physics in it.
* **Added** — each tracer can have its own ``Transport`` (issue 120): ``tracers``
  of every configuration takes a tuple with one for each, in the order of
  ``state.tracers``. An anomaly can go without a limiter beside a tag that is
  kept at or above 0, and ``run`` refuses a start below 0 only for the latter.
  Each gets what it would get if all had its choice. One ``Transport`` is still
  for all.
* **Changed** — ``tracer_room`` of ``tendency`` in ``dycore.sphere`` and
  ``shallow_water.sphere`` counts only for tracers whose ``Transport`` has
  ``positive=True``, as ``room`` does for the waters. ``step`` and ``run`` give
  what they gave.
* **Added** — ``climt_fv.Transport(scheme, limiter, positive=False)``, how a
  field is carried, and three ready-made ones, ``BOUNDED``, ``SMOOTH`` and
  ``UNLIMITED``. The configurations of all models take one for each field:
  ``DycoreConfig`` for ``entropy``, ``water``, ``momentum`` and ``tracers``,
  ``dycore.sphere.SphereConfig`` for ``entropy``, ``water`` and ``tracers``,
  ``BoussinesqConfig`` for ``b``, ``q``, ``momentum`` and ``tracers``,
  ``SWParams`` and ``shallow_water.sphere.SphereConfig`` for ``tracers``. So
  each field can have its own scheme, tracers between plates and their ``b`` and
  ``q`` can have the limiter "colella_sekora", and water on the sphere can be
  held at or above 0 without a limiter. ``max_stable_dt`` counts the schemes in
  use. The defaults, and all results, stay as they were.
  ``docs/dycore_box.md`` has a table.
* **Deprecated** — the options ``scalar_scheme``, ``momentum_scheme``,
  ``limiter``, ``tracer_limiter`` and ``tracer_positive`` of these
  configurations. For one release they can still be given, with a warning that
  says what to write instead. They can no longer be read: ``config.limiter`` is
  now ``config.entropy.limiter`` and ``config.water.limiter``, and reading it
  raises an AttributeError that says so. The property ``config.limiters`` is
  gone. ``dataclasses.asdict`` of a configuration makes a dict of each
  ``Transport`` too, so it no longer gives the arguments for another one: use
  ``dataclasses.replace``. On the sphere a limiter for the waters also kept them
  at or above 0; a ``water`` of your own needs ``positive=True`` for that.
* **Documentation** — ``docs/pauluis_held.md`` reports the runs of
  ``cases.pauluis_held`` to equilibrium: moistening makes most of the entropy, as
  in the paper; a moist run in two dimensions needs its mean wind held; and at a
  spacing of 2 km hydrostatic balance hardly changes the heat fluxes or the total
  entropy production.

0.5.0
-----

* **Added** — ``layered_transport`` (it returns a ``LayeredTransport``) and
  ``horizontal_diffusion``, for tracers in stacked layers of fixed mass such as
  an ocean's, from mass fluxes and conductances on whole faces. A coast is a face
  where these are zero. ``climt_fv.layers.max_stable_dt`` gives the longest
  explicit step of the diffusion. ``LatLonGrid`` has ``spacing_x`` and
  ``spacing_y``, the distances between the centres of its cells.
* **Added** — sources of mass, water, momentum, energy and tracers on the
  hydrostatic sphere (issue 155). ``climt_fv.dycore.sphere.run`` takes
  ``processes``, and ``tendency``, ``step`` and ``max_stable_dt`` take
  ``sources``. The new module ``climt_fv.dycore.sphere_sources`` makes them for
  evaporation, condensation, rain and physics that gives tendencies. Mass,
  water and angular momentum change by exactly what is stated, energy to second
  order in the step. Without them all results stay as they were.
* **Added** — ``BoxConfig(imposed_wind=True)`` holds the horizontal mean wind of
  the compressible Bénard box near a profile, ``BoxParams.mean_wind``, which it
  takes up within ``BoxParams.tau_wind``. The work of that force is in the
  ledger, ``Ledger.work``, a new field before ``entropy``, and in ``box.budget``;
  the entropy budget has it as "imposed wind", which brings and makes none.
  ``cases.pauluis_held(imposed_wind=True)`` and the option ``--imposed-wind`` of
  ``scripts/experiments/benard_equilibrium.py`` take the mean wind of Pauluis
  and Held (2002), without which the box makes a strong one of its own. The
  script's lines now have the mean wind of each layer. Without the option all
  results stay as they were.
* **Fixed** — cells next to a pole no longer run dry in fast shallow water
  (``climt_fv.shallow_water.sphere``, issue 33). The polar filter now also acts
  on the flux of the depth, where it held only the winds, and in the same way on
  the forces, so that the budgets close as before. Results change a little near
  the poles: the largest error of a smooth flow over them rises by 10 to 26 %,
  the mean error does not. The ground pushes on the filtered depth there.
* **Added** — acoustic sub-steps between plates in the compressible Bénard box:
  ``BoxConfig(surface="plates")`` takes a dycore with ``n_acoustic``, which it
  refused before because runs blew up (issue 113). Conduction and viscosity are
  then evaluated at every stage of a step, and the ledger has the heat of the
  last stage. Without ``n_acoustic`` all results stay as they were.
* **Added** — ``climt_fv.dycore.step_with_forces`` and ``dycore.Forces``: a step
  with momentum, energy and a force on w that are evaluated at every
  Runge-Kutta stage, for damping too strong to be held over a step with
  sub-steps. ``climt_fv.benard.physics.between_plates`` gives those of plates.
* **Added** — ``scripts/experiments/benard_equilibrium.py`` reports negative rain
  as it does negative vapour (issue 147).
* **Changed** — ``climt_fv.dycore.max_stable_dt`` of a hydrostatic run counts the
  air that passes between two layers in a second over the mass of the lighter
  one, as the sphere's does. Where air rushes through a thin layer the step it
  gave was too long, in one case 22 times, and the run failed within a few
  steps. Give it the ``column``. Steps of hydrostatic runs become shorter where
  air passes between layers; other runs keep theirs.
* **Fixed** — ``climt_fv.dycore.run`` names a wind that is not finite at the
  start, where it asked for "dt <= 0 s", and refuses a column whose shares do
  not sum to 1. ``max_stable_dt`` works with ``column.shares`` traced by JAX.
* **Fixed** — friction between plates in the compressible Bénard box
  (``surface="plates"``) takes the depth of the air at the faces, where the
  wind lies, and not that of the cell to one side. Friction was not the same for
  air and its mirror image where the depth of a layer varies: by 0.2 % in
  convection at a Rayleigh number of 1e4.
* **Fixed** — sound no longer grows in wind with shear when
  ``climt_fv.dycore`` runs with acoustic sub-steps (issue 136). The new
  ``DycoreConfig.sound_damping``, 0.05 by default, damps it in every sub-step.
  Runs with ``n_acoustic`` change a little and lose a little more energy while
  they ring with sound; ``sound_damping=0`` gives the results of before.
  With 2 sub-steps the longest step is 5 % shorter.
  ``docs/acoustic_substeps.md``, section 3, has the numbers.
* **Changed** — ``DycoreConfig.limiter`` is ``("colella_sekora", "monotone")`` by
  default, for entropy and for water, where it was None. A warm bubble no longer
  becomes warmer than it was, and a cold front depends less on the spacing, but
  on coarse cells its coldest air warms more (``docs/vertical_slice.md``,
  section 4). ``limiter=None`` gives the results of before. The cases of
  ``climt_fv.benard`` name their limiter and do not change.
* **Added** — ``SphereConfig(polar_filter="fluxes")`` in
  ``climt_fv.dycore.sphere``: the polar filter smooths the fluxes of mass,
  entropy, waters and tracers and the whole acceleration, where the default,
  ``"winds"``, smooths the winds that carry the mass. Wind over a pole then no
  longer shortens the step: with 60 m/s at 96 rows it is 344 s instead of 117 s.
  The budgets close as before. Tracers can leave their range a little near the
  poles. The default is unchanged but for rounding. ``docs/dycore_sphere.md``
  compares the two. New: ``climt_fv.latlon_transport.mending`` and
  ``climt_fv.dycore.sphere.POLAR_FILTERS``, the names of the two.
* **Changed** — ``climt_fv.benard.box.max_stable_dt`` counts what the heat of
  condensation does to saturation (issue 71): in "dilute" and "full" air the
  longest step is ``tau`` over 4 to 5 at 298 K, where it was ``tau``, and
  ``box.run`` refuses longer ones, which condensed too much. Runs whose step
  sound sets do not change. ``jax.vmap`` of ``box.run`` over ``e_ref`` or
  ``planet.latent_ref`` in such air now fails; over ``box.step`` it works.
* **Fixed** — dew in "full" and "cloudy" air takes the wind, temperature and
  kinetic energy of the lowest layer along; it left them behind, which sped up
  the wind and warmed the air a little.
* **Fixed** — in "full" air rain cannot evaporate and fall out of a layer
  beyond what there is, and ``physics.saturated`` evaporates no cloud unasked
  where the vapour is below 0.
* **Fixed** — rain no longer warms a slab for lying above height 0;
  ``physics.slab_at`` and ``slab_temperature`` take the ``height``.
* **Fixed** — ``climt_fv.benard.max_stable_dt`` of the Boussinesq box gives
  "upwind1", "centred4" and "centred6" the shorter steps that they need, takes
  every parameter that JAX traces, and counts vapour below 0 at the plates as 0.
* **Fixed** — ``box.max_stable_dt`` with a traced fall speed in a NumPy state;
  the gradient of the cut of rain where next to none is left; and for "cloudy"
  air the limit is that of the saturated air that ``box.run`` starts from.
* **Changed** — the Bénard boxes refuse, by name, parameters and options out of
  range that they took before, and ``cases.compressible_box`` gives Earth's
  rain to Earth only: "full" air on another planet needs its ``cloud``.
* **Fixed** — the initial states of ``climt_fv.lcs.waves`` have no flow through
  the closed walls. They had that of the wave of an unbounded plane, which the
  model kept for the whole run, so that water passed the walls: 71 % of the
  largest v for ``rossby_packet`` with walls at 5 degrees, 2.6 % at 10 degrees and
  nothing that matters at 20 degrees.
* **Fixed** — a wind patch (``WindSpec``) across the seam of a periodic axis blows
  on both sides of it; it ended in a jump. ``wind_profile`` takes ``period``.
  ``x_flat`` with ``periodic_x=True`` is refused. Other winds stay as they were.
* **Fixed** — ``free_wave_fields`` and ``group_velocity`` for the Yanai wave
  (j = 0) at a period of 13.2 days (mode 1), where they were 0/0. ``omega_of_k``,
  ``k_of_omega`` and ``rossby_packet`` refuse j = 0, for which they could return
  a root that is no wave, and ``omega_of_k`` refuses k > 0 for "rossby".
* **Added** — ``climt_fv.shallow_water.run(positive_h=False)``, for a linear model
  whose h only stands for a pressure. ``lcs.run_modes`` uses it: a slow mode
  (below about 0.75 m/s with ``yanai_packet``) was refused at step 0.
* **Changed** — ``climt_fv.shallow_water.run`` refuses a state of the wrong shape
  or with flow through a wall, and values of ``phys`` that ``SWParams`` refuses.
* **Fixed** — under JAX, ``shallow_water.tendency`` and ``step`` can be
  differentiated with respect to the time, the wind scale and ``phys`` also from
  a NumPy state, and refuse these, ``dt`` and the forcing in single precision.
* **Fixed** — ``lcs.Domain`` without open sides takes a ``res`` that does not
  divide the width of the sponge, and ``run_modes`` a state whose tracers are None.
* **Fixed** — ``LatLonGrid.courant_y`` divides the swept area by the area of
  the cell it was swept from. Where the wind changes sign between a face and
  the midpoint of the way, it took the cell on the other side, up to 3 times
  larger or smaller next to a pole.
* **Fixed** — ``shallow_water.sphere.max_stable_dt`` counts the planet's
  rotation, and allows a normal step without a polar filter
  (``lat_cut = pi/2``), where it gave about 1e-13 s. Steps get a little
  shorter, more so on few rows and where gravity waves are slow.
* **Fixed** — ``driver.run`` and the models built on it: a JAX array in ``dt``
  or ``traced`` is enough for a JAX run, single precision there raises
  ``JaxPrecisionError``, snapshots may hold Python floats also if none is
  saved, and no step is computed beyond the end of the run.
* **Fixed** — under JAX, ``shallow_water.sphere.run`` without tracers can be
  mapped over the ground, and more functions refuse single precision.
* **Fixed** — the "positive" limiter for values below 1e-150: nothing falls
  below 0 there, and the gradient is finite. Such cells become flat.
* **Fixed** — ``positivity.renormalise_outflow`` with a single cell between
  walls, and with a traced ``dt`` or ``sink`` alone.
* **Changed** — ``angular_momentum.advect`` spreads the force beside a pole that
  closes the energy like the filtered wind, not like the wind. Where mass and
  wind alternate strongly from cell to cell the old force had any size; the new
  one is bounded by the winds, and the energy closes in every state. Smooth flow
  over the poles is pushed as before. Runs of ``shallow_water.sphere`` and
  ``dycore.sphere`` change a little where there is noise beside the poles.
* **Fixed** — ``shallow_water.sphere.step`` takes a list of tracers with
  ``tracer_positive`` too, as ``run`` does.
* **Changed** — ``LatLonGrid`` refuses a radius that is not positive, or an
  array that is not one per level, (levels, 1, 1).
* **Fixed** — ``climt_fv.dycore.sphere.max_stable_dt`` counts the turning of the
  planet, and the Courant number that ``scalar_scheme`` allows. Without the
  first the step was too long for a planet that turns faster than sound crosses
  two cells, and the run blew up; on Earth the limit hardly changes. The second
  counts only where the wind sets the step.
* **Fixed** — ``climt_fv.dycore.sphere.run`` works under ``jax.vmap`` over the
  ground, the planet or the column without tracers too, and its ``step`` takes
  a list of tracers, as ``run`` does.
* **Fixed** — the gradient of ``dycore.cases.simple_physics`` is finite in calm
  air.
* **Fixed** — ``dycore.sources``, ``dycore.budgets`` and ``dycore.motion`` work
  when JAX traces one of their inputs alone, such as ``planet.g0``, and refuse
  float32 sources of tracers as they refuse other float32 fields.
* **Changed** — ``climt_fv.latlon_transport.no_more_than`` takes further axes in
  front, such as one of tracers. It and the box's cut leave a hair in a cell
  that would be drained exactly, as in one that would be drained by more.
  ``face_x`` and ``face_y`` refuse grids that they would get wrong: an odd
  number of columns, or fewer than 3 rows or columns.

0.4.1
-----

* **Fixed** — with numba installed, ``column_diffusion``, ``air_column`` and
  ``mix_column`` took ends, columns and fields of a wrong length or shape and
  gave wrong numbers without an error. They now refuse them, as without numba,
  and take what broadcasts. Arguments of the right shapes give the same results.
* **Fixed** — ``mix_column`` gives empty tracers back in the form it got them, so
  that ``jax.lax.scan`` accepts the state; ``air_column`` computes in float64
  from float32 NumPy arrays without numba too, and gives all its fields as JAX
  arrays when any argument is one.
* **Added** — ``scripts/experiments/benard_equilibrium.py`` takes
  ``--water-limiter``, ``--n-acoustic`` and ``--longest-step``.

0.4.0
-----

* **Added** — ``climt_fv.air_column``, the numerics of a boundary layer, with
  NumPy or JAX arrays: ``air_column`` (heights, densities and masses of the
  layers), ``mix_column`` (one implicit step for heat, vapour, winds and
  tracers, with nonlocal fluxes, the exchange with the surface and friction
  heat) and ``air_response`` (what a surface flux adds to the lowest layer);
  ``AirColumn``, ``Mixing``, ``SurfaceEnd`` and ``Mixed`` are what they take
  and return. Moved from climt, with the same results. A scheme brings its
  diffusivities, nonlocal fluxes and surface exchange, and nothing else.
* **Added** — the extra ``numba``. With numba installed, the functions above and
  ``column_diffusion`` run compiled on NumPy arrays, from 64 columns on in
  parallel. The first call loads numba, and the first ever compiles for some
  seconds.
* **Changed** — an acoustic sub-step of ``climt_fv.dycore`` pushes the
  horizontal winds half before and half after the rest, the second time with
  the new pressure, where it pushed them once, before. A cloud that forms no
  longer gains energy that nothing brings (issue 125). Runs with
  ``DycoreConfig.n_acoustic`` change a little; runs without it do not.
  ``docs/acoustic_substeps.md`` compares the two.
* **Added** — ``BoxConfig(kind="cloudy")`` in ``climt_fv.benard.box``
  (experimental): vapour, cloud that moves with the air, and rain that falls and
  evaporates on its way. After every step vapour and cloud are at saturation.
  How much condenses and how fast rain forms, evaporates and falls is said by a
  ``benard.physics.Cloud`` of two functions that you give; the budgets do not
  depend on them. ``benard.physics.saturated``, ``cases.moist_bubble`` (Bryan
  and Fritsch 2002) and ``cases.equivalent_temperature``. New page
  ``docs/cloudy_box.md``.
* **Changed** — the physics of cloud and rain is an argument of the compressible
  Bénard box, ``climt_fv.benard.Cloud``: functions that return amounts and
  speeds, given as ``BoxConfig.cloud``. They get the whole ``BoxParams``, whose
  new field ``cloud`` is for parameters of their own. **"Full" air now needs
  one:** ``BoxConfig(kind="full", cloud=earth_rain.EARTH)`` gives the rain of
  0.3.0, and the ready-made cases take it by default. ``fall_speed``,
  ``evaporation_rate`` and their fitted constants moved from
  ``climt_fv.benard.physics`` to the new ``climt_fv.benard.earth_rain``.
* **Added** — ``climt_fv.driver.run(health_takes_inputs=True)``, for a health
  check that needs the parameters and the configuration of the run.
* **Added** — ``cases.compressible_box`` takes ``planet`` and ``t_rad``, so that
  the box can hold another atmosphere, such as methane over Titan. Without them it
  is on Earth, as before.
* **Added** — ``climt_fv.dycore.sources.condensed``: the state after an amount
  of vapour has condensed at once, or condensate evaporated, with the energy of
  every layer kept whatever the amount; ``thermo.temperature_after``.
* **Added** — several condensates in ``climt_fv.dycore`` and its sphere: a
  state's water may be ``(vapour, *condensates)``, such as (vapour, cloud,
  rain), where before it held two waters at most. All are the same liquid, so
  the air sees their sum. ``sources.condensation(into=)`` and
  ``sources.falling(which=)`` say which condensate forms or falls, and must
  with more than one; ``sources.conversion`` turns one water into another;
  ``thermo.per_water``. Runs with up to two waters give the same results as
  before, bit for bit.
* **Added** — ``climt_fv.latlon_transport``: ``face_x``, ``face_y`` and
  ``no_more_than``, the faces of a scalar on a latitude-longitude grid with flow
  across the poles, and the bound that lets no cell lose more than it holds.
  They were private in ``climt_fv.dycore.sphere``. The gradient of the bound is
  now finite where hardly anything is left.
* **Changed** — ``climt_fv.dycore.cases.simple_physics.forcing`` mixes a
  condensate through the boundary layer, as it does vapour, but without a flux
  at the ground; before, it passed it on unmixed. New: ``mix_amount`` and
  ``Mixing.heat``.
* **Added** — any number of passive tracers in ``climt_fv.dycore.sphere`` and
  ``climt_fv.shallow_water.sphere``: the state's last field ``tracers``, the
  options ``tracer_limiter`` ("monotone") and ``tracer_positive`` (False),
  ``Totals.tracers`` and ``shallow_water.sphere.tracer_totals``, and
  ``scalar_scheme`` for shallow water. ``simple_physics.forcing`` mixes them
  through the boundary layer. ``climt_fv.latlon_transport`` also has
  ``SCHEMES``, ``LIMITERS`` and ``COURANT``, the longest stable Courant number
  of each scheme. Without tracers all results stay as they were.
* **Added** — passive tracers in the planar shallow-water model: the last field
  ``SWState.tracers``, amounts per area (n, ny, nx), empty by default, and
  ``SWParams.scalar_scheme``, ``tracer_limiter`` and ``tracer_positive``.
  Damped water has the concentration of its cell, so damping changes the total
  of a tracer; ``forcing`` may bring tracers, a scalar or a field for each.
  **Unpacking a state into three names,** ``u, v, h = state``, **now
  fails:** read ``state.u``, ``state.v`` and ``state.h``. A loop over all
  fields now also meets ``tracers``. ``lcs.run_modes``
  refuses tracers, because a mode's wind is only a part of the wind.
* **Added** — passive tracers in the Boussinesq box: the last field
  ``BoussinesqState.tracers``, concentrations (n, nz, ny, nx), empty by
  default, and ``BoussinesqConfig.tracer_limiter`` and ``tracer_positive``.
  They diffuse as heat does and do not pass through the plates. **Unpacking a
  state into six names now fails:** read its fields by name.
* **Added** — ``climt_fv.positivity.renormalise_outflow(sink=...)``, a loss
  inside the cells that shares the cut.
* **Added** — passive tracers in ``climt_fv.dycore``, any number of them, with
  and without acoustic sub-steps: ``DycoreState.tracers`` (amounts per area in
  one array, by default none), ``Sources.tracers``, ``Totals.tracers``,
  ``DycoreConfig.tracer_limiter`` and ``DycoreConfig.tracer_positive``,
  ``dycore.per_dry_air`` and ``motion.tracer_rates``. Runs without tracers give
  the same results as before. Code that unpacks a ``DycoreState``, ``Sources``
  or ``Totals`` into a fixed number of names must take one more, or read the
  fields by name.
* **Added** — passive tracers in the compressible Bénard box:
  ``BoxState.air.tracers``, with the options of ``BoxConfig.dycore``. Rain
  leaves them behind.
* **Added** — ``after_stage`` of ``climt_fv.integrate.ws_rk3``: a function that
  runs at the end of each stage, with the stage's flux and length, and may
  change its result. Without it nothing changes.
* **Added** — ``climt_fv.tracers.without_rounding``, which takes for 0 what a sink
  of a whole tracer leaves below 0 by rounding.
* **Added** — ``climt_fv.dycore.motion.no_more_than``, which cuts the flows of a
  tracer so that no cell loses more than it may, on squares and hexagons.

0.3.0
-----

* **Added** — ``climt_fv.column_diffusion`` (in ``climt_fv.diffusion``), one
  implicit step of diffusion along the first axis for every column, with NumPy
  or JAX arrays. It returns the new values and the fluxes through every
  interface, so that each layer's change is the difference of two of them.
  Each end may exchange implicitly with a target value.
* **Added** — ``climt_fv.tracers``, what the models need to carry any number of
  passive tracers in one array: ``none``, ``prepared``, ``each``, ``finite``
  and ``check_options``. No model carries tracers yet.
* **Added** — ``climt_fv.dycore.config.level_value(tapered_ends=True)``, which
  keeps the slope of the layers beside the lid and the ground only as far as
  the profile goes on beside them, and ``tracer_levels``, which does so under
  the limiter "monotone";
  ``climt_fv.dycore.state.per_dry_air``.
* **Fixed** — the gradient of ``climt_fv.positivity.renormalise_outflow`` is
  finite where a cell would lose less than about 1e-154. Nothing leaves a cell
  that is short of tracer and would lose less than 1e-150.
* **Added** — ``climt_fv.dycore.sphere`` (experimental), the hydrostatic model
  on a rotating sphere with ground: ``SphereConfig``, ``SphereState``,
  ``SphereColumn``, ``Air``, ``Report``, ``Totals``, ``from_winds``, ``winds``,
  ``air``, ``interface_pressure``, ``rows_of``, ``tendency``, ``step``,
  ``max_stable_dt``, ``run`` and ``totals``. Mass, water and angular momentum
  close to round-off, and energy does in space: what the scheme takes from the
  winds goes back as heat. With a limiter for the waters, the default, none
  becomes negative. ``docs/dycore_sphere.md`` says how to use it and what it
  scores.
* **Added** — ``climt_fv.dycore.cases.sphere``: ``baroclinic_wave``,
  ``held_suarez`` with ``held_suarez_forcing``, ``mountain``,
  ``tropical_cyclone``, the levels of ``coordinate`` and the constants
  ``PLANET`` and ``CYCLONE_PLANET``; and
  ``climt_fv.dycore.cases.simple_physics``, the physics of Reed and Jablonowski
  (2012): ``SimplePhysics``, ``Mixing``, ``columns``, ``mix_wind`` and
  ``forcing``.
* **Added** — ``climt_fv.dycore.motion.by_height`` and ``by_mass``, which the
  box and the sphere share. They were private.
* **Added** — ``climt_fv.dycore.acoustic``: ``frozen`` (which makes a
  ``Frozen``), ``sub_step`` (which also returns a ``Moved``) and
  ``wind_departure``, the acoustic sub-steps of the non-hydrostatic model. With
  ``DycoreConfig.n_acoustic``, ``dycore.step`` moves sound in them, implicitly
  in the vertical.
* **Added** — ``column`` of ``dycore.max_stable_dt``. With
  ``DycoreConfig.n_acoustic`` it returns the limit of the step with sub-steps,
  and ``dycore.run`` refuses a longer step. The depth of the layers no longer
  limits sound; it still enters through the exchange of mass between layers,
  which limits the step more where they are thin. Without ``n_acoustic``
  nothing changes.
* **Added** — ``--substeps N`` of ``examples/density_current.py``, a run with
  acoustic sub-steps. ``docs/dycore_box.md`` says how long a step may be, when
  to use the sub-steps, and what they cost in accuracy and energy.
* **Added** — ``climt_fv.dycore``: ``DycoreConfig.n_acoustic`` (the number of
  acoustic sub-steps in the last stage; ``None``, the default, is the explicit
  step) and ``DycoreConfig.off_centring``, the weight of the new values in
  their implicit part;
  ``thermo.pressure_slopes`` with ``thermo.PressureSlopes``, the derivatives of
  the pressure; and ``motion.motion_and_parts`` with ``motion.Parts``, which
  also returns what ``motion`` computes on the way.
* **Added** — ``climt_fv.tridiagonal.solve``, which solves one tridiagonal
  system along the first axis for every column, with NumPy or JAX arrays.
* **Added** — ``climt_fv.shallow_water.sphere``, shallow water on a rotating
  sphere with ground: ``SphereConfig``, ``SphereState``, ``StepFlux``,
  ``from_winds``, ``winds``, ``tendency``, ``step``, ``max_stable_dt``, ``run``,
  ``energy``, ``total_angular_momentum``, ``vorticity`` and
  ``potential_enstrophy``. It conserves volume and angular momentum to
  round-off; the kinetic energy that its upwind face values remove is reported
  and lost. ``docs/shallow_water_sphere.md`` says how to use it and what it
  scores.
* **Added** — ``climt_fv.angular_momentum``, the operators behind it, for one
  layer or many and for any mass per cell: ``Rows``, ``u_mass``, ``v_mass``,
  ``mass_fluxes``, ``outflow``, ``push``, ``advect``, ``Advection`` and
  ``with_zeros``. Between rows the upwind part leaves rigid rotation about any
  axis alone; acting on the angular velocity it pushed falsely on air that
  crosses a pole.
* **Added** — ``climt_fv.shallow_water.cases``: ``steady_flow``, ``mountain``,
  ``rossby_haurwitz``, ``jet`` and ``noise``, each a ``Case``, with
  ``height_error`` and ``short_waves``.
* **Added** — ``limiter="colella_sekora"`` in the transport functions, after
  Colella and Sekora (2008), which leaves smooth peaks alone where
  ``"monotone"`` flattens them. At 1 degree the error of the Gaussian hills
  after one period is a quarter of that with ``"monotone"``. In return, values
  can leave the initial range near sharp edges (by up to 7 % of it in the
  slotted cylinders), a tracer can become slightly negative, and sums of
  tracers are kept to about 1e-4 instead of rounding.
* **Added** — ``limiter`` of ``face_value``, ``mol_tendency``, ``mol_step``,
  ``ffsl_sweep``, ``vertical_ffsl`` and ``split_sweeps`` also takes a tuple with
  one name for each tracer: ``("monotone", "monotone", "colella_sekora")``.
  Tracers whose sum matters must share ``"monotone"`` or ``None``.
* **Added** — ``LatLonGrid.shape``, with the levels if the grid has them.
* **Added** — ``DycoreConfig.limiter`` takes ``"colella_sekora"``, and a pair
  such as ``("colella_sekora", "monotone")``: one limiter for entropy and one
  for water. ``DycoreConfig.limiters`` gives the pair. The default stays
  ``None``, no limiter for either.
* **Changed** — ``climt_fv.dycore``: with a limiter for water, the layers next to
  the lid and the ground no longer become negative with ``"monotone"``.
  Without one nothing changes.
* **Added** — ``scripts/experiments/dycore_schemes.py`` scores a scheme and a
  limiter in the dycore on waves, air at rest over a hill, a cold front, a warm
  bubble and noise.
* **Added** — ``climt_fv.planet.Planet``, the constants of a planet and its air,
  with ``Planet.earth`` and ``Planet.diluted`` (vapour with the gas constant and
  heat capacity of dry air, condensate with its heat capacity).
* **Added** — ``climt_fv.dycore`` (experimental) with
  ``climt_fv.dycore.thermo``, the thermodynamics of dry air, vapour and
  condensate: ``mixture``, ``sigma``, ``pressure_temperature``,
  ``balanced_temperature``, ``latent_heat``, ``enthalpies`` and ``gibbs``.
* **Added** — ``climt_fv.dycore.config``: ``DycoreConfig``, the ``Lattice`` of
  squares, hexagons or a slice that it names, the shifts ``ahead`` and
  ``behind``, the values on the faces ``face_value`` (horizontal) and
  ``level_value`` (vertical), and ``with_ends``.
* **Added** — ``climt_fv.dycore.config``: ``face_mean``, ``layer_mean``,
  ``with_ground`` and ``to_layers``, which give amounts per face or per
  interface to layers.
* **Added** — ``climt_fv.dycore.state``: ``DycoreState``, ``Column`` and
  ``interface_mass``; and ``climt_fv.dycore.energy``: ``kinetic``,
  ``total_energy``, its derivatives ``slopes`` (``Slopes``) and
  ``balanced_heights``.
* **Added** — ``climt_fv.dycore.motion.motion``, the rates of change by adiabatic
  motion on squares or hexagons, hydrostatic or not, for any of the schemes:
  mass, water, momentum and energy are exact in space.
* **Added** — ``climt_fv.dycore.sources``, what a process brings to the air
  (``Sources``, with ``Sources.zero``, ``add`` and ``with_local_wind``), the one
  rule that turns it into rates of change (``source_rates``), and the sources of
  ``condensation``, ``falling`` rain, ``raining_out``, ``leaving`` vapour and
  vapour ``from_ground``; ``Fallen`` is what reaches the ground.
* **Added** — ``climt_fv.dycore.model``, the dycore in time: ``tendency``, the
  Wicker-Skamarock RK3 ``step``, the time-step limit ``max_stable_dt`` and the
  run loop ``run``; and ``climt_fv.dycore.budgets`` with ``totals`` and
  ``Totals``.
* **Added** — ``climt_fv.dycore.cases.slice``, the box cases ``wave``,
  ``hill``, ``density_current`` and ``bubble``, the viscosity of the density
  current, ``diffusion``, and the position of its ``front``.
* **Added** — ``climt_fv.dycore`` exports ``DycoreConfig``, ``DycoreState``,
  ``Column``, ``Planet``, ``Sources``, ``tendency``, ``step``, ``run``,
  ``max_stable_dt``, ``totals``, ``balanced_heights`` and the modules
  ``sources``, ``thermo`` and ``cases``.
* **Added** — ``climt_fv.dycore`` exports ``namespace``, the array module of a
  state, which a process needs to run on NumPy and JAX;
  ``climt_fv.dycore.motion.divergence``, the divergence of fluxes across faces;
  and ``climt_fv.dycore.sources.work_on_winds``, the work of forces on the winds.
* **Changed** — ``climt_fv.dycore``: ``tendency``, ``step`` and ``run`` refuse a
  state or shares of layers whose shapes are not those of the configuration.
  Every field of ``Sources`` must be a scalar or of the layers' shape, and the
  rates given to the constructors must fit the layers: a ``(ny, nx)`` flux used
  to arrive in every layer. ``DycoreConfig.hydrostatic`` must be a bool. A
  bad initial state is reported as such.
* **Added** — ``docs/dycore_box.md``, how to use the box and write a process
  (its code runs in the tests); ``examples/density_current.py``; and the
  package's scores beside the prototype's in ``docs/vertical_slice.md``. Known
  limitation: in the non-hydrostatic model air at rest can start to move by
  itself between extremely uneven layers.
* **Fixed** — ``climt_fv.dycore``: air at rest no longer starts to move where
  the thickness of the layers jumps. The pressure between two layers, which
  pushes along the slope of their interface, was the plain mean of the two; it
  is now linear in mass, so that in balance it is the weight above. Layers of
  equal mass give the same results; with others they change slightly.
* **Fixed** — ``climt_fv.dycore``: a gravity wave no longer grows in air at
  rest below a deep top layer. The entropy between two layers is interpolated
  by height, and the heat that the exchange of mass between layers returns is
  shared by mass; both were shared evenly.
* **Added** — ``climt_fv.benard``, Boussinesq convection between plates in a
  doubly periodic box, hydrostatic or not, dry or with vapour that rains out,
  the Rainy-Benard model of Vallis, Parker and Tobias (2019).
  ``BoussinesqConfig`` holds the grid and the switches, ``BoussinesqParams``
  the physical parameters. ``tendency`` returns a ``BoussinesqState`` whose
  ``BoussinesqLedger`` has every term of the budgets of heat, water and energy,
  the kinetic energy lost to the face values included; the budgets close to
  round-off in space for every scheme. ``project`` removes the ``divergence``
  of a wind exactly for the discrete operators. With ``lower="bulk"`` a bulk
  formula replaces diffusion of b and q at the lower plate. The limiter
  "positive" acts on q only, and the scheme ``weno5js`` is refused, because it
  needs an ``eps`` that the configuration does not hold. Also ``step``,
  ``saturation``, ``kinetic_energy`` and ``potential_energy``.
* **Added** — ``climt_fv.benard.run``, on the shared run loop, and
  ``max_stable_dt``. They raise ``ValueError`` naming a parameter that is out
  of its range, and ``run`` one naming the limits that a step exceeds:
  advection, and diffusion and condensation together. A wind that outgrows the
  step, or a field that is not finite, stops the run with the step's number.
  ``jax.grad`` with respect to the parameters works. ``budget`` returns the
  heat, water and energy that the ledger leaves unexplained, and Nusselt
  numbers, in moist air those of b + gamma q.
* **Changed** — ``climt_fv.benard.max_stable_dt`` and ``run`` refuse infinite
  parameters by name, but for ``tau``, with which it never rains.
* **Added** — ``climt_fv.benard.cases``: ``rolls``, ``box`` and ``rainy``,
  two-dimensional moist convection, and ``REFERENCES``, growth rates, critical
  Rayleigh numbers and Nusselt numbers, each a ``Reference`` with its source.
* **Added** — ``scripts/experiments/benard_equilibrium.py`` runs the
  compressible box of ``cases.pauluis_held`` for days of model time, in blocks
  after which it keeps the whole state, so that a run can stop and go on. Each
  block gives a line with the heat fluxes, the entropy budget and the gaps, and
  ``--table`` prints their means.
* **Added** — ``scripts/experiments/benard_stress_test.py`` runs dry or rainy
  convection with a scheme, hydrostatic or not, and prints a table of the
  kinetic energy that each scheme takes out (in z, and in x and y), the winds,
  the Nusselt numbers and the errors of the budgets.
  ``docs/benard_hierarchy.md`` holds the table for six choices of scheme and
  says what it shows and what it does not. Below the onset of convection a weak
  flow remains with upwind faces, and with the limiter "monotone" on centred
  ones, unless ``extrapolate`` holds "b".
* **Added** — ``walls="extrapolate"`` of ``face_value``, ``mol_tendency`` and
  ``mol_step``: next to a wall the stencil stays, on values extrapolated
  linearly beyond it, and the face values are second order. The default,
  ``walls="lower_order"``, does what it did. With extrapolation the limiter's
  bounds do not hold in the cells at the walls: do not use it for a tracer that
  must not become negative. ``LatLonGrid`` refuses it along the latitudes,
  which end at the poles. Also ``climt_fv.reconstruct.pad_extrapolated``, and
  ``extrapolate`` of a grid's ``pad``.
* **Added** — ``BoussinesqConfig.extrapolate``, the fields ("b", "q", "winds")
  that use it next to the plates. ``("b",)`` removes the weak flow below the
  onset of convection, with upwind faces and with the limiter "monotone", and
  the growth rates then match linear theory. ``--extrapolate`` of
  ``benard_stress_test.py`` does the same.
* **Added** — ``scripts/experiments/benard_heat_flux.py``, the heat flux of
  dry two-dimensional convection against the number of levels. On 24 levels
  the default face values next to the plates make it about 3 too large out of
  8; with "b" and "winds" extrapolated it is within 0.4.
* **Added** — ``climt_fv.face_value`` and ``climt_fv.upwind_value``, the values
  on the faces that the method-of-lines fluxes advect: the mass flux times the
  value is the flux of ``mol_tendency``. Where the mass flux is 0 the value is
  the mean of the two edge values, and on walls it is 0.
* **Added** — ``climt_fv.driver``, the run loop shared by the models: ``run``,
  ``RunResult``, ``check_schedule`` and ``stop_points``.
* **Added** — ``climt_fv.cgrid``, C-grid operators with metrics for Cartesian
  and latitude-longitude grids: ``CGridMetrics`` (``cartesian``, ``latlon``),
  ``to_faces``, ``to_centres``, ``grad_to_faces``, ``divergence``,
  ``corner_vorticity``, ``kinetic_energy``, ``pv_flux``, ``laplacian_vector``
  and ``mask_walls``. On the sphere use the ``dh`` sampling: on ``gl`` the
  kinetic energy and the Laplacian are inaccurate next to the poles, and the
  error grows with resolution. On ``dh`` the Laplacian's error in the row
  next to the pole is bounded but does not vanish for every flow.
* **Added** — ``climt_fv.filters.polar_filter``, a Fourier filter that damps
  short zonal waves poleward of a cut-off latitude on a lat-lon grid. It
  conserves each row's mean, removes variance from the field it is applied to
  and returns float64. Its docstring says which fields of a model to filter.
* **Added** — ``fast_step`` and ``n_substeps`` keywords of ``ws_rk3``: acoustic
  sub-steps inside each stage, with the step flux averaged over the sub-steps
  of the final stage. Without them the results are unchanged.
* **Added** — ``climt_fv.integrate.ws_rk3_substeps``, the number and size of the
  sub-steps in each stage.
* **Added** — ``LatLonGrid.interface_measure``, the areas of the cells' bottom
  and top faces from one radius per interface, for deep-atmosphere geometry.
* **Added** — ``shallow_water.SWGeometry.metrics``, the ``CGridMetrics`` of the
  model's grid.
* **Added** — ``AGENTS.md``, the rules for adding to climt-fv: layers and
  imports, one place for each thing, testing tiers and the refactor rule.
* **Added** — ``docs/horizontal_grids.md``, what latitude-longitude, hexagonal
  and cubed-sphere grids can conserve, derived and checked by
  ``tests/test_docs.py``, which runs the page's code.
* **Added** — ``docs/sphere_gate.md``, tests of the angular-momentum scheme on
  the sphere: the rows next to the poles, the polar filter, noise near the
  grid scale and thin layers. Its code runs in the tests and needs JAX. The
  3-D prototype has the polar filter in both forms, on the velocity and on the
  mass flux with the lost work returned as heat.
* **Added** — flake8 settings in ``setup.cfg``; the code, tests, examples and
  scripts pass them.
* **Added** — a GitHub Actions workflow: lint and the fast tests, with and
  without JAX, on pull requests; the slow tests daily and on demand.
* **Added** — the dycore's equation set (``docs/superpowers/specs``) and sympy
  tests of its reductions and conservation laws. ``docs/dycore_equations.md``
  derives them step by step; its code blocks run in the tests. No model code
  yet.
* **Fixed** — ``LatLonGrid.faces_from_centres`` returns the mean of the wind over
  each face, not its value at one point, and ``courant_x``, ``courant_y`` and
  ``grids`` departure points interpolate the wind at higher order, also next to
  the poles. In a non-divergent flow the air mass of the rows next to the poles
  drifted by 48 % in 12 days at L = 32, and by more at higher resolution; it now
  drifts by 1 % or less with 252 steps or more. Results on the sphere change.
* **Added** — ``validation/``, comparisons with CAM-FV's published tracer
  results for 2-D transport, two 3-D tests of DCMIP 2012 and the terminator
  chemistry test (not in the wheel): reference data, diagnostics, cases, 154
  comparisons and a report. They run with ``pytest -m validation`` only.
* **Changed** — ``shallow_water.run`` steps through ``climt_fv.driver.run``;
  its signature and results are the same. ``shallow_water.RunResult`` is now
  ``climt_fv.driver.RunResult``.
* **Changed** — the shallow-water operators call ``climt_fv.cgrid``; their
  names, signatures and results (to round-off) are the same.
* **Changed** — ``tests`` is a regular package, so ``tests.helpers`` imports
  even when another installed package also ships a ``tests`` package.
* **Fixed** — ``climt_fv.flux.upwind_flux`` with one cell on a bounded axis
  returns its two faces, which carry nothing. It returned an empty array, and
  so did ``mol_tendency``. Results for two or more cells are the same.
* **Added** — ``--rung box-dry|box-dilute|box-full`` of
  ``scripts/experiments/benard_stress_test.py`` runs the compressible Bénard
  box with a scheme, hydrostatic or not, from a state spun up once per rung and
  model (``--spin-up``), and ``--table`` prints the heat that the scheme
  returns, its mixing of vapour and rain in the entropy budget, and the gaps of
  the budgets. ``docs/benard_hierarchy.md`` has the 30 runs and says how to run
  the box: "upwind5" returns least heat in five of the six cases, and
  "centred2" destroys entropy.
* **Added** — the compressible Bénard box takes the dycore's acoustic sub-steps
  (``n_acoustic``) over a slab or a fixed ground, and refuses them between
  plates, where they are unstable with conduction and viscosity.
* **Added** — ``climt_fv.benard.physics``, the processes in the air of the
  compressible Bénard box: ``BoxParams``, ``air_planet``,
  ``saturation_pressure``, ``saturation``, the rain's ``fall_speed`` and
  ``evaporation_rate``, and ``in_air``, which gives the sources of radiation,
  condensation, evaporating and falling rain. Its fitted constants are
  ``FALL_SPEED``, ``FALL_CONTENT``, ``FALL_DENSITY``, ``MIN_CONTENT``,
  ``EVAPORATION``, ``EVAPORATION_CONTENT``, ``EVAPORATION_DENSITY``,
  ``DROP_LATENT_HEAT``, ``DROP_CONDUCTIVITY``, ``FULLER``,
  ``FULLER_EXPONENT``, ``FULLER_VOLUMES``, ``FULLER_MOLAR_MASSES`` and
  ``FULLER_PRESSURE``.
* **Added** — the ground below ``climt_fv.benard.physics``: ``Slab`` with
  ``slab_at`` and ``slab_temperature``, and ``physics``, which adds sensible
  heat, friction and evaporation over a slab, a fixed ground or (dry air only)
  plates to the processes in the air, and returns ``Ground``, what crosses the
  ground and the lid.
* **Added** — ``climt_fv.dycore`` exports ``ahead``, ``behind`` and the module
  ``energy``.
* **Added** — ``climt_fv.benard.box``, the compressible Bénard box: ``BoxConfig``,
  ``BoxState``, ``Ledger``, ``step``, ``run``, ``max_stable_dt`` and ``budget``.
  ``climt_fv.benard`` exports the module ``box`` and ``BoxParams``.
* **Added** — ``climt_fv.benard.entropy``, the entropy budget of the
  compressible Bénard box for dry and "full" air: ``total``, ``terms`` and
  ``Entropy``, what each process brings from outside and what it produces.
  ``BoxConfig(entropy=True)`` adds their time integrals to the ledger and
  ``entropy`` to ``box.budget``; ``box.zero_ledger`` gives the ledger to start
  from. ``climt_fv.benard`` exports the module ``entropy``.
* **Added** — cases of the compressible Bénard box in
  ``climt_fv.benard.cases``: ``compressible_box``, convection over a slab or a
  fixed ground in dry, dilute or "full" air; ``thin_layer``, dry rolls between
  plates that approach the Boussinesq ones, with
  ``superadiabatic_nusselt``; and ``pauluis_held``, the equilibrium of Pauluis
  and Held (2002). ``box.run`` and ``box.max_stable_dt`` refuse plates without
  a ``viscosity``, ``prandtl`` and ``t_lid`` above 0.

0.2.0
-----

* LCS layer, general winds, sponges.

0.1.0
-----

* Validated rotating shallow-water core.
