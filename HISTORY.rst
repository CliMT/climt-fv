=======
History
=======

Unreleased
----------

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
  to arrive in every layer. ``DycoreConfig.nonhydrostatic`` must be a bool. A
  bad initial state is reported as such.
* **Added** — ``docs/dycore_box.md``, how to use the box and write a process
  (its code runs in the tests); ``examples/density_current.py``; and the
  package's scores beside the prototype's in ``docs/vertical_slice.md``. Known
  limitation: in the non-hydrostatic model air at rest can start to move under a
  lid higher up than 150 hPa.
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
  derives them step by step; its code blocks run in the tests.
* **Changed** — ``shallow_water.run`` steps through ``climt_fv.driver.run``;
  its signature and results are the same. ``shallow_water.RunResult`` is now
  ``climt_fv.driver.RunResult``.
* **Changed** — the shallow-water operators call ``climt_fv.cgrid``; their
  names, signatures and results (to round-off) are the same.
* **Changed** — ``tests`` is a regular package, so ``tests.helpers`` imports
  even when another installed package also ships a ``tests`` package.

0.2.0
-----

* LCS layer, general winds, sponges.

0.1.0
-----

* Validated rotating shallow-water core.
