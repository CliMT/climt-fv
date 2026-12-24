=======
History
=======

Unreleased
----------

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
* **Added** — ``climt_fv.benard.cases``: ``rolls``, ``box`` and ``rainy``,
  two-dimensional moist convection, and ``REFERENCES``, growth rates, critical
  Rayleigh numbers and Nusselt numbers, each a ``Reference`` with its source.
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

0.2.0
-----

* LCS layer, general winds, sponges.

0.1.0
-----

* Validated rotating shallow-water core.
