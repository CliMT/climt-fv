=======
History
=======

Unreleased
----------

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
* **Added** — flake8 settings in ``setup.cfg``; the code, tests, examples and
  scripts pass them.
* **Added** — a GitHub Actions workflow: lint and the fast tests, with and
  without JAX, on pull requests; the slow tests daily and on demand.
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

0.2.0
-----

* LCS layer, general winds, sponges.

0.1.0
-----

* Validated rotating shallow-water core.
