=======
History
=======

Unreleased
----------

* **Added** — ``AGENTS.md``, the rules for adding to climt-fv: layers and
  imports, one place for each thing, testing tiers and the refactor rule.
* **Added** — ``climt_fv.driver``, the run loop shared by the models: ``run``,
  ``RunResult``, ``check_schedule`` and ``stop_points``.
* **Added** — ``climt_fv.cgrid``, C-grid operators with metrics for Cartesian
  and latitude-longitude grids: ``CGridMetrics`` (``cartesian``, ``latlon``),
  ``to_faces``, ``to_centres``, ``grad_to_faces``, ``divergence``,
  ``corner_vorticity``, ``kinetic_energy``, ``pv_flux``, ``laplacian_vector``
  and ``mask_walls``. On the sphere use the ``dh`` sampling: on ``gl`` the
  kinetic energy and the Laplacian are inaccurate next to the poles, and the
  error grows with resolution.
* **Added** — ``shallow_water.SWGeometry.metrics``, the ``CGridMetrics`` of the
  model's grid.
* **Added** — flake8 settings in ``setup.cfg``; the code, tests, examples and
  scripts pass them.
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
