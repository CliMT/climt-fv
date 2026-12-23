=======
History
=======

Unreleased
----------

* **Added** — ``AGENTS.md``, the rules for adding to climt-fv: layers and
  imports, one place for each thing, testing tiers and the refactor rule.
* **Added** — flake8 settings in ``setup.cfg``; the code, tests, examples and
  scripts pass them.
* **Changed** — ``tests`` is a regular package, so ``tests.helpers`` imports
  even when another installed package also ships a ``tests`` package.
* **Added** — ``fast_step`` and ``n_substeps`` keywords of ``ws_rk3``: acoustic
  sub-steps inside each stage, with the step flux averaged over the sub-steps
  of the final stage. Without them the results are unchanged.
* **Added** — ``climt_fv.integrate.ws_rk3_substeps``, the number and size of the
  sub-steps in each stage.
* **Added** — ``LatLonGrid.interface_measure``, the areas of the cells' bottom
  and top faces from one radius per interface, for deep-atmosphere geometry.
* **Added** — ``climt_fv.filters.polar_filter``, a Fourier filter that damps
  short zonal waves poleward of a cut-off latitude on a lat-lon grid. It
  conserves each row's mean and removes variance.

0.2.0
-----

* LCS layer, general winds, sponges.

0.1.0
-----

* Validated rotating shallow-water core.
