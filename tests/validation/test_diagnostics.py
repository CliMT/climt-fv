"""Analytic checks of validation.diagnostics (spec §5.4).

Equation numbers are those of Lauritzen et al. (2012), GMD 5, 887-901 (LSPT2012).
"""

from pathlib import Path

import numpy as np
import pytest

from climt_fv.grids.latlon import LatLonGrid
from validation.diagnostics import (
    convergence_rate,
    filament_lf,
    minimal_resolution,
    normalised_norms,
    phi_extrema,
    read_conv_file,
)

CONV = Path(__file__).resolve().parents[2] / "validation" / "reference" / "lauritzen2014" / "conv" / "data"
TAUS = np.round(np.arange(0.1, 0.9 + 1e-9, 0.05), 2)


def _cosine_bells_l32():
    """Cosine bells, LSPT2012 eqs. (10)-(11), b = 0.1, c = 0.9, r = 1/2, on the L = 32 GL grid."""
    grid = LatLonGrid.from_sampling("gl", 32)
    lat, lon = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    q0 = np.full(lon.shape, 0.1)
    for lc in (5 * np.pi / 6, 7 * np.pi / 6):
        ri = np.arccos(np.clip(np.cos(lat) * np.cos(lon - lc), -1.0, 1.0))
        q0 = np.where(ri < 0.5, 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ri / 0.5)), q0)
    return q0, np.broadcast_to(grid.cell_measure, q0.shape)


def test_norms_zero_for_exact():
    q0, area = _cosine_bells_l32()
    n = normalised_norms(q0, q0, area)
    assert n == {"l1": 0.0, "l2": 0.0, "linf": 0.0}


def test_norms_scaled_field():
    q0, area = _cosine_bells_l32()
    n = normalised_norms(1.1 * q0, q0, area)
    for k in ("l1", "l2", "linf"):
        np.testing.assert_allclose(n[k], 0.1, rtol=1e-12)


def test_norms_area_weighting():
    n = normalised_norms(np.array([2.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, 3.0]))
    assert n["l1"] == pytest.approx(0.25, rel=1e-14)


def test_norms_reject_zero_exact():
    with pytest.raises(ValueError):
        normalised_norms(np.ones(3), np.zeros(3), np.ones(3))


def test_phi_extrema_signs():
    q0 = np.linspace(0.1, 1.0, 10)
    q = q0.copy()
    q[-1] = 0.9
    pmin, pmax = phi_extrema(q, q0)
    assert pmin == 0.0
    np.testing.assert_allclose(pmax, -1.0 / 9.0, rtol=1e-12)


def test_phi_rejects_constant_q0():
    with pytest.raises(ValueError):
        phi_extrema(np.ones(4), np.full(4, 0.5))


def test_filament_exact_is_100():
    q0, area = _cosine_bells_l32()
    lf = filament_lf(q0, q0, area, TAUS)
    np.testing.assert_array_equal(lf, 100.0)


def test_filament_scaled():
    q0, area = _cosine_bells_l32()
    q = 0.1 + 0.5 * (q0 - 0.1)
    lf = filament_lf(q, q0, area, TAUS)
    expected = np.array(
        [100.0 * (area[q >= t].sum() / area[q0 >= t].sum()) for t in TAUS]
    )
    np.testing.assert_allclose(lf, expected, rtol=1e-12)
    assert lf[-1] == 0.0  # 0.1 + 0.5*0.9 = 0.55 < 0.9


def test_filament_ignores_rounding_at_the_threshold():
    """The lowest threshold is the bells' background, so a loss of 1e-16 there is rounding; 1e-9 is a real loss."""
    q0, area = _cosine_bells_l32()
    np.testing.assert_array_equal(filament_lf(q0 - 4e-16, q0, area, TAUS), 100.0)
    assert filament_lf(q0 - 1e-9, q0, area, [0.1])[0] < 50.0


def test_filament_empty_reference_is_nan():
    lf = filament_lf(np.ones(3), np.zeros(3), np.ones(3), [0.5])
    assert np.isnan(lf[0])


def test_rate_recovers_power_law():
    dl = np.array([2.0, 1.0, 0.5])
    assert convergence_rate(dl, 3.0 * dl**2) == pytest.approx(2.0, rel=1e-12)


def test_rate_on_camfv_files_reported():
    dl, l2, linf = read_conv_file(CONV / "conv-CAM-FV-sp-gs-cfl0.2.dat")
    assert convergence_rate(dl, l2) == pytest.approx(1.58, abs=0.01)
    assert convergence_rate(dl, linf) == pytest.approx(1.23, abs=0.01)


def test_minimal_resolution_interpolates():
    dm = minimal_resolution(np.array([2.0, 1.0]), np.array([0.066, 0.0165]))
    np.testing.assert_allclose(dm, np.sqrt(2.0), rtol=1e-3)


def test_minimal_resolution_never_crosses():
    assert np.isnan(minimal_resolution(np.array([2.0, 1.0]), np.array([0.5, 0.2])))
