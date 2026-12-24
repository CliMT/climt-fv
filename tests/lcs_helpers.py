"""Measurement helpers for the LCS wave gates (tests/test_lcs_wave_gates.py)."""

import numpy as np


def centroid_x(field, x):
    """x-centroid Σᵢ xᵢwᵢ/Σᵢ wᵢ of ``field``, where wᵢ is ``field`` summed over
    every axis but the last (the x axis) and ``x`` holds the column
    positions. The weights are used as given, so pass a positive field
    (p of a single-signed packet, v²) or accept that signed lobes cancel."""
    field = np.asarray(field, dtype=np.float64)
    w = field.reshape(-1, field.shape[-1]).sum(axis=0)
    x = np.asarray(x, dtype=np.float64)
    if w.shape != x.shape:
        raise ValueError(f"field has {w.size} columns but x has {x.size} positions")
    return float(np.sum(w * x) / np.sum(w))


def efold_fit(profile, coord):
    """Least-squares e-folding scale L of profile ∝ e^{−coord/L}: the fit of
    ln(profile) = a − coord/L, returning L (in the units of ``coord``).

    For a Gaussian profile ∝ e^{−y²/2R²}, pass coord = y²/2; the result is R².
    Every profile value must be > 0."""
    profile = np.asarray(profile, dtype=np.float64)
    coord = np.asarray(coord, dtype=np.float64)
    if profile.shape != coord.shape or profile.size < 2:
        raise ValueError("profile and coord need the same shape and at least 2 points")
    if not np.all(profile > 0):
        raise ValueError("efold_fit needs a positive profile")
    slope = np.polyfit(coord, np.log(profile), 1)[0]
    return -1.0 / slope
