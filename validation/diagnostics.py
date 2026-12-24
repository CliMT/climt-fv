"""Field diagnostics of the transport test suite (spec §5.4).

Definitions follow Lauritzen, Skamarock, Prather and Taylor (2012), "A standard
test case suite for two-dimensional linear transport on the sphere", GMD 5,
887-901 (LSPT2012). Equation numbers below are that paper's. NumPy, float64.
"""

from pathlib import Path

import numpy as np


def _f64(x):
    return np.asarray(x, dtype=np.float64)


def normalised_norms(q, q_exact, area):
    """Normalised standard errors of LSPT2012 Appendix A (Williamson et al. 1992):

        l1   = I[|q − q_T|] / I[|q_T|]
        l2   = (I[(q − q_T)²] / I[q_T²])^½
        linf = max|q − q_T| / max|q_T|

    with I[f] = Σ area·f the discrete global integral. Appendix A's equations are
    unnumbered; LSPT2012 reports only l2 and linf. l1 is not defined in LSPT2012;
    it has the same form as in Williamson et al. (1992).
    Raises ValueError if q_exact is identically zero (normalisation undefined).
    """
    q, qe = _f64(q), _f64(q_exact)
    a = np.broadcast_to(_f64(area), qe.shape)
    if not np.any(qe != 0.0):
        raise ValueError("exact field is identically zero; normalised norms undefined")
    d = q - qe
    return {
        "l1": float(np.sum(a * np.abs(d)) / np.sum(a * np.abs(qe))),
        "l2": float(np.sqrt(np.sum(a * d**2) / np.sum(a * qe**2))),
        "linf": float(np.max(np.abs(d)) / np.max(np.abs(qe))),
    }


def phi_extrema(q, q0):
    """Unboundedness diagnostics of LSPT2012 Appendix A (unnumbered):

        φmin = (min q − min q_T) / Δφ0,   φmax = (max q − max q_T) / Δφ0,

    Δφ0 = max q0 − min q0. Here q0 serves as both q_T and the initial field (the
    test flows return to their initial state at t = T, LSPT2012 eq. 23).
    Raises ValueError if q0 is constant (Δφ0 = 0).
    """
    q, q0 = _f64(q), _f64(q0)
    lo, hi = float(np.min(q0)), float(np.max(q0))
    if hi == lo:
        raise ValueError("q0 is constant; φmin/φmax normalisation undefined")
    return (float(np.min(q)) - lo) / (hi - lo), (float(np.max(q)) - hi) / (hi - lo)


THRESHOLD_ROUNDING = 1e-12  # far above the rounding of a run (some 1e-16), far below any error of the schemes


def filament_lf(q, q0, area, taus):
    """Filament preservation diagnostic, LSPT2012 eqs. (27)-(30):

        A(τ, f) = Σ_{k : f_k ≥ τ} area_k              (eqs. 27-29)
        ℓ_f(τ)  = 100 · A(τ, q) / A(τ, q0)             (eq. 30)

    Where A(τ, q0) = 0, eq. (30) sets ℓ_f = 0; we return NaN instead so that an
    undefined value cannot be mistaken for total filament loss.

    Cells within ``THRESHOLD_ROUNDING`` below τ count as reaching it. The test's lowest threshold, 0.1, is also the
    background value of its cosine bells, where the last digit of a run would otherwise decide the score.
    """
    q, q0 = _f64(q), _f64(q0)
    a = np.broadcast_to(_f64(area), q0.shape)
    out = np.empty(len(taus))
    for i, t in enumerate(np.asarray(taus, dtype=np.float64) - THRESHOLD_ROUNDING):
        a0 = np.sum(a[q0 >= t])
        out[i] = 100.0 * (np.sum(a[q >= t]) / a0) if a0 > 0.0 else np.nan
    return out


def convergence_rate(dlambda_deg, err):
    """Rate K of LSPT2012 eq. (26), log(l) = A − K log(Δλ), sign-flipped so that
    err ∝ Δλ^K gives K > 0: the least-squares slope of log err on log Δλ over all points."""
    x, y = np.log(_f64(dlambda_deg)), np.log(_f64(err))
    return float(np.polyfit(x, y, 1)[0])


def minimal_resolution(dlambda_deg, l2, threshold=0.033):
    """"Minimal" resolution Δλ_m of LSPT2012 Sect. 3.2: the Δλ at which l2 = 0.033,
    by linear interpolation in log Δλ–log l2 between the first bracketing pair
    (points taken coarsest first). NaN if l2 never crosses the threshold."""
    dl, e = _f64(dlambda_deg), _f64(l2)
    order = np.argsort(dl)[::-1]
    dl, e = np.log(dl[order]), np.log(e[order])
    lt = np.log(threshold)
    for i in range(len(dl) - 1):
        if (e[i] - lt) * (e[i + 1] - lt) <= 0.0 and e[i] != e[i + 1]:
            w = (lt - e[i]) / (e[i + 1] - e[i])
            return float(np.exp(dl[i] + w * (dl[i + 1] - dl[i])))
    return float("nan")


def read_conv_file(path):
    """Read a CAM-FV convergence file of the Lauritzen et al. (2014) supplement
    (conv/data/conv-*.dat): columns Δλ [deg], l2, linf."""
    d = np.loadtxt(Path(path), dtype=np.float64, ndmin=2)
    return d[:, 0], d[:, 1], d[:, 2]
