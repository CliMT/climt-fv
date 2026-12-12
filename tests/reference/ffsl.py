"""Scalar reference for the FFSL swept flux (walks cells one by one)."""

import math


def _qhat(qbar, qL, qR, alpha, from_right):
    q6 = 6.0 * (qbar - 0.5 * (qL + qR))
    dq = qR - qL
    if from_right:
        return qR - 0.5 * alpha * (dq - q6 * (1.0 - 2.0 * alpha / 3.0))
    return qL + 0.5 * alpha * (dq + q6 * (1.0 - 2.0 * alpha / 3.0))


def swept_flux_ref(qbar, qL, qR, courant, mu, *, periodic):
    """1-D swept flux; ``courant`` has n faces (periodic) or n+1 (bounded)."""
    n = len(qbar)
    out = []
    for k in range(len(courant)):
        c = float(courant[k])
        if not periodic and (k == 0 or k == n):
            out.append(0.0)
            continue
        whole = int(math.floor(abs(c)))
        alpha = abs(c) - whole
        total = 0.0
        if c >= 0:
            j = k - 1
            for _ in range(whole):
                total += qbar[j % n] * mu[j % n]
                j -= 1
            j %= n
            total += alpha * mu[j] * _qhat(qbar[j], qL[j], qR[j], alpha, True)
            out.append(total)
        else:
            j = k
            for _ in range(whole):
                total += qbar[j % n] * mu[j % n]
                j += 1
            j %= n
            total += alpha * mu[j] * _qhat(qbar[j], qL[j], qR[j], alpha, False)
            out.append(-total)
    return out


def swept_flux_mass_ref(qbar, qL, qR, m, mass_flux, *, periodic, max_whole_cells=0, whole_cells=None):
    """1-D tracer flux from a mass flux (FFSL mode 2), walking upwind cell by cell.

    Whole cells are taken while their summed mass stays strictly below |F^m|
    (at most ``max_whole_cells``), or exactly ``whole_cells[k]`` of them. On a
    bounded row the walk stops one cell before the wall; the last cell is the
    partial one, with α = (|F^m| − Σ m_j)/m_{j*} clipped to [0, 1]."""
    n = len(qbar)
    out = []
    for k in range(len(mass_flux)):
        if not periodic and (k == 0 or k == n):
            out.append(0.0)
            continue
        F = float(mass_flux[k])
        a = abs(F)
        pos = F >= 0
        step = -1 if pos else 1
        j = k - 1 if pos else k
        if periodic:
            cap = n - 1
        else:
            cap = (k if pos else n - k) - 1
        limit = cap if whole_cells is None else min(int(whole_cells[k]), cap)
        if whole_cells is None:
            limit = min(limit, max_whole_cells)
        cum = 0.0
        total = 0.0
        taken = 0
        while taken < limit and (whole_cells is not None or cum + m[j % n] < a):
            cum += m[j % n]
            total += m[j % n] * qbar[j % n]
            taken += 1
            j += step
        j %= n
        rem = a - cum
        alpha = min(max(rem / m[j], 0.0), 1.0)
        total += rem * _qhat(qbar[j], qL[j], qR[j], alpha, pos)
        out.append(total if pos else -total)
    return out
