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
