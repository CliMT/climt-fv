"""Scalar-loop reference limiters written directly from spec §5.5."""

import numpy as np

H = 3


def _pmin(qb, a, r):
    dq, q6 = r - a, 6.0 * (qb - 0.5 * (a + r))
    m = min(a, r)
    if q6 < 0:
        xi = (dq + q6) / (2 * q6)
        if 0 < xi < 1:
            m = min(m, a + (dq + q6) ** 2 / (4 * q6))
    return m


def parabola_minimum_ref(qbar, qL, qR):
    return np.array([_pmin(float(a), float(b), float(c)) for a, b, c in zip(qbar, qL, qR)])


def positive_parabola_ref(qbar, qL, qR):
    outL, outR = np.array(qL, dtype=float), np.array(qR, dtype=float)
    for i, (qb, a, r) in enumerate(zip(qbar, qL, qR)):
        if qb <= 0:
            outL[i] = outR[i] = qb
            continue
        m = _pmin(qb, a, r)
        if m < 0:
            t = qb / (qb - m)
            outL[i], outR[i] = qb + t * (a - qb), qb + t * (r - qb)
    return outL, outR


def clip_edges_to_neighbours_ref(q, qL, qR):
    n = len(q) - 2 * H
    outL, outR = np.array(qL, dtype=float), np.array(qR, dtype=float)
    for i in range(n):
        c = i + H
        outR[i] = min(max(qR[i], min(q[c], q[c + 1])), max(q[c], q[c + 1]))
        outL[i] = min(max(qL[i], min(q[c - 1], q[c])), max(q[c - 1], q[c]))
    return outL, outR


def ppm_monotone_ref(qbar, qL, qR):
    outL, outR = np.array(qL, dtype=float), np.array(qR, dtype=float)
    for i, (qb, a, r) in enumerate(zip(qbar, qL, qR)):
        dq, q6 = r - a, 6.0 * (qb - 0.5 * (a + r))
        if (r - qb) * (qb - a) <= 0:
            outL[i] = outR[i] = qb
        elif dq * q6 > dq * dq:
            outL[i] = 3 * qb - 2 * r
        elif -dq * dq > dq * q6:
            outR[i] = 3 * qb - 2 * a
    return outL, outR


def _cut(own, *others):
    """``own`` cut to the smallest of itself and the others in its own direction, 0 where a sign differs."""
    if own > 0:
        return max(min(own, *others), 0.0)
    if own < 0:
        return min(max(own, *others), 0.0)
    return 0.0


def colella_sekora_ref(q, qL, qR, C=1.25):
    """The three steps of the design 2026-12-25-peak-limiter, one cell at a time."""
    def D(i):
        return q[i - 1] - 2 * q[i] + q[i + 1]

    def face(f, i):  # between cells i and i + 1
        if min(q[i], q[i + 1]) <= f <= max(q[i], q[i + 1]):
            return f
        curvature = 3 * (q[i] + q[i + 1] - 2 * f)
        return (q[i] + q[i + 1]) / 2 - _cut(curvature, C * D(i), C * D(i + 1)) / 6

    outL, outR = np.array(qL, dtype=float), np.array(qR, dtype=float)
    for k in range(len(q) - 2 * H):
        i = k + H
        minus, plus = face(qL[k], i - 1) - q[i], face(qR[k], i) - q[i]
        if minus * plus >= 0 or (q[i + 1] - q[i]) * (q[i] - q[i - 1]) <= 0:
            own = 6 * (minus + plus)
            factor = _cut(own, C * D(i - 1), C * D(i), C * D(i + 1)) / own if own else 0.0
            minus, plus = factor * minus, factor * plus
        elif abs(minus) > 2 * abs(plus):
            minus = -2 * plus
        elif abs(plus) > 2 * abs(minus):
            plus = -2 * minus
        outL[k], outR[k] = q[i] + minus, q[i] + plus
    return outL, outR
