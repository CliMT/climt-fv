"""Scalar-loop reference reconstructions written directly from spec §5.3."""

import numpy as np

H = 3


def edge_pairs_ref(q1d, scheme, eps=None, p=2):
    q = [float(v) for v in q1d]
    n = len(q) - 2 * H
    qL, qR = np.empty(n), np.empty(n)
    for i in range(n):
        c = i + H  # padded index of cell i
        if scheme == "upwind1":
            qR[i] = qL[i] = q[c]
        elif scheme == "upwind3":
            qR[i] = (-q[c - 1] + 5 * q[c] + 2 * q[c + 1]) / 6
            qL[i] = (2 * q[c - 1] + 5 * q[c] - q[c + 1]) / 6
        elif scheme == "upwind5":
            qR[i] = (2 * q[c - 2] - 13 * q[c - 1] + 47 * q[c] + 27 * q[c + 1] - 3 * q[c + 2]) / 60
            qL[i] = (-3 * q[c - 2] + 27 * q[c - 1] + 47 * q[c] - 13 * q[c + 1] + 2 * q[c + 2]) / 60
        elif scheme.startswith("centred"):
            qL[i] = _face(q, c, scheme)  # face i: between cells i-1 and i
            qR[i] = _face(q, c + 1, scheme)  # face i+1
        else:
            raise ValueError(scheme)
    return qL, qR


def _face(q, k, scheme):
    if scheme == "centred2":
        return (q[k - 1] + q[k]) / 2
    if scheme == "centred4":
        return (7 * (q[k - 1] + q[k]) - (q[k - 2] + q[k + 1])) / 12
    if scheme == "centred6":
        return (37 * (q[k - 1] + q[k]) - 8 * (q[k - 2] + q[k + 1]) + (q[k - 3] + q[k + 2])) / 60
    raise ValueError(scheme)
