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
        elif scheme in ("weno5js", "weno5z"):
            kind = "js" if scheme == "weno5js" else "z"
            return weno_ref(q1d, kind, 1e-40 if eps is None else eps, p)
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


def weno_ref(q1d, kind, eps, p=2, order=5):
    """Scalar-loop WENO5/WENO3 (kind "js" or "z"), straight from spec §5.3."""
    q = [float(v) for v in q1d]
    n = len(q) - 2 * H
    qL, qR = np.empty(n), np.empty(n)
    for i in range(n):
        c = i + H
        if order == 5:
            qR[i] = _weno5_point(q[c - 2], q[c - 1], q[c], q[c + 1], q[c + 2], kind, eps, p)
            qL[i] = _weno5_point(q[c + 2], q[c + 1], q[c], q[c - 1], q[c - 2], kind, eps, p)
        else:
            qR[i] = _weno3_point(q[c - 1], q[c], q[c + 1], kind, eps, p)
            qL[i] = _weno3_point(q[c + 1], q[c], q[c - 1], kind, eps, p)
    return qL, qR


def _omega(beta, d, tau, kind, eps, p):
    if kind == "js":
        alpha = [dk / (eps + bk) ** 2 for dk, bk in zip(d, beta)]
    else:
        alpha = [dk * (1 + (tau / (bk + eps)) ** p) for dk, bk in zip(d, beta)]
    s = sum(alpha)
    return [a / s for a in alpha]


def _weno5_point(qm2, qm1, q0, qp1, qp2, kind, eps, p):
    cand = [
        (2 * qm2 - 7 * qm1 + 11 * q0) / 6,
        (-qm1 + 5 * q0 + 2 * qp1) / 6,
        (2 * q0 + 5 * qp1 - qp2) / 6,
    ]
    beta = [
        13 / 12 * (qm2 - 2 * qm1 + q0) ** 2 + 1 / 4 * (qm2 - 4 * qm1 + 3 * q0) ** 2,
        13 / 12 * (qm1 - 2 * q0 + qp1) ** 2 + 1 / 4 * (qm1 - qp1) ** 2,
        13 / 12 * (q0 - 2 * qp1 + qp2) ** 2 + 1 / 4 * (3 * q0 - 4 * qp1 + qp2) ** 2,
    ]
    w = _omega(beta, (0.1, 0.6, 0.3), abs(beta[0] - beta[2]), kind, eps, p)
    return sum(wk * ck for wk, ck in zip(w, cand))


def _weno3_point(qm1, q0, qp1, kind, eps, p):
    cand = [(-qm1 + 3 * q0) / 2, (q0 + qp1) / 2]
    beta = [(q0 - qm1) ** 2, (qp1 - q0) ** 2]
    w = _omega(beta, (1 / 3, 2 / 3), abs(beta[0] - beta[1]), kind, eps, p)
    return sum(wk * ck for wk, ck in zip(w, cand))
