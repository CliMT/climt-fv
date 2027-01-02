"""Edge-value reconstructions from cell means (spec §5.3).

Every kernel takes cell means padded by ``HALO`` cells on each side of the
transport axis and returns the edge pair ``(qL, qR)`` of the n interior
cells: ``qL[i]`` is the value at the west (lower) face of cell i and
``qR[i]`` the value at its east (upper) face.
"""

import numpy as np

from climt_fv._xp import namespace

HALO = 3

# Upwind-biased (odd order): q_R[i] = sum_j c_j * q[i+j]; q_L is the mirror
# image (offset j -> -j). Offsets are relative to cell i.
_UPWIND_R = {
    "upwind1": {0: 1.0},
    "upwind3": {-1: -1 / 6, 0: 5 / 6, 1: 2 / 6},
    "upwind5": {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60},
}

# Centred (even order): value at face k = sum_j c_j * q[k+j], offsets relative
# to cell k (face k lies between cells k-1 and k).
_CENTRED = {
    "centred2": {-1: 1 / 2, 0: 1 / 2},
    "centred4": {-2: -1 / 12, -1: 7 / 12, 0: 7 / 12, 1: -1 / 12},
    "centred6": {
        -3: 1 / 60, -2: -8 / 60, -1: 37 / 60, 0: 37 / 60, 1: -8 / 60, 2: 1 / 60,
    },
}

# WENO5 (spec §5.3): the "coefficient table" of a WENO scheme is its kind.
_WENO5 = {"weno5js": "js", "weno5z": "z"}

SCHEMES = tuple(_UPWIND_R) + tuple(_CENTRED) + tuple(_WENO5) + ("stable2",)


def _combine(q, coeffs, start, count):
    """sum_j c_j * q[..., start + j : start + j + count] (q has the axis last)."""
    return sum(c * q[..., start + j : start + j + count] for j, c in coeffs.items())


def _upwind_pairs(q, coeffs, n):
    qR = _combine(q, coeffs, HALO, n)
    qL = _combine(q, {-j: c for j, c in coeffs.items()}, HALO, n)
    return qL, qR


def _centred_pairs(q, coeffs, n):
    faces = _combine(q, coeffs, HALO, n + 1)  # faces k = 0 .. n
    return faces[..., :-1], faces[..., 1:]


def _weights(xp, betas, d, kind, eps, p, tau):
    """Normalised nonlinear weights omega_k from smoothness indicators.

    The alpha_k are divided by their maximum before normalising, which is
    algebraically identical and keeps sum(alpha) (and its square in
    reverse-mode AD) from overflowing. All divisors are >= eps > 0 or >= 1.
    """
    if kind == "js":
        alphas = [dk / (eps + b) ** 2 for dk, b in zip(d, betas)]
    elif kind == "z":
        if p == 2:
            # tau is the signed difference here; squaring it avoids abs.
            alphas = [dk * (1.0 + tau**2 / (b + eps) ** 2) for dk, b in zip(d, betas)]
        else:
            t = xp.abs(tau)
            alphas = [dk * (1.0 + t / (b + eps)) for dk, b in zip(d, betas)]
    else:
        raise ValueError(f"unknown WENO kind {kind!r}")
    amax = alphas[0]
    for a in alphas[1:]:
        amax = xp.maximum(amax, a)
    alphas = [a / amax for a in alphas]  # amax >= min(d)*(...) > 0
    total = sum(alphas)  # >= 1
    return [a / total for a in alphas]


def _weno5_face(xp, a, b, c, d_, e, kind, eps, p):
    """WENO5 value at the downwind face of the cell holding ``c`` for the
    stencil (a, b, c, d_, e) = (q[i-2], ..., q[i+2])."""
    p0 = (2 * a - 7 * b + 11 * c) / 6
    p1 = (-b + 5 * c + 2 * d_) / 6
    p2 = (2 * c + 5 * d_ - e) / 6
    b0 = 13 / 12 * (a - 2 * b + c) ** 2 + 1 / 4 * (a - 4 * b + 3 * c) ** 2
    b1 = 13 / 12 * (b - 2 * c + d_) ** 2 + 1 / 4 * (b - d_) ** 2
    b2 = 13 / 12 * (c - 2 * d_ + e) ** 2 + 1 / 4 * (3 * c - 4 * d_ + e) ** 2
    w0, w1, w2 = _weights(xp, (b0, b1, b2), (0.1, 0.6, 0.3), kind, eps, p, b0 - b2)
    # Written as c + sum w_k (p_k - c) so a constant field is reproduced exactly.
    return c + w0 * (p0 - c) + w1 * (p1 - c) + w2 * (p2 - c)


def _weno3_face(xp, b, c, d_, kind, eps, p):
    """WENO3 value at the downwind face for the stencil (q[i-1], q[i], q[i+1])."""
    p0 = (-b + 3 * c) / 2
    p1 = (c + d_) / 2
    b0 = (c - b) ** 2
    b1 = (d_ - c) ** 2
    w0, w1 = _weights(xp, (b0, b1), (1 / 3, 2 / 3), kind, eps, p, b0 - b1)
    return c + w0 * (p0 - c) + w1 * (p1 - c)


def _shifted(q, n):
    """Views q[i+j] of the n interior cells for j = -3..3 (axis last)."""
    return {j: q[..., HALO + j : HALO + j + n] for j in range(-HALO, HALO + 1)}


def _weno5_pairs(q, kind, n, eps, p):
    xp = namespace(q)
    s = _shifted(q, n)
    qR = _weno5_face(xp, s[-2], s[-1], s[0], s[1], s[2], kind, eps, p)
    qL = _weno5_face(xp, s[2], s[1], s[0], s[-1], s[-2], kind, eps, p)
    return qL, qR


def _weno3_pair(q, *, axis, kind, eps, p):
    """WENO3 edge pair ``(qL, qR)`` of the interior cells of padded ``q``.

    Same input/output shapes as ``edge_pairs``; ``kind`` is "js" or "z".
    """
    xp = namespace(q)
    qm = xp.moveaxis(q, axis, -1)
    n = qm.shape[-1] - 2 * HALO
    s = _shifted(qm, n)
    qR = _weno3_face(xp, s[-1], s[0], s[1], kind, eps, p)
    qL = _weno3_face(xp, s[1], s[0], s[-1], kind, eps, p)
    return xp.moveaxis(qL, -1, axis), xp.moveaxis(qR, -1, axis)


_UPWIND_ORDER = ("upwind1", "upwind3", "upwind5")  # index = half-width
_CENTRED_ORDER = (None, "centred2", "centred4", "centred6")  # index = half-width


def _select_where(xp, cands, h):
    """cands[h] chosen elementwise by the static int array h (values 0..len-1).

    Every candidate is finite, so unselected branches cannot poison gradients."""
    out = cands[0]
    for k in range(1, len(cands)):
        out = xp.where(h == k, cands[k], out)
    return out


def _select_per_cell(xp, cands, open_cells, hs):
    """Per-cell choice among candidate pairs indexed by half-width 0..hs."""
    from climt_fv.stencil import cell_half_width

    h = np.minimum(cell_half_width(open_cells), hs)
    qL = _select_where(xp, [c[0] for c in cands], h)
    qR = _select_where(xp, [c[1] for c in cands], h)
    return qL, qR


def _centred_reduced(xp, qm, scheme, n, open_cells):
    """Per-face centred orders 2*h with q̄ at closed faces (h = 0)."""
    from climt_fv.stencil import edge_half_widths

    hs = _CENTRED_ORDER.index(scheme)
    hL, hR = edge_half_widths(open_cells)
    hL, hR = np.minimum(hL, hs), np.minimum(hR, hs)
    q0 = qm[..., HALO : HALO + n]
    candL, candR = [q0], [q0]
    for s in _CENTRED_ORDER[1 : hs + 1]:
        fL, fR = _centred_pairs(qm, _CENTRED[s], n)
        candL.append(fL)
        candR.append(fR)
    return _select_where(xp, candL, hL), _select_where(xp, candR, hR)


def stable_jump(jump, is_open, *, axis):
    """A fifth-order jump on the faces along ``axis``, with the sign of the plain one and no larger.

    ``jump`` holds the plain differences x of the cells on either side of each face, in the units of the field.
    ``is_open`` is True on the faces that are open, and broadcasts to ``jump``. The result, in the same units, is
    (6 x_0 − 4 (x_−1 + x_1) + x_−2 + x_2)/30, clipped to lie between 0 and x_0. This is the jump between what the
    fifth-order upwind values of either side give. A difference at or beyond a closed face counts as the last one before
    it. The stencil wraps round at the ends of ``axis``, as a periodic axis does. On an axis with walls the end faces
    are closed, so that nothing is read across them."""
    xp = namespace(jump, is_open)
    is_open = xp.broadcast_to(is_open, xp.shape(jump))

    def beyond(way):
        """The differences one and two faces away, on the side that ``way`` = 1 (lower) or −1 (upper) gives."""
        first = xp.roll(is_open, way, axis)
        near = xp.where(first, xp.roll(jump, way, axis), jump)
        return near, xp.where(first & xp.roll(is_open, 2 * way, axis), xp.roll(jump, 2 * way, axis), near)

    (near_below, far_below), (near_above, far_above) = beyond(1), beyond(-1)
    smooth = (6.0 * jump - 4.0 * (near_below + near_above) + far_below + far_above) / 30.0
    return xp.clip(smooth, xp.minimum(jump, 0.0), xp.maximum(jump, 0.0))


def _stable_pairs(xp, qm, n, open_cells):
    """The mean of the two cells beside a face less half their ``stable_jump``, upwind of a flux; q̄ at closed faces."""
    jump = qm[..., 1:] - qm[..., :-1]           # on the faces −2 .. n + 2; face k lies between cells k − 1 and k
    is_open = True
    if open_cells is not None:
        # Faces beyond the interior count only as long as all from the interior to them are open, which is what
        # ``open_cells`` holds for the cells at the ends.
        first, last = open_cells.left[..., :1], open_cells.right[..., -1:]
        is_open = np.concatenate([first >= 3, first >= 2, open_cells.left > 0, last >= 1, last >= 2, last >= 3],
                                 axis=-1)
    half = 0.5 * (jump - stable_jump(jump, is_open, axis=-1))[..., 2 : n + 3]      # on the faces 0 .. n
    if open_cells is not None:
        half = xp.where(is_open[..., 2 : n + 3], half, 0.0)
    q0 = qm[..., HALO : HALO + n]
    return q0 - half[..., :-1], q0 + half[..., 1:]


def pad_extrapolated(q, *, axis=-1):
    """``q`` with ``HALO`` cells added on both sides of ``axis``, on the straight line through the last two cells.

    With one cell there is no line, and the added cells repeat it. ``edge_pairs`` of the result with
    ``open_cells=None`` is second order next to the ends."""
    xp = namespace(q)
    qm = xp.moveaxis(q, axis, -1)
    first, last = qm[..., :1], qm[..., -1:]
    if qm.shape[-1] == 1:
        below = above = xp.zeros_like(first)
    else:
        below, above = first - qm[..., 1:2], last - qm[..., -2:-1]
    padded = xp.concatenate([first + m * below for m in range(HALO, 0, -1)] + [qm]
                            + [last + m * above for m in range(1, HALO + 1)], axis=-1)
    return xp.moveaxis(padded, -1, axis)


def edge_pairs(q, scheme, *, axis=-1, open_cells=None, eps=None, p=2):
    """Edge pair ``(qL, qR)`` of the interior cells of ``q`` along ``axis``.

    ``q`` is padded by ``HALO`` cells on each side of ``axis`` (length n+6);
    the outputs have length n there. ``scheme`` is one of ``SCHEMES``.
    ``open_cells`` (a ``stencil.OpenCells``, cell axis last) lowers the
    order near closed faces (spec §5.4): upwind 5/3/1 and WENO5/WENO3/upwind1
    per cell, centred 6/4/2 per face with q̄ itself at a closed face. Orders
    are capped at the requested scheme's, so they are never raised. With
    ``open_cells=None`` no selection is done at all.

    ``"stable2"``: upwind of a flux the value at a face is the mean of the two
    cells less half their ``stable_jump``, ½(q_i + q_{i+1}) ∓ ½J(Δq). It is of
    second order at most, with a dissipation of fifth order. At a closed face
    it is q̄, and the jumps beside it read nothing beyond.

    WENO schemes: ``"weno5js"`` requires ``eps`` (units of q², spec §5.3);
    ``"weno5z"`` uses ``eps`` only as a division guard (default 1e-40) and
    ``p`` in {1, 2} (p = 2 is smooth in q).
    """
    xp = namespace(q)
    qm = xp.moveaxis(q, axis, -1)
    n = qm.shape[-1] - 2 * HALO
    if scheme in _UPWIND_R:
        if open_cells is None:
            qL, qR = _upwind_pairs(qm, _UPWIND_R[scheme], n)
        else:
            hs = _UPWIND_ORDER.index(scheme)
            cands = [_upwind_pairs(qm, _UPWIND_R[s], n) for s in _UPWIND_ORDER[: hs + 1]]
            qL, qR = _select_per_cell(xp, cands, open_cells, hs)
    elif scheme in _CENTRED:
        if open_cells is None:
            qL, qR = _centred_pairs(qm, _CENTRED[scheme], n)
        else:
            qL, qR = _centred_reduced(xp, qm, scheme, n, open_cells)
    elif scheme in _WENO5:
        kind = _WENO5[scheme]
        if eps is None:
            if kind == "js":
                raise ValueError("weno5js requires eps (units of q^2); see spec §5.3")
            eps = 1e-40
        if kind == "z" and p not in (1, 2):
            raise ValueError(f"weno5z p must be 1 or 2, got {p!r}")
        qL, qR = _weno5_pairs(qm, kind, n, eps, p)
        if open_cells is not None:
            s = _shifted(qm, n)
            w3 = (
                _weno3_face(xp, s[1], s[0], s[-1], kind, eps, p),
                _weno3_face(xp, s[-1], s[0], s[1], kind, eps, p),
            )
            cands = [(s[0], s[0]), w3, (qL, qR)]
            qL, qR = _select_per_cell(xp, cands, open_cells, 2)
    elif scheme == "stable2":
        qL, qR = _stable_pairs(xp, qm, n, open_cells)
    else:
        raise ValueError(f"unknown reconstruction scheme {scheme!r}; expected one of {SCHEMES}")
    return xp.moveaxis(qL, -1, axis), xp.moveaxis(qR, -1, axis)
