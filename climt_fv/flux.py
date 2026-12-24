"""Face fluxes from edge pairs and their divergence (spec §5.2, §5.6.1)."""

import numpy as np

from climt_fv._xp import namespace


def upwind_flux(qL, qR, mass_flux, *, axis=-1, periodic):
    """Upwind face flux F_k = max(M,0)·qR[k−1] + min(M,0)·qL[k].

    ``qL``/``qR`` are the edge values of the n cells along ``axis``;
    ``mass_flux`` lives on the faces (n on a periodic axis, n+1 on a bounded
    one). On a bounded axis faces 0 and n are walls and carry exactly 0."""
    xp = namespace(qL, qR, mass_flux)
    L = xp.moveaxis(qL, axis, -1)
    R = xp.moveaxis(qR, axis, -1)
    M = xp.moveaxis(mass_flux, axis, -1)
    if periodic:
        up_plus = xp.roll(R, 1, axis=-1)  # qR[k-1], face 0 takes cell n-1
        F = xp.maximum(M, 0.0) * up_plus + xp.minimum(M, 0.0) * L
    else:
        Mi = M[..., 1:-1]
        inner = xp.maximum(Mi, 0.0) * R[..., :-1] + xp.minimum(Mi, 0.0) * L[..., 1:]
        zero = xp.zeros_like(inner, shape=inner.shape[:-1] + (1,))  # inner is empty if there is one cell
        F = xp.concatenate([zero, inner, zero], axis=-1)
    return xp.moveaxis(F, -1, axis)


def upwind_value(qL, qR, mass_flux, *, axis=-1, periodic):
    """Face value of the upwind selection, so that ``upwind_flux`` = mass_flux·value.

    qR[k−1] where the flux is positive, qL[k] where it is negative and their
    mean where it is 0. The arguments are those of ``upwind_flux``; on a
    bounded axis faces 0 and n are walls and hold exactly 0."""
    xp = namespace(qL, qR, mass_flux)
    L = xp.moveaxis(qL, axis, -1)
    R = xp.moveaxis(qR, axis, -1)
    M = xp.moveaxis(mass_flux, axis, -1)
    if periodic:
        below, above = xp.roll(R, 1, axis=-1), L  # qR[k-1], qL[k]
    else:
        below, above, M = R[..., :-1], L[..., 1:], M[..., 1:-1]
    value = xp.where(M > 0, below, xp.where(M < 0, above, 0.5 * (below + above)))
    if not periodic:
        zero = xp.zeros_like(value, shape=value.shape[:-1] + (1,))  # value is empty if there is one cell
        value = xp.concatenate([zero, value, zero], axis=-1)
    return xp.moveaxis(value, -1, axis)


def flux_divergence(F, *, axis=-1, periodic):
    """Net outflow F_{i+1} − F_i of each cell along ``axis``."""
    xp = namespace(F)
    Fm = xp.moveaxis(F, axis, -1)
    if periodic:
        d = xp.roll(Fm, -1, axis=-1) - Fm
    else:
        d = Fm[..., 1:] - Fm[..., :-1]
    return xp.moveaxis(d, -1, axis)


def parabola_mean(qbar, qL, qR, alpha, from_right):
    """Mean of the PPM parabola over the fraction ``alpha`` of a cell at one end.

    With q₆ = 6[q̄ − (q_L+q_R)/2] and Δq = q_R − q_L (spec §5.5):
    from the right end q_R − (α/2)[Δq − q₆(1 − 2α/3)], from the left end
    q_L + (α/2)[Δq + q₆(1 − 2α/3)]. ``from_right`` may be a bool array."""
    xp = namespace(qbar, qL, qR, alpha)
    q6 = 6.0 * (qbar - 0.5 * (qL + qR))
    dq = qR - qL
    curv = q6 * (1.0 - 2.0 * alpha / 3.0)
    right = qR - 0.5 * alpha * (dq - curv)
    left = qL + 0.5 * alpha * (dq + curv)
    return xp.where(from_right, right, left)


def _block_sums(xp, x, nlevels, periodic):
    """[B_0, …, B_{L−1}] with B_j[i] = x[i] + … + x[i + 2^j − 1] along the last
    axis, wrapping on a periodic axis and taking zeros past the end otherwise."""
    n = x.shape[-1]
    B = [x]
    for j in range(1, nlevels):
        s = 2 ** (j - 1)
        b = B[-1]
        if periodic:
            nxt = xp.roll(b, -s, axis=-1)
        elif s < n:
            nxt = xp.concatenate([b[..., s:], xp.zeros_like(b[..., :s])], axis=-1)
        else:
            nxt = xp.zeros_like(b)
        B.append(b + nxt)
    return B


def _window_sum(xp, take, B, start, count, n, periodic):
    """Σ x[start … start + count − 1] (``count`` ≤ 2^len(B) − 1) as the sum of
    the dyadic blocks picked by the bits of ``count``. Its rounding error is
    that of ≤ log2(count) additions of the window's own values. A difference
    of prefix sums instead carries the rounding of the row's running total,
    ~n·eps of the row: enough to break q ≥ 0 to round-off on long rows
    (spec §8 D1), measured at n ≥ 100 with whole cells swept."""
    total = 0.0
    cur = start
    for j, b in enumerate(B):
        bit = (count // 2**j) % 2 == 1
        idx = cur % n if periodic else xp.minimum(cur, n - 1)  # unused where bit is off
        total = total + xp.where(bit, take(b, idx), 0.0)
        cur = cur + xp.where(bit, 2**j, 0)
    return total


def swept_flux_courant(qbar, qL, qR, courant, cell_measure, *, axis=-1, periodic):
    """FFSL face flux from geometric Courant numbers (spec §5.6.2).

    F_k = sign(c_k)·[Σ q̄_j μ_j over the floor(|c_k|) whole upwind cells
    + α μ_{j*} q̂(α)], α = |c_k| − floor(|c_k|), q̂ the parabola mean over the
    swept fraction of the partial cell j*. The whole-cell sum is taken by
    dyadic blocks (``_window_sum``), the same sum ``swept_flux_mass`` uses,
    rather than as a difference of prefix sums, whose cancellation error
    grows with the row length. Inputs are the n unpadded cells;
    ``courant`` lives on the faces (n periodic, n+1 bounded). Any |c| < n is
    allowed on a periodic axis; on a bounded axis |c| < 1 and the end faces
    are exactly 0. The sign comes from ``where`` on c ≥ 0, so integer and
    zero Courant numbers stay differentiable. Leading axes are batch axes
    (spec §5.2) and broadcast: e.g. ``qbar`` of shape (nlev, ny, nx) with
    ``courant`` of shape (ny, nx); use a negative ``axis`` when the numbers of
    dimensions differ."""
    xp = namespace(qbar, qL, qR, courant, cell_measure)
    mu = xp.broadcast_to(cell_measure, xp.shape(qbar))
    arrays = [xp.asarray(a) for a in (qbar, qL, qR, mu, courant)]
    nd = max(a.ndim for a in arrays)
    if axis >= 0 and any(a.ndim != nd for a in arrays):
        raise ValueError("use a negative axis when the arrays' numbers of dimensions differ")
    Q, L, R, M, C = (xp.moveaxis(_expand(xp, a, nd), axis, -1) for a in arrays)
    n, nf = Q.shape[-1], C.shape[-1]
    batch = np.broadcast_shapes(*(a.shape[:-1] for a in (Q, L, R, M, C)))
    Q, L, R, M = (xp.broadcast_to(a, batch + (n,)) for a in (Q, L, R, M))
    C = xp.broadcast_to(C, batch + (nf,))
    pos = C >= 0
    a = xp.abs(C)
    k = xp.broadcast_to(xp.arange(C.shape[-1]), C.shape)

    def take(x, idx):
        return xp.take_along_axis(x, idx, axis=-1)

    if periodic:
        whole_f = xp.floor(a)
        alpha = a - whole_f
        whole = whole_f.astype(k.dtype)
        jstar = xp.where(pos, k - 1 - whole, k + whole) % n
        start = xp.where(pos, k - whole, k) % n  # first whole cell in index order
        B = _block_sums(xp, Q * M, (n - 1).bit_length(), True)
        total = _window_sum(xp, take, B, start, whole, n, True)
    else:
        alpha = a
        jstar = xp.clip(xp.where(pos, k - 1, k), 0, n - 1)
        total = 0.0
    qhat = parabola_mean(take(Q, jstar), take(L, jstar), take(R, jstar), alpha, pos)
    total = total + alpha * take(M, jstar) * qhat
    F = xp.where(pos, total, -total)
    if not periodic:
        F = xp.where((k == 0) | (k == n), 0.0, F)
    return xp.moveaxis(F, -1, axis)


def check_courant(courant, *, axis=-1, periodic):
    """Host-side (NumPy) check that departure points stay ordered (spec §5.6.2).

    Raises ``ValueError`` when divergence could empty a cell: periodic
    |c| ≥ n or c_{i+1} − c_i ≥ 1 (cyclic, equal cells); bounded |c| ≥ 1,
    nonzero end faces, or max(c_{i+1},0) + max(−c_i,0) ≥ 1 (exact in units of
    cell i, so valid on rows of unequal cells), or a non-finite value."""
    C = np.moveaxis(np.asarray(courant, dtype=float), axis, -1)
    if not np.all(np.isfinite(C)):
        raise ValueError("Courant numbers must be finite")  # NaN passes every test below
    if periodic:
        n = C.shape[-1]
        if np.any(np.abs(C) >= n):
            raise ValueError(f"periodic |Courant| must be < n = {n}")
        if np.any(np.roll(C, -1, axis=-1) - C >= 1.0):
            raise ValueError("c_{i+1} - c_i >= 1: departure points cross (divergence empties a cell)")
    else:
        if np.any(np.abs(C) >= 1.0):
            raise ValueError("bounded |Courant| must be < 1")
        if np.any(C[..., 0] != 0.0) or np.any(C[..., -1] != 0.0):
            raise ValueError("bounded end-face Courant numbers must be exactly 0")
        if np.any(np.maximum(C[..., 1:], 0.0) + np.maximum(-C[..., :-1], 0.0) >= 1.0):
            raise ValueError("a cell is drained by Courant numbers summing to >= 1")


def _expand(xp, x, nd):
    """``x`` with singleton axes prepended up to ``nd`` dimensions."""
    return xp.reshape(x, (1,) * (nd - x.ndim) + tuple(x.shape))


def swept_flux_mass(qbar, qL, qR, mass, mass_flux, *, axis=-1, periodic, whole_cells=None,
                    max_whole_cells=0):
    """FFSL tracer flux from a given air-mass flux (mode 2, spec §5.6.2).

    The swept amount at face k is the mass |F^m_k|, taken from the upwind
    cells. ``whole`` of them are swept entirely, and a fraction α of the next
    one, j*:

        F^q_k = sign(F^m_k)·[Σ_whole m_j q̄_j + (|F^m_k| − Σ_whole m_j)·q̂(α)],
        α = (|F^m_k| − Σ_whole m_j)/m_{j*}, clipped to [0, 1],

    with q̂ the mean of cell j*'s parabola over the swept fraction
    (``parabola_mean``). ``whole`` is ``whole_cells`` (an int array on faces)
    if given; otherwise it is Σ_{w=1}^{max_whole_cells} [cum_w < |F^m_k|],
    cum_w the mass of the w nearest upwind cells (a static, vectorised loop).
    The whole-cell sums of m and m·q̄ are dyadic block sums (``_window_sum``),
    whose error is relative to the window rather than, as for differences of
    prefix sums, to the row's running total. On a bounded axis it is capped at (cells between face and wall) − 1, so
    a flux equal to the mass up to the wall ends with α = 1 on the last cell
    and nothing beyond the wall is read; faces 0 and n are exactly 0.

    ``qbar``, ``qL``, ``qR`` and ``mass`` are the n unpadded cells;
    ``mass_flux`` lives on the faces (n periodic, n+1 bounded). The q arrays
    may carry leading (tracer) axes that ``mass`` and ``mass_flux`` lack; use
    a negative ``axis`` then. The kernel does not check its inputs: see
    ``check_mass_flux`` for the conditions it assumes."""
    xp = namespace(qbar, qL, qR, mass, mass_flux)
    arrays = [xp.asarray(a) for a in (qbar, qL, qR, mass, mass_flux)]
    nd = max(a.ndim for a in arrays)
    if axis >= 0 and any(a.ndim != nd for a in arrays):
        raise ValueError("use a negative axis when the arrays' numbers of dimensions differ")
    Q, L, R, m, Fm = (xp.moveaxis(_expand(xp, a, nd), axis, -1) for a in arrays)
    n, nf = Q.shape[-1], Fm.shape[-1]
    mb = np.broadcast_shapes(m.shape[:-1], Fm.shape[:-1])
    m = xp.broadcast_to(m, mb + (n,))
    Fm = xp.broadcast_to(Fm, mb + (nf,))
    qb = np.broadcast_shapes(Q.shape[:-1], L.shape[:-1], R.shape[:-1], mb)
    Q, L, R = (xp.broadcast_to(a, qb + (n,)) for a in (Q, L, R))

    def take(x, idx):
        idx = xp.broadcast_to(idx, tuple(x.shape[:-1]) + tuple(idx.shape[-1:]))
        return xp.take_along_axis(x, idx, axis=-1)

    pos = Fm >= 0
    a = xp.abs(Fm)
    k = xp.broadcast_to(xp.arange(nf), Fm.shape)
    # A periodic flux below the row's mass never needs n whole cells, and a
    # bounded face never has more than n − 1 cells before the wall.
    nmax = min(int(max_whole_cells), n - 1)
    cap = n - 1 if periodic else xp.maximum(xp.where(pos, k, n - k) - 1, 0)

    if whole_cells is None:
        # whole = Σ_w [cum_w < |F|], with cum_w accumulated one upwind cell at
        # a time. Bounded rows read zeros past the walls (a pad of nmax + 1).
        if periodic:
            mp, off = m, 0
        else:
            z = xp.zeros(tuple(m.shape[:-1]) + (nmax + 1,), dtype=m.dtype)
            mp, off = xp.concatenate([z, m, z], axis=-1), nmax + 1
        whole = xp.zeros_like(k)
        cum = xp.zeros_like(a)
        for w in range(1, nmax + 1):
            j = off + xp.where(pos, k - w, k + w - 1)
            cum = cum + take(mp, j % n if periodic else j)
            whole = whole + (cum < a).astype(k.dtype)
        bound = nmax
    else:
        wc = xp.moveaxis(_expand(xp, xp.asarray(whole_cells), nd), axis, -1)
        whole = xp.broadcast_to(wc, Fm.shape).astype(k.dtype)
        bound = n - 1
    whole = xp.maximum(xp.minimum(whole, cap), 0)
    nlevels = int(bound).bit_length()
    start = xp.where(pos, k - whole, k)  # first whole cell in index order
    if periodic:
        start = start % n

    def whole_sum(x):
        """Σ x over the whole cells of each face, by dyadic blocks."""
        return _window_sum(xp, take, _block_sums(xp, x, nlevels, periodic), start, whole, n,
                           periodic)

    jstar = xp.where(pos, k - 1 - whole, k + whole)
    jstar = jstar % n if periodic else xp.maximum(xp.minimum(jstar, n - 1), 0)
    rem = a - whole_sum(m)
    mj = take(m, jstar)
    ok = mj > 0
    alpha = xp.where(ok, rem / xp.where(ok, mj, 1.0), 0.0)  # guarded before the where
    alpha = xp.maximum(xp.minimum(alpha, 1.0), 0.0)
    qhat = parabola_mean(take(Q, jstar), take(L, jstar), take(R, jstar), alpha, pos)
    total = whole_sum(m * Q) + rem * qhat
    F = xp.where(pos, total, -total)
    if not periodic:
        F = xp.where((k == 0) | (k == n), 0.0, F)
    return xp.moveaxis(F, -1, axis)


def check_mass_flux(mass, mass_flux, *, axis=-1, periodic, max_whole_cells):
    """Host-side (NumPy) check of the conditions ``swept_flux_mass`` assumes.

    Raises ``ValueError`` if any value is not finite or any mass is ≤ 0; if
    a bounded end-face flux is nonzero, a bounded swept region reaches past
    the wall, or a periodic |F^m| reaches the whole row's mass; if a face needs more than
    ``max_whole_cells`` whole cells; or if departure points cross, i.e.
    mass − flux_divergence(mass_flux) ≤ 0 in some cell (equivalently
    P_k − F^m_k, P_k the mass before face k, fails to increase strictly,
    across the periodic seam too)."""
    m = np.moveaxis(np.asarray(mass, dtype=float), axis, -1)
    F = np.moveaxis(np.asarray(mass_flux, dtype=float), axis, -1)
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(F))):
        raise ValueError("mass and mass_flux must be finite")  # NaN passes every test below
    nd = max(m.ndim, F.ndim)
    m = m.reshape((1,) * (nd - m.ndim) + m.shape)
    F = F.reshape((1,) * (nd - F.ndim) + F.shape)
    n, nf = m.shape[-1], F.shape[-1]
    batch = np.broadcast_shapes(m.shape[:-1], F.shape[:-1])
    m = np.broadcast_to(m, batch + (n,))
    F = np.broadcast_to(F, batch + (nf,))
    if not np.all(m > 0):
        raise ValueError("every cell mass must be > 0")
    if nf != (n if periodic else n + 1):
        raise ValueError(f"mass_flux needs {n if periodic else n + 1} faces, got {nf}")
    a, pos = np.abs(F), F >= 0
    k = np.broadcast_to(np.arange(nf), F.shape)

    def take(x, idx):
        return np.take_along_axis(x, idx, axis=-1)

    if periodic:
        if np.any(a >= np.sum(m, axis=-1, keepdims=True)):
            raise ValueError("periodic |mass flux| must be below the row's total mass")
        reach = np.full(F.shape, n - 1)  # a flux below the row mass needs ≤ n − 1 whole cells
    else:
        if np.any(F[..., 0] != 0.0) or np.any(F[..., -1] != 0.0):
            raise ValueError("bounded end-face mass fluxes must be exactly 0")
        S = np.concatenate([np.zeros(batch + (1,)), np.cumsum(m, -1)], -1)
        wall = np.where(pos, take(S, k), S[..., n:] - take(S, k))
        if np.any(a > wall):
            raise ValueError("a swept region leaves the bounded domain (|F^m| > mass up to the wall)")
        reach = np.where(pos, k, n - k)
    # A face needs more than max_whole_cells iff cum_w < |F| for w = max_whole_cells + 1,
    # with cum_w accumulated one upwind cell at a time exactly as swept_flux_mass does.
    w = int(max_whole_cells) + 1
    if w <= n - 1:
        cum = np.zeros(F.shape)
        for v in range(1, w + 1):
            j = np.where(pos, k - v, k + v - 1)
            # bounded: where w <= reach these cells are all inside the walls; clipping
            # only touches faces the test below ignores
            cum = cum + take(m, j % n if periodic else np.clip(j, 0, n - 1))
        if np.any((w <= reach) & (cum < a)):
            raise ValueError(f"a face needs more than max_whole_cells = {max_whole_cells} whole cells")
    if np.any(m - flux_divergence(F, periodic=periodic) <= 0.0):
        raise ValueError("departure points cross: the sweep empties a cell")
