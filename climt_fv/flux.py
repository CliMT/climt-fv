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
        zero = xp.zeros_like(inner[..., :1])
        F = xp.concatenate([zero, inner, zero], axis=-1)
    return xp.moveaxis(F, -1, axis)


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


def swept_flux_courant(qbar, qL, qR, courant, cell_measure, *, axis=-1, periodic):
    """FFSL face flux from geometric Courant numbers (spec §5.6.2).

    F_k = sign(c_k)·[Σ q̄_j μ_j over the floor(|c_k|) whole upwind cells
    + α μ_{j*} q̂(α)], α = |c_k| − floor(|c_k|), q̂ the parabola mean over the
    swept fraction of the partial cell j*. Inputs are the n unpadded cells;
    ``courant`` lives on the faces (n periodic, n+1 bounded). Any |c| < n is
    allowed on a periodic axis; on a bounded axis |c| < 1 and the end faces
    are exactly 0. The sign comes from ``where`` on c ≥ 0, so integer and
    zero Courant numbers stay differentiable."""
    xp = namespace(qbar, qL, qR, courant, cell_measure)
    mu = xp.broadcast_to(cell_measure, xp.shape(qbar))
    Q, L, R, M, C = (xp.moveaxis(a, axis, -1) for a in (qbar, qL, qR, mu, courant))
    n = Q.shape[-1]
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
        X = Q * M
        S = xp.concatenate(
            [xp.zeros_like(X[..., :1]), xp.cumsum(xp.concatenate([X, X, X], axis=-1), axis=-1)],
            axis=-1,
        )
        lo = xp.where(pos, n + k - whole, n + k)
        hi = xp.where(pos, n + k, n + k + whole)
        total = take(S, hi) - take(S, lo)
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
    cell i, so valid on rows of unequal cells)."""
    C = np.moveaxis(np.asarray(courant, dtype=float), axis, -1)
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
