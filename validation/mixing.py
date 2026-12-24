"""Numerical mixing diagnostics ℓ_r, ℓ_u, ℓ_o (Lauritzen and Thuburn 2012).

Definitions as stated in Lauritzen, Skamarock, Prather and Taylor (2012), GMD 5,
887-901 (LSPT2012), Appendices B and C, and restated for DCMIP test 1-1 in Kent,
Ullrich and Jablonowski (2014), QJRMS 140, 1279-1293, Appendix C, eqs. (60)-(66).
Equation numbers are LSPT2012's unless marked Kent.

Two tracers χ (cosine bells, eq. 11, χ ∈ [0.1, 1]) and ξ = ψ(χ) (eq. 13) start on
the curve ψ(χ) = a_ψ χ² + b_ψ with a_ψ = −0.8, b_ψ = 0.9 (eqs. 14-15). Each scatter
point (χ_k, ξ_k) contributes its normalised distance d_k to the curve, weighted
by its cell area, to exactly one diagnostic, chosen by where the point lies
(Fig. C1): ℓ_r in the convex hull A, ℓ_u in the rest of the range box B, ℓ_o
outside the box. NumPy, float64.
"""

import numpy as np

A_PSI, B_PSI = -0.8, 0.9  # LSPT2012 eq. (15); also Kent eq. (32)
CHI_BOUNDS = (0.1, 1.0)  # χ^(min), χ^(max): the range of eq. (11), b = 0.1, c = 0.9
XI_BOUNDS = (0.1, 0.892)  # ξ^(min) = ψ(1), ξ^(max) = ψ(0.1); R_ξ = 0.792 (Appendix B)
NAMES = ("lr", "lu", "lo")


def psi(chi):
    """The pre-existing functional relation ξ = ψ(χ) = −0.8χ² + 0.9, eqs. (14)-(15)."""
    chi = np.asarray(chi, dtype=np.float64)
    return A_PSI * chi * chi + B_PSI


def _stationary_points(chi, xi, r_chi, r_xi):
    """Real roots of dL_k²/dχ = 0 for L_k of eq. (B3), as an (n, 3) array (NaN where
    fewer than three are real).

    With s = (R_ξ/R_χ)², dL²/dχ = 0 is the depressed cubic χ³ + pχ + q = 0 with
    p = [s − 2a_ψ(ξ_k − b_ψ)]/(2a_ψ²) and q = −s χ_k/(2a_ψ²). For LSPT2012's
    R_χ = 0.9, R_ξ = 0.792 this is p = 1.25ξ_k − 0.52, q = −0.605χ_k, whose
    Cardano root is eqs. (B6)-(B7); for Kent's R_χ = 1, R_ξ = 0.8 it is Kent eqs.
    (61)-(62). Where (B7)'s square root is of a negative number there are three
    real roots, which (B6) cannot return; they come from the trigonometric form.
    """
    s = (r_xi / r_chi) ** 2
    p = (s - 2 * A_PSI * (xi - B_PSI)) / (2 * A_PSI**2)
    q = -s * chi / (2 * A_PSI**2)
    disc = (q / 2) ** 2 + (p / 3) ** 3
    roots = np.full(chi.shape + (3,), np.nan)
    one = disc >= 0
    sq = np.sqrt(disc[one])
    roots[one, 0] = np.cbrt(-q[one] / 2 + sq) + np.cbrt(-q[one] / 2 - sq)
    three = ~one  # disc < 0 implies p < 0
    m = 2 * np.sqrt(-p[three] / 3)
    arg = np.clip(3 * q[three] / (p[three] * m), -1.0, 1.0)
    phi = np.arccos(arg) / 3
    for j in range(3):
        roots[three, j] = m * np.cos(phi - 2 * np.pi * j / 3)
    return roots


def normalised_distance(chi, xi, *, chi_bounds=CHI_BOUNDS, xi_bounds=XI_BOUNDS):
    """d_k of eq. (B1): the minimal normalised distance L_k (eq. B3, with R_χ, R_ξ
    of eqs. B4-B5) between (χ_k, ξ_k) and the curve (χ, ψ(χ)) for χ in [χ^(min),
    χ^(max)].

    Evaluated as the minimum of L_k over every candidate the constrained minimum
    can be at: the stationary points clamped to the range (eq. B2 applied to each
    root, eq. B6 where there is one), the two ends of the range, and χ_k itself
    clamped. Where (B6) is real this equals L_k(χ_k^(ψ)) of eqs. (B1)-(B2); the
    last candidate makes d_k exactly 0 for points on the curve.
    """
    chi = np.asarray(chi, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64)
    c0, c1 = chi_bounds
    r_chi, r_xi = c1 - c0, xi_bounds[1] - xi_bounds[0]
    roots = _stationary_points(chi, xi, r_chi, r_xi)
    own = chi[..., None]
    cands = np.concatenate([roots, own, np.full_like(own, c0), np.full_like(own, c1)], axis=-1)
    cands = np.where(np.isnan(cands), own, cands)
    cands = np.clip(cands, c0, c1)
    L = np.sqrt(((own - cands) / r_chi) ** 2 + ((xi[..., None] - psi(cands)) / r_xi) ** 2)
    return L.min(axis=-1)


def classify(chi, xi, *, chi_bounds=CHI_BOUNDS, xi_bounds=XI_BOUNDS):
    """Region of each point, 0 = A, 1 = B, 2 = overshooting (Fig. C1).

    A (eq. C2): χ_k ∈ [χ^(min), χ^(max)] and F(χ_k) ≤ ξ_k ≤ ψ(χ_k), with F the
    straight line from (χ^(min), ξ^(max)) to (χ^(max), ξ^(min));
    B (eq. C4): in [χ^(min), χ^(max)] × [ξ^(min), ξ^(max)] and not in A;
    otherwise overshooting (eq. C5).
    """
    chi = np.asarray(chi, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64)
    (c0, c1), (x0, x1) = chi_bounds, xi_bounds
    in_chi = (chi >= c0) & (chi <= c1)
    line = x1 + (x0 - x1) * (chi - c0) / (c1 - c0)
    in_a = in_chi & (line <= xi) & (xi <= psi(chi))
    in_box = in_chi & (xi >= x0) & (xi <= x1)
    return np.where(in_a, 0, np.where(in_box, 1, 2))


def _contributions(chi, xi, area, **bounds):
    """Per-point terms d_k ΔA_k of eqs. (C1), (C3), (C5), shape (3, n)."""
    d = normalised_distance(chi, xi, **bounds)
    region = classify(chi, xi, **bounds)
    return np.stack([np.where(region == i, d * area, 0.0) for i in range(3)])


def mixing_diagnostics(chi, xi, area, *, chi_bounds=CHI_BOUNDS, xi_bounds=XI_BOUNDS):
    """(ℓ_r, ℓ_u, ℓ_o) of eqs. (C1), (C3), (C5) (Kent eqs. 66-68):

        ℓ_i = (1/A) Σ_k d_k ΔA_k over the points in region i,  A = Σ_k ΔA_k,

    region A for ℓ_r, B for ℓ_u, neither for ℓ_o (see :func:`classify`), d_k of
    :func:`normalised_distance`. Their sum is (1/A) Σ_k d_k ΔA_k (eq. C6).
    Defaults are LSPT2012's ranges; Kent's DCMIP test 1-1 uses
    ``chi_bounds=(0, 1), xi_bounds=(0.1, 0.9)`` (Kent eq. 65).
    """
    chi = np.asarray(chi, dtype=np.float64).ravel()
    xi = np.asarray(xi, dtype=np.float64).ravel()
    area = np.broadcast_to(np.asarray(area, dtype=np.float64), chi.shape).ravel()
    c = _contributions(chi, xi, area, chi_bounds=chi_bounds, xi_bounds=xi_bounds)
    total = area.sum()
    return tuple(float(v) for v in c.sum(axis=1) / total)


def mixing_bounds(chi, xi, area, dchi, dxi, *, seed, draws=2,
                  chi_bounds=CHI_BOUNDS, xi_bounds=XI_BOUNDS):
    """Range of (ℓ_r, ℓ_u, ℓ_o) over inputs known only to ±(dchi, dxi) (spec §5.4:
    printed precision), as {name: (min, max)}.

    The range is taken over four recomputations: two extremes and ``draws``
    seeded uniform draws χ_k + U(−dχ_k, dχ_k), ξ_k + U(−dξ_k, dξ_k). Each ℓ_i is a
    sum of independent per-point terms, so its extremes over the box of inputs
    are the sums of per-point extremes; the per-point extreme is taken over a
    3 × 3 stencil of that point's box (centre, edge midpoints, corners). The
    stencil lies inside the box, so the range it gives is never wider than the
    true one. Corners alone are not enough: d_k is a distance, smallest where
    the box comes closest to the curve, which is often an edge midpoint. Nor is
    shifting every input by the same +d or −d an extreme: it moves the background
    points printed as 0.1 or 0.892 out of the range together and makes ℓ_o large
    in both directions.
    """
    chi = np.asarray(chi, dtype=np.float64).ravel()
    xi = np.asarray(xi, dtype=np.float64).ravel()
    area = np.broadcast_to(np.asarray(area, dtype=np.float64), chi.shape).ravel()
    dchi = np.broadcast_to(np.asarray(dchi, dtype=np.float64), chi.shape)
    dxi = np.broadcast_to(np.asarray(dxi, dtype=np.float64), chi.shape)
    kw = dict(chi_bounds=chi_bounds, xi_bounds=xi_bounds)
    total = area.sum()
    samples = np.stack([_contributions(chi + sc * dchi, xi + sx * dxi, area, **kw)
                        for sc in (-1, 0, 1) for sx in (-1, 0, 1)])  # (9, 3, n)
    recomputed = [samples.min(axis=0).sum(axis=1) / total,
                  samples.max(axis=0).sum(axis=1) / total]
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        c = _contributions(chi + dchi * rng.uniform(-1, 1, chi.shape),
                           xi + dxi * rng.uniform(-1, 1, xi.shape), area, **kw)
        recomputed.append(c.sum(axis=1) / total)
    recomputed = np.stack(recomputed)
    return {n: (float(recomputed[:, i].min()), float(recomputed[:, i].max()))
            for i, n in enumerate(NAMES)}
