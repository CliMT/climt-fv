"""Critical Rayleigh numbers and growth rates of Boussinesq convection between plates, hydrostatic or not.

Evidence for the Rayleigh-Benard hierarchy; not model code. Chebyshev collocation in z, one horizontal wavenumber k.
Lengths in H, buoyancy in its difference between the plates, time in H/U with U the free-fall speed:

    delta (dw/dt) = -dp/dz + b + nu lap(w),   du/dt = -dp/dx + nu lap(u),   db/dt = w + kappa lap(b),   div u = 0
    nu = sqrt(Pr/Ra), kappa = 1/sqrt(Ra Pr)

Run: python onset.py"""

import numpy as np
from scipy.linalg import eig
from scipy.optimize import brentq


def cheb(n):
    """Points on [0, 1] and the matrix of d/dz."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.r_[2, np.ones(n - 1), 2] * (-1.)**np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(n + 1))
    return .5 * (x + 1), 2 * (D - np.diag(D.sum(1)))


def growth(Ra, k, Pr=1., walls="no-slip", hydrostatic=False, n=32):
    """Largest growth rate at wavenumber k. Unknowns w and b; p is eliminated with the divergence of the momentum
    equations: d/dt (w_zz - delta k^2 w) = -k^2 b + nu lap(w_zz - delta k^2 w)."""
    nu, kappa, d = (Pr / Ra)**.5, (Ra * Pr)**-.5, 0. if hydrostatic else 1.
    z, D = cheb(n)
    I, Z, D2 = np.eye(n + 1), np.zeros((n + 1, n + 1)), D @ D
    lap = D2 - k**2 * I
    vort = D2 - d * k**2 * I
    A = np.block([[nu * lap @ vort, -k**2 * I], [I, kappa * lap]])
    B = np.block([[vort, Z], [Z, I]])
    m = n + 1
    slip = D if walls == "no-slip" else D2
    for row, condition in ((0, I[0]), (n, I[n]), (1, slip[0]), (n - 1, slip[n])):
        A[row], B[row] = np.r_[condition, 0 * I[0]], 0
    for row in (0, n):
        A[m + row], B[m + row] = np.r_[0 * I[0], I[row]], 0
    s = eig(A, B, right=False)
    s = s[np.isfinite(s) & (abs(s) < 1e3)]
    return s.real.max()


def moist_growth(Ra, k, beta=1.1, gamma=.19, alpha=3., walls=("no-slip", "no-slip"), n=40):
    """Growth rate of the saturated state at rest between saturated plates, condensation at once (tau = 0), Pr = 1.
    Then q = q_s(T), m = b + gamma q obeys dm/dt + w dm0/dz = kappa lap m with dm0/dz constant, and b = m/(1 + gamma
    alpha q_s). ``walls``: lower, upper."""
    z, D = cheb(n)
    I, Z, D2 = np.eye(n + 1), np.zeros((n + 1, n + 1)), D @ D
    m0 = gamma + (beta - 1 + gamma * np.exp(-alpha) - gamma) * z
    T = -z
    for _ in range(50):                                         # T + beta z + gamma exp(alpha T) = m0
        T = T - (T + beta * z + gamma * np.exp(alpha * T) - m0) / (1 + gamma * alpha * np.exp(alpha * T))
    response = np.diag(1 / (1 + gamma * alpha * np.exp(alpha * T)))
    nu, vort = Ra**-.5, D2 - k**2 * I
    A = np.block([[nu * vort @ vort, -k**2 * response], [-(m0[0] - m0[-1]) * I, nu * vort]])
    B = np.block([[vort, Z], [Z, I]])
    slip = [D if w == "no-slip" else D2 for w in walls]
    for row, condition in ((0, I[0]), (n, I[n]), (1, slip[1][0]), (n - 1, slip[0][n])):
        A[row], B[row] = np.r_[condition, 0 * I[0]], 0
    for row in (0, n):
        A[n + 1 + row], B[n + 1 + row] = np.r_[0 * I[0], I[row]], 0
    s = eig(A, B, right=False)
    s = s[np.isfinite(s) & (abs(s) < 1e3)]
    return s.real.max()


def critical(k, **options):
    return brentq(lambda Ra: growth(Ra, k, **options), 50, 1e5, xtol=1e-6, rtol=1e-10)


if __name__ == "__main__":
    pi = np.pi
    print("free-slip, k = pi/sqrt(2):", critical(pi / 2**.5, walls="free-slip"), " exact", 27 * pi**4 / 4)
    print("no-slip, k = 3.11632:     ", critical(3.11632), " textbook 1707.762")
    print("critical Rayleigh number; k = 2 pi is the longest wave in a cube, 2 pi sqrt(2) the first diagonal one")
    for walls in ("free-slip", "no-slip"):
        for hydro in (False, True):
            row = [critical(k, walls=walls, hydrostatic=hydro) for k in (pi, 2 * pi, 2 * 2**.5 * pi)]
            print(f"  {walls:10s} hydrostatic={hydro!s:6s} k = pi: {row[0]:10.3f}  2 pi: {row[1]:10.3f}  "
                  f"2 sqrt(2) pi: {row[2]:10.3f}")
    print("free-slip formulas (k^2+pi^2)^3/k^2 and (k^2+pi^2)^2 pi^2/k^2 at 2 pi:",
          (5 * pi**2)**3 / (4 * pi**2), (5 * pi**2)**2 / 4)
    print("growth rates at Ra = 1e4, Pr = 1, free-slip, per free-fall time")
    for hydro in (False, True):
        print(f"  hydrostatic={hydro!s:6s}", "  ".join(
            f"{j}: {growth(1e4, 2 * pi * j, walls='free-slip', hydrostatic=hydro):.5f}" for j in range(1, 6)))
    print("saturated state at rest, alpha = 3, gamma = 0.19, k = 2.68: critical Rayleigh number (Oishi and Brown 2025: "
          "1.56e4 at beta = 1.1, 2.27e5 at beta = 1.175)")
    for beta in (1.1, 1.175):
        for walls in (("no-slip", "free-slip"), ("no-slip", "no-slip")):
            Rac = brentq(lambda Ra: moist_growth(Ra, 2.68, beta=beta, walls=walls), 1e3, 1e7, rtol=1e-8)
            print(f"  beta {beta} plates {walls}: {Rac:.4g}")
    print("growth rate at Ra = 2.5e4, beta = 1.1, no-slip and free-slip plate:",
          moist_growth(2.5e4, 2.68, walls=("no-slip", "free-slip")))
