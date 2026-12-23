"""How the cos(phi) Coriolis force shifts wave speeds with the true radius and with a fixed radius profile.

Linear waves exp(ikx) on an isothermal atmosphere at rest at the equator, hydrostatic, with F = 2 Omega + 2U/a. Two
mass-coordinate systems (Lorenz staggering, uniform layers) are compared with the same problem solved in height
coordinates, which has neither levels nor a profile. Also: how fast the iteration for dz/dt converges.

    python slice.py        # NumPy and SciPy; about a minute

Numbers quoted in docs/dycore_equations.md, sections 4 and 6."""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

# g, R_g, c_p, T, F, surface pressure, lid pressure, radius (SI). The lid is at 1/1000 of the surface pressure: uniform
# layers resolve the external mode poorly under a higher one.
PLANETS = {
    "Earth": (9.81, 287., 1004., 250., 2 * 7.292e-5 + 2 * 30 / 6.371e6, 1e5, 1e2, 6.371e6),
    "Titan": (1.35, 290., 1040., 130., 2 * 4.56e-6 + 2 * 100 / 2.575e6, 1.45e5, 1.45e2, 2.575e6),
    "HD 209458b": (9.42, 3780., 13200., 1500., 2 * 2.06e-5 + 2 * 5e3 / 9.44e7, 2e7, 2e4, 9.44e7),
}


def tendency_matrix(planet, F, k, n_layers, system, passes=None):
    """d/dt of (u, sigma, surface pressure). ``system`` is "true" or "profile". ``passes``: iterations for dz/dt in the
    true-radius system; None solves for it exactly. Returns the matrix and the iteration's contraction factor."""
    g, Rg, cp, T, _, ps, pt, _ = planet
    N, d = n_layers, 1 / n_layers
    n = 2 * N + 1
    mass = (ps - pt) / g
    eta = np.arange(N + 1) / N
    p_int = pt + eta * (ps - pt)
    p = .5 * (p_int[1:] + p_int[:-1])
    alpha = Rg * T / p
    dz = alpha * mass * d
    sigma = cp * np.log(T) - Rg * np.log(p)
    identity = np.eye(n)
    U, S, Ps = identity[:N], identity[N:2 * N], identity[2 * N]

    # Perturbation pressure and height as linear functions of the state.
    dp = np.zeros((N + 1, n))
    for j in range(N):
        dp[j + 1] = dp[j] + Ps * d - (F * mass * d * U[j] if system == "true" else 0)
    dp = .5 * (dp[1:] + dp[:-1])
    dT = T / cp * (S + Rg * dp / p[:, None])
    thickness = alpha[:, None] * (dT / T - dp / p[:, None]) * mass * d + alpha[:, None] * Ps / g * d
    height = np.zeros((N + 1, n))
    for j in range(N - 1, -1, -1):
        height[j] = height[j + 1] + thickness[j]
    height = .5 * (height[1:] + height[:-1])

    # Continuity, vertical advection of sigma, pressure force.
    A = np.zeros((n, n), complex)
    mass_t = -1j * k * mass * d * U.sum(0)
    flux = np.array([-(eta[j] * mass_t + 1j * k * mass * d * U[:j].sum(0)) for j in range(N + 1)])
    A[2 * N] = g * mass_t
    for j in range(N):
        if j < N - 1:
            A[N + j] -= flux[j + 1] * (sigma[j + 1] - sigma[j]) / (2 * mass * d)
        if j > 0:
            A[N + j] -= flux[j] * (sigma[j] - sigma[j - 1]) / (2 * mass * d)
    crossing = -.5 * (flux[1:] + flux[:-1]) / mass * (dz / d)[:, None]      # etadot dz/deta
    A[:N] = -1j * k * (alpha[:, None] * dp + g * height) - F * crossing

    if system == "profile":
        r_gamma = -(dz / d)[:, None] * F * U
        potential = np.zeros((N + 1, n))
        for j in range(N - 1, -1, -1):
            potential[j] = potential[j + 1] - r_gamma[j] * d
        constant = (.5 * (eta[1:] + eta[:-1])[:, None] * r_gamma).sum(0) * d
        A[:N] -= 1j * k * (.5 * (potential[1:] + potential[:-1]) + constant)
        return A, 0.

    rise = np.zeros((n, n))                                                  # -F dz/dt, with dz/dt from d(state)/dt
    rise[:N] = -F * height
    contraction = np.abs(np.linalg.eigvals(rise)).max()
    if passes is None:
        return np.linalg.solve(identity - rise, A), contraction
    first = A.copy()
    for _ in range(passes):
        A = first + rise @ A
    return A, contraction


def frequencies(*args, **kwargs):
    return np.sort(np.linalg.eigvals(tendency_matrix(*args, **kwargs)[0]).imag)


def lid_residual(om, k, F, planet):
    """Height coordinates, time dependence exp(i om t): zero when om is an eigenfrequency. p'/rho and w/i are
    integrated from w = 0 at the ground to the lid, where the pressure following a parcel is constant."""
    g, Rg, cp, T, _, ps, pt, _ = planet
    N2, c2 = g * g / (cp * T), Rg * T * cp / (cp - Rg)
    A = np.array([[N2 / g - F * k / om, -(N2 + F * F) / om], [k * k / om - om / c2, g / c2 + k * F / om]])
    P, W = expm(A * Rg * T / g * np.log(ps / pt)) @ np.array([1., 0.])
    return om * P - g * W


def height_coordinate_shift(guess, k, planet):
    """Relative shift by F of the mode nearest ``guess``, or nan if the bracket holds no single root."""
    F = planet[4]
    try:
        om0 = brentq(lid_residual, .9 * guess, 1.1 * guess, args=(k, 0., planet), xtol=1e-18, rtol=1e-14)
        om1 = brentq(lid_residual, .93 * om0, 1.06 * om0, args=(k, F, planet), xtol=1e-18, rtol=1e-14)
    except ValueError:
        return np.nan
    return om1 / om0 - 1


if __name__ == "__main__":
    print("Relative shift of the westward modes' speed by F (nan: root not bracketed)")
    print(f"{'':12s}{'mode':>5s}{'height':>12s}{'true':>12s}{'profile':>12s}")
    for name, planet in PLANETS.items():
        F, k = planet[4], 10 / planet[7]
        plain, true, profile = [frequencies(planet, f, k, 480, s)
                                for f, s in ((0., "true"), (F, "true"), (F, "profile"))]
        for i in (1, 2, 3):
            w0 = plain[-i]
            print(f"{name:12s}{i:5d}{height_coordinate_shift(w0, k, planet):12.2e}"
                  f"{true[-i] / w0 - 1:12.2e}{profile[-i] / w0 - 1:12.2e}")
    print("\nIteration for dz/dt, 60 layers: contraction, then largest frequency error over the largest frequency")
    for name, planet in PLANETS.items():
        F, k = planet[4], 10 / planet[7]
        exact = frequencies(planet, F, k, 60, "true")
        errors = [np.abs(frequencies(planet, F, k, 60, "true", passes=n) - exact).max() / exact.max() for n in (1, 2)]
        print(f"{name:12s}{tendency_matrix(planet, F, k, 60, 'true')[1]:10.1e}", *(f"{x:10.1e}" for x in errors))
