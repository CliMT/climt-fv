"""How much of the vertical motion of slow flow is motion of the levels, which a fixed radius profile leaves out.

Linear, hydrostatic, isothermal atmosphere at rest on an f-plane, mass coordinate with 40 uniform layers. A heating
pattern exp(ik(x - ct)) moves slowly; the script prints |dz/dt at fixed eta| / |w| over the column, against 1/k in units
of sqrt(gH)/f, the external deformation radius.

    python slow_flow.py        # NumPy, a few seconds

Numbers quoted in docs/dycore_equations.md, section 7."""

import numpy as np

# g, R_g, c_p, T, f, surface pressure, lid pressure (SI), speed of the pattern
CASES = {
    "Earth, 45 N": (9.81, 287., 1004., 250., 1.03e-4, 1e5, 1e4, 10.),
    "Titan, in its jet": (1.35, 290., 1040., 130., 8e-5, 1.45e5, 1.45e4, 10.),
    "HD 209458b": (9.42, 3780., 13200., 1500., 1.4e-4, 2e7, 2e6, 300.),
}


def share(case, scale, N=40):
    g, Rg, cp, T, f, ps, pt, speed = case
    k = f / (scale * np.sqrt(Rg * T))
    d, mass, eta = 1 / N, (ps - pt) / g, np.arange(N + 1) / N
    p_int = pt + eta * (ps - pt)
    p = .5 * (p_int[1:] + p_int[:-1])
    alpha, sigma = Rg * T / p, cp * np.log(T) - Rg * np.log(p)
    n = 3 * N + 1                                          # u, v, sigma, surface pressure
    U, V, S, Ps = np.split(np.eye(n), [N, 2 * N, 3 * N])
    dp = (np.arange(N) + .5)[:, None] * d * Ps
    dT = T / cp * (S + Rg * dp / p[:, None])
    thickness = (alpha[:, None] * (dT / T - dp / p[:, None]) * mass + alpha[:, None] * Ps / g) * d
    height = np.vstack([np.cumsum(thickness[::-1], 0)[::-1], np.zeros(n)])
    height = .5 * (height[1:] + height[:-1])

    A = np.zeros((n, n), complex)
    convergence = -1j * k * mass * d * np.vstack([np.zeros(n), np.cumsum(U, 0)])
    A[-1] = g * convergence[-1]
    flux = convergence - eta[:, None] * convergence[-1]    # downward mass flux across levels
    step = np.concatenate([[0], np.diff(sigma), [0]])[:, None]
    A[2 * N:3 * N] = -(flux[1:] * step[1:] + flux[:-1] * step[:-1]) / (2 * mass * d)
    A[:N] = -1j * k * (alpha[:, None] * dp + g * height) + f * V
    A[N:2 * N] = -f * U
    across = -.5 * (flux[1:] + flux[:-1]) / mass * (alpha * mass)[:, None]      # etadot dz/deta

    heating = np.zeros(n, complex)
    heating[2 * N:3 * N] = np.sin(np.pi * (eta[1:] - d / 2))
    response = np.linalg.solve(-1j * k * speed * np.eye(n) - A, heating)
    level = -1j * k * speed * (height @ response)
    return np.linalg.norm(level) / np.linalg.norm(level + across @ response)


if __name__ == "__main__":
    scales = (.1, .2, .4, .8, 1.6)
    print(f"{'1/k over sqrt(gH)/f':20s}{'radius (km)':>12s}", *(f"{x:6.1f}" for x in scales))
    for name, case in CASES.items():
        radius = np.sqrt(case[1] * case[3]) / case[4] / 1e3
        print(f"{name:20s}{radius:12.0f}", *(f"{share(case, x):6.2f}" for x in scales))
