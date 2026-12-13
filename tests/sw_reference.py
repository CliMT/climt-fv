"""Reference solutions for the shallow-water validation tests (spec §6).

Linear waves (Task 4): the C-grid and continuous inertia–gravity
frequencies, the Kelvin wave, the QG Rossby channel mode, the normal-mode
frequency of the continuous linear shallow-water channel, and a bump in
geostrophic balance. Arakawa & Lamb (1977) and Gill (1982) are cited without
equation numbers (not checked against the originals); each relation here is
derived in its docstring and tested.

Grid positions are computed here from ``p`` alone (face k between cells
k − 1 and k, x_f = k·Δx, x_c = (k + ½)Δx), not taken from the model's
``geometry``. Pure NumPy (numpy.linalg only).
"""

import math

import numpy as np

from climt_fv.shallow_water import SWState


def grid_positions(p):
    """(x_c, y_c, x_f, y_f): centres and faces; a bounded axis has n + 1 faces."""
    dx, dy = p.Lx / p.nx, p.Ly / p.ny
    x_c = (np.arange(p.nx) + 0.5) * dx
    y_c = (np.arange(p.ny) + 0.5) * dy
    x_f = np.arange(p.nx + (0 if p.periodic_x else 1)) * dx
    y_f = np.arange(p.ny + (0 if p.periodic_y else 1)) * dy
    return x_c, y_c, x_f, y_f


def _deformation_radius(p):
    return math.sqrt(p.gprime * p.H) / p.f0


# ------------------------------------------------------------------ inertia–gravity


def cgrid_inertia_gravity_omega(k, l, p):
    """Frequency of the linear f-plane C-grid inertia–gravity wave (k, l).

    ω² = f₀² cos²(kΔx/2) cos²(lΔy/2)
         + 4g′H (sin²(kΔx/2)/Δx² + sin²(lΔy/2)/Δy²)   (Arakawa & Lamb 1977).

    The two-point average between u- and v-positions multiplies a mode by
    cos(kΔx/2) along x (cos(lΔy/2) along y), and the centred difference by
    2i sin(kΔx/2)/Δx; the Coriolis term averages over both axes."""
    dx, dy = p.Lx / p.nx, p.Ly / p.ny
    cx, cy = math.cos(k * dx / 2), math.cos(l * dy / 2)
    sx, sy = math.sin(k * dx / 2), math.sin(l * dy / 2)
    return math.sqrt((p.f0 * cx * cy) ** 2
                     + 4 * p.gprime * p.H * (sx**2 / dx**2 + sy**2 / dy**2))


def inertia_gravity_omega(k, l, p):
    """Continuous inertia–gravity frequency √(f₀² + g′H(k² + l²))."""
    return math.sqrt(p.f0**2 + p.gprime * p.H * (k * k + l * l))


# ------------------------------------------------------------------ Kelvin


def kelvin_fields(p, k, t, eta0=1.0):
    """Kelvin wave along the south wall (y = 0) of an f-plane channel, as an SWState.

    η = η₀ e^{−y/L_d} cos(k(x − ct)), u = (g′/c)η, v = 0, with c = √(g′H),
    L_d = c/f₀; h = H + η. Exact for the linear equations in a channel of any
    width: ∂u/∂t = −g′∂η/∂x and ∂η/∂t = −H∂u/∂x give c² = g′H, and the
    y-momentum balance f₀u = −g′∂η/∂y gives f₀/c = 1/L_d. With f₀ > 0 the
    wave travels east with the coast on its right."""
    x_c, y_c, x_f, y_f = grid_positions(p)
    c = math.sqrt(p.gprime * p.H)
    Ld = c / p.f0
    decay = np.exp(-y_c / Ld)[:, None]
    eta = eta0 * decay * np.cos(k * (x_c[None, :] - c * t))
    u = (p.gprime / c) * eta0 * decay * np.cos(k * (x_f[None, :] - c * t))
    v = np.zeros((y_f.size, p.nx))
    return SWState(u, v, p.H + eta)


# ------------------------------------------------------------------ Rossby


def rossby_channel_omega(p, k, n, W):
    """QG Rossby frequency of mode n in a channel of width W:
    ω = −βk/(k² + (nπ/W)² + L_d⁻²), L_d = √(g′H)/f₀ (fields ∝ e^{i(kx − ωt)})."""
    Ld = _deformation_radius(p)
    return -p.beta * k / (k * k + (n * math.pi / W) ** 2 + Ld**-2)


def rossby_qg_fields(p, k, W, eta0=1.0):
    """The n = 1 QG channel mode as an SWState (channel y ∈ [0, W] = [0, p.Ly]).

    ψ = ε sin(πy/W) cos(kx), η = f₀ψ/g′ (ε = g′η₀/f₀), u = −∂ψ/∂y,
    v = ∂ψ/∂x (geostrophic with f₀), each at its own positions; h = H + η.
    v = 0 on the walls."""
    x_c, y_c, x_f, y_f = grid_positions(p)
    eps = p.gprime * eta0 / p.f0
    a = math.pi / W
    eta = (p.f0 / p.gprime) * eps * np.sin(a * y_c)[:, None] * np.cos(k * x_c)[None, :]
    u = -eps * a * np.cos(a * y_c)[:, None] * np.cos(k * x_f)[None, :]
    v = -eps * k * np.sin(a * y_f)[:, None] * np.sin(k * x_c)[None, :]
    return SWState(u, v, p.H + eta)


def sw_channel_matrix(p, k, W, N):
    """Symmetric matrix whose eigenvalues approximate the normal-mode
    frequencies ω of the continuous linear shallow-water channel.

    Channel y ∈ [0, W], walls v = 0 at y = 0, W, f = f₀ + β(y − W/2), fields
    ∝ e^{i(kx − ωt)}:

        −iωû − fv̂ = −ikg′η̂,   −iωv̂ + fû = −g′η̂_y,   −iωη̂ + H(ikû + v̂_y) = 0.

    With v̂ = iṽ and η̂ = (c/g′)η′, c = √(g′H), this is the real, symmetric
    eigenproblem

        ωû = −fṽ + ckη′,   ωṽ = −fû − cη′_y,   ωη′ = ckû + cṽ_y.

    Discretised on a 1-D staggered grid of N cells (û, η′ at centres, ṽ on
    the N − 1 interior faces): ∂_y from centres to faces is the difference G
    and ṽ_y = −Gᵀṽ; the Coriolis terms are −A(fṽ) and −f(Aᵀû), A the
    two-point average from faces to centres (wall faces zero). The matrix is
    symmetric, so ω is real, and the error is O(Δy²). Unknowns ordered
    (û, ṽ, η′), size 3N − 1."""
    c = math.sqrt(p.gprime * p.H)
    dy = W / N
    y_f = np.arange(1, N) * dy
    f_f = p.f0 + p.beta * (y_f - W / 2)
    A = np.zeros((N, N - 1))
    A[np.arange(N - 1), np.arange(N - 1)] = 0.5
    A[np.arange(1, N), np.arange(N - 1)] = 0.5
    G = np.zeros((N - 1, N))
    G[np.arange(N - 1), np.arange(N - 1)] = -1.0 / dy
    G[np.arange(N - 1), np.arange(1, N)] = 1.0 / dy
    iu, iv, ie = slice(0, N), slice(N, 2 * N - 1), slice(2 * N - 1, 3 * N - 1)
    M = np.zeros((3 * N - 1, 3 * N - 1))
    M[iu, iv] = -A * f_f[None, :]
    M[iv, iu] = M[iu, iv].T
    M[iu, ie] = c * k * np.eye(N)
    M[ie, iu] = c * k * np.eye(N)
    M[iv, ie] = -c * G
    M[ie, iv] = M[iv, ie].T
    return M


def sw_channel_rossby_omega(p, k, n, W, N=400, extrapolate=True):
    """Frequency of the n-th Rossby normal mode of the continuous linear
    shallow-water channel (``sw_channel_matrix``), k > 0.

    The mode is the eigenvalue nearest the QG estimate ``rossby_channel_omega``
    for n; it must be nearer to it than to the QG estimates for n ± 1. With
    ``extrapolate`` the eigen-solves at N and 2N are combined by Richardson
    extrapolation for the O(Δy²) error, ω = ω_{2N} + (ω_{2N} − ω_N)/3."""

    def solve(m):
        w = np.linalg.eigvalsh(sw_channel_matrix(p, k, W, m))
        guess = [rossby_channel_omega(p, k, j, W) for j in (n - 1, n, n + 1) if j >= 1]
        pick = w[np.argmin(np.abs(w - rossby_channel_omega(p, k, n, W)))]
        nearest = min(guess, key=lambda g: abs(pick - g))
        if nearest != rossby_channel_omega(p, k, n, W):
            raise RuntimeError(f"Rossby mode n = {n} is ambiguous: eigenvalue {pick:.4g}")
        return float(pick)

    if not extrapolate:
        return solve(N)
    w1, w2 = solve(N), solve(2 * N)
    return w2 + (w2 - w1) / 3.0


# ------------------------------------------------------------------ geostrophic balance


def geostrophic_bump_fields(p, eta0=1.0):
    """f-plane bump in geostrophic balance, as an SWState (doubly periodic).

    η = η₀ exp(cos(ax) + cos(by)) minus its mean over the grid's centres,
    a = 2π/Lx, b = 2π/Ly; u = −(g′/f₀)∂η/∂y and v = (g′/f₀)∂η/∂x from the
    analytic derivatives, at their own faces; h = H + η."""
    x_c, y_c, x_f, y_f = grid_positions(p)
    a, b = 2 * math.pi / p.Lx, 2 * math.pi / p.Ly

    def bump(x, y):
        return eta0 * np.exp(np.cos(a * x)[None, :] + np.cos(b * y)[:, None])

    eta = bump(x_c, y_c)
    eta = eta - eta.mean()
    s = p.gprime / p.f0
    u = -s * bump(x_f, y_c) * (-b * np.sin(b * y_c))[:, None]
    v = s * bump(x_c, y_f) * (-a * np.sin(a * x_c))[None, :]
    return SWState(u, v, p.H + eta)
