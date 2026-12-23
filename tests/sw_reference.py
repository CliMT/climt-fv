"""Reference solutions for the shallow-water validation tests (spec §6).

Linear waves (Task 4): the C-grid and continuous inertia–gravity
frequencies, the Kelvin wave, the QG Rossby channel mode, the normal-mode
frequency of the continuous linear shallow-water channel, and a bump in
geostrophic balance. Arakawa & Lamb (1977) and Gill (1982) are cited without
equation numbers (not checked against the originals); each relation here is
derived in its docstring and tested.

Grid positions are computed here from ``p`` alone (face k between cells
k − 1 and k, x_f = k·Δx, x_c = (k + ½)Δx), not taken from the model's
``geometry``. Pure NumPy (numpy.linalg only), except the Munk no-slip
reference (Task 6), which solves a sparse system with scipy.sparse
(imported there; scipy is a test-only dependency).
"""

import functools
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


def cgrid_inertia_gravity_omega(k, ell, p):
    """Frequency of the linear f-plane C-grid inertia–gravity wave (k, l).

    ω² = f₀² cos²(kΔx/2) cos²(lΔy/2)
         + 4g′H (sin²(kΔx/2)/Δx² + sin²(lΔy/2)/Δy²)   (Arakawa & Lamb 1977).

    The two-point average between u- and v-positions multiplies a mode by
    cos(kΔx/2) along x (cos(lΔy/2) along y), and the centred difference by
    2i sin(kΔx/2)/Δx; the Coriolis term averages over both axes."""
    dx, dy = p.Lx / p.nx, p.Ly / p.ny
    cx, cy = math.cos(k * dx / 2), math.cos(ell * dy / 2)
    sx, sy = math.sin(k * dx / 2), math.sin(ell * dy / 2)
    return math.sqrt((p.f0 * cx * cy) ** 2
                     + 4 * p.gprime * p.H * (sx**2 / dx**2 + sy**2 / dy**2))


def inertia_gravity_omega(k, ell, p):
    """Continuous inertia–gravity frequency √(f₀² + g′H(k² + l²))."""
    return math.sqrt(p.f0**2 + p.gprime * p.H * (k * k + ell * ell))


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


# ------------------------------------------------------------------ steady gyres


def _wind_wavenumber(p):
    """k with τ_x = −τ₀ cos(ky): π/L_y ("single"), 2π/L_y ("double"), 0 ("none")."""
    return {"single": 1.0, "double": 2.0, "none": 0.0}[p.wind] * math.pi / p.Ly


def _gyre_coefficients(p, walls):
    """Roots m_j, scaled-exponential origins x_j, coefficients C_j and the
    particular solution F_p of the gyre ODE (see ``gyre_profile``)."""
    if p.A > 0 and walls != "free-slip":
        raise NotImplementedError(
            "no-slip walls with A > 0: ψ is not separable; use munk_noslip_reference")
    if p.A == 0 and p.r == 0:
        raise ValueError("r = A = 0: the Sverdrup balance cannot meet both walls")
    k = _wind_wavenumber(p)
    c = p.tau0 * k / (p.rho0 * p.H)
    A, r, beta, Lx = p.A, p.r, p.beta, p.Lx
    # Characteristic polynomial in μ = m·L_x (roots O(L_x/δ), well scaled):
    # A(m⁴ − 2k²m² + k⁴) − r(m² − k²) − βm = 0, normalised by its largest
    # coefficient; degree 2 when A = 0.
    coef = np.array([A / Lx**4, 0.0, -(2 * A * k**2 + r) / Lx**2, -beta / Lx,
                     A * k**4 + r * k**2])
    if A == 0:
        coef = coef[2:]
    coef = coef / np.max(np.abs(coef))
    mu = np.roots(coef).astype(complex)
    for _ in range(3):  # Newton polish
        mu = mu - np.polyval(coef, mu) / np.polyval(np.polyder(coef), mu)
    m = mu / Lx
    # Scaled exponentials e^{m(x − x_j)}: x_j = L_x for growing roots, 0 for
    # decaying ones, so no term exceeds 1 on [0, L_x].
    xr = np.where(m.real > 0, Lx, 0.0)
    Fp = c / (A * k**4 + r * k**2)
    rows, rhs = [], []
    for xw in (0.0, Lx):
        e = np.exp(m * (xw - xr))
        rows.append(e)
        rhs.append(-Fp)
        if A > 0:  # free slip: F'' = 0
            rows.append(m**2 * e)
            rhs.append(0.0)
    C = np.linalg.solve(np.array(rows), np.array(rhs, dtype=complex))
    return m, xr, C, Fp


def gyre_profile(p, x, walls, deriv=0):
    """F(x) (or its ``deriv``-th derivative) with ψ = F(x) sin(ky) the steady
    solution of the linear vorticity equation (spec §3)

        A∇⁴ψ − r∇²ψ − β∂ψ/∂x = −k·∇×τ/(ρ₀H),

    for τ_x = −τ₀ cos(ky), k = π/L_y ("single") or 2π/L_y ("double"):
    ∇×τ = −τ₀k sin(ky), so F satisfies the constant-coefficient ODE

        A(F'''' − 2k²F'' + k⁴F) − r(F'' − k²F) − βF' = τ₀k/(ρ₀H) ≡ c,

    with F = 0 at x = 0, L_x, and F'' = 0 there when A > 0 (free slip:
    ∇²ψ = (F'' − k²F) sin(ky) = 0 on the walls; ψ = ∇²ψ = 0 hold on the
    y-walls through sin(ky)). Stommel (1948) is A = 0; Munk (1950) free-slip
    is A > 0. The solution is F_p + Σ C_j e^{m_j(x − x_j)}: F_p = c/(Ak⁴ + rk²),
    m_j the roots of A(m⁴ − 2k²m² + k⁴) − r(m² − k²) − βm = 0 (``numpy.roots``
    on the polynomial in m·L_x, Newton-polished), x_j = L_x for Re m_j > 0
    and 0 otherwise, and C_j from the 2×2 or 4×4 boundary-condition solve.
    Units: m² s⁻¹ (velocity streamfunction; the transport is H·ψ)."""
    x = np.asarray(x, dtype=float)
    if p.wind == "none":
        return np.zeros_like(x)
    m, xr, C, Fp = _gyre_coefficients(p, walls)
    z = m[:, None] * (x.ravel()[None, :] - xr[:, None])
    if deriv == 0:
        # F = (F_p + Σ C_j) + Σ C_j (e^{z_j} − 1): F_p and the slow interior
        # exponential nearly cancel (|C_j| ≈ F_p ≫ |F| when the interior
        # root is small), and this form keeps the point-to-point round-off at
        # ε|F| instead of ε·F_p, which matters for finite-difference checks.
        F = (Fp + np.sum(C)) + np.sum(C[:, None] * np.expm1(z), axis=0)
    else:
        F = np.sum(C[:, None] * m[:, None] ** deriv * np.exp(z), axis=0)
    return F.real.reshape(x.shape)


def gyre_reference(p, x, y, walls):
    """ψ(y, x) = F(x) sin(ky) on the grid of ``y`` × ``x``, shape
    (len(y), len(x)); see ``gyre_profile``. ``walls`` is "free-slip" or, for
    A = 0 (no viscous wall condition), anything; no-slip with A > 0 raises
    NotImplementedError (not separable)."""
    F = gyre_profile(p, x, walls)
    k = _wind_wavenumber(p)
    return np.sin(k * np.asarray(y, dtype=float))[:, None] * F[None, :]


# ------------------------------------------------------------------ Munk, no slip


def _second_difference(n, h, walls):
    """1-D second differences on nodes 0 … n (spacing h) of ψ given at the
    interior nodes 1 … n − 1, with ψ = 0 on nodes 0 and n.

    Returns (G, L): G, (n + 1) × (n − 1), gives ψ'' at every node, the wall
    rows from a ghost node beyond the wall: ψ_{−1} = ψ_1 (no slip,
    ∂ψ/∂n = 0 by a centred difference, so ψ''_0 = 2ψ_1/h²) or
    ψ_{−1} = −ψ_1 (free slip, ψ''_0 = 0); L = G[1:−1], (n − 1) × (n − 1),
    the Dirichlet second difference at the interior nodes."""
    from scipy import sparse

    m = n - 1
    L = sparse.diags([np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)], [-1, 0, 1]) / h**2
    wall = 2.0 / h**2 if walls == "no-slip" else 0.0
    first = sparse.csr_matrix(([wall], ([0], [0])), shape=(1, m))
    last = sparse.csr_matrix(([wall], ([0], [m - 1])), shape=(1, m))
    G = sparse.vstack([first, L, last])
    return G.tocsr(), L.tocsr()


def munk_fd_operator(p, n, walls):
    """Second-order finite-difference operator of the linear steady vorticity
    equation (``gyre_profile``)

        A∇⁴ψ − r∇²ψ − β∂ψ/∂x

    on the corners of an n × n grid over the basin (nodes x_i = iL_x/n,
    y_j = jL_y/n, i, j = 0 … n), acting on ψ at the (n − 1)² interior
    nodes, ordered row-major (y outer, x inner); ψ = 0 on the walls.

    ∇⁴ψ is the five-point Laplacian of ζ = ∇²ψ, where ζ is the five-point
    Laplacian of ψ at every node, including the wall nodes: there the
    second difference across the wall uses a ghost node (``walls``:
    "no-slip", ψ_{−1} = ψ_1, so ∂ψ/∂n = 0 and ζ_wall = 2ψ_1/Δ², Thom's
    formula; "free-slip", ψ_{−1} = −ψ_1, ζ_wall = 0), and the second
    difference along the wall vanishes (ψ = 0 there). This is the C-grid
    model's corner vorticity with its no-slip and free-slip wall rules.
    With G the 1-D second difference to all nodes and L its interior rows
    (``_second_difference``), the Laplacian of ζ at the interior nodes is

        ∇⁴ = B_y ⊗ I + 2 L_y ⊗ L_x + I ⊗ B_x,   B = D·G,

    D the interior second difference of a field on all nodes (so D·E = L,
    E the zero-wall embedding). ∂/∂x is the centred difference
    (ψ_{i+1} − ψ_{i−1})/(2Δx). Returns a CSR matrix."""
    from scipy import sparse

    if walls not in ("no-slip", "free-slip"):
        raise ValueError(f"walls must be 'no-slip' or 'free-slip', got {walls!r}")
    ops = []
    for Lb in (p.Lx, p.Ly):
        h = Lb / n
        G, L = _second_difference(n, h, walls)
        D = sparse.diags([np.ones(n - 1), -2 * np.ones(n - 1), np.ones(n - 1)], [0, 1, 2],
                         shape=(n - 1, n + 1)) / h**2
        ops.append((h, L, (D @ G).tocsr()))
    (hx, Lx_, Bx), (_, Ly_, By) = ops
    m = n - 1
    eye = sparse.identity(m, format="csr")
    Cx = sparse.diags([-np.ones(m - 1), np.ones(m - 1)], [-1, 1]) / (2 * hx)
    bih = sparse.kron(By, eye) + 2 * sparse.kron(Ly_, Lx_) + sparse.kron(eye, Bx)
    lap = sparse.kron(Ly_, eye) + sparse.kron(eye, Lx_)
    M = p.A * bih - p.r * lap - p.beta * sparse.kron(eye, Cx)
    return M.tocsr()


def munk_fd_solve(p, n, walls, forcing=None):
    """ψ (m² s⁻¹) on the (n + 1) × (n + 1) corners of an n × n grid over the
    basin, from a sparse direct solve (``scipy.sparse.linalg.spsolve``) of
    ``munk_fd_operator``(p, n, walls)·ψ = forcing, zero on the walls.

    ``forcing`` (n − 1, n − 1) at the interior nodes defaults to the wind's,
    −k·∇×τ/(ρ₀H) = (τ₀k/(ρ₀H)) sin(ky) for τ_x = −τ₀ cos(ky)."""
    from scipy.sparse.linalg import spsolve

    if forcing is None:
        k = _wind_wavenumber(p)
        y = np.arange(1, n) * (p.Ly / n)
        c = p.tau0 * k / (p.rho0 * p.H)
        forcing = np.broadcast_to((c * np.sin(k * y))[:, None], (n - 1, n - 1))
    forcing = np.asarray(forcing, dtype=float)
    if forcing.shape != (n - 1, n - 1):
        raise ValueError(f"forcing must have shape {(n - 1, n - 1)}, got {forcing.shape}")
    sol = spsolve(munk_fd_operator(p, n, walls), forcing.ravel(), permc_spec="MMD_AT_PLUS_A")
    psi = np.zeros((n + 1, n + 1))
    psi[1:-1, 1:-1] = sol.reshape(n - 1, n - 1)
    return psi


@functools.lru_cache(maxsize=8)
def _munk_noslip_cached(A, r, beta, tau0, rho0, H, wind, Lx, Ly, n_ref):
    from climt_fv.shallow_water import SWParams

    p = SWParams(Lx=Lx, Ly=Ly, beta=beta, A=A, r=r, tau0=tau0, rho0=rho0, H=H, wind=wind,
                 walls="no-slip")
    psi = munk_fd_solve(p, n_ref, "no-slip")
    psi.setflags(write=False)
    return psi


def _linear_weights(x_nodes, x):
    """Indices i and weights w with f(x) ≈ (1 − w) f[i] + w f[i + 1] on the
    uniform nodes ``x_nodes``."""
    h = x_nodes[1] - x_nodes[0]
    s = np.clip((np.asarray(x, dtype=float) - x_nodes[0]) / h, 0.0, x_nodes.size - 1)
    i = np.minimum(np.floor(s).astype(int), x_nodes.size - 2)
    return i, s - i


def munk_noslip_reference(p, n_ref):
    """No-slip Munk reference ψ (m² s⁻¹, velocity streamfunction, Vallis
    2017 ch. 19 signs: u = −∂ψ/∂y, v = ∂ψ/∂x) at the model's corners,
    shape (ny + 1, nx + 1).

    The linear steady vorticity equation A∇⁴ψ − r∇²ψ − β∂ψ/∂x =
    −k·∇×τ/(ρ₀H) with ψ = ∂ψ/∂n = 0 on all four walls is not separable;
    it is solved by ``munk_fd_solve`` on an n_ref × n_ref grid (second
    order, ghost-node closure of the no-slip condition) and interpolated
    bilinearly to the model's corners (exact where the corners are
    reference nodes, i.e. when nx and ny divide n_ref). The solve is cached
    per physical parameters and n_ref (``p.nx``, ``p.ny`` and ``p.walls``
    play no part in it)."""
    psi = _munk_noslip_cached(p.A, p.r, p.beta, p.tau0, p.rho0, p.H, p.wind, p.Lx, p.Ly,
                              int(n_ref))
    xr = np.linspace(0.0, p.Lx, n_ref + 1)
    yr = np.linspace(0.0, p.Ly, n_ref + 1)
    _, _, x_f, y_f = grid_positions(p)
    ix, wx = _linear_weights(xr, x_f)
    iy, wy = _linear_weights(yr, y_f)
    along_x = psi[:, ix] * (1 - wx) + psi[:, ix + 1] * wx
    return along_x[iy] * (1 - wy)[:, None] + along_x[iy + 1] * wy[:, None]
