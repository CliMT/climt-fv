"""Gyre diagnostics of the shallow-water core (spec §5).

Every function takes NumPy or JAX arrays and returns NumPy arrays or Python
floats (inputs are converted with ``numpy.asarray``). Notation and signs
follow Vallis (2017) ch. 19: u = −∂ψ/∂y, v = ∂ψ/∂x, δ_S = r/β,
δ_M = (A/β)^{1/3}, δ_I = (U/β)^{1/2}.

Integrals carry no density: the transport streamfunction and Sverdrup
transport are in m³ s⁻¹ (1 Sv = 1e6 m³ s⁻¹), ``total_mass`` is a volume in m³
(times ρ₀ for kg), ``energy`` is in m⁵ s⁻² (times ρ₀ for J) and
``potential_enstrophy`` in m s⁻² (h·q²·Δx·Δy with q in m⁻¹ s⁻¹).
"""

import math

import numpy as np

from climt_fv.shallow_water.operators import corner_vorticity, h_at_q, h_at_u, h_at_v
from climt_fv.shallow_water.params import SWParams, geometry, resolve_phys

__all__ = [
    "analytic_widths",
    "boundary_current_width",
    "energy",
    "potential_enstrophy",
    "resolution_warnings",
    "sverdrup_transport",
    "total_mass",
    "transport_streamfunction",
]


def _np_fields(state):
    """u, v and h as NumPy arrays."""
    return tuple(np.asarray(x, dtype=float) for x in state[:3])


# ------------------------------------------------------------------ transports


def transport_streamfunction(U, p: SWParams) -> np.ndarray:
    """Transport streamfunction ψ at corners, (nyv, nxu), in m³ s⁻¹.

    ψ = 0 on the south wall and ψ[j + 1, i] = ψ[j, i] − U[j, i]·Δy (so
    U = −∂ψ/∂y), with U = h_u·u the zonal mass flux on x-faces (e.g.
    ``RunResult.flux[0]``). For a discretely non-divergent flow (a steady
    state) the sum is path-independent, ψ[j, i + 1] − ψ[j, i] = V[j, i]·Δx,
    and ψ vanishes on the north wall; ψ on the north wall is the net zonal
    transport across each meridian, so it measures how far from steady the
    flow is. On a periodic y-axis the last row (= the first) is dropped."""
    U = np.asarray(U, dtype=float)
    dy = p.Ly / p.ny
    psi = np.concatenate([np.zeros((1, U.shape[-1])), -np.cumsum(U * dy, axis=0)], axis=0)
    return psi[: p.ny + (0 if p.periodic_y else 1)]


def boundary_current_width(V, p: SWParams) -> float:
    """Width (m) of the western boundary current: (∫₀^{x₀} V dx)/V_max at the
    v-row nearest y = L_y/2.

    V (nyv, nx) is the meridional mass flux (or velocity) at cell centres;
    V_max is its value of largest magnitude in that row (the sign is taken
    from it, so a southward current works too), and x₀ is the first zero
    crossing east of the maximum (L_x if none). V is read as the piecewise
    linear interpolant through the cell centres, extended to the walls
    x = 0, L_x by quadratic extrapolation from the three nearest centres
    (the Stommel current is largest on the wall); V_max is taken over these
    nodes and the integral is exact for the interpolant. For V ∝ e^{−x/δ}
    the width is δ, up to O(Δx²) and the e^{−L_x/δ} tail.

    Raises ValueError on a periodic x-axis (no western wall)."""
    if p.periodic_x:
        raise ValueError("boundary_current_width needs walls in x (periodic_x is True)")
    V = np.asarray(V, dtype=float)
    dx = p.Lx / p.nx
    y_f = np.arange(V.shape[0]) * (p.Ly / p.ny)
    row = V[int(np.argmin(np.abs(y_f - p.Ly / 2)))]
    xs = np.concatenate([[0.0], (np.arange(p.nx) + 0.5) * dx, [p.Lx]])
    vs = np.concatenate([[(15 * row[0] - 10 * row[1] + 3 * row[2]) / 8], row,
                         [(15 * row[-1] - 10 * row[-2] + 3 * row[-3]) / 8]])
    imax = int(np.argmax(np.abs(vs)))
    vmax = vs[imax]
    if vmax == 0:
        return 0.0
    vs = vs / vmax  # positive near the maximum
    neg = np.nonzero(vs[imax:] <= 0)[0]
    if neg.size:
        i1 = imax + int(neg[0])  # first node at or past the crossing
        x0 = xs[i1 - 1] + (xs[i1] - xs[i1 - 1]) * vs[i1 - 1] / (vs[i1 - 1] - vs[i1])
        xs = np.concatenate([xs[:i1], [x0]])
        vs = np.concatenate([vs[:i1], [0.0]])
    return float(np.sum(0.5 * (vs[1:] + vs[:-1]) * np.diff(xs)))


def _wind_curl_mid(p):
    """k·∇×τ = −∂τ_x/∂y at y = L_y/2 for the analytic wind (N m⁻³)."""
    n = {"single": 1.0, "double": 2.0, "none": 0.0}[p.wind]
    if n == 0.0:
        return 0.0
    k = n * math.pi / p.Ly
    return -p.tau0 * k * math.sin(k * p.Ly / 2)


def sverdrup_transport(p: SWParams) -> float:
    """Sverdrup meridional transport across the basin at y = L_y/2 (m³ s⁻¹):
    L_x·(k·∇×τ)/(ρ₀β), from the analytic wind (βV = k·∇×τ/ρ₀ in the
    interior). Negative (southward) for the single gyre, 0 at mid-basin for
    the double gyre and without wind; ``math.inf`` if β = 0."""
    if p.beta == 0:
        return math.inf
    return p.Lx * _wind_curl_mid(p) / (p.rho0 * p.beta)


# ------------------------------------------------------------------ widths


def analytic_widths(p: SWParams, U=None) -> dict:
    """Analytic boundary-layer widths (m): "stommel" r/β, "munk" (A/β)^{1/3}
    and "inertial" (|U|/β)^{1/2} for a boundary-current speed U (None if U
    is not given).

    A width is ``math.inf`` when its formula is undefined for the parameters:
    β = 0 (no westward intensification, every width), or a zero numerator
    (r = 0, A = 0 or U = 0: that layer does not exist). Never divides by
    zero."""

    def width(num, power):
        if p.beta == 0 or num == 0:
            return math.inf
        return (num / abs(p.beta)) ** power

    return {
        "stommel": width(p.r, 1.0),
        "munk": width(p.A, 1.0 / 3.0),
        "inertial": None if U is None else width(abs(float(U)), 0.5),
    }


def resolution_warnings(p: SWParams, U=None) -> list:
    """Messages for under-resolved boundary layers, one per width below
    3·max(Δx, Δy): Stommel if r > 0, Munk if A > 0, inertial if U is given;
    one message when r = A = 0 (no friction: no frictional boundary layer
    and no steady state) and one when β = 0 (no western boundary current
    forms). Empty when everything is resolved."""
    msgs = []
    if p.r == 0 and p.A == 0:
        msgs.append("no friction (r = A = 0): no western boundary layer and no "
                    "steady state.")
    if p.beta == 0:
        msgs.append("β = 0: no western boundary current forms (the boundary-layer "
                    "widths r/β, (A/β)^(1/3), (U/β)^(1/2) are undefined).")
        return msgs
    d = max(p.Lx / p.nx, p.Ly / p.ny)
    w = analytic_widths(p, U)
    checks = [("Stommel", "r/β", w["stommel"], p.r > 0, "increase r"),
              ("Munk", "(A/β)^(1/3)", w["munk"], p.A > 0, "increase A"),
              ("inertial", "(U/β)^(1/2)", w["inertial"], U is not None, "")]
    for name, formula, width, active, fix in checks:
        if active and width < 3 * d:
            hint = f"{fix} or refine the grid" if fix else "refine the grid"
            msgs.append(
                f"{name} layer width {formula} = {width / 1e3:.3g} km spans only "
                f"{width / d:.2g} grid cells (Δ = {d / 1e3:.3g} km); at least 3 are needed: "
                f"{hint}.")
    return msgs


# ------------------------------------------------------------------ integrals


def total_mass(state, p: SWParams) -> float:
    """Σ h·Δx·Δy over cells (m³; times ρ₀ for kg)."""
    h = np.asarray(state[2], dtype=float)
    return float(h.sum() * (p.Lx / p.nx) * (p.Ly / p.ny))


def energy(state, p: SWParams, phys=None) -> float:
    """Σ(½h_u u²)·ΔxΔy + Σ(½h_v v²)·ΔxΔy + Σ(½g′h²)·ΔxΔy (m⁵ s⁻²).

    Kinetic energy on the faces with h_u, h_v the model's thickness on faces
    (``h_at_u``, ``h_at_v``; H in linear mode, consistent with the linear
    mass fluxes H·u). This is Sadourny's (1975, p. 682)
    E = ½Σ(P² + avg_x(P)·u² + avg_y(P)·v²) divided by g′ (his P = g′h), the
    energy his eq. (3) conserves; with u = 0 on wall faces it also equals
    Σ_centres h·½(avg_x u² + avg_y v²).
    The potential energy includes the rest state's ½g′H² per cell, a
    constant under mass conservation. g′ and H come from ``phys`` if given."""
    ph = resolve_phys(p, phys)
    u, v, h = _np_fields(state)
    hu, hv = (h_at_u(h, p), h_at_v(h, p)) if p.nonlinear else (ph.H, ph.H)
    e = (0.5 * hu * u**2).sum() + (0.5 * hv * v**2).sum() + (0.5 * ph.gprime * h**2).sum()
    return float(e * (p.Lx / p.nx) * (p.Ly / p.ny))


def potential_enstrophy(state, p: SWParams, phys=None) -> float:
    """Σ ½·h_q·q²·ΔxΔy over all corners, q = (f + ζ)/h_q.

    Sadourny's (1975, p. 682) Z = ½Σ η²·avg_y(avg_x(P)), the quantity his
    eq. (4) conserves on a periodic plane, with η = q and P → h.

    ζ is ``corner_vorticity`` (wall rule of ``p.walls``) and h_q is
    ``h_at_q`` (mean of the cells around a corner), so in nonlinear mode q is
    the model's PV. In linear mode h_q = H, consistent with the linear
    model's energy (the model itself uses q = f/H there; ζ is added here so
    the diagnostic sees the flow). In linear mode this is a diagnostic only,
    not a conserved quantity of the linear model: the linearised PV,
    (f + ζ)/H − f(h − H)/H², is not what is summed here. Every corner,
    including wall corners, counts with the full ΔxΔy. H comes from ``phys``
    if given."""
    u, v, h = _np_fields(state)
    g = geometry(p)
    zeta = corner_vorticity(u, v, p, g)
    hq = h_at_q(h, p) if p.nonlinear else resolve_phys(p, phys).H
    q = (g.f_q + zeta) / hq
    return float((0.5 * hq * q**2).sum() * g.dx * g.dy)
