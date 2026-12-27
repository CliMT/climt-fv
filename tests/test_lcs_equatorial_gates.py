"""Equatorial gates of the LCS spec (§7): gate 10a, the x-uniform equatorial
wind of the Video 10.4 set-up (via 10.3a).

Mode 1 (c = 2.65 m s⁻¹, H = 278.6 m, no mixing) on JAX, equatorial β-plane,
cyclic in x, walls at ±30°, and a uniform eastward stress τ₀ = 0.15 N m⁻²
switched on at t = 0. The forcing per unit mass is F = τ₀/(ρ₀H) =
5.25×10⁻⁷ m s⁻². The response is x-uniform, so p_x = 0 everywhere, and the
x-momentum equation is u_t = F + βy v.

- On the equator, y = 0, so u = F·t exactly, at any time: the fronts from the
  walls change v and p but not the forcing of u on y = 0.
- Away from the equator, a fluid column spun up from rest on the local
  f = βy oscillates inertially about the Ekman drift: v = −(F/f)(1 − cos ft).
  The mean of v over one inertial period 2π/|f| is then −F/(βy). At
  |y| ≥ 5R₀ (R₀ = (c/β)^½ = 341 km, so |lat| ≥ 15.3°) the correction from the
  growing pressure gradient is below 2(R₀/y)⁴ = 0.3%.

Gate 10a replaces spec gate 10's "until the fronts arrive" with these exact
statements. Task 18 keeps the 14.1a patch measurement as a reported number.
"""

import math

import numpy as np
import pytest

from climt_fv.lcs import BETA_EQ, MODE1, RHO0, Domain
from climt_fv.lcs import domain as lcs_domain
from climt_fv.lcs.driver import run_mode

DAY = 86400.0
M_PER_DEG = lcs_domain.RE * math.pi / 180.0
NOTEBOOK_RES = 0.25


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)


def x_uniform_jet(res, days=20.0, every_hours=0.5, mode=MODE1):
    """Run the gate set-up and return (t in s, F, lat_v, u, v). u and v are the
    single columns at the first u and v faces (the response is x-uniform),
    with a t = 0 rest frame prepended: u has shape (n + 1, ny), v (n + 1, ny + 1)."""
    _jax()
    d = Domain(40.0, 50.0, -30.0, 30.0, res, "equatorial", periodic_x=True)
    wind = d.wind("x")
    F = wind.tau0 / (RHO0 * mode.H)
    n = int(round(days * 24.0 / every_hours))
    r = run_mode(d, mode, winds=(wind,), frame_interval=every_hours * 3600.0, n_frames=n,
                 snapshot=lambda s: {"u": s.u[:, 0], "v": s.v[:, 0]}, backend="jax")
    u, v = r.frames[0]["u"], r.frames[0]["v"]
    t = np.concatenate([[0.0], r.t])
    u = np.concatenate([np.zeros_like(u[:1]), u])
    v = np.concatenate([np.zeros_like(v[:1]), v])
    return t, F, d.lat_v, u, v


def equator_error(t, F, lat_v, u):
    """max over t of |ū − F·t|/(F·t_end), where ū is the mean of the two u
    rows beside the equator's v row (cell centres at ∓res/2)."""
    j0 = int(np.argmin(np.abs(lat_v)))
    assert lat_v[j0] == 0.0
    u_eq = 0.5 * (u[:, j0 - 1] + u[:, j0])
    return float(np.max(np.abs(u_eq - F * t)) / (F * t[-1]))


def ekman_errors(t, F, lat_v, v, lat_max=25.0, start_days=0.0, mode=MODE1):
    """(lat, mean v / (−F/(βy)) − 1) on every v row with 5R₀ ≤ |y| and
    |lat| ≤ ``lat_max``, where mean v is the trapezoidal mean over one local
    inertial period 2π/(β|y|) starting at ``start_days``, from the frames
    linearly interpolated onto 2001 points."""
    R0 = math.sqrt(mode.c / BETA_EQ)
    out = []
    for j, lat in enumerate(lat_v):
        y = lat * M_PER_DEG
        if abs(y) < 5.0 * R0 or abs(lat) > lat_max:
            continue
        f = BETA_EQ * y
        period = 2.0 * math.pi / abs(f)
        tt = np.linspace(start_days * DAY, start_days * DAY + period, 2001)
        mean_v = np.trapezoid(np.interp(tt, t, v[:, j]), tt) / period
        out.append((lat, mean_v / (-F / f) - 1.0))
    return np.array(out)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_x_uniform_equatorial_jet():
    """Gate 10a: u = F·t on the equator and the inertial-period mean of v is
    the Ekman drift −F/(βy) at |y| ≥ 5R₀.

    Measured 2026-12-18 (20 days, frames every 30 min, Δt = 1800 s, Ekman rows
    5R₀ ≤ |y|, |lat| ≤ 25°, mean over the first inertial period):

        res    equator error    worst Ekman error
        1.0°   3.3×10⁻²         4.2×10⁻³ (16°S)
        0.5°   8.3×10⁻³         6.9×10⁻⁴ (15.5°N)
        0.25°  2.1×10⁻³         2.3×10⁻⁴ (15.5°N)

    The equator error falls 4× per halving of Δ: it is the β(Δ/2)v term the u
    rows at ±Δ/2 see, because only the corners on y = 0 have f = 0.
    The Ekman error is also near second order. Bars are 1.5× the 0.25° values.

    The Ekman statement holds only before the fronts arrive. Averaging over the
    inertial period that starts on day 3 gives 6.7% at 17.75°N, from
    inertia-gravity transients radiated from the equatorial band. The wall
    fronts are later: rows up to 28° stay within 1.7×10⁻³ over the first period.
    So the gate averages over the first inertial period."""
    t, F, lat_v, u, v = x_uniform_jet(NOTEBOOK_RES)
    assert equator_error(t, F, lat_v, u) <= 1.5 * 2.1e-3
    errs = ekman_errors(t, F, lat_v, v)
    assert len(errs) >= 2 * 30, "too few Ekman rows; check the 5R₀ cut and lat_max"
    assert np.all(np.isin([-1.0, 1.0], np.sign(errs[:, 0])))
    assert np.max(np.abs(errs[:, 1])) <= 1.5 * 2.3e-4
