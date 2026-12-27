"""Wave gates 3, 5 and 6 of the LCS spec (§7), and the resolution checks of
``Domain.regime_warnings``.

Each gate runs the set-up of a McCreary & Shetye video (7.4a, 8.3a, 8.1a,
8.2a) with mode 1 (c = 2.65 m s⁻¹, H = 278.6 m, no mixing) on JAX and
measures one error. The errors were measured at res = 1.0°, 0.5° and 0.25°
(2026-12-17); each docstring holds that table. The bar is 1.5× the error at
0.25°, the grid the Waves notebook uses (the book's grid for basins ≥ 80°
wide). The sponge gate asserts at 0.5° with bars from 0.5°, to keep the
file's run time down; its reflections barely depend on resolution (table in
its docstring).
"""

import math

import numpy as np
import pytest

from climt_fv.lcs import BETA_EQ, MODE1, Domain, p_from_h
from climt_fv.lcs import domain as lcs_domain
from climt_fv.lcs import waves
from climt_fv.lcs.driver import run_mode
from climt_fv.shallow_water.params import geometry
from tests.lcs_helpers import centroid_x, efold_fit

DAY = 86400.0
M_PER_DEG = lcs_domain.RE * math.pi / 180.0
NOTEBOOK_RES = 0.25
OMEGA = lcs_domain.OMEGA


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)


def _run(domain, mode, initial, days, every):
    """Frames of float64 p (m² s⁻²) and v (m s⁻¹) on the extended domain at
    t = 0, every, …, days (days)."""
    _jax()
    H, scale = mode.H, mode.c**2 / mode.H
    r = run_mode(domain, mode, initial, frame_interval=every * DAY, n_frames=int(round(days / every)),
                 snapshot=lambda s: {"p": (s.h - H) * scale, "v": s.v}, backend="jax")
    p = np.concatenate([p_from_h(np.asarray(initial.h), mode)[None], r.frames[0]["p"]])
    v = np.concatenate([np.asarray(initial.v)[None], r.frames[0]["v"]])
    return np.concatenate([[0.0], r.t / DAY]), p, v


def _centred(err, measured):
    """The centred bar for a systematic, signed error: |err − measured| ≤
    0.5·|measured|, i.e. err stays on the measured side of zero, within
    0.5–1.5× the measured value."""
    return abs(err - measured) <= 0.5 * abs(measured)


def _speed(t_days, positions_m):
    """Least-squares slope of position against time, m s⁻¹."""
    return np.polyfit(t_days * DAY, positions_m, 1)[0]


# ------------------------------------------------------------------ gate 5


def coastal_kelvin_errors(res, lat=10.0, mode=MODE1):
    """Video 7.4a: a coastal Kelvin packet (p₀/g = 10 cm, Δx = 10° at 80°E)
    on the southern wall of a cyclic f-plane channel at ``lat`` (40–140°E,
    ``lat``–``lat`` + 20°N), run 20 days with daily frames.

    Returns (speed error, e-fold error, balance error), each relative:
    - speed: the slope against time of the x-centroid of p² on the wall row,
      vs c. Weighting by p² makes it the centroid of the packet's potential
      energy, which moves at the discrete group velocity and lags when the
      grid disperses the packet;
    - e-fold: the offshore e-folding scale of p on day 20, fitted on the column
      of the wall-row maximum over the rows where p > e⁻³ of its wall value
      (at least 2 rows), vs c/f. It measures how well the initial profile is
      kept over the run, not whether a Kelvin profile forms;
    - balance: the slope of the centroid of p over all rows, vs c. This is
      not a speed check: continuity gives d/dt Σx·p = c²Σu exactly, and the
      initial u = p/c makes it c at t = 0 by construction, so it measures only
      how far the run drifts from u = p/c (Kelvin balance)."""
    d = Domain(40.0, 140.0, lat, lat + 20.0, res, "f", lat0=lat, periodic_x=True)
    t, p, _ = _run(d, mode, waves.coastal_kelvin(d, mode, 80.0, 10.0), 20.0, 1.0)
    g = geometry(d.params(mode))
    speed = _speed(t, [centroid_x(p[n, 0] ** 2, g.x_c) for n in range(t.size)])
    balance = _speed(t, [centroid_x(p[n], g.x_c) for n in range(t.size)])
    R = mode.c / (2.0 * OMEGA * math.sin(math.radians(lat)))
    prof = p[-1][:, int(np.argmax(p[-1][0]))]
    keep = prof > math.exp(-3.0) * prof[0]
    keep[:2] = True
    return (speed / mode.c - 1.0, efold_fit(prof[keep], g.y_c[keep]) / R - 1.0,
            balance / mode.c - 1.0)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_coastal_kelvin_speed_and_decay():
    """Gate 5, coastal Kelvin wave (7.4a set-up; see ``coastal_kelvin_errors``).

    Measured (2026-12-17), relative errors; c/f = 104.7 km at 10°N:

    | res   | cells per c/f | speed (p², wall row) | e-fold  | balance (p centroid) |
    |-------|---------------|----------------------|---------|----------------------|
    | 1.0°  | 0.94          | −1.03%               | −7.93%  | −5.00%               |
    | 0.5°  | 1.88          | −0.276%              | −2.13%  | −1.31%               |
    | 0.25° | 3.76          | −0.0723%             | −0.580% | −0.333%              |

    The speed error converges at second order and is set by the packet's
    cells in x, not by c/f: moving the wall from 5°N to 20°N at 0.25° (7.5 to
    1.9 cells per c/f) changes it only from −0.0730% to −0.0701%.

    The speed diagnostic can fail: with the pressure gradient of the u
    equation scaled by 0.9 (throwaway run, 0.25°; theory c√0.9, −5.13%) it
    gives −5.22%, while the balance check, an identity of continuity, stays
    at −0.332%.

    Bars:
    - speed: centred on the measured, signed 0.25° error (``_centred``):
      −0.108% ≤ err ≤ −0.036%;
    - e-fold: symmetric, |err| ≤ 1.5× the 0.25° error = 0.87% (a resolution
      error whose size, not sign, matters; ``MIN_CELLS_PER_DEFORMATION_RADIUS``
      is read off the same bar);
    - balance: symmetric, |err| ≤ 1.5 × 0.333% = 0.50%. It checks Kelvin
      balance (u = p/c), not the speed."""
    speed, efold, balance = coastal_kelvin_errors(NOTEBOOK_RES)
    assert _centred(speed, -7.23e-4)
    assert abs(efold) <= 0.0087
    assert abs(balance) <= 0.0050


def equatorial_kelvin_errors(res, mode=MODE1):
    """Video 8.3a: an equatorial Kelvin packet (p₀/g = 10.2 cm, Δx = 20° at
    60°E) in a cyclic 0–150°E, 20°S–20°N basin, run 20 days with daily frames.

    Returns (speed error, R₀ error), each relative:
    - speed: the slope against time of the x-centroid of p² over the rows
      within ±R₀ of the equator, vs c (see ``coastal_kelvin_errors`` for why
      p² and not p);
    - R₀: p ∝ e^{−y²/2R₀²} fitted on day 20 on the column of the maximum of
      the row next to the equator, over the rows where p > e⁻³ of the
      column's maximum (``efold_fit`` against y²/2 gives R₀²), vs (c/β)^{1/2}.
      It measures how well the initial profile is kept, not whether it forms."""
    d = Domain(0.0, 150.0, -20.0, 20.0, res, "equatorial", periodic_x=True)
    t, p, _ = _run(d, mode, waves.equatorial_kelvin(d, mode, 60.0, 20.0), 20.0, 1.0)
    pp = d.params(mode)
    g = geometry(pp)
    ye = g.y_c - pp.y0
    R0 = math.sqrt(mode.c / BETA_EQ)
    band = np.abs(ye) <= R0
    speed = _speed(t, [centroid_x(p[n][band] ** 2, g.x_c) for n in range(t.size)])
    j = int(np.argmin(np.abs(ye)))
    prof = p[-1][:, int(np.argmax(p[-1][j]))]
    keep = prof > math.exp(-3.0) * prof.max()
    return speed / mode.c - 1.0, math.sqrt(efold_fit(prof[keep], 0.5 * ye[keep] ** 2)) / R0 - 1.0


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_equatorial_kelvin_speed_and_decay():
    """Gate 5, equatorial Kelvin wave (8.3a set-up; see
    ``equatorial_kelvin_errors``).

    R₀ is the model's (c/β)^{1/2} = 340 km (c = 2.65 m s⁻¹, β = 2Ω/Re =
    2.29×10⁻¹¹ m⁻¹ s⁻¹). The 8.3a caption prints R₀ = 351 km, which matches
    neither this nor the book's own β = 2.28×10⁻¹¹ (341 km); 351 km would need
    c = 2.81 m s⁻¹. The gate uses the model's R₀.

    Measured (2026-12-17), relative errors:

    | res   | cells per R₀ | speed (p², |y| ≤ R₀) | R₀       |
    |-------|--------------|----------------------|----------|
    | 1.0°  | 3.06         | −0.288%              | −0.829%  |
    | 0.5°  | 6.12         | −0.0729%             | −0.291%  |
    | 0.25° | 12.24        | −0.0185%             | −0.0624% |

    The speed diagnostic can fail: with the pressure gradient of the u
    equation scaled by 0.9 (throwaway run, 0.25°; theory −5.13%) it gives
    −5.35%.

    Bars:
    - speed: centred on the measured, signed 0.25° error (``_centred``):
      −0.0278% ≤ err ≤ −0.0093%;
    - R₀: symmetric, |err| ≤ 1.5× the 0.25° error = 0.094% (a resolution
      error; ``MIN_CELLS_PER_EQUATORIAL_RADIUS`` is read off the same bar)."""
    speed, efold = equatorial_kelvin_errors(NOTEBOOK_RES)
    assert _centred(speed, -1.85e-4)
    assert abs(efold) <= 0.00094


# ------------------------------------------------------------------ gate 6


def packet_group_velocity_error(kind, res, mode=MODE1):
    """Relative error of the v² envelope's centroid speed over 60 days (daily
    frames, least-squares slope) against ``waves.group_velocity``.

    - "rossby" (8.1a): j = 1, P = 45 d, long branch, Δx = 100° at 90°E, in a
      cyclic 90°W–270°E basin;
    - "rossby_broad": the same wave with a 200° envelope, in a cyclic
      180°W–360°E basin, so that the packet holds few wavenumbers besides k;
    - "yanai" (8.2a): P = 15 d, Δx = 60° at 30°E, in a cyclic 150°W–210°E basin.

    Every basin spans ±20° and centres the packet, so that nothing crosses
    the cyclic seam in 60 days (the fastest waves, at c, travel 123°). v² is
    taken at the cell centres (sum of the two faces); Kelvin waves have no v
    and do not enter it."""
    if kind in ("rossby", "rossby_broad"):
        if kind == "rossby":
            d = Domain(-90.0, 270.0, -20.0, 20.0, res, "equatorial", periodic_x=True)
            init = waves.rossby_packet(d, mode)
        else:
            d = Domain(-180.0, 360.0, -20.0, 20.0, res, "equatorial", periodic_x=True)
            init = waves.rossby_packet(d, mode, dlon=200.0)
        om = 2.0 * math.pi / (45.0 * DAY)
        cg = waves.group_velocity(om, waves.k_of_omega(om, 1, mode.c, BETA_EQ, "long"), 1, mode.c, BETA_EQ)
    else:
        d = Domain(-150.0, 210.0, -20.0, 20.0, res, "equatorial", periodic_x=True)
        init = waves.yanai_packet(d, mode)
        om = 2.0 * math.pi / (15.0 * DAY)
        cg = waves.group_velocity(om, waves.yanai_k(om, mode.c, BETA_EQ), 0, mode.c, BETA_EQ)
    t, _, v = _run(d, mode, init, 60.0, 1.0)
    g = geometry(d.params(mode))
    v2 = v[:, :-1] ** 2 + v[:, 1:] ** 2
    return _speed(t, [centroid_x(v2[n], g.x_c) for n in range(t.size)]) / cg - 1.0


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_rossby_broad_group_velocity():
    """Gate 6, the dispersion relation: the 8.1a wave (j = 1, P = 45 d, long;
    c_g = −0.547 m s⁻¹) in a 200° envelope, which holds few wavenumbers
    besides k (see ``packet_group_velocity_error``, "rossby_broad").

    Measured (2026-12-17), relative error of the v² centroid speed:

    | res   | error    |
    |-------|----------|
    | 1.0°  | −6.93%   |
    | 0.5°  | −1.52%   |
    | 0.25° | −0.0733% |

    It can fail: with the pressure gradient of the u equation scaled by 0.9
    (throwaway run, 0.25°) it gives −4.72%.

    Bar: centred on the measured, signed 0.25° error (``_centred``):
    −0.110% ≤ err ≤ −0.037%."""
    assert _centred(packet_group_velocity_error("rossby_broad", NOTEBOOK_RES), -7.33e-4)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_rossby_packet_group_velocity():
    """Gate 6, j = 1 long Rossby packet as the notebook shows it (8.1a; see
    ``packet_group_velocity_error``). c_g = −0.547 m s⁻¹.

    Measured (2026-12-17), relative error of the v² centroid speed:

    | res   | error   |
    |-------|---------|
    | 1.0°  | −9.35%  |
    | 0.5°  | −4.15%  |
    | 0.25° | −2.76%  |

    At 0.25° most of the error is the packet's own spread of wavenumbers, not
    the grid: the 200° envelope of ``test_rossby_broad_group_velocity`` gives
    −0.07%. The error is therefore a systematic bias of this packet, and the
    bar is centred on it (``_centred``): −4.14% ≤ err ≤ −1.38%. A packet
    moving faster than c_g fails."""
    assert _centred(packet_group_velocity_error("rossby", NOTEBOOK_RES), -2.76e-2)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_yanai_packet_group_velocity():
    """Gate 6, Yanai packet (8.2a; see ``packet_group_velocity_error``).
    c_g = +0.740 m s⁻¹.

    Measured (2026-12-17), relative error of the v² centroid speed:

    | res   | error   |
    |-------|---------|
    | 1.0°  | +1.80%  |
    | 0.5°  | +0.628% |
    | 0.25° | +0.291% |

    Bar: centred on the measured, signed 0.25° error (``_centred``):
    +0.146% ≤ err ≤ +0.437%."""
    assert _centred(packet_group_velocity_error("yanai", NOTEBOOK_RES), 2.91e-3)


# ------------------------------------------------------------------ gate 3


def sponge_reflection(wave, sponge, res, widen=1.0):
    """Reflection from one open side: max over the interior and over frames
    after the incident wave reaches that side of |p − p_wide|/max|p_inc|.

    p_wide is the same run with that side's interior widened by ``widen`` times
    its width (1 → twice as wide, so the sponge is twice as far away); both
    runs are compared on the narrow run's interior. max|p_inc| is the peak |p|
    of the initial state. Frames every 2 days.

    - "kelvin": equatorial Kelvin packet (Δx = 20° at 40°E) towards an open
      east side; interior 0–80°E, 20°S–20°N; 140 days. The reflected j = 1
      Rossby waves (c/3) cross the interior in 100 days; the wide run's own
      reflection would reach 80°E only after ~150 days.
    - "rossby45": the 8.1a packet (j = 1, P = 45 d, long; Δx = 100° at 60°E)
      towards an open west side; interior 0–120°E; 300 days.
    - "rossby120": as "rossby45" with P = 120 d (nearly non-dispersive long
      waves, the kind the forced equatorial runs send west); 200 days.

    The incident wave reaches the side at t_in = (distance of the packet's
    leading edge)/|c_g|. Before that |p − p_wide|/max|p_inc| is ≤ 1.1×10⁻⁴
    (small gravity waves from the packet's start reach the sponges first)."""
    mode = MODE1
    if wave == "kelvin":
        W, days = 80.0, 140.0

        def mk(w):
            return Domain(0.0, w, -20.0, 20.0, res, "equatorial", open_east=True, sponge=sponge)

        dn, dw = mk(W), mk(W + widen * W)

        def init(d):
            return waves.equatorial_kelvin(d, mode, 40.0, 20.0)

        t_in = (W - 50.0) * M_PER_DEG / mode.c / DAY
        cols_w = slice(dw._i0, dw._i0 + dn.nx_interior)
    else:
        W = 120.0
        P, days = (45.0, 300.0) if wave == "rossby45" else (120.0, 200.0)

        def mk(lw):
            return Domain(lw, W, -20.0, 20.0, res, "equatorial", open_west=True, sponge=sponge)

        dn, dw = mk(0.0), mk(-widen * W)

        def init(d):
            return waves.rossby_packet(d, mode, period_days=P, lon_m=60.0, dlon=100.0)

        om = 2.0 * math.pi / (P * DAY)
        cg = waves.group_velocity(om, waves.k_of_omega(om, 1, mode.c, BETA_EQ, "long"), 1, mode.c, BETA_EQ)
        t_in = 10.0 * M_PER_DEG / abs(cg) / DAY
        cols_w = slice(dw.nx - dn.nx_interior, dw.nx)
    tn, pn, _ = _run(dn, mode, init(dn), days, 2.0)
    _, pw, _ = _run(dw, mode, init(dw), days, 2.0)
    pn = pn[(slice(None),) + dn.crop_c]
    pw = pw[:, :, cols_w]
    diff = np.abs(pn - pw).max(axis=(1, 2)) / np.abs(pn[0]).max()
    return float(diff[tn >= t_in].max())


# Reflection measured 2026-12-17 (see test_sponge_reflection), at 0.5°.
_REFLECTION_05 = {("kelvin", "book"): 5.06e-4, ("kelvin", "smooth"): 2.70e-2,
                  ("rossby45", "book"): 9.12e-2, ("rossby45", "smooth"): 1.30e-2,
                  ("rossby120", "book"): 7.72e-3, ("rossby120", "smooth"): 4.33e-3}
REFLECTION_TARGET = 0.05


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
@pytest.mark.parametrize("wave", ["kelvin", "rossby45", "rossby120"])
@pytest.mark.parametrize("sponge", ["book", "smooth"])
def test_sponge_reflection(wave, sponge):
    """Gate 3: reflection from the book and the smooth sponge (C.3); see
    ``sponge_reflection`` for the definition and set-ups.

    Measured (2026-12-17), reflection as a fraction of the incident peak p:

    | wave → side          | sponge | 1.0°    | 0.5°    | 0.25°   |
    |----------------------|--------|---------|---------|---------|
    | eq. Kelvin → east    | book   | 0.123%  | 0.051%  | 0.012%  |
    | eq. Kelvin → east    | smooth | 2.32%   | 2.70%   | 2.95%   |
    | Rossby P = 45 d → W  | book   | 11.3%   | 9.12%   | 8.37%   |
    | Rossby P = 45 d → W  | smooth | 1.53%   | 1.30%   | 1.21%   |
    | Rossby P = 120 d → W | book   | 0.93%   | 0.77%   | 0.74%   |
    | Rossby P = 120 d → W | smooth | 0.45%   | 0.43%   | 0.45%   |

    p_wide is clean: with the interior 4× as wide instead of 2×, every value
    at 0.5° changes by ≤ 1.2×10⁻⁴.

    The target is ≤ 5% in amplitude. The book sponge misses it for the 45-day
    long Rossby packet (8.4% at 0.25°). The excess is confined to the 10°
    next to the open side (0.5°, after day 150: max 9.1% within 10° of it,
    3.6% at 10–20°, ≤ 1.4% beyond), at 5°S on day 262, as a wave of ~6°
    wavelength. That fits reflected short Rossby waves at P = 45 d
    (wavelength 4.7°, eastward c_g = 0.09 m s⁻¹), which stay near the side
    they leave; this is an inference from the pattern, not a separate test.
    The smooth sponge meets the target (1.2%), and the book sponge meets it
    for the low-frequency P = 120 d packet (0.74%). The smooth sponge reflects
    more of the equatorial Kelvin wave (2.7%) than the book one (0.05%), but
    stays within the target.

    Bars (upper bars, since a reflection is a non-negative size): 1.5× the
    0.5° value (the test runs at 0.5°), and the 5% target for every case but
    the book sponge with the 45-day packet, which is recorded instead."""
    refl = sponge_reflection(wave, sponge, 0.5)
    assert refl <= 1.5 * _REFLECTION_05[(wave, sponge)]
    if (wave, sponge) != ("rossby45", "book"):
        assert refl <= REFLECTION_TARGET


# ------------------------------------------------------------------ regime


def _cells(msgs):
    return [m for m in msgs if "deformation radius" in m]


def test_regime_warnings_resolution(monkeypatch):
    """c/|f| at the poleward interior edge ("f", "beta"), R₀ ("equatorial")
    and a sponge narrower than the book's. The gate set-ups at the notebook
    grid (0.25°) give no warning; MIN_CELLS_PER_* come from the measurements
    in their docstrings."""
    mode = MODE1
    # 7.4a: c/f = 104.7 km at 10°N is 0.94 cells at 1°, 3.76 at 0.25°.
    coarse = Domain(40.0, 140.0, 10.0, 30.0, 1.0, "f", lat0=10.0, periodic_x=True)
    msgs = _cells(coarse.regime_warnings(mode))
    assert len(msgs) == 1 and "0.9 cells" in msgs[0] and "10°N" in msgs[0]
    # 8.3a: R₀ = 340 km is 6.1 cells at 0.5°.
    eq_coarse = Domain(0.0, 150.0, -20.0, 20.0, 0.5, "equatorial", periodic_x=True)
    msgs = _cells(eq_coarse.regime_warnings(mode))
    assert len(msgs) == 1 and "6.1 cells" in msgs[0] and "R₀" in msgs[0]
    # Every gate set-up at the notebook grid: no warning at all.
    r = NOTEBOOK_RES
    notebook = [
        Domain(40.0, 140.0, 10.0, 30.0, r, "f", lat0=10.0, periodic_x=True),
        Domain(0.0, 150.0, -20.0, 20.0, r, "equatorial", periodic_x=True),
        Domain(-90.0, 270.0, -20.0, 20.0, r, "equatorial", periodic_x=True),
        Domain(-150.0, 210.0, -20.0, 20.0, r, "equatorial", periodic_x=True),
        Domain(0.0, 80.0, -20.0, 20.0, r, "equatorial", open_east=True),
        Domain(0.0, 120.0, -20.0, 20.0, r, "equatorial", open_west=True, sponge="smooth"),
    ]
    for d in notebook:
        assert d.regime_warnings(mode) == [], d
    # β-plane: the poleward edge sets the check. Mid-basin (8°N) c/f is 4.7
    # cells; at 14°N it is 2.7.
    beta_n = Domain(40.0, 100.0, 2.0, 14.0, r, "beta")
    msgs = _cells(beta_n.regime_warnings(mode))
    assert len(msgs) == 1 and "14°N" in msgs[0] and "2.7 cells" in msgs[0]
    beta_s = Domain(40.0, 100.0, -14.0, -2.0, r, "beta")
    msgs = _cells(beta_s.regime_warnings(mode))
    assert len(msgs) == 1 and "14°S" in msgs[0]
    assert Domain(40.0, 100.0, 2.0, 10.0, r, "beta").regime_warnings(mode) == []  # 3.75 cells at 10°N
    # The threshold itself: just above and just below MIN_CELLS_PER_EQUATORIAL_RADIUS.
    n_min = lcs_domain.MIN_CELLS_PER_EQUATORIAL_RADIUS
    step = r * M_PER_DEG
    for factor, n_expected in ((1.02, 0), (0.98, 1)):
        c = BETA_EQ * (factor * n_min * step) ** 2
        m = lcs_domain.Mode(c, mode.H)
        assert len(_cells(notebook[1].regime_warnings(m))) == n_expected
    n_min = lcs_domain.MIN_CELLS_PER_DEFORMATION_RADIUS
    for factor, n_expected in ((1.02, 0), (0.98, 1)):
        c = 2.0 * OMEGA * math.sin(math.radians(10.0)) * factor * n_min * step
        m = lcs_domain.Mode(c, mode.H)
        assert len(_cells(notebook[0].regime_warnings(m))) == n_expected
    # A sponge narrower than the book's (only reachable through a new entry
    # in the sponge table; the two built-in sponges are not narrower).
    monkeypatch.setitem(lcs_domain._SPONGES, "narrow", (10.0, ((500.0e3, 1.0 / 86.2e3),)))
    narrow = Domain(0.0, 80.0, -20.0, 20.0, r, "equatorial", open_east=True, sponge="narrow")
    msgs = narrow.regime_warnings(mode)
    assert len(msgs) == 1 and "narrower" in msgs[0] and "sponge" in msgs[0]
    closed = Domain(0.0, 80.0, -20.0, 20.0, r, "equatorial", sponge="narrow")
    assert closed.regime_warnings(mode) == []


def test_measurement_helpers():
    """centroid_x and efold_fit on exact profiles: a symmetric bump's
    centroid is its centre, and an exponential and a Gaussian give back their
    scales (measured errors ≤ 1e-15 relative; bar 1e-12)."""
    x = np.linspace(0.0, 10.0, 101)
    bump = np.exp(-((x - 5.0) ** 2))
    assert abs(centroid_x(np.stack([bump, 2.0 * bump]), x) - 5.0) < 1e-12
    y = np.linspace(0.0, 5.0, 11)
    assert abs(efold_fit(3.0 * np.exp(-y / 1.7), y) / 1.7 - 1.0) < 1e-12
    assert abs(math.sqrt(efold_fit(np.exp(-0.5 * (y / 2.2) ** 2), 0.5 * y**2)) / 2.2 - 1.0) < 1e-12
    with pytest.raises(ValueError):
        efold_fit(np.array([1.0, -1.0]), np.array([0.0, 1.0]))
