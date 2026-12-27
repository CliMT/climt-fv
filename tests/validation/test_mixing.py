"""Mixing diagnostics and CAM-FV's published fields (spec §5.4).

The gate: our ℓ_r, ℓ_u, ℓ_o, fed CAM-FV's own scatter data from the Lauritzen et
al. (2014) supplement, must reproduce the values that paper published for them
(``histogram/all.txt``). If they do not, every mixing comparison is blocked.

Equation numbers are those of Lauritzen, Skamarock, Prather and Taylor (2012),
GMD 5, 887-901 (LSPT2012), unless marked Kent et al. (2014).

Orientation of the vendored files (spec Review Focus 2) is pinned against the
exact solution at the file's time, obtained by integrating the non-divergent flow
of LSPT2012 eqs. (18)-(19) backward from each grid point to t = 0 and evaluating
the initial condition there (LSPT2012 Sect. 2.2: point values). A transposed,
flipped or mirrored read gives plausible ranges but does not match that solution.
"""

import functools

import numpy as np
import pytest

from validation.camfv_files import (
    all_txt_value,
    mix_grid,
    mix_halfwidth,
    read_mix_file,
    read_rough_file,
    rough_file_time,
)
from validation.mixing import CHI_BOUNDS, XI_BOUNDS, mixing_bounds, mixing_diagnostics, psi
from validation.reference import REFERENCE_DIR

LZ = REFERENCE_DIR / "lauritzen2014"
MIX = LZ / "scatter" / "data"
ROUGH = LZ / "contour" / "data"

# all.txt rows and columns (gnuplot $n numbering) of CAM-FV's shape-preserving
# mixing values: rows from column 2 ("CAM-FV-CN0.2", "CAM-FV-CN1.2"); columns from
# histogram/mix-histogram.gp (plots $29-$31 and $52-$54 as the right-hand,
# shape-preserving bars) and the supplement's all.xlsx header row
# ("lr-sp 1.5", "lu-sp 1.5", "lo-sp 1.5"; "lr-sp 0.75", ...).
ALL_TXT_ROW = {"0.2": 10, "1.2": 13}
ALL_TXT_COLS = {"1.5": (29, 30, 31), "0.75": (52, 53, 54)}
NPOINTS = {"1.5": 29040, "0.75": 115680}  # (2·120)·121 and (2·240)·241

CASES = [(dx, cn) for dx in ("1.5", "0.75") for cn in ("0.2", "1.2")]
SP_ROUGH = sorted(ROUGH.glob("rough-CAM-FV-*-sp-*.nc"))
UN_ROUGH = sorted(ROUGH.glob("rough-CAM-FV-*-un-*.nc"))


def _mix_path(dx, cn):
    return MIX / f"mix-CAM-FV-dx{dx}-sp-CFL{cn}.dat"


# --- exact solution of the non-divergent flow (test support) ------------------

T_PERIOD = 5.0  # LSPT2012 Sect. 2.3: non-dimensional T = 5, R = 1
LAMBDA_C = (5 * np.pi / 6, 7 * np.pi / 6)  # LSPT2012 eqs. (5)-(6), θ_i = 0


def _velocity(X, t):
    """LSPT2012 eqs. (18)-(19) (R = 1, T = 5) as a Cartesian vector at unit vectors X."""
    lon = np.arctan2(X[1], X[0])
    lat = np.arcsin(np.clip(X[2], -1.0, 1.0))
    lp = lon - 2 * np.pi * t / T_PERIOD
    ct = np.cos(np.pi * t / T_PERIOD)
    u = 10 / T_PERIOD * np.sin(lp) ** 2 * np.sin(2 * lat) * ct + 2 * np.pi / T_PERIOD * np.cos(lat)
    v = 10 / T_PERIOD * np.sin(2 * lp) * np.cos(lat) * ct
    e_lon = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)])
    e_lat = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    return u * e_lon + v * e_lat


@functools.lru_cache(maxsize=None)
def _departure(lat_deg, lon_deg, t, nsteps=100):
    """(lon, lat) in radians at t = 0 of the trajectories through (lat_deg, lon_deg)
    (tuples, one entry per point) at time t, by RK4 backward in Cartesian
    coordinates. 100 steps over t = T/2 move the end points by < 2e-6 rad
    against 400 steps."""
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    X = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    h, s = -t / nsteps, t
    for _ in range(nsteps):
        k1 = _velocity(X, s)
        k2 = _velocity(X + h / 2 * k1, s + h / 2)
        k3 = _velocity(X + h / 2 * k2, s + h / 2)
        k4 = _velocity(X + h * k3, s + h)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        X /= np.linalg.norm(X, axis=0)
        s += h
    return np.mod(np.arctan2(X[1], X[0]), 2 * np.pi), np.arcsin(np.clip(X[2], -1.0, 1.0))


def _great_circle(lon, lat, lc):
    return np.arccos(np.clip(np.cos(lat) * np.cos(lon - lc), -1.0, 1.0))


def _cosine_bells(lon, lat, b=0.1, c=0.9, r=0.5):
    """LSPT2012 eqs. (10)-(11), hmax = 1, r = R/2."""
    out = np.full(lon.shape, b)
    for lc in LAMBDA_C:
        ri = _great_circle(lon, lat, lc)
        out = np.where(ri < r, b + c * 0.5 * (1.0 + np.cos(np.pi * ri / r)), out)
    return out


def _slotted_cylinders(lon, lat, *, mirrored=False, b=0.1, c=1.0, r=0.5):
    """LSPT2012 eq. (12): the strip |λ − λ_i| < r/6 is cut out of cylinder 1 except
    where θ − θ_1 < −5r/12 (slot open to the north) and out of cylinder 2 except
    where θ − θ_2 > 5r/12 (slot open to the south). ``mirrored`` swaps the sides."""
    out = np.full(lon.shape, b)
    for i, lc in enumerate(LAMBDA_C):
        inside = _great_circle(lon, lat, lc) <= r
        strip = np.abs(lon - lc) < r / 6
        solid_south = (i == 0) != mirrored
        tail = lat < -5 / 12 * r if solid_south else lat > 5 / 12 * r
        out = np.where(inside & (~strip | tail), c, out)
    return out


def _l2(q, exact, w):
    return float(np.sqrt(np.sum(w * (q - exact) ** 2) / np.sum(w * exact**2)))


# --- analytic checks of the diagnostic ---------------------------------------

def test_mixing_zero_on_curve():
    chi = np.linspace(0.1, 1.0, 37)
    xi = psi(chi)  # LSPT2012 eqs. (14)-(15)
    area = np.cos(np.linspace(-1.5, 1.5, 37))
    assert mixing_diagnostics(chi, xi, area) == (0.0, 0.0, 0.0)


def test_mixing_overshoot_only():
    # Three points on ψ and one at (1.1, 0.1), outside [0.1, 1] × [0.1, 0.892].
    # Its nearest point on ψ within the range is the end (1, ψ(1)) = (1, 0.1)
    # (the stationary point of eq. B3 is at χ > 1 and is clamped by eq. B2), so
    # d = |1.1 − 1|/R_χ = 0.1/0.9 = 1/9 and, with equal areas, ℓ_o = (1/4)(1/9).
    chi = np.array([0.2, 0.5, 0.8, 1.1])
    xi = np.array([psi(0.2), psi(0.5), psi(0.8), 0.1])
    lr, lu, lo = mixing_diagnostics(chi, xi, np.ones(4))
    assert lr == 0.0 and lu == 0.0
    assert lo == pytest.approx(1.0 / 36.0, rel=1e-12)


def test_mixing_classifies_regions():
    # Points chosen in each region of Fig. C1: above ψ (convex side, B), between
    # the line F and ψ (A), and below F but in range (B).
    chi = np.array([0.5, 0.5, 0.5])
    xi = np.array([0.8, 0.6, 0.2])  # ψ(0.5) = 0.7, F(0.5) = 0.892 − 0.792·(0.4/0.9) = 0.54
    each = [mixing_diagnostics(chi[[k]], xi[[k]], np.ones(1)) for k in range(3)]
    assert each[0][0] == 0.0 and each[0][1] > 0.0 and each[0][2] == 0.0
    assert each[1][0] > 0.0 and each[1][1] == 0.0 and each[1][2] == 0.0
    assert each[2][0] == 0.0 and each[2][1] > 0.0 and each[2][2] == 0.0


def test_distance_root_matches_lspt_b6_b7():
    # Where the discriminant of eq. (B7) is positive the closed form (B6)-(B7) is
    # the unique stationary point of eq. (B3); our d must equal L_k at its clamp.
    rng = np.random.default_rng(1)
    chi = rng.uniform(0.1, 1.0, 2000)
    xi = rng.uniform(0.42, 0.892, 2000)  # 125ξ − 52 > 0: discriminant positive
    ck = np.cbrt(65340 * chi + 12 * np.sqrt(12 * (125 * xi - 52) ** 3 + 29648025 * chi**2)) / 60
    root = np.clip(ck + (13 / 75 - 5 / 12 * xi) / ck, 0.1, 1.0)
    d_b6 = np.sqrt(((chi - root) / 0.9) ** 2 + ((xi - psi(root)) / 0.792) ** 2)
    for k in range(0, 2000, 97):
        lr, lu, lo = mixing_diagnostics(chi[[k]], xi[[k]], np.ones(1))
        assert lr + lu + lo == pytest.approx(d_b6[k], rel=1e-10, abs=1e-15)


def test_distance_root_matches_kent_61_62():
    # Kent et al. (2014) eqs. (60)-(65) restate the same distance for DCMIP test 1-1,
    # with χ ∈ [0, 1] and ξ ∈ [0.1, 0.9]; our d with those bounds must match eq. (61)-(62).
    rng = np.random.default_rng(2)
    chi = rng.uniform(0.0, 1.0, 500)
    xi = rng.uniform(0.55, 0.9, 500)  # 2ξ − 1 > 0: discriminant positive
    C = np.cbrt(432 * chi + 6 * np.sqrt(750 * (2 * xi - 1) ** 3 + 5184 * chi**2)) / 12
    root = np.clip(C + (5 / 24 - 5 / 12 * xi) / C, 0.0, 1.0)
    d_kent = np.sqrt((chi - root) ** 2 + ((xi - psi(root)) / 0.8) ** 2)
    for k in range(0, 500, 23):
        lr, lu, lo = mixing_diagnostics(chi[[k]], xi[[k]], np.ones(1),
                                        chi_bounds=(0.0, 1.0), xi_bounds=(0.1, 0.9))
        assert lr + lu + lo == pytest.approx(d_kent[k], rel=1e-10, abs=1e-15)


def test_distance_three_real_roots():
    # (0.12, 0.12): eq. (B7)'s square root is of a negative number (three stationary
    # points). d must still be the minimal normalised distance to ψ on [0.1, 1].
    chi, xi = np.array([0.12]), np.array([0.12])
    lr, lu, lo = mixing_diagnostics(chi, xi, np.ones(1))
    grid = np.linspace(0.1, 1.0, 2_000_001)
    brute = np.min(np.sqrt(((0.12 - grid) / 0.9) ** 2 + ((0.12 - psi(grid)) / 0.792) ** 2))
    assert np.isfinite(lu) and lr == 0.0 and lo == 0.0
    assert lu == pytest.approx(brute, rel=1e-9)


# --- CAM-FV's scatter files ---------------------------------------------------

@pytest.mark.parametrize("dx,cn", CASES)
def test_mix_file_orientation(dx, cn):
    chi, xi, area = read_mix_file(_mix_path(dx, cn))
    assert chi.shape == xi.shape == area.shape == (NPOINTS[dx],)
    assert abs(area.sum() - 1.0) < 1e-12
    # Column 1 is χ, column 2 is ξ: the modal pair is the background (b, ψ(b)) = (0.1, 0.892).
    pairs, counts = np.unique(np.stack([chi, xi]), axis=1, return_counts=True)
    assert tuple(pairs[:, np.argmax(counts)]) == (0.1, 0.892)
    # Point order (latitude fastest, south first, longitude from 0 eastward):
    # χ at t = T/2 must match the exact cosine bells there, and the transposed,
    # latitude-flipped and longitude-reversed reads must not.
    lat, lon, _ = mix_grid(chi.size)
    nlat = int(round((1 + np.sqrt(1 + 2 * chi.size)) / 2))
    nlon = chi.size // nlat
    w = np.cos(np.deg2rad(lat))
    ex = _cosine_bells(*_departure(tuple(lat), tuple(lon), T_PERIOD / 2))
    grid = chi.reshape(nlon, nlat)  # [longitude, latitude] in the read order
    reads = {
        "as read": chi,
        "longitude fastest": chi.reshape(nlat, nlon).T.ravel(),
        "latitude flipped": grid[:, ::-1].ravel(),
        "longitude reversed": grid[::-1, :].ravel(),
    }
    l2 = {k: _l2(v, ex, w) for k, v in reads.items()}
    assert l2["as read"] < 0.25, l2
    assert all(v > 3 * l2["as read"] for k, v in l2.items() if k != "as read"), l2


@pytest.mark.parametrize("dx", ["1.5", "0.75"])
def test_mix_file_range_cn02(dx):
    # At CN 0.2 CAM-FV's published ℓ_o is ≤ 5.78e-10 (all.txt row 10), so its
    # scatter stays within print precision (1e-6) of the initial range.
    chi, xi, _ = read_mix_file(_mix_path(dx, "0.2"))
    assert chi.min() >= 0.1 - 1e-6 and chi.max() <= 1.0 + 1e-6
    assert xi.min() >= 0.1 - 1e-6 and xi.max() <= 0.892 + 1e-6


def test_mix_halfwidth():
    # %g with 6 significant digits: half a unit in the 6th significant digit.
    h = mix_halfwidth(np.array([0.1, 0.0999999, 0.892, 0.0819129, 1.0]))
    assert h == pytest.approx([5e-7, 5e-8, 5e-7, 5e-8, 5e-6], rel=1e-12)


def _sig3(x):
    return float(f"{x:.2e}")


@pytest.mark.parametrize("dx,cn", CASES)
def test_mixing_reproduces_camfv(dx, cn, record_property):
    row = ALL_TXT_ROW[cn]
    published = tuple(all_txt_value(row, col) for col in ALL_TXT_COLS[dx])
    chi, xi, area = read_mix_file(_mix_path(dx, cn))
    ours = mixing_diagnostics(chi, xi, area)
    bounds = None
    for name, o, p in zip(("lr", "lu", "lo"), ours, published):
        if _sig3(o) == p:
            path = "3sf"
        else:
            if bounds is None:
                bounds = mixing_bounds(chi, xi, area, mix_halfwidth(chi), mix_halfwidth(xi), seed=0)
            lo_b, hi_b = bounds[name]
            assert lo_b <= p <= hi_b, (
                f"{name} dx{dx} CN{cn}: ours {o:.4g}, published {p:.3g}, "
                f"print-precision range [{lo_b:.4g}, {hi_b:.4g}]")
            path = f"print-precision range [{lo_b:.4g}, {hi_b:.4g}]"
        record_property(f"{name}_path", path)
        record_property(f"{name}_ours", f"{o:.6g}")
        record_property(f"{name}_published", f"{p:.3g}")
        print(f"dx{dx} CN{cn} {name}: ours {o:.4g} published {p:.3g} via {path}")


# --- CAM-FV's slotted-cylinder files -------------------------------------------

@pytest.mark.parametrize("path", SP_ROUGH, ids=lambda p: p.stem)
def test_rough_file_bounds(path):
    lat, lon, q = read_rough_file(path)
    assert np.all(np.diff(lat) > 0) and lat[0] == -90.0 and lat[-1] == 90.0
    assert rough_file_time(path) == T_PERIOD / 2
    # Units and range: mixing ratio in [b, c] = [0.1, 1] (eq. 12) up to CAM-FV's
    # own over/undershoots, which its published slotted-cylinder values put at
    # about 0.1 of the range (all.txt row 13, cols 38/39: φmax = 0.104,
    # φmin = −0.106 at 0.75°, CN 1.2).
    assert q.min() >= 0.1 - 0.1 and q.max() <= 1.0 + 0.1
    assert q.max() > 0.9  # the cylinders are there
    # The slots: the field must match the exact solution with eq. (12)'s slot
    # sides better than with the sides swapped, and better than any
    # latitude-flipped, longitude-reversed or half-turn-shifted read.
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    dep = _departure(tuple(LAT.ravel()), tuple(LON.ravel()), T_PERIOD / 2)
    ex = _slotted_cylinders(*dep).reshape(q.shape)
    ex_mirrored = _slotted_cylinders(*dep, mirrored=True).reshape(q.shape)
    w = np.cos(np.deg2rad(LAT))
    l2 = {
        "as read": _l2(q, ex, w),
        "slots swapped": _l2(q, ex_mirrored, w),
        "latitude flipped": _l2(q[::-1], ex, w),
        "longitude reversed": _l2(q[:, ::-1], ex, w),
        "longitude shifted 180": _l2(np.roll(q, q.shape[1] // 2, axis=1), ex, w),
    }
    assert min(l2, key=l2.get) == "as read", l2


@pytest.mark.parametrize("path", UN_ROUGH, ids=lambda p: p.stem)
def test_rough_un_files_are_placeholders(path):
    # CAM-FV's unlimited slotted-cylinder files hold the background 0.1 everywhere
    # (float32): no field, so no bar can come from them.
    _, _, q = read_rough_file(path)
    assert np.all(q == np.float32(0.1))


def test_mixing_bounds_contain_base():
    chi, xi, area = read_mix_file(_mix_path("1.5", "1.2"))
    ours = dict(zip(("lr", "lu", "lo"), mixing_diagnostics(chi, xi, area)))
    b = mixing_bounds(chi, xi, area, mix_halfwidth(chi), mix_halfwidth(xi), seed=0)
    for k in ours:
        assert b[k][0] <= ours[k] <= b[k][1]


def test_bounds_constants():
    # LSPT2012 Appendix B: R_χ = 0.9, R_ξ = 0.792 (eqs. B4-B5), the range of
    # eqs. (11) and (14)-(15); the supplement's scatter/data/bounds.dat agrees.
    assert CHI_BOUNDS == (0.1, 1.0) and XI_BOUNDS == (0.1, 0.892)
    assert psi(0.1) == 0.892


@pytest.mark.parametrize("shape", ((), (1, 1), (4, 1), (4, 6)))
def test_fields_and_areas_of_any_shape_that_broadcast(shape):
    """The area of a latitude-longitude grid is (nlat, 1)."""
    rng = np.random.default_rng(0)
    chi, xi, area = rng.uniform(0.1, 1.0, (4, 6)), rng.uniform(0.1, 0.9, (4, 6)), rng.uniform(1.0, 2.0, shape)
    flat = chi.ravel(), xi.ravel(), np.broadcast_to(area, chi.shape).ravel()
    assert mixing_diagnostics(chi, xi, area) == mixing_diagnostics(*flat)
    assert (mixing_bounds(chi, xi, area, np.full((4, 1), 1e-3), 1e-3, seed=0)
            == mixing_bounds(*flat, 1e-3, 1e-3, seed=0))


def test_fields_of_two_shapes_are_refused():
    chi = np.full((4, 6), 0.5)
    with pytest.raises(ValueError):
        mixing_diagnostics(chi, chi.T, 1.0)
