"""Latitude-longitude grid for the s2fft rectangular samplings (spec §5.9).

Rows may run north-first (the climt/s2fft default) or south-first; all arrays
are kept in the given row order. Meridional Courant numbers are in index
direction, so flipping the row order flips their sign.
"""

import numpy as np

from climt_fv._xp import namespace
from climt_fv.grids._departure import midpoint_courant
from climt_fv.reconstruct import HALO, pad_extrapolated
from climt_fv.stencil import OpenCells, open_cells_from_closed

_SAMPLINGS = ("gl", "mw", "mwss", "dh")


def _lagrange_weights(x_nodes, x):
    """Lagrange weights of the polynomial through ``x_nodes`` evaluated at ``x``."""
    w = np.ones(len(x_nodes))
    for i, xi in enumerate(x_nodes):
        for j, xj in enumerate(x_nodes):
            if i != j:
                w[i] *= (x - xj) / (xi - xj)
    return w


class LatLonGrid:
    """Finite-volume lat-lon grid: axis -1 longitude (periodic), -2 latitude
    (poles closed), -3 levels (bounded, optional).

    Use :meth:`from_sampling` or :meth:`from_latitudes`.
    """

    def __init__(self, lat, lat_edges, nlon, radius, nlev):
        lat = np.asarray(lat, float)
        lat_edges = np.asarray(lat_edges, float)
        self.lat = lat
        self.lat_edges = lat_edges
        self.nlat = lat.size
        self.nlon = int(nlon)
        self.lon = 2 * np.pi * np.arange(self.nlon) / self.nlon
        self.north_first = bool(lat[0] > lat[-1])

        if np.ndim(radius) not in (0, 3) or not (np.isfinite(radius).all() and np.all(np.asarray(radius) > 0)):
            raise ValueError("radius must be positive: one number, or one per level with the shape (levels, 1, 1); got "
                             f"{radius!r}")
        if np.ndim(radius) == 0:
            radius = float(radius)
        else:
            radius = np.asarray(radius, float)
            if radius.ndim == 3:
                if nlev is None:
                    nlev = radius.shape[0]
                elif radius.shape[0] not in (1, nlev):
                    raise ValueError(
                        f"radius has {radius.shape[0]} levels but nlev={nlev}")
        self.radius = radius
        self.nlev = None if nlev is None else int(nlev)

        dlon = 2 * np.pi / self.nlon
        dsin = np.abs(np.diff(np.sin(lat_edges)))[:, None]
        self.cell_measure = radius**2 * dlon * dsin
        self.len_x = radius * np.abs(np.diff(lat_edges))[:, None]
        cos_e = np.cos(lat_edges)
        cos_e[[0, -1]] = 0.0
        self.len_y = radius * cos_e[:, None] * dlon
        # Metres between the centres on both sides of a face: along a row, and between rows. A face at a pole has the
        # distance from the last row to the pole, which is 0 if that row is the pole.
        self.spacing_x = radius * np.cos(lat)[:, None] * dlon
        to_pole = np.concatenate([[lat_edges[0]], lat, [lat_edges[-1]]])
        self.spacing_y = radius * np.abs(np.diff(to_pole))[:, None]

        # Index-direction sign of a northward velocity.
        self._sign = -1.0 if self.north_first else 1.0
        n = self.nlat
        k = np.arange(n + 1)
        self._up_lo = np.clip(k - 1, 0, n - 1)  # upwind row for w >= 0
        self._up_hi = np.clip(k, 0, n - 1)  # upwind row for w < 0
        self._pole = np.zeros((n + 1, 1), bool)
        self._pole[[0, -1]] = True
        # Meridional departure points (courant_y): the three faces of each
        # face's quadratic for v in latitude, k − 1, k, k + 1 shifted to avoid
        # the polar faces (v_y is 0 there, not the cross-polar wind's limit,
        # and the polar faces' own Courant numbers are 0), its nodes and its
        # Lagrange denominators, and Δσ = |Δ sin φ| per row. Fewer than four
        # rows leave no three off-pole faces: the stencil then keeps them.
        lo = np.clip(k - 1, 1, n - 3) if n >= 4 else np.clip(k - 1, 0, n - 2)
        self._yq_faces = [lo + d for d in range(3)]
        nodes = [lat_edges[f] for f in self._yq_faces]
        self._yq_nodes = [x[:, None] for x in nodes]
        self._yq_den = [np.prod([nodes[s] - nodes[t] for t in range(3) if t != s], axis=0)[:, None]
                        for s in range(3)]
        self._dsig = np.abs(np.diff(np.sin(lat_edges)))[:, None]
        self._v_weights = {o: self._meridional_weights(o) for o in (2, 4)}
        self._u_weights = {o: self._row_mean_weights(o) for o in (2, 4)}

    @property
    def shape(self) -> tuple:
        """(nlat, nlon), or (nlev, nlat, nlon) of a grid with levels."""
        levels = () if self.nlev is None else (self.nlev,)
        return (*levels, self.nlat, self.nlon)

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_sampling(cls, sampling, L, radius=6.371e6, *, north_first=True, nlev=None):
        L = int(L)
        if sampling == "gl":
            x, w = np.polynomial.legendre.leggauss(L)  # south to north
            lat = np.arcsin(x)
            edges = cls._gaussian_edges(w)
            nlon = 2 * L - 1
            if north_first:
                lat, edges = lat[::-1], edges[::-1]
            return cls(lat, edges, nlon, radius, nlev)
        if sampling == "mw":
            theta, nlon = np.pi * (2 * np.arange(L) + 1) / (2 * L - 1), 2 * L - 1
        elif sampling == "mwss":
            theta, nlon = np.pi * np.arange(L + 1) / L, 2 * L
        elif sampling == "dh":
            theta, nlon = np.pi * (2 * np.arange(2 * L) + 1) / (4 * L), 2 * L - 1
        else:
            raise ValueError(f"sampling must be one of {_SAMPLINGS}, got {sampling!r}")
        lat = np.pi / 2 - theta  # north to south
        if not north_first:
            lat = lat[::-1]
        return cls(lat, cls._midpoint_edges(lat), nlon, radius, nlev)

    @classmethod
    def from_latitudes(cls, lat_deg, nlon, radius=6.371e6, *, edges="midpoint", nlev=None):
        lat_deg = np.asarray(lat_deg, float)
        lat = np.radians(lat_deg)
        if edges == "midpoint":
            lat_edges = cls._midpoint_edges(lat)
        elif edges == "gaussian":
            x, w = np.polynomial.legendre.leggauss(lat.size)
            ref = np.degrees(np.arcsin(x))
            south_first = lat_deg[0] < lat_deg[-1]
            given = lat_deg if south_first else lat_deg[::-1]
            if not np.all(np.abs(given - ref) <= 1e-10):
                raise ValueError("lat_deg are not Gaussian latitudes")
            lat_edges = cls._gaussian_edges(w)
            if not south_first:
                lat_edges = lat_edges[::-1]
        else:
            raise ValueError(f"edges must be 'midpoint' or 'gaussian', got {edges!r}")
        return cls(lat, lat_edges, nlon, radius, nlev)

    @staticmethod
    def _gaussian_edges(w):
        """Edges (south to north) with sin(edge) = -1 + cumsum(w)."""
        s = np.concatenate([[-1.0], -1.0 + np.cumsum(w)])
        edges = np.arcsin(np.clip(s, -1.0, 1.0))
        edges[0], edges[-1] = -np.pi / 2, np.pi / 2
        return edges

    @staticmethod
    def _midpoint_edges(lat):
        end = np.pi / 2 if lat[0] > lat[-1] else -np.pi / 2
        return np.concatenate([[end], 0.5 * (lat[1:] + lat[:-1]), [-end]])

    # ---------------------------------------------------------------- protocol
    def _check_axis(self, axis):
        if not isinstance(axis, int) or axis not in (-1, -2, -3):
            raise ValueError(f"axis must be -1, -2 or -3, got {axis!r}")

    def is_periodic(self, axis) -> bool:
        self._check_axis(axis)
        return axis == -1

    def pad(self, q, axis, *, extrapolate=False):
        self._check_axis(axis)
        if extrapolate and axis == -2:
            raise ValueError("values cannot be extrapolated along axis -2: it ends at the poles, not at walls")
        if extrapolate and axis == -3:
            return pad_extrapolated(q, axis=axis)
        xp = namespace(q)
        widths = [(0, 0)] * q.ndim
        widths[q.ndim + axis] = (HALO, HALO)
        return xp.pad(q, widths, mode="wrap" if axis == -1 else "edge")

    def open_cells(self, axis) -> OpenCells:
        self._check_axis(axis)
        if axis == -1:
            return open_cells_from_closed(np.zeros(self.nlon, bool), periodic=True)
        if axis == -2:
            n = self.nlat
        else:
            if self.nlev is None:
                raise ValueError("open_cells(-3) needs nlev")
            n = self.nlev
        closed = np.zeros(n + 1, bool)
        closed[[0, -1]] = True
        return open_cells_from_closed(closed, periodic=False)

    def courant(self, velocity, dt, axis):
        if axis == -1:
            return self.courant_x(velocity, dt)
        if axis == -2:
            return self.courant_y(velocity, dt)
        raise ValueError(f"courant is defined for axes -1 and -2, got {axis!r}")

    def mass_from_dp(self, dp):
        xp = namespace(dp)
        return xp.asarray(dp) * self.cell_measure

    def interface_measure(self, r_interfaces):
        """Areas r²·Δλ·|Δ sin φ| of the cells' bottom and top faces, shape
        (nlev + 1, nlat, 1), for one radius per interface.

        ``r_interfaces`` has shape (nlev + 1,) or (nlev + 1, 1, 1). This is
        separate from ``radius``, which is the layer-centre radius used by
        ``cell_measure``, ``len_x`` and ``len_y``. NumPy input must be
        positive and monotone (ties allowed); JAX values are not checked, as
        they may be traced."""
        xp = namespace(r_interfaces)
        r = xp.asarray(r_interfaces, float)
        if not (r.ndim == 1 or (r.ndim == 3 and r.shape[1:] == (1, 1))):
            raise ValueError(f"r_interfaces must have shape (nlev + 1,) or (nlev + 1, 1, 1), got {r.shape}")
        r = r.reshape(-1)
        if self.nlev is not None and r.size != self.nlev + 1:
            raise ValueError(f"r_interfaces has {r.size} values but nlev={self.nlev} needs {self.nlev + 1}")
        if xp is np:
            if not np.all(r > 0):
                raise ValueError("r_interfaces must be positive")
            if not (np.all(np.diff(r) >= 0) or np.all(np.diff(r) <= 0)):
                raise ValueError("r_interfaces must be monotone")
        dlon = 2 * np.pi / self.nlon
        return r[:, None, None]**2 * dlon * self._dsig

    # ------------------------------------------------------------- velocities
    def _meridional_weights(self, order):
        """(nlat+1, nlat) matrix interpolating row values to ``lat_edges``."""
        n = self.nlat
        W = np.zeros((n + 1, n))
        for k in range(1, n):
            half = 2 if (order == 4 and 2 <= k <= n - 2) else 1
            rows = np.arange(k - half, k + half)
            W[k, rows] = _lagrange_weights(self.lat[rows], self.lat_edges[k])
        return W

    def _row_mean_weights(self, order):
        """(nlat, nlat) matrix taking row point values to means in latitude over
        each row's span [φ_j, φ_{j+1}] (``lat_edges``): the integral of the
        Lagrange polynomial through ``order`` rows (degree order − 1) over the
        span, divided by its width. The rows are the ``order`` nearest the
        span's middle, two on each side of it for order 4 (one-sided at the
        poles), so the mean is accurate to O(Δφ^order)."""
        n = self.nlat
        size = min(order, n)
        x, w = np.polynomial.legendre.leggauss(3)  # exact for degree ≤ 5
        M = np.zeros((n, n))
        for j in range(n):
            a, b = self.lat_edges[j], self.lat_edges[j + 1]
            mid = 0.5 * (a + b)
            # the pair of rows (k, k + 1) whose latitudes bracket the middle
            k = j if j < n - 1 and (self.lat[j] - mid) * (self.lat[j + 1] - mid) <= 0 else j - 1
            lo = int(np.clip(k - (size // 2 - 1), 0, n - size))
            rows = np.arange(lo, lo + size)
            for xi, wi in zip(x, w):
                M[j, rows] += 0.5 * wi * _lagrange_weights(self.lat[rows], mid + 0.5 * (b - a) * xi)
        return M

    def faces_from_centres(self, u, v, *, order=4):
        """Face means of the face-normal wind from cell-centre point values
        ``u`` (eastward) and ``v`` (northward), accurate to ``order`` (2 or 4).

        These are what :meth:`courant_x` and :meth:`courant_y` need: the area
        swept through an x-face is Δt·∫u·a dφ = Δt·ū·``len_x``, and through a
        y-face Δt·a·cos φ_e·∫v dλ = Δt·v̄·``len_y``. Returns

        * ``u_x`` (nlat, nlon): u interpolated in longitude to x-face i
          (between columns i − 1 and i) and averaged in latitude over the
          face's span (:meth:`_row_mean_weights`). A point value at the
          cell-centre latitude would be only first order wherever a row's
          latitude is off the middle of its span, as in the Gauss–Legendre
          polar rows; the zonal flux divergence there then does not converge
          (≈ 0.5 wind/radius in the polar rows at every resolution for a
          non-divergent flow), and the air mass drifts by O(1) in a period.
        * ``v_y`` (nlat + 1, nlon): v averaged in longitude over each y-face
          ((v_{i−1} + 22·v_i + v_{i+1})/24 for order 4; the point value, a
          2nd-order mean, for order 2) and interpolated in latitude to the
          face (``lat_edges``). Exactly 0 on the polar faces."""
        if order not in (2, 4):
            raise ValueError(f"order must be 2 or 4, got {order!r}")
        xp = namespace(u, v)
        if order == 4:
            u_x = (9.0 * (xp.roll(u, 1, axis=-1) + u)
                   - (xp.roll(u, 2, axis=-1) + xp.roll(u, -1, axis=-1))) / 16.0
            v = (xp.roll(v, 1, axis=-1) + 22.0 * v + xp.roll(v, -1, axis=-1)) / 24.0
        else:
            u_x = 0.5 * (xp.roll(u, 1, axis=-1) + u)
        u_x = xp.einsum("fj,...jl->...fl", xp.asarray(self._u_weights[order]), u_x)
        v_y = xp.einsum("fj,...jl->...fl", xp.asarray(self._v_weights[order]), v)
        return u_x, v_y

    def courant_x(self, u_x, dt):
        """Zonal Courant numbers from eastward ``u_x`` on x-faces (eastward is
        increasing index), ``u_x`` the mean over each face's latitude span (as
        :meth:`faces_from_centres` gives it): the distance in cells from each face to its
        departure point under the zonal wind along the row, found with the
        midpoint rule (spec §5.6.2). Cells of a row are equal, so this is the
        swept area over the cell area. Pass the time-centred wind."""
        xp = namespace(u_x, dt)
        w = xp.asarray(u_x) * (self.len_x / self.cell_measure)  # cells per second
        return midpoint_courant(w, dt, axis=-1, periodic=True)

    def courant_y(self, v_y, dt):
        """Meridional Courant numbers in index direction from the physical
        northward ``v_y`` on y-faces: the sign flips when rows run
        north-first. Exactly 0 on the polar faces.

        Each is the area swept between the face and its departure point under
        the meridional wind along the column, over the upwind cell's area
        (spec §5.6.2). In σ = sin φ the swept area is a²·Δλ·|σ_face − σ_d|.

        The departure latitude is the midpoint rule on dφ/dt = v/a:
        φ_mid = φ_face − ½Δt·v_face/a, φ_d = φ_face − Δt·v(φ_mid)/a, with v at
        φ_mid from the quadratic in latitude through three faces (the face and
        its neighbours, shifted off the polar faces, where v_y is 0 rather than
        the cross-polar wind's limit); |c| < 1 keeps φ_d in the upwind cell.
        The swept σ, sin φ_face − sin φ_d, is then exact for that φ_d.

        Near a pole the polar cell's Δσ ≈ x₁²/2 (x₁ the polar row's width in
        colatitude) is O(Δφ²), not O(Δφ), so a departure error of O(Δt³) would
        be first order in c unless something O(x) multiplies it. Here the
        error in φ_d is multiplied by cos φ ≈ x in the swept σ: c converges at
        2nd order on the face next to the pole too. The midpoint rule taken on
        dσ/dt = v·cos φ/a instead errs by ∝ Δt³·∂²(v cos φ)/∂φ², whose part
        −2·(∂v/∂φ)·sin φ does not vanish at the pole: first order there for a
        cross-polar wind that varies with latitude. Pass the time-centred
        wind."""
        xp = namespace(v_y, dt)
        v = xp.asarray(v_y)
        phi = xp.asarray(self.lat_edges)[:, None]
        half = np.pi / 2
        phi_mid = xp.clip(phi - (0.5 * dt / self.radius) * v, -half, half)
        v_mid = 0.0
        for s in range(3):
            num = 1.0
            for t in range(3):
                if t != s:
                    num = num * (phi_mid - self._yq_nodes[t])
            v_mid = v_mid + (num / self._yq_den[s]) * v[..., self._yq_faces[s], :]
        turned = xp.clip((dt / self.radius) * v_mid, phi - half, phi + half)  # φ_face − φ_d, φ_d kept on the sphere
        # sin φ_face − sin φ_d as a product: their difference would lose digits in slow winds
        swept = self._sign * 2.0 * xp.cos(phi - 0.5 * turned) * xp.sin(0.5 * turned)  # index direction
        dsig = self._dsig
        # Swept from cell k − 1 if positive. The wind at the face may have the other sign.
        c = swept / xp.where(swept >= 0, dsig[self._up_lo], dsig[self._up_hi])
        return xp.where(self._pole, 0.0, c)
