"""Test cases of shallow water on the sphere: the steady flow, the mountain and the Rossby-Haurwitz wave of Williamson
et al. (1992, J. Comput. Phys. 102, 211; their tests 2, 5 and 6), the jet of Galewsky et al. (2004, Tellus A 56, 429)
and noise. The planet is theirs: radius 6371.22 km, 7.292e-5 1/s, 9.80616 m/s2.

Each case takes the number of rows and passes other keywords to ``SphereConfig``. Fields are values at the points where
the grid holds them.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv.planet import Planet
from climt_fv.shallow_water.sphere import SphereConfig, SphereState, from_winds

DAY = 86400.
PLANET = Planet.earth()._replace(radius=6.37122e6, g0=9.80616)


class Case(NamedTuple):
    """What a run needs: ``run(case.state, case.config, case.planet, dt, nsteps, ground=case.ground)``."""

    config: SphereConfig
    planet: Planet
    ground: Any         # height of the ground, m
    state: SphereState


def _case(config, surface, u, v, *, planet=PLANET, ground=None):
    """A case from functions of latitude and longitude: height of the surface and winds."""
    lon, half = config.longitudes, np.pi / config.columns
    at_u = np.meshgrid(config.latitudes, lon - half, indexing="ij")
    at_v = np.meshgrid(config.latitude_edges, lon, indexing="ij")
    centres = np.meshgrid(config.latitudes, lon, indexing="ij")
    b = np.zeros(centres[0].shape) if ground is None else ground(*centres)
    return Case(config, planet, b, from_winds(surface(*centres) - b, u(*at_u), v(*at_v), config, planet))


def _calm(lat, lon):
    return 0 * lat


def steady_flow(rows, *, over_the_poles=False, **options):
    """Test 2: rigid rotation of the water at 38.6 m/s in balance, which should stay as it is.

    Along the equator the scheme holds it to round-off, which shows exactness and not accuracy. ``over_the_poles``
    turns the flow's axis into the equator, on a planet that does not rotate, because the model's planet can only
    rotate about the axis of the grid."""
    speed, gh = 2 * np.pi * PLANET.radius / (12 * DAY), 2.94e4
    if over_the_poles:
        def surface(lat, lon):
            return (gh - speed**2 / 2 * (np.cos(lon) * np.cos(lat))**2) / PLANET.g0
        return _case(SphereConfig(rows, **options), surface, lambda lat, lon: speed * np.cos(lon) * np.sin(lat),
                     lambda lat, lon: -speed * np.sin(lon), planet=PLANET._replace(omega=0.))

    def surface(lat, lon):
        return (gh - (PLANET.radius * PLANET.omega * speed + speed**2 / 2) * np.sin(lat)**2) / PLANET.g0
    return _case(SphereConfig(rows, **options), surface, lambda lat, lon: speed * np.cos(lat), _calm)


def mountain(rows, **options):
    """Test 5: a westerly flow of 20 m/s meets a cone 2000 m high at 30 N, 90 W."""
    def ground(lat, lon):
        distance = np.hypot(np.mod(lon, 2 * np.pi) - 1.5 * np.pi, lat - np.pi / 6)
        return 2000 * (1 - np.minimum(distance, np.pi / 9) / (np.pi / 9))

    def surface(lat, lon):
        return 5960 - (PLANET.radius * PLANET.omega * 20 + 200) * np.sin(lat)**2 / PLANET.g0
    return _case(SphereConfig(rows, **options), surface, lambda lat, lon: 20 * np.cos(lat), _calm, ground=ground)


def rossby_haurwitz(rows, **options):
    """Test 6: the Rossby-Haurwitz wave of zonal wavenumber 4, which moves east almost unchanged."""
    a, omega, w = PLANET.radius, PLANET.omega, 7.848e-6

    def u(lat, lon):
        c = np.cos(lat)
        return a * w * (c + c**3 * (4 * np.sin(lat)**2 - c**2) * np.cos(4 * lon))

    def v(lat, lon):
        return -4 * a * w * np.cos(lat)**3 * np.sin(lat) * np.sin(4 * lon)

    def surface(lat, lon):
        c = np.cos(lat)
        zonal = w / 2 * (2 * omega + w) * c**2 + w**2 / 4 * c**8 * (5 * c**2 + 26 - 32 / c**2)
        four = (omega + w) * w / 15 * c**4 * (26 - 25 * c**2)
        eight = w**2 / 4 * c**8 * (5 * c**2 - 6)
        return 8000 + a**2 / PLANET.g0 * (zonal + four * np.cos(4 * lon) + eight * np.cos(8 * lon))
    return _case(SphereConfig(rows, **options), surface, u, v)


def jet(rows, *, bump=120., **options):
    """Galewsky's balanced jet of 80 m/s at 45 N. A ``bump`` of water (m) makes it unstable; without it, with 0, the
    jet should stay as it is."""
    south, north = np.pi / 7, np.pi / 2 - np.pi / 7

    def u(lat, lon=None):
        inside = (lat > south) & (lat < north)
        x = np.where(inside, (lat - south) * (lat - north), -1.)
        return np.where(inside, 80 * np.exp(4 / (north - south)**2 + 1 / x), 0.)

    # The depth in balance, from pole to pole by the trapezoidal rule, with 10 km of water on average.
    lat = np.linspace(-np.pi / 2, np.pi / 2, 200001)
    slope = u(lat) * (2 * PLANET.radius * PLANET.omega * np.sin(lat) + np.tan(lat) * u(lat)) / PLANET.g0
    width = lat[1] - lat[0]
    drop = np.concatenate([[0.], np.cumsum(.5 * (slope[1:] + slope[:-1]) * width)])
    share = drop * np.cos(lat)
    mean = .5 * width * np.sum(.5 * (share[1:] + share[:-1]))

    def surface(p, q):
        east = np.mod(q + np.pi, 2 * np.pi) - np.pi
        return (1e4 + mean - np.interp(p, lat, drop)
                + bump * np.cos(p) * np.exp(-(3 * east)**2 - (15 * (np.pi / 4 - p))**2))
    return _case(SphereConfig(rows, **options), surface, u, _calm)


def noise(rows, *, seed=1, **options):
    """Eddies of 30 m/s and wavenumber 8 in 9 km of water that turns with 30 m/s at the equator. The ground holds the
    turning water in balance, so that the eddies are all that evolves."""
    speed, random = 30., np.random.default_rng(seed)
    waves = random.standard_normal((40, 3))
    waves *= 8 / np.linalg.norm(waves, axis=1, keepdims=True)
    phases = 2 * np.pi * random.random(40)

    def eddies(lat, lon):
        """A wind without divergence, as a vector in space, and the unit vectors east and north."""
        up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
        east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
        slope = np.cos(up @ waves.T + phases) @ waves / 40**.5
        return speed * 2**.5 / 8 * np.cross(up, slope), east, np.cross(up, east)

    def u(lat, lon):
        wind, east, _ = eddies(lat, lon)
        return speed * np.cos(lat) + np.sum(wind * east, -1)

    def v(lat, lon):
        wind, _, north = eddies(lat, lon)
        return np.sum(wind * north, -1)

    def ground(lat, lon):
        return -(PLANET.radius * PLANET.omega * speed + speed**2 / 2) / PLANET.g0 * np.sin(lat)**2
    return _case(SphereConfig(rows, **options), lambda lat, lon: 9e4 / PLANET.g0 + ground(lat, lon), u, v,
                 ground=ground)


# ------------------------------------------------------------------ measures


def height_error(h, exact, config):
    """(l1, l2, largest) error of h over the same norm of ``exact``, weighted by area (Williamson's eq. 82-84)."""
    w, h, exact = np.cos(config.latitudes)[:, None], np.asarray(h), np.asarray(exact)
    error = h - exact
    return (np.sum(w * abs(error)) / np.sum(w * abs(exact)), (np.sum(w * error**2) / np.sum(w * exact**2))**.5,
            abs(error).max() / abs(exact).max())


def short_waves(u):
    """Share of the variance of u in zonal waves shorter than three cells, equatorward of 60 degrees."""
    u = np.asarray(u)
    cut = u.shape[0] // 6
    power = abs(np.fft.rfft(u[cut:u.shape[0] - cut], axis=1))**2
    return power[:, u.shape[1] // 3:].sum() / power[:, 1:].sum()
