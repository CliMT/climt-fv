"""Test cases of the hydrostatic model on the sphere: initial states and Held and Suarez's forcing.

- ``baroclinic_wave``: Jablonowski and Williamson (2006, QJ 132, 2943), as written out in Lauritzen et al. (2010, JAMES
  2, 15), eqs. 2.2-2.11; dry, or with the vapour of DCMIP 2012's moist variant.
- ``held_suarez``: Held and Suarez (1994, BAMS 75, 1825); ``run`` it with ``forcing=held_suarez_forcing``.
- ``mountain``: air at rest over a mountain 2000 m high, where every wind is an error.
- ``tropical_cyclone``: the vortex of Reed and Jablonowski (2011, MWR 139, 689); ``run`` it with the ``forcing`` of
  :mod:`.simple_physics`.

Each takes the number of rows and of levels, passes other keywords to ``SphereConfig`` and returns ``(config, planet,
column, state)`` with NumPy arrays. The moist formulas are those of climt's ``DcmipInitialConditions``, a port of the
DCMIP Fortran.
"""

import numpy as np

from ... import angular_momentum as am
from ..._xp import namespace
from ...planet import Planet
from ..sphere import SphereColumn, SphereConfig, air, from_winds, rows_of

DAY = 86400.
#: The constants of the test cases, not those of ``Planet.earth``.
PLANET = Planet.earth()._replace(radius=6.371229e6, omega=7.29212e-5, g0=9.80616, r_dry=287.04, cp_dry=1004.64)
#: The same where vapour differs from dry air in its gas constant alone, as in the thermodynamics of the simple physics.
CYCLONE_PLANET = PLANET._replace(cp_vap=PLANET.cp_dry, cp_cond=PLANET.cp_dry)

#: Table 1 of Lauritzen et al. (2010): the 26 levels of CAM, interfaces from the top. p = A p0 + B ps
CAM26_A = np.array([
    .002194067, .004895209, .009882418, .01805201, .02983724, .04462334, .06160587, .07851243, .07731271, .07590131,
    .07424086, .07228744, .06998933, .06728574, .06410509, .06036322, .05596111, .05078225, .04468960, .03752191,
    .02908949, .02084739, .01334443, .00708499, .00252136, 0., 0.])
CAM26_B = np.array([
    0., 0., 0., 0., 0., 0., 0., 0., .01505309, .03276228, .05359622, .07810627, .1069411, .1408637, .1807720, .2277220,
    .2829562, .3479364, .4243822, .5143168, .6201202, .7235355, .8176768, .8962153, .9534761, .9851122, 1.])


def coordinate(levels):
    """(A, B) on the levels + 1 interfaces, p = A p0 + B ps, p0 = 1e5 Pa: CAM's levels for 26, else
    levels that get thinner towards both ends, from 300 Pa on."""
    if levels == 26:
        return CAM26_A, CAM26_B
    s = np.linspace(0, 1, levels + 1)
    eta = .003 + .997 * (.5 * s + 1.4 * s**2 - .9 * s**3)   # slope .5 at the top, .6 at the ground, 1.2 between
    b = np.clip((eta - .1) / .9, 0, None)**1.3
    return eta - b, b


def _points(config):
    """(lon, lat) of the west faces, the row edges between the poles and the centres, each broadcastable to a layer."""
    lon, lat, edges = config.longitudes[None, :], config.latitudes[:, None], config.latitude_edges[:, None]
    return (lon - np.pi / config.columns, lat), (lon, edges), (lon, lat)


def _column_and_mass(config, planet, p_surface, ground):
    """(column, mass, p on the interfaces) of layers on the coordinate."""
    a, b = [c[:, None, None] for c in coordinate(config.levels)]
    p_i = a * 1e5 + b * p_surface * np.ones((1, config.rows, config.columns))
    return SphereColumn(float(p_i[0, 0, 0]), np.diff(b, axis=0), ground), np.diff(p_i, axis=0) / planet.g0, p_i


def _at_rest(config, planet, column, mass, T):
    zero = np.zeros(config.shape)
    return config, planet, column, from_winds(mass, zero, zero[:, 1:], T, (), config, planet, column)


# ------------------------------------------------------------------ baroclinic wave

_U0, _ETA0 = 35., .252


def _jw_shapes(lat):
    s, c = np.sin(lat), np.cos(lat)
    return -2 * s**6 * (c**2 + 1 / 3) + 10 / 63, 8 / 5 * c**3 * (s**2 + 2 / 3) - np.pi / 4


def _jw_wind(lon, lat, eta, bump):
    u = _U0 * np.cos((eta - _ETA0) * np.pi / 2)**1.5 * np.sin(2 * lat)**2
    distance = np.arccos(np.clip(np.sin(2 * np.pi / 9) * np.sin(lat)
                                 + np.cos(2 * np.pi / 9) * np.cos(lat) * np.cos(lon - np.pi / 9), -1, 1))
    return u + bump * np.exp(-(10 * distance)**2)


def _jw_temperature(lat, eta, planet):
    wave, spin = _jw_shapes(lat)
    eta_v = (eta - _ETA0) * np.pi / 2
    mean = 288. * eta**(planet.r_dry * .005 / planet.g0) + 4.8e5 * np.clip(.2 - eta, 0, None)**5
    return mean + .75 * eta * np.pi * _U0 / planet.r_dry * np.sin(eta_v) * np.cos(eta_v)**.5 * (
        wave * 2 * _U0 * np.cos(eta_v)**1.5 + spin * planet.radius * planet.omega)


def baroclinic_wave(rows, levels=26, *, bump=1., moist=False, planet=PLANET, **options):
    """Two balanced jets that a push of ``bump`` m/s makes unstable; with 0 the exact state is steady."""
    config = SphereConfig(levels, rows, **options)
    (lon_u, lat_u), (_, lat_v), (_, lat) = _points(config)
    wave, spin = _jw_shapes(lat)
    low = _U0 * np.cos((1 - _ETA0) * np.pi / 2)**1.5
    ground = low * (wave * low + spin * planet.radius * planet.omega) / planet.g0 * np.ones(config.shape[1:])
    column, mass, p_i = _column_and_mass(config, planet, 1e5, ground)
    eta = .5 * (p_i[1:] + p_i[:-1]) / 1e5
    T, water = _jw_temperature(lat, eta, planet), ()
    if moist:
        q = .021 * np.exp(-(lat / (2 * np.pi / 9))**4) * np.exp(-((eta - 1) * 1e5 / 34000.)**2)
        T, water = T / (1 + (planet.r_vap / planet.r_dry - 1) * q), (mass * q,)
    u = _jw_wind(lon_u, lat_u, eta, bump)
    v = np.zeros((config.levels, config.rows - 1, config.columns))
    return config, planet, column, from_winds(mass, u, v, T, water, config, planet, column)


# ------------------------------------------------------------------ Held and Suarez


def held_suarez(rows, levels=26, *, seed=0, planet=PLANET, **options):
    """Air at rest at 280 K with noise of 0.1 K, over flat ground. Under the forcing jets and storms form in it."""
    config = SphereConfig(levels, rows, **options)
    column, mass, _ = _column_and_mass(config, planet, 1e5, 0.)
    T = 280. + .1 * np.random.default_rng(seed).standard_normal(config.shape)
    return _at_rest(config, planet, column, mass, T)


def held_suarez_forcing(state, dt, config, planet, column):
    """The state after ``dt`` of the forcing, as ``run`` takes it: temperature relaxes towards a fixed one, winds below
    0.7 of the surface pressure towards rest over the ground, both implicit, by 1 / (1 + dt k).

    What the drag takes from the winds is lost, as in the paper, so energy is not conserved. Vapour is not counted in
    the heat capacity: the case is dry."""
    xp = namespace(*state[:4], *state.water, *column, *planet)
    at = air(state, planet, column)
    sin2 = np.sin(config.latitudes)[:, None]**2
    low = xp.maximum(0., (at.p / at.p_i[-1] - .7) / .3)
    pn = at.p / 1e5
    wanted = xp.maximum(200., (315. - 60. * sin2 - 10. * xp.log(pn) * (1 - sin2)) * pn**(planet.r_dry / planet.cp_dry))
    k_T = 1 / 40. + (1 / 4. - 1 / 40.) * low * (1 - sin2)**2
    T = (at.T + dt / DAY * k_T * wanted) / (1 + dt / DAY * k_T)
    entropy = state.entropy + state.mass * planet.cp_dry * xp.log(T / at.T)
    R, m_u = rows_of(config, planet).R, am.u_mass(state.mass)
    turning = m_u * planet.omega * R**2
    a = turning + (state.angular_momentum - turning) / (1 + dt / DAY * am.u_mass(low))
    return state._replace(angular_momentum=a, v=state.v / (1 + dt / DAY * am.v_mass(low)), entropy=entropy)


# ------------------------------------------------------------------ rest over a mountain


def mountain(rows, levels=26, *, planet=PLANET, **options):
    """Air at rest over a mountain 2000 m high at 45 N 90 E. T falls by 6.5 K/km from 288 K to 216.5 K, then stays."""
    config = SphereConfig(levels, rows, **options)
    lon, lat = _points(config)[2]
    distance = np.arccos(np.clip(np.sin(np.pi / 4) * np.sin(lat)
                                 + np.cos(np.pi / 4) * np.cos(lat) * np.cos(lon - np.pi / 2), -1, 1))
    ground, lapse, T0 = 2000. * np.exp(-(distance / .25)**2), .0065, 288.
    power = planet.r_dry * lapse / planet.g0                # T depends on p alone, so the air is in balance at rest
    column, mass, p_i = _column_and_mass(config, planet, 1e5 * (1 - lapse * ground / T0)**(1 / power), ground)
    T = np.maximum(216.5, T0 * (.5 * (p_i[1:] + p_i[:-1]) / 1e5)**power)
    return _at_rest(config, planet, column, mass, T)


# ------------------------------------------------------------------ Reed and Jablonowski's cyclone

_RP, _DP, _ZP, _GAMMA, _TS, _Q0 = 282e3, 1115., 7000., .007, 302.15, .021
_P00, _Z_TROP, _Q_TROP, _CENTRE = 101500., 15000., 1e-11, (np.pi, np.pi / 18)


def _vortex(lon, lat, p, planet):
    """(u, v, T, q) at pressure p, and the surface pressure: climt's port of DCMIP 2012 test 5, vectorised."""
    g, gas, a = planet.g0, planet.r_dry, planet.radius
    f, T0 = 2 * planet.omega * np.sin(_CENTRE[1]), _TS * (1 + .608 * _Q0)
    s, c = np.sin(_CENTRE[1]), np.cos(_CENTRE[1])
    r = a * np.arccos(np.clip(s * np.sin(lat) + c * np.cos(lat) * np.cos(lon - _CENTRE[0]), -1, 1))
    lon, lat, r = np.broadcast_arrays(lon, lat, r)
    shape = np.exp(-(r / _RP)**1.5)
    p_s = _P00 - _DP * shape
    z = T0 / _GAMMA * (1 - (p / p_s)**(gas * _GAMMA / g))
    for _ in range(12):                                     # Newton: the height of pressure p in the vortex
        ratio, dip = (T0 - _GAMMA * z) / T0, _DP * shape * np.exp(-(z / _ZP)**2)
        value = p - (_P00 - dip) * ratio**(g / (gas * _GAMMA))
        slope = (-2 * z / _ZP**2 * dip * ratio**(g / (gas * _GAMMA))
                 + g / (gas * T0) * (_P00 - dip) * ratio**(g / (gas * _GAMMA) - 1))
        z = np.where(r < 1e6, z - value / slope, z)
    below = z <= _Z_TROP
    Tv = T0 - _GAMMA * np.minimum(z, _Z_TROP)
    with np.errstate(over="ignore"):
        ratio = 1 - _P00 / _DP * np.exp((r / _RP)**1.5) * np.exp((z / _ZP)**2)
    warm = 2 * gas * Tv * z / (g * _ZP**2)
    speed = -f * r / 2 + np.sqrt((f * r / 2)**2 - 1.5 * (r / _RP)**1.5 * gas * Tv / (warm + ratio))
    d1 = s * np.cos(lat) - c * np.sin(lat) * np.cos(lon - _CENTRE[0])
    d2 = c * np.sin(lon - _CENTRE[0])
    d = np.maximum(1e-25, np.hypot(d1, d2))
    q = np.where(below, _Q0 * np.exp(-z / 3000.) * np.exp(-(z / 8000.)**2), _Q_TROP)
    T = np.where(below, Tv / (1 + .608 * q) / (1 + warm / ratio), T0 - _GAMMA * _Z_TROP)
    return below * speed * d1 / d, below * speed * d2 / d, T, q, p_s


def tropical_cyclone(rows, levels=26, *, planet=CYCLONE_PLANET, **options):
    """A weak warm vortex, 1115 Pa deep, at 10 N 180 E, in moist air at rest over a sea of 302.15 K."""
    config = SphereConfig(levels, rows, **options)
    points_u, points_v, points = _points(config)

    def surface(lon, lat):
        return _vortex(lon, lat, 1e5, planet)[4]

    column, mass, p_i = _column_and_mass(config, planet, surface(*points), 0.)
    p = .5 * (p_i[1:] + p_i[:-1])
    _, _, T, q, _ = _vortex(*points, p, planet)
    u = _vortex(*points_u, am.u_mass(p), planet)[0]
    v = _vortex(*points_v, am.v_mass(p), planet)[1]
    return config, planet, column, from_winds(mass, u, v, T, (mass * q,), config, planet, column)
