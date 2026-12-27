"""Advection on the sphere with exact angular momentum: against the prototype, and its budgets on random states."""

import pathlib

import numpy as np
import pytest

from climt_fv import angular_momentum as am
from climt_fv.grids import LatLonGrid
from climt_fv.planet import Planet
from climt_fv.shallow_water.sphere import SphereConfig, from_winds, tendency
from tests.sphere_helpers import closure

GOLDEN = pathlib.Path(__file__).parent / "golden" / "sphere.npz"
OMEGA = 7.292e-5


@pytest.mark.parametrize("upwind", [0, 1])
@pytest.mark.parametrize("shape", [(10, 20), (9, 15)])
def test_tendencies_of_the_prototype(shape, upwind):
    """The fixture is made by golden.py in docs/superpowers/specs/evidence/2026-12-25-shallow-water-sphere."""
    name = f"{shape[0]}x{shape[1]}"
    with np.load(GOLDEN) as data:
        radius, omega, g0 = data["planet"]
        h, u, v, ground = (data[f"{name}.{q}"] for q in ("h", "u", "v", "ground"))
        expected = [data[f"{name}.upwind{upwind}.{q}"] for q in ("h", "angular_momentum", "v")]
    planet = Planet.earth()._replace(radius=radius, omega=omega, g0=g0)
    config = SphereConfig(*shape, upwind=upwind)
    rates, _ = tendency(from_winds(h, u, v, config, planet), config, planet, ground)
    for rate, old in zip(rates, expected):
        np.testing.assert_allclose(rate, old, rtol=0, atol=1e-12 * abs(old).max())


def _noise(rows=9, columns=15, radius=6.4e6, levels=3):
    """Rows, masses and winds of ``levels`` layers."""
    random = np.random.default_rng(3)
    lat = (np.arange(rows) + .5) * 180 / rows - 90
    r = am.Rows.of(LatLonGrid.from_latitudes(lat, columns, radius=1.), radius, np.pi / 4)
    mass = r.area * 1e3 * (1 + .3 * random.random((levels, rows, columns)))
    return (r, mass, 30 * random.standard_normal((levels, rows, columns)),
            30 * random.standard_normal((levels, rows - 1, columns)))


@pytest.mark.parametrize("upwind", [0., .5, 1.])
@pytest.mark.parametrize("columns", [15, 18])
def test_budgets(upwind, columns):
    """Advection exerts no torque. Its work is minus the energy removed, whatever the filter does."""
    r, mass, u, v = _noise(columns=columns)
    F, G = am.mass_fluxes(mass, u, v, r)
    flow = am.advect(mass, u, v, F, G, OMEGA, r, upwind)
    mass_rate = -am.outflow(F, G)
    assert closure(mass_rate) < 1e-13
    assert closure(flow.angular_momentum) < 1e-13

    # d/dt of mass_u u^2/2 = (d(mass_u a)/dt - a d(mass_u)/dt) u/R + u^2/2 d(mass_u)/dt
    a = r.R * (u + OMEGA * r.R)
    work_u = flow.angular_momentum * u / r.R + am.u_mass(mass_rate) * (.5 * u**2 - a * u / r.R)
    work_v = v * (flow.v_momentum + r.smooth(flow.turning)) + .5 * v**2 * am.v_mass(mass_rate)
    assert closure(work_u, work_v, flow.removed) < 1e-13
    if upwind:
        assert flow.removed.sum() > .1 * abs(flow.removed).sum()    # noise is damped
    else:
        assert not flow.removed.any()


def test_push_works_as_the_flow_lifts():
    """The work of a potential on the winds is what the mass gains in it, with the filter on."""
    r, mass, u, v = _noise()
    p = 1e4 * np.random.default_rng(5).random(mass.shape)
    torque, force = am.push(mass, p, r)
    F, G = am.mass_fluxes(mass, u, v, r)
    assert closure(r.smooth(torque) * u / r.R, v * r.smooth(force), -am.outflow(F, G) * p) < 1e-13


def test_one_radius_per_level():
    """Layers of different radius at once are the layers one by one."""
    radius = np.array([6.4e6, 6.5e6, 6.7e6])[:, None, None]
    r, mass, u, v = _noise(radius=radius)
    F, G = am.mass_fluxes(mass, u, v, r)
    together = am.advect(mass, u, v, F, G, OMEGA, r, 1.)
    for k in range(3):
        one = am.Rows.of(r.grid, float(radius[k, 0, 0]), r.lat_cut)
        f, g = am.mass_fluxes(mass[k], u[k], v[k], one)
        for a, b in zip(together, am.advect(mass[k], u[k], v[k], f, g, OMEGA, one, 1.)):
            np.testing.assert_allclose(a[k], b, rtol=0, atol=1e-13 * abs(b).max())


@pytest.mark.parametrize("wind", [np.cos, np.sin, np.ones_like], ids=["cos", "sin", "one"])
def test_rigid_rotation_is_not_damped(wind):
    """cos(phi), and the sin(phi) and 1 of flow over the poles, pass between rows undamped whatever carries them."""
    r, mass, u, v = _noise()
    F, G = am.mass_fluxes(mass, u, v, r)
    u = 0 * u + 30 * wind(r.grid.lat)[:, None]
    with_upwind, centred = (am.advect(mass, u, 0 * v, F, G, OMEGA, r, upwind) for upwind in (1., 0.))
    assert abs(with_upwind.removed).max() < 1e-13 * abs(F * u**2).max()
    np.testing.assert_allclose(with_upwind.angular_momentum, centred.angular_momentum, rtol=0,
                               atol=1e-13 * abs(centred.angular_momentum).max())


@pytest.mark.parametrize("lat, message", [
    (np.linspace(85, -85, 18), "south to north"),
    (np.degrees(np.arcsin(np.polynomial.legendre.leggauss(18)[0])), "equal widths"),
    (np.array([-60., 0., 60.]), "at least 4 rows")], ids=["north first", "uneven", "too few"])
def test_rows_that_do_not_fit(lat, message):
    with pytest.raises(ValueError, match=message):
        am.Rows.of(LatLonGrid.from_latitudes(lat, 36, radius=1.), 6.4e6, np.pi / 4)


def _against_the_wind():
    """Rows, mass and winds that alternate from cell to cell: the filtered wind carries mass against the wind itself in
    the rows beside the poles. The winds differ between the poles, so that their errors can't cancel."""
    grid = LatLonGrid.from_latitudes(-90 + (np.arange(64) + .5) * 180 / 64, 128, radius=1.)
    wave = (-1.)**np.arange(128)
    mass, v = 1e14 * (1 + .6 * wave) * np.ones((64, 1)), (1 - 5 * wave) * np.linspace(1, 2, 63)[:, None]
    return am.Rows.of(grid, 6.4e6, np.pi / 4), mass, 0 * mass, v


def test_energy_where_the_filter_turns_the_flow_round():
    r, mass, u, v = _against_the_wind()
    F, G = am.mass_fluxes(mass, u, v, r)
    assert (G[1] * v[0]).sum() < 0
    flow = am.advect(mass, u, v, F, G, 0., r, 1.)
    work = v * (flow.v_momentum + r.smooth(flow.turning)) + .5 * v**2 * am.v_mass(-am.outflow(F, G))
    assert closure(work, flow.removed) < 1e-13


@pytest.mark.parametrize("state", [_noise, _against_the_wind])
def test_the_force_beside_a_pole_is_bounded_by_the_winds(state):
    """The sum around the pole has the shape of G/mass, so its divisor is a sum of squares. By Cauchy and Schwarz no
    force exceeds the root of the mean of ``left`` squared times that of the ring's mass over the cell's."""
    r, mass, u, v = state()
    F, G = am.mass_fluxes(mass, u, v, r)
    force = am.advect(mass, 0 * u, v, F, G, 0., r, 0.).turning[..., [0, -1], :]
    m = am.v_mass(mass)[..., [0, -1], :]
    # v^2/2 of the row and of the next one bound what the kinetic energy needs
    square = abs(v).max(axis=(-1, -2), keepdims=True)**2
    assert (abs(force) <= m * square / r.dy * np.sqrt(m.sum(-1, keepdims=True) / m)).all()
    assert abs(force).max() > 0


def test_energy_with_filtered_mass_fluxes():
    """The same sum does the work of fluxes that were filtered themselves, which carry mass at the wind G/mass."""
    r, mass, u, v = _noise()
    G = am.with_zeros(r.smooth(am.v_mass(mass) * v) / r.dy)
    half = am.with_zeros(.5 * v**2)
    needed = am._diff(am._mean(half)) - am._mean(am.with_zeros(am._diff(half[..., 1:-1, :])))
    force = am.advect(mass, 0 * u, v, 0 * u, G, 0., r, 0.).turning * r.dy / am.v_mass(mass)
    for row in (0, -1):
        flux = G[..., 1:-1, :][..., row, :]
        assert closure(flux * force[..., row, :], flux * needed[..., row, :]) < 1e-13
        shape = flux / am.v_mass(mass)[..., row, :]
        np.testing.assert_allclose(force[..., row, :] * shape[..., :1], shape * force[..., row, :1], rtol=0,
                                   atol=1e-12 * abs(force).max() * abs(shape).max())
