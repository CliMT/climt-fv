"""Initial states of the Boussinesq box and of the compressible one, and the values to compare their runs with.

``rolls``, ``box`` and ``rainy`` are Boussinesq, with level 0 at the bottom, and return (configuration, parameters,
state): NumPy arrays, at rest, with b on the straight line between the plates plus a disturbance that vanishes on them.
In moist air q is on its own line, or at saturation where that is less.

``compressible_box``, ``thin_layer`` and ``pauluis_held`` are for ``climt_fv.benard.box``, with level 0 at the top and
the constants of ``Planet.earth()``. They return (``BoxConfig``, ``BoxParams``, ``Column``, ``BoxState``): NumPy arrays,
at rest and in hydrostatic balance, in layers of equal depth, with an empty ledger.
"""

import warnings
from typing import Any, NamedTuple

import numpy as np

from climt_fv import dycore
from climt_fv.benard import earth_rain
from climt_fv.benard.boussinesq import BoussinesqLedger, BoussinesqParams, BoussinesqState, saturation
from climt_fv.benard.box import BoxConfig, BoxState, zero_ledger
from climt_fv.benard.config import BoussinesqConfig
from climt_fv.benard.physics import _KINDS, BoxParams, air_planet, saturation_pressure, slab_at
from climt_fv.benard.physics import saturation as saturation_mass_fraction
from climt_fv.dycore import Column, DycoreConfig, DycoreState, Planet


class Reference(NamedTuple):
    """A value from outside the model, or a dict of them keyed by Rayleigh number, and where it comes from."""

    value: Any
    source: str


_PROTOTYPES = "docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/"
_LINEAR = "linear theory, Chebyshev collocation in z (" + _PROTOTYPES + "onset.py)"
_SPECTRAL = "steady rolls by Newton's method on a spectral expansion (" + _PROTOTYPES + "steady.py)"

REFERENCES = {
    "growth_full": Reference(
        0.33756, "growth rate at Ra 1e4, Pr 1, wavenumber 2 pi, no-slip plates; " + _LINEAR),
    "growth_hydrostatic": Reference(
        1.18668, "the same in the hydrostatic model; " + _LINEAR),
    "nusselt_air": Reference(
        {5e3: 2.110260, 1e4: 2.652502, 5e4: 4.1577}, "Pr 0.71, wavenumber 3.117, no-slip plates; " + _SPECTRAL),
    "nusselt_full": Reference(
        2.265632, "Ra 1e4, Pr 1, wavenumber 2 pi, no-slip plates; " + _SPECTRAL),
    "nusselt_hydrostatic": Reference(
        1.612376, "Ra 2e3, Pr 1, wavenumber 2 pi, no-slip plates, hydrostatic model; " + _SPECTRAL),
    "critical_cube_full": Reference(
        3784.341, "critical Rayleigh number at wavenumber 2 pi, one wave across a cube, no-slip plates; " + _LINEAR),
    "critical_cube_hydrostatic": Reference(
        1236.496, "the same in the hydrostatic model; " + _LINEAR),
    "moist_critical_ra": Reference(
        1.56e4, "critical Rayleigh number of saturated air at rest at Pr 1, wavenumber 2.68, alpha 3, beta 1.1, gamma "
                "0.19, tau 1e-3, lower plate no-slip, upper free-slip; Oishi and Brown (2025, J. Fluid Mech. 1007, "
                "A60), section 4.1"),
}


def _at_rest(config, params, disturbance):
    """The lines between the plates plus ``disturbance`` sin(pi z) in b, and q at most at saturation for the line of b.
    """
    nz, ny, nx = config.shape
    z = ((np.arange(nz) + 0.5) / nz)[:, None, None]
    u, v, still = np.zeros((3,) + config.shape)
    b = params.b_lower + (params.b_upper - params.b_lower) * z + still
    q = params.q_lower + (params.q_upper - params.q_lower) * z + still
    if config.moist:
        q = np.minimum(q, saturation(b, config, params))
    ledger = BoussinesqLedger(*np.zeros(len(BoussinesqLedger._fields)))
    return BoussinesqState(u, v, np.zeros((nz + 1, ny, nx)), b + disturbance * np.sin(np.pi * z), q, ledger)


def _one_wave(nx):
    return np.cos(2 * np.pi * (np.arange(nx) + 0.5) / nx)


def rolls(ra, pr=1.0, wavenumber=2 * np.pi, levels=32, hydrostatic=False, scheme="centred2"):
    """Two-dimensional rolls in the x-z plane between no-slip plates: a box as long as one wave, in cells as close to
    square as their number allows, started from that wave in b with amplitude 0.1. ``scheme`` is that of all fields."""
    length = 2 * np.pi / wavenumber
    nx = round(levels * length)
    config = BoussinesqConfig((levels, 1, nx), size=(length, 1.0), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    params = BoussinesqParams(ra=ra, pr=pr)
    return config, params, _at_rest(config, params, 0.1 * _one_wave(nx))


def box(ra, pr=1.0, cells=24, aspect=2, hydrostatic=False, scheme="upwind3", seed=0):
    """Three-dimensional convection between no-slip plates, ``aspect`` times as long and wide as deep: ``cells`` levels
    and ``aspect`` × ``cells`` columns each way, rounded, started from normal noise of standard deviation 0.05 in b,
    drawn with ``seed``. ``scheme`` is that of all fields."""
    columns = round(aspect * cells)
    shape = (cells, columns, columns)
    config = BoussinesqConfig(shape, size=(aspect, aspect), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    params = BoussinesqParams(ra=ra, pr=pr)
    return config, params, _at_rest(config, params, 0.05 * np.random.default_rng(seed).standard_normal(shape))


def rainy(ra, gamma, beta=1.2, alpha=3.0, tau=0.05, levels=24, aspect=4, slip=(False, False), lower="plate",
          scheme="upwind3", wavenumber=None, hydrostatic=False, seed=0):
    """Two-dimensional moist convection in the x-z plane, the Rainy-Benard model of Vallis, Parker and Tobias (2019), at
    Pr = 1: saturated plates with b = 0 and q = 1 below, b = ``beta`` - 1 and q = exp(-``alpha``) above.

    The box is ``aspect`` times as long as deep, in cells as close to square as their number allows, and starts from
    normal noise of standard deviation 0.3 in b, drawn with ``seed``. With ``wavenumber`` it is as long as one wave
    instead, and starts from that wave with amplitude 0.1; ``aspect`` and ``seed`` are not used. ``lower="bulk"`` sets
    the transfer velocity ``exchange`` to 0.02. ``scheme`` is that of all fields.

    From plate to plate b + gamma q falls only for gamma > (beta - 1)/(1 - exp(-alpha)), 0.21 at the defaults. With
    gamma = 0.19, the value printed in that paper, the motion dies out at Ra 2e6 and beta 1.2."""
    length = aspect if wavenumber is None else 2 * np.pi / wavenumber
    shape = (levels, 1, round(levels * length))
    config = BoussinesqConfig(shape, size=(length, 1.0), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme, moist=True, lower=lower, slip=slip)
    params = BoussinesqParams(ra=ra, b_lower=0.0, b_upper=beta - 1, q_lower=1.0, q_upper=np.exp(-alpha), gamma=gamma,
                              alpha=alpha, beta=beta, tau=tau, exchange=0.02 if lower == "bulk" else 0.0)
    if wavenumber is None:
        disturbance = 0.3 * np.random.default_rng(seed).standard_normal(shape)
    else:
        disturbance = 0.1 * _one_wave(shape[-1])
    return config, params, _at_rest(config, params, disturbance)


def _balanced_air(p, T, vapour_pressure, config, planet):
    """(``DycoreState``, ``Column``) at rest, for the ``BoxConfig`` ``config``: layers between the pressures ``p`` (Pa,
    nz + 1 of them, from the lid down), at temperature ``T`` (K) and vapour pressure ``vapour_pressure`` (Pa), both
    (nz, ny, nx), and heights in hydrostatic balance over the ground at 0. There is no rain."""
    middle = (.5 * (p[1:] + p[:-1]))[:, None, None]
    air = air_planet(config.kind, planet)
    mass = np.diff(p)[:, None, None] / planet.g0 * np.ones_like(T)
    water = ()
    kind = _KINDS[config.kind]
    if kind.waters:
        if np.any(vapour_pressure >= middle):
            raise ValueError("the vapour pressure exceeds the pressure of the air: reduce humidity, e_ref or t_ground")
        ratio = planet.r_dry / planet.r_vap
        others = 0. if kind.dilute else (1 - ratio) * vapour_pressure
        water = (mass * ratio * vapour_pressure / (middle - others), *(np.zeros_like(T) for _ in kind.waters[1:]))
    entropy = mass * dycore.thermo.sigma(T, middle, mass, water, air)
    column = Column(float(p[0]), (np.diff(p) / (p[-1] - p[0]))[:, None, None])
    z = dycore.balanced_heights(mass, entropy, water, np.zeros(T.shape[1:]), air, column)
    winds = tuple(np.zeros_like(T) for _ in config.dycore.geometry.shifts)
    return DycoreState(winds, mass, entropy, water, z, np.zeros_like(T)), column


def _pressure(z, T, vapour_pressure, planet):
    """Pressure (Pa) in balance at the heights ``z`` (m), from 0 up, with ``p_ref`` at the ground, for the temperature
    (K) and vapour pressure (Pa) there: dp/dz = -g (p - (1 - r_dry/r_vap) vapour_pressure)/(r_dry T)."""
    def integral(f):
        return np.concatenate([[0.], np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(z))])

    rate = planet.g0 / (planet.r_dry * T)
    dry = np.exp(-integral(rate))
    lighter = (1 - planet.r_dry / planet.r_vap) * vapour_pressure
    return dry * (planet.p_ref + integral(rate * lighter / dry))


def compressible_box(kind="full", cells=(16, 24, 24), depth=8e3, width=32e3, lattice="squares", hydrostatic=False,
                     scheme="upwind3", limiter=None, e_ref=3533., exchange=.1, tau=20., tau_rad=21600., surface="slab",
                     t_ground=300., slab_heat=1e8, slab_water=1e3, humidity=.8, noise=.5, entropy=None, seed=0,
                     lapse=6.5e-3, cloud=None, cloud_params=()):
    """Air of a constant lapse rate that is cooled towards 200 K over a warm ground, a ``BoxConfig`` of ``kind`` "dry",
    "dilute" or "full".

    ``cells`` is (levels, rows, columns); one row makes a slice. The box is ``depth`` m deep and ``width`` m wide along
    x, in cells as wide as long; on hexagons ``width`` is the side of the rhombus. ``scheme`` is that of all fields and
    ``limiter`` that of entropy and water.

    ``e_ref`` is the saturation pressure at 300 K (Pa), ``exchange`` the transfer velocity at the ground (m/s), ``tau``
    the condensation time (s) and ``tau_rad`` that of the cooling (s). The ground is at ``t_ground`` (K): with
    ``surface="slab"`` a slab of heat capacity ``slab_heat`` (J/m2/K) that holds ``slab_water`` (kg/m2, none under dry
    air), with "fixed" for good. ``entropy`` keeps the entropy budget; None means yes, but for dilute air.

    The air starts 1 K colder than the ground, cools by ``lapse`` (K/m) upwards, down to 200 K, and has relative
    humidity ``humidity`` and normal noise of standard deviation ``noise`` (K) in the temperature, drawn with ``seed``.
    The pressure at the ground is 1e5 Pa.

    ``cloud``, a :class:`climt_fv.benard.physics.Cloud`, and its parameters ``cloud_params`` say how the rain of "full"
    air evaporates and falls; None is the rain on Earth of ``benard.earth_rain``.

    Warns (UserWarning) if ``kind`` is "dilute" and the saturation mass fraction at the ground exceeds 0.1, where vapour
    without weight is no approximation any more.
    """
    if surface == "plates":
        raise ValueError('surface must be "slab" or "fixed", got "plates": thin_layer is the case between plates')
    nz, ny, nx = cells
    grid = DycoreConfig((nz, ny, nx), width / nx, lattice=lattice, hydrostatic=hydrostatic, scalar_scheme=scheme,
                        momentum_scheme=scheme, limiter=limiter)
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {tuple(_KINDS)}, got {kind!r}")
    air = _KINDS[kind]
    earths = air.rains and cloud is None
    config = BoxConfig(grid, kind=kind, surface=surface, entropy=not air.dilute if entropy is None else entropy,
                       cloud=earth_rain.EARTH if earths else cloud)
    planet = Planet.earth()
    params = BoxParams(planet, e_ref=e_ref, exchange=exchange, tau=tau, t_rad=200., tau_rad=tau_rad,
                       slab_heat=slab_heat, t_ground=t_ground, cloud=cloud_params)
    if earths:
        params = params._replace(cloud=earth_rain.parameters(params))
    if air.dilute:
        share = float(saturation_mass_fraction(planet.p_ref, t_ground, 1., (0.,), kind, params))
        if share > .1:
            warnings.warn(f'kind="dilute" with a saturation mass fraction of {share:.2g} at the ground, above 0.1: '
                          'temperatures can be wrong by tens of kelvin; use kind="full"', UserWarning, stacklevel=2)

    def vapour_pressure(T):
        return 0 * T if not air.waters else humidity * saturation_pressure(T, kind, params)

    z = np.linspace(depth, 0., nz + 1)
    fine = np.linspace(0., depth, 4001)
    profile = np.maximum(t_ground - 1. - lapse * fine, params.t_rad)
    # Dilute vapour has no weight.
    p = np.interp(z, fine, _pressure(fine, profile, vapour_pressure(profile) * air.water_weighs, planet))
    T = np.interp(.5 * (z[1:] + z[:-1]), fine, profile)[:, None, None]
    T = T + noise * np.random.default_rng(seed).standard_normal(grid.shape)
    state, column = _balanced_air(p, T, vapour_pressure(T), config, planet)
    water = np.full((ny, nx), float(slab_water) if air.waters else 0.)
    slab = slab_at(np.full((ny, nx), float(t_ground)), water, kind, params)
    return config, params, column, BoxState(state, slab, zero_ledger(config))


def thin_layer(ra, contrast=.1, adiabatic=.5, cells=24, hydrostatic=False, scheme="centred2"):
    """One roll of dry air, two-dimensional and as wide as deep, between no-slip plates around 300 K at Prandtl number
    1: ``cells`` levels and columns.

    The plates differ by the temperature difference along the adiabat, g depth/cp, plus an excess of ``contrast`` ×
    300 K, and ``adiabatic`` is the ratio of the two, which sets the depth: 1535 m at the defaults. ``ra`` is the
    Rayleigh number g × contrast × depth³/ν² of the excess. As ``contrast`` goes to 0 this is the Boussinesq ``rolls``
    of the same ``ra``. The start is the straight line between the plates plus one wave with a tenth of the excess.
    ``scheme`` is that of all fields.
    """
    for name, value in (("ra", ra), ("contrast", contrast), ("adiabatic", adiabatic)):
        if not value > 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    planet = Planet.earth()
    middle = 300.
    excess = contrast * middle
    depth = adiabatic * excess * planet.cp_dry / planet.g0
    total = (1 + adiabatic) * excess
    grid = DycoreConfig((cells, 1, cells), depth / cells, hydrostatic=hydrostatic, scalar_scheme=scheme,
                        momentum_scheme=scheme)
    config = BoxConfig(grid, kind="dry", surface="plates", entropy=False)

    above = np.linspace(1., 0., cells + 1)                              # height over depth
    T_levels = middle + total * (.5 - above)
    p = planet.p_ref * (T_levels / T_levels[-1])**(planet.g0 * depth / (planet.r_dry * total))
    density = .5 * (p[0] + p[-1]) / (planet.r_dry * middle)
    viscosity = density * (planet.g0 * contrast * depth**3 / ra)**.5
    # Without radiation or a bulk formula: the plates bring all the heat.
    params = BoxParams(planet, e_ref=3533., exchange=0., tau=20., t_rad=200., tau_rad=np.inf, slab_heat=1e6,
                       t_ground=middle + total / 2, viscosity=viscosity, prandtl=1., t_lid=middle - total / 2)

    wave = np.sin(np.pi * .5 * (above[1:] + above[:-1]))[:, None, None] * _one_wave(cells)
    T = (.5 * (T_levels[1:] + T_levels[:-1]))[:, None, None] + .1 * excess * wave
    air, column = _balanced_air(p, T, 0 * T, config, planet)
    still = np.zeros((1, cells))
    slab = slab_at(still + params.t_ground, still, "dry", params)
    return config, params, column, BoxState(air, slab, zero_ledger(config))


def superadiabatic_nusselt(lid_heat, config, params, column, state):
    """Nusselt number of a run between plates, less the part along the adiabat, to compare with the Boussinesq one.

    ``lid_heat`` is the heat into the air through the lid (W/m2, so negative in convection): what ``ledger.lid_heat``
    gains over a time, divided by it. With k = viscosity × cp/prandtl the number is

        (-lid_heat depth/k - g depth/cp)/(t_ground - t_lid - g depth/cp),

    1 for conduction. ``depth`` is that of air at rest on the straight line between the plates, with the mass of
    ``state``, which may be any state of the run: the lid is at a constant pressure and moves a little.
    """
    if config.surface != "plates":
        raise ValueError(f'config.surface must be "plates", got {config.surface!r}')
    planet = params.planet
    across = params.t_ground - params.t_lid
    p_ground = column.p_top + planet.g0 * np.mean(np.sum(state.air.mass, axis=0))
    depth = (planet.r_dry * across / planet.g0 * np.log(p_ground / column.p_top)
             / np.log(params.t_ground / params.t_lid))
    adiabat = planet.g0 * depth / planet.cp_dry
    conductivity = params.viscosity * planet.cp_dry / params.prandtl
    return (-lid_heat * depth / conductivity - adiabat) / (across - adiabat)


def pauluis_held(kind, columns=128, levels=40, scheme="upwind3", hydrostatic=True):
    """The two-dimensional radiative-convective equilibrium of Pauluis and Held (2002, J. Atmos. Sci. 59, 125-139), of
    ``kind`` "dry" or "full", without their viscosity.

    A slice 18 km deep of ``columns`` 2 km apart, over a ground held at 298.15 K with transfer velocity 0.01 m/s, cooled
    towards 200 K over 40 days. It starts from a lapse rate of 6.5 K/km ("full") or 9.7 K/km ("dry"), relative humidity
    0.6 and noise of 0.2 K, as :func:`compressible_box` does, and keeps the entropy budget. ``scheme`` is that of all
    fields.
    """
    if kind not in ("dry", "full"):
        raise ValueError(f'kind must be "dry" or "full", got {kind!r}')
    return compressible_box(kind, cells=(levels, 1, columns), depth=18e3, width=2e3 * columns, hydrostatic=hydrostatic,
                            scheme=scheme, exchange=.01, tau_rad=40 * 86400., surface="fixed", t_ground=298.15,
                            lapse=6.5e-3 if kind == "full" else 9.7e-3, humidity=.6, noise=.2, entropy=True)
