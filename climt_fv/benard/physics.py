"""What the processes of the compressible Bénard box bring: condensation, rain and radiation in the air, and a
slab, a fixed ground or plates below it.

Three kinds of air: "dry"; "dilute" (vapour without weight, rain that leaves at once); "full" (vapour and rain have
weight, rain falls and evaporates). Arrays are (level, y, x), level 0 at the top, as in the dycore.

How fast rain evaporates and falls is not decided here but by the :class:`Cloud` that the caller gives, which returns
amounts and speeds. What they do to the air, its weight, energy and momentum, is.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv import dycore
from climt_fv.dycore import Planet, Sources, ahead, behind, namespace

_SURFACES = ("slab", "fixed", "plates")


class _Kind(NamedTuple):
    """What the code asks about a kind of air. It never compares names, so that a new kind cannot take a wrong branch
    unseen."""

    waters: tuple           # their names, in the order of ``state.water``
    water_weighs: bool      # water counts in the mass and carries its enthalpy, in the air and in the slab
    lags: bool              # vapour above saturation condenses within ``BoxParams.tau``

    @property
    def dilute(self):
        """Whether the air has vapour without weight."""
        return bool(self.waters) and not self.water_weighs

    @property
    def rains(self):
        """Whether rain stays in the air, where it falls and evaporates."""
        return "rain" in self.waters


_KINDS = {"dry": _Kind((), False, False),
          "dilute": _Kind(("vapour",), False, True),
          "full": _Kind(("vapour", "rain"), True, True)}


class Cloud(NamedTuple):
    """The physics of cloud and rain that the box is given: two functions of arrays. Hashable, so static under ``jit``.

    ``rates(vapour, cloud, rain, T, p, density, params)`` returns (cloud that turns into rain, rain that evaporates,
    both kg/m3/s, fall speed of the rain, m/s). ``vapour``, ``cloud`` and ``rain`` are contents and ``density`` is that
    of the air, all kg/m3, T in K, p in Pa; transport can leave a content slightly below 0. ``condense`` is for a kind
    of air with cloud, of which there is none yet: None. ``params`` is ``BoxParams.cloud``.

    ``climt_fv.benard.earth_rain`` has one for rain on Earth.
    """

    condense: Any
    rates: Any


class BoxParams(NamedTuple):
    """The parameters of the compressible box; traced under JAX."""

    planet: Planet          # the real planet, in every kind
    e_ref: Any              # saturation pressure at planet.t_ref, Pa
    exchange: Any           # transfer velocity at the ground, m/s
    tau: Any                # condensation time, s
    t_rad: Any              # temperature that radiation relaxes to, K
    tau_rad: Any            # radiation time, s; inf switches radiation off
    slab_heat: Any          # heat capacity of the slab, J/m2/K
    t_ground: Any           # temperature of the ground, K
    viscosity: Any = 0.     # kg/m/s
    prandtl: Any = 1.       # Prandtl number
    t_lid: Any = 0.         # temperature of the lid, K
    cloud: Any = ()         # parameters of the functions of ``BoxConfig.cloud``, a pytree


class Slab(NamedTuple):
    """The slab under the air; (ny, nx)."""

    energy: Any             # J/m2
    water: Any              # kg/m2


class Ground(NamedTuple):
    """What crosses the ground and the lid; (ny, nx). ``energy`` and ``water`` are what the slab gains."""

    energy: Any             # W/m2
    water: Any              # kg/m2/s, rain - evaporation
    rain: Any               # kg/m2/s, into the ground
    evaporation: Any        # kg/m2/s, into the air; negative is dew
    lid_heat: Any           # W/m2, into the air through the lid


class _Layers(NamedTuple):
    """What the processes need of the air's layers."""

    depth: Any              # m
    p: Any                  # Pa
    T: Any                  # K
    cp: Any                 # J/kg/K
    e: Any                  # vapour pressure, Pa; negative where the vapour is; None if dry


def air_planet(kind, planet):
    """The constants the dycore gets. The saturation pressure needs those of real vapour, so it never gets these."""
    return planet.diluted() if _KINDS[kind].dilute else planet


def _check_waters(air, kind):
    """Raise ValueError unless ``air`` has the waters of ``kind``. Reads their number only, so tracers pass."""
    waters = _KINDS[kind].waters
    if len(air.water) != len(waters):
        raise ValueError(f'kind="{kind}" needs {len(waters)} waters in state.air.water '
                         f"({', '.join(waters) or 'none'}), but the state has {len(air.water)}")


def _check_cloud(kind, cloud):
    """Raise ValueError unless ``cloud`` is what ``kind`` needs: a :class:`Cloud` for rain in the air, else None."""
    if not _KINDS[kind].rains:
        if cloud is not None:
            raise ValueError(f'kind="{kind}" has no rain in the air, so it takes no cloud: leave cloud=None')
    elif not callable(getattr(cloud, "rates", None)):
        raise ValueError(f'kind="{kind}" needs cloud, a benard.Cloud whose function `rates` says how rain evaporates '
                         "and falls, and its parameters in BoxParams.cloud; got "
                         f"{cloud!r}. For rain on Earth take benard.earth_rain.EARTH and, for BoxParams, "
                         "benard.earth_rain.parameters(params)")


def _balanced(air, config, planet, column):
    """``air`` with z in hydrostatic balance and w 0 if the run of the ``DycoreConfig`` ``config`` is hydrostatic,
    else ``air``."""
    if not config.hydrostatic:
        return air
    z = dycore.balanced_heights(air.mass, air.entropy, air.water, air.z[-1], planet, column)
    return air._replace(z=z, w=0 * air.w)


def saturation_pressure(T, kind, params):
    """Saturation pressure (Pa) at T (K): Clausius-Clapeyron with the latent heat of ``thermo.latent_heat``, or a
    constant one if dilute."""
    planet = params.planet
    xp = namespace(T, params.e_ref, *planet)
    slope = 0. if _KINDS[kind].dilute else planet.cp_vap - planet.cp_cond
    return params.e_ref * xp.exp((planet.latent_ref - slope * planet.t_ref) / planet.r_vap * (1 / planet.t_ref - 1 / T)
                                 + slope / planet.r_vap * xp.log(T / planet.t_ref))


def _gas_ratio(mass, water, kind, params):
    """R of the air over r_vap; dry air's R if dilute."""
    planet = params.planet
    if _KINDS[kind].dilute:
        return planet.r_dry / planet.r_vap
    return dycore.thermo.mixture(mass, water, planet)[0] / planet.r_vap


def saturation(p, T, mass, water, kind, params):
    """Mass fraction of vapour at saturation, at pressure p (Pa) and temperature T (K).

    Where the saturation pressure reaches p the air boils and nothing can condense: there it is 1.
    """
    e_s = saturation_pressure(T, kind, params)
    xp = namespace(p, e_s, mass, *water)
    return xp.where(e_s >= p, 1., xp.minimum(_gas_ratio(mass, water, kind, params) * e_s / p, 1.))


def _water(state, kind, name):
    """The water ``name`` of the air, kg/m2 per layer; 0 if ``kind`` has none of that name."""
    waters = _KINDS[kind].waters
    return state.water[waters.index(name)] if name in waters else 0 * state.mass


def _rates(state, kind, cloud, params, layers):
    """What ``cloud.rates`` gives for the :class:`_Layers` of ``state``: (cloud that turns into rain, rain that
    evaporates, both kg/m3/s, fall speed, m/s). Its only caller, so that all see the same rain."""
    contents = (_water(state, kind, name) / layers.depth for name in ("vapour", "cloud", "rain"))
    return cloud.rates(*contents, layers.T, layers.p, state.mass / layers.depth, params.cloud)


def _layers(state, kind, params):
    """The :class:`_Layers` of ``state``."""
    planet = air_planet(kind, params.planet)
    mass = state.mass
    depth = state.z[:-1] - state.z[1:]
    p, T = dycore.thermo.pressure_temperature(mass, state.entropy, state.water, depth, planet)
    _, cp = dycore.thermo.mixture(mass, state.water, planet)
    e = None
    if _KINDS[kind].waters:
        e = _water(state, kind, "vapour") / mass * p / _gas_ratio(mass, state.water, kind, params)
    return _Layers(depth, p, T, cp, e)


def in_air(state, kind, config, params, cloud=None):
    """({process: Sources}, Fallen) of the processes in the air; ``config`` is a ``DycoreConfig`` and ``cloud`` the
    :class:`Cloud` of air with rain in it, here "full".

    The processes are "radiation", with water "condensation", and if "full" "rain evaporating" and "falling rain".
    ``Fallen`` is the rain that reaches the ground; dilute rain leaves at once and takes no energy or momentum. In a
    hydrostatic run the caller has balanced ``state.z``.
    """
    _check_cloud(kind, cloud)
    return _in_air(state, kind, config, params, cloud, _layers(state, kind, params))


def _in_air(state, kind, config, params, cloud, layers):
    """``in_air`` with the :class:`_Layers` of ``state``."""
    xp = namespace(state.mass, state.entropy, *state.water, state.z, *params, *params.planet)
    air = _KINDS[kind]
    mass = state.mass
    depth, p, T, cp, _ = layers
    none = Sources.zero(state)
    zero = xp.zeros_like(mass[0])
    fallen = dycore.sources.Fallen(zero, zero, tuple(zero for _ in state.wind))
    out = {"radiation": none._replace(energy=-mass * cp * (T - params.t_rad) / params.tau_rad)}

    if air.lags:
        q_s = saturation(p, T, mass, state.water, kind, params)
        rate = mass * xp.maximum(_water(state, kind, "vapour") / mass - q_s, 0.) / params.tau
        if air.dilute:
            out["condensation"] = none._replace(water=(-rate,), energy=params.planet.latent_ref * rate)
            fallen = fallen._replace(mass=xp.sum(rate, axis=0))
        else:
            out["condensation"] = dycore.sources.condensation(rate, state)
    if air.rains:
        _, back, speed = _rates(state, kind, cloud, params, layers)
        out["rain evaporating"] = dycore.sources.condensation(-depth * back, state)
        flux = xp.maximum(_water(state, kind, "rain"), 0.) / depth * speed
        xp = namespace(flux)                            # ``params.cloud`` may be traced where all else is NumPy
        flux = xp.concatenate([xp.zeros_like(flux[:1]), flux])
        out["falling rain"], fallen = dycore.sources.falling(flux, state, config, air_planet(kind, params.planet))
    return out, fallen


def _fall_rate(state, kind, cloud, params):
    """The largest fall speed over depth (1/s) of the rain; 0 without rain, and for air that has none."""
    xp = namespace(state.mass, state.entropy, *state.water, state.z)
    if not _KINDS[kind].rains:
        # Of the state, so that under jax.vmap it is batched as the other health value is (climt_fv.driver.run).
        return 0 * xp.sum(state.entropy)
    layers = _layers(state, kind, params)
    speed = _rates(state, kind, cloud, params, layers)[2]
    xp = namespace(speed, layers.depth)
    return xp.max(xp.where(_water(state, kind, "rain") > 0, speed / layers.depth, 0.))


def slab_at(T, water, kind, params):
    """The :class:`Slab` at temperature ``T`` (K) holding ``water`` (kg/m2), both (ny, nx).

    Water that weighs ("full") counts with its enthalpy in the slab's energy."""
    planet = params.planet
    energy = params.slab_heat * T + 0 * water
    if _KINDS[kind].water_weighs:
        energy = energy + water * dycore.thermo.enthalpies(T, planet)[2]
    return Slab(energy, water)


def slab_temperature(slab, kind, params):
    """Temperature (K) of the slab: the inverse of ``slab_at``."""
    if not _KINDS[kind].water_weighs:
        return slab.energy / params.slab_heat
    planet = params.planet
    at_zero = dycore.thermo.enthalpies(0., planet)[2]
    return (slab.energy - slab.water * at_zero) / (params.slab_heat + slab.water * planet.cp_cond)


def _across(f, k, depth, config):
    """What each cell of depth ``depth`` gains per area by diffusion of f, coefficient k, from its neighbours."""
    lattice = config.geometry
    total = 0 * f
    for shift in lattice.shifts:
        flux = -k * .5 * (depth + behind(depth, shift)) * (f - behind(f, shift)) / config.spacing
        total = total - lattice.per_area * (ahead(flux, shift) - flux)
    return total


def _between_plates(f, k, depth, top, bottom, config):
    """(gain of each layer, flux into the air at the lid, at the ground) by diffusion of f, coefficient k, between
    plates that hold f at ``top`` and ``bottom``."""
    xp = namespace(f, k, depth, top, bottom)
    inside = k * (f[1:] - f[:-1]) / (.5 * (depth[1:] + depth[:-1]))     # upward, between layers
    at_lid = 2 * k * (f[:1] - top) / depth[:1]                          # upward, out of the air
    at_ground = 2 * k * (bottom - f[-1:]) / depth[-1:]                  # upward, into the air
    up = xp.concatenate([at_lid, inside, at_ground])
    return up[1:] - up[:-1] + _across(f, k, depth, config), -at_lid[0], at_ground[0]


def _plates(air, layers, config, params):
    """(heat, friction, lid heat, ground heat) of dry air between no-slip plates at ``t_lid`` and ``t_ground``: the
    Sources of conduction and of viscosity, and the heat into the air at each plate, W/m2.

    Friction states no energy: the dycore finds the heat of the lost wind energy itself.
    """
    xp = namespace(air.mass, air.entropy, *air.wind, air.z, air.w, *params, *params.planet)
    mu, depth = params.viscosity, layers.depth
    conductivity = mu * params.planet.cp_dry / params.prandtl
    heat, lid_heat, ground_heat = _between_plates(layers.T, conductivity, depth, params.t_lid, params.t_ground, config)
    momentum = tuple(_between_plates(u, mu, depth, 0., 0., config)[0] for u in air.wind)

    force_w = 0 * air.w
    if not config.hydrostatic:
        w = xp.concatenate([air.w, 0 * air.w[:1]])
        strain = mu * (w[1:] - w[:-1]) / depth                          # downward, one value per layer
        force_w = strain - xp.concatenate([0 * strain[:1], strain[:-1]])
        between = xp.concatenate([.5 * depth[:1], .5 * (depth[1:] + depth[:-1])])
        force_w = force_w + _across(air.w, mu, between, config)
    none = Sources.zero(air)
    return none._replace(energy=heat), none._replace(momentum=momentum, force_w=force_w), lid_heat, ground_heat


def physics(air, slab, dt, kind, surface, config, params, cloud=None):
    """({process: Sources}, :class:`Ground`) of the processes in the air and at the ground; ``config`` is a
    ``DycoreConfig`` and ``cloud`` that of ``in_air``. In a hydrostatic run the caller has balanced ``air.z``.

    The processes are those of ``in_air``, "sensible heat", "friction" and, with water, "evaporation". ``surface`` is
    "slab" (transfer velocity ``exchange``, temperature of the ``slab``, which never evaporates more than its water in
    ``dt`` seconds), "fixed" (the same at ``t_ground``, and the ground never runs dry) or "plates" (dry air only:
    conduction and no slip at ``t_ground`` and ``t_lid``, ``viscosity`` and ``prandtl`` in the air). With "slab" and
    "fixed" ``lid_heat`` is 0 and ``viscosity`` is not used. The ground books what crosses it whatever ``surface`` is;
    the momentum it takes is not booked.
    """
    if surface not in _SURFACES:
        raise ValueError(f"surface must be one of {_SURFACES}, got {surface!r}")
    if surface == "plates" and _KINDS[kind].waters:
        raise ValueError(f'surface="plates" is for dry air only, got kind={kind!r}; use "slab" or "fixed"')
    _check_cloud(kind, cloud)
    xp = namespace(air.mass, air.entropy, *air.water, air.z, *slab, dt, *params, *params.planet)
    planet = air_planet(kind, params.planet)
    layers = _layers(air, kind, params)
    out, fallen = _in_air(air, kind, config, params, cloud, layers)
    zero = xp.zeros_like(air.mass[0])

    if surface == "plates":
        out["sensible heat"], out["friction"], lid_heat, heat = _plates(air, layers, config, params)
        return out, Ground(-heat, zero, zero, zero, lid_heat)

    def lowest(flux):
        return xp.concatenate([xp.zeros_like(air.mass[:-1]), flux[None]])

    T_s = slab_temperature(slab, kind, params) if surface == "slab" else params.t_ground + zero
    T, cp = layers.T[-1], layers.cp[-1]
    exchange = air.mass[-1] / layers.depth[-1] * params.exchange       # kg/m2/s
    heat = exchange * cp * (T_s - T)
    none = Sources.zero(air)
    out["sensible heat"] = none._replace(energy=lowest(heat))
    out["friction"] = none._replace(momentum=dycore.sources.with_local_wind(lowest(-exchange), air, config))
    if not _KINDS[kind].waters:
        return out, Ground(-heat, zero, zero, zero, zero)

    deficit = saturation_pressure(T_s, kind, params) - layers.e[-1]
    evaporation = params.exchange * deficit / (params.planet.r_vap * T)
    if surface == "slab":
        # Short of water/dt by a few units of round-off, so that dt * evaporation never exceeds the water. Below the
        # normal numbers round-off is no longer relative to the value: there, and below 0, nothing evaporates.
        rate = slab.water / dt
        limit = xp.where(rate > np.finfo(float).tiny, rate * (1 - 2 * np.finfo(float).eps), 0.)
        evaporation = xp.minimum(evaporation, limit)
    if _KINDS[kind].dilute:
        out["evaporation"] = none._replace(water=(lowest(evaporation),))
        energy = -heat - params.planet.latent_ref * evaporation
    else:
        out["evaporation"] = dycore.sources.from_ground(evaporation, T_s, air, config, planet)
        energy = fallen.energy - heat - out["evaporation"].energy[-1]
    return out, Ground(energy, fallen.mass - evaporation, fallen.mass, evaporation, zero)
