"""What the processes of the compressible Bénard box bring: condensation, rain and radiation in the air, and a
slab, a fixed ground or plates below it.

Four kinds of air: "dry"; "dilute" (vapour without weight, rain that leaves at once); "full" (vapour and rain have
weight, rain falls and evaporates); "cloudy" (as "full", but vapour becomes cloud, which stays in the air it formed in
and evaporates there or turns into rain; vapour and cloud are at saturation after every step). Arrays are
(level, y, x), level 0 at the top, as in the dycore.

How much condenses in "cloudy" air and how fast rain forms, evaporates and falls is not decided here but by the
:class:`Cloud` that the caller gives, which returns amounts and speeds. What they do to the air, its weight, energy and
momentum, is.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv import dycore
from climt_fv.dycore import Planet, Sources, ahead, behind, namespace

_SURFACES = ("slab", "fixed", "plates")
_WIND_AT_PLATES = 'imposed_wind=True is not for surface="plates", which hold the wind themselves; use "slab" or "fixed"'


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

    @property
    def clouds(self):
        """Whether vapour becomes cloud, and is at saturation with it after every step."""
        return "cloud" in self.waters


_KINDS = {"dry": _Kind((), False, False),
          "dilute": _Kind(("vapour",), False, True),
          "full": _Kind(("vapour", "rain"), True, True),
          "cloudy": _Kind(("vapour", "cloud", "rain"), True, False)}


class Cloud(NamedTuple):
    """The physics of cloud and rain that the box is given: two functions of arrays. Hashable, so static under ``jit``.

    ``rates(vapour, cloud, rain, T, p, density, params)`` returns (cloud that turns into rain, rain that evaporates,
    both kg/m3/s, fall speed of the rain, m/s). ``vapour``, ``cloud`` and ``rain`` are contents and ``density`` is that
    of the air, all kg/m3, T in K, p in Pa; transport can leave a content slightly below 0. ``params`` is the whole
    ``BoxParams``: take the planet and ``e_ref`` from there, not from copies, and parameters that the box does not have
    from its field ``cloud``.

    ``condense(mass, vapour, cloud, rain, T, p, depth, hydrostatic, params)`` is for "cloudy" air, else None. It returns
    the vapour (kg/m2) that must condense in each layer for saturation, or below 0 the cloud that evaporates. All masses
    are kg/m2 and ``depth`` is that of the layers, m. A layer keeps its enthalpy and pressure if ``hydrostatic``, else
    its internal energy and volume; ``dycore.thermo.temperature_after`` gives its temperature for any amount.

    They return amounts and speeds, never a temperature, and no budget depends on them: the box gives no more cloud
    and rain than it has, and what is below 0 counts as 0, but for the result of ``condense``.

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
    cloud: Any = ()         # what the functions of ``BoxConfig.cloud`` need beyond the above, a pytree
    mean_wind: Any = ()     # with ``BoxConfig.imposed_wind``: per lattice direction the profile (nz,), m/s
    tau_wind: Any = 3600.   # the time in which the mean wind goes to it, s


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
    if _KINDS[kind].clouds:
        if not (callable(getattr(cloud, "condense", None)) and callable(getattr(cloud, "rates", None))):
            raise ValueError(f'kind="{kind}" needs cloud, a benard.Cloud with two functions: `condense` says how much '
                             "vapour must condense for saturation and `rates` how fast rain forms, evaporates and "
                             f"falls; parameters of their own go into BoxParams.cloud; got {cloud!r}")
        return
    if not _KINDS[kind].rains:
        if cloud is not None:
            raise ValueError(f'kind="{kind}" has no rain in the air, so it takes no cloud: leave cloud=None')
    elif not callable(getattr(cloud, "rates", None)):
        raise ValueError(f'kind="{kind}" needs cloud, a benard.Cloud whose function `rates` says how rain evaporates '
                         f"and falls; got {cloud!r}. For rain on Earth take benard.earth_rain.EARTH")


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
    return cloud.rates(*contents, layers.T, layers.p, state.mass / layers.depth, params)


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


def in_air(state, kind, config, params, cloud=None, dt=None):
    """({process: Sources}, Fallen) of the processes in the air; ``config`` is a ``DycoreConfig`` and ``cloud`` the
    :class:`Cloud` of air with rain in it, "full" or "cloudy". ``dt`` (s) is the step: in it no more
    rain evaporates and falls out of a layer together than there is, and in "cloudy" air, which needs ``dt``, no more
    cloud turns into rain. Without ``dt`` "full" air has no such limit.

    The processes are "radiation", in "dilute" and "full" air "condensation", in "cloudy" air "cloud to rain", and in
    both with rain "rain evaporating" and "falling rain". "cloudy" air condenses after the step (``saturated``).
    ``Fallen`` is the rain that reaches the ground; dilute rain leaves at once and takes no energy or momentum. In a
    hydrostatic run the caller has balanced ``state.z``.
    """
    _check_cloud(kind, cloud)
    if _KINDS[kind].clouds and dt is None:
        raise ValueError(f'kind="{kind}" needs dt, the time (s) in which no more water may leave than there is')
    return _in_air(state, kind, config, params, cloud, _layers(state, kind, params), dt)


def _in_air(state, kind, config, params, cloud, layers, dt):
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
        turned, back, speed = _rates(state, kind, cloud, params, layers)
        rain, drops = air.waters.index("rain"), xp.maximum(_water(state, kind, "rain"), 0.)
        xp = namespace(drops, back, turned, speed, dt)  # ``params.cloud`` may be traced where all else is NumPy
        back, flux = depth * xp.maximum(back, 0.), drops / depth * xp.maximum(speed, 0.)
        if air.clouds:
            there = xp.maximum(_water(state, kind, "cloud"), 0.)
            turned = xp.clip(depth * turned, 0., there / dt)
            out["cloud to rain"] = dycore.sources.conversion(turned, state, air.waters.index("cloud"), rain)
        if dt is not None:
            back, flux = _no_more_than_there_is(back, flux, drops / dt)
        out["rain evaporating"] = dycore.sources.condensation(-back, state, into=rain)
        flux = xp.concatenate([xp.zeros_like(flux[:1]), flux])
        out["falling rain"], fallen = dycore.sources.falling(flux, state, config, air_planet(kind, params.planet),
                                                             which=rain)
    return out, fallen


def _no_more_than_there_is(one, other, most):
    """``one`` and ``other``, two losses that are not negative, cut in the same proportion where their sum exceeds
    ``most``."""
    xp = namespace(one, other, most)
    both = one + other
    short = both > most
    some = short & (both > 1e-150)      # the square of a smaller one, in the gradient of the ratio, underflows
    share = xp.where(some, most / xp.where(some, both, 1.), xp.where(short, 0., 1.))
    return share * one, share * other


def saturated(state, kind, cloud, config, params, column):
    """The air ``state`` of ``kind`` "cloudy" once vapour and cloud have come to saturation, as ``cloud.condense`` says:
    its vapour condenses, or its cloud evaporates, at once. ``config`` is a ``DycoreConfig``.

    Every layer keeps its mass, water, winds and energy whatever ``cloud`` returns; no more condenses than the vapour
    there is and no more evaporates than the cloud. In a hydrostatic run the caller has balanced ``state.z``, and it is
    balanced again. Raises ValueError for another ``kind``, which has no cloud to be at saturation with."""
    if not _KINDS[kind].clouds:
        raise ValueError(f'only air of kind "cloudy" comes to saturation at once, got kind={kind!r}')
    _check_cloud(kind, cloud)
    layers = _layers(state, kind, params)
    vapour, held, rain = (_water(state, kind, name) for name in ("vapour", "cloud", "rain"))
    amount = cloud.condense(state.mass, vapour, held, rain, layers.T, layers.p, layers.depth, config.hydrostatic,
                            params)
    xp = namespace(vapour, held, amount)
    amount = xp.clip(amount, -xp.maximum(held, 0.), xp.maximum(vapour, 0.))
    into = _KINDS[kind].waters.index("cloud")
    return dycore.sources.condensed(amount, state, config, params.planet, column, into=into)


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


def _excess_decay(state, kind, hydrostatic, params):
    """How many times faster than 1/tau the vapour above saturation goes when it condenses, in each layer: the heat of
    condensation raises saturation, at constant pressure if ``hydrostatic``, else at constant volume. 1 where the air
    boils, because nothing condenses there."""
    layers = _layers(state, kind, params)
    p, T = layers.p, layers.T
    planet = params.planet
    dilute = _KINDS[kind].dilute
    latent = planet.latent_ref if dilute else dycore.thermo.latent_heat(T, planet)
    R, cp = dycore.thermo.mixture(state.mass, state.water, air_planet(kind, planet))
    e_s = saturation_pressure(T, kind, params)
    xp = namespace(e_s, p, cp, latent)
    by_T = latent / (planet.r_vap * T)                      # d ln(q_s)/d ln(T) at constant pressure
    if hydrostatic:
        warming = latent / cp
        lighter = 0. if dilute else e_s / p                 # q_s is R/r_vap e_s/p, and vapour that goes lowers R
    else:
        by_T = by_T - 1.
        warming = (latent if dilute else latent - planet.r_vap * T) / (cp - R)
        lighter = 0.
    q_s = saturation(p, T, state.mass, state.water, kind, params)
    return xp.where(e_s < p, 1. + q_s * by_T * warming / T - lighter, 1.)


def slab_at(T, water, kind, params, height=0.):
    """The :class:`Slab` at temperature ``T`` (K) holding ``water`` (kg/m2), both (ny, nx), at the ``height`` (m) of the
    ground, ``state.z[-1]``.

    Water that weighs ("full") counts with its enthalpy and its potential energy in the slab's energy."""
    planet = params.planet
    energy = params.slab_heat * T + 0 * water
    if _KINDS[kind].water_weighs:
        energy = energy + water * (dycore.thermo.enthalpies(T, planet)[2] + planet.g0 * height)
    return Slab(energy, water)


def slab_temperature(slab, kind, params, height=0.):
    """Temperature (K) of the slab: the inverse of ``slab_at``."""
    if not _KINDS[kind].water_weighs:
        return slab.energy / params.slab_heat
    planet = params.planet
    at_zero = dycore.thermo.enthalpies(0., planet)[2] + planet.g0 * height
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
    """({process: Sources}, :class:`Ground`) of dry air between no-slip plates at ``t_lid`` and ``t_ground``: "sensible
    heat" is conduction and "friction" viscosity.

    Friction states no energy: the dycore finds the heat of the lost wind energy itself.
    """
    xp = namespace(air.mass, air.entropy, *air.wind, air.z, air.w, *params, *params.planet)
    mu, depth = params.viscosity, layers.depth
    conductivity = mu * params.planet.cp_dry / params.prandtl
    heat, lid_heat, ground_heat = _between_plates(layers.T, conductivity, depth, params.t_lid, params.t_ground, config)
    momentum = tuple(_between_plates(u, mu, .5 * (depth + behind(depth, shift)), 0., 0., config)[0]
                     for u, shift in zip(air.wind, config.geometry.shifts, strict=True))

    force_w = 0 * air.w
    if not config.hydrostatic:
        w = xp.concatenate([air.w, 0 * air.w[:1]])
        strain = mu * (w[1:] - w[:-1]) / depth                          # downward, one value per layer
        force_w = strain - xp.concatenate([0 * strain[:1], strain[:-1]])
        between = xp.concatenate([.5 * depth[:1], .5 * (depth[1:] + depth[:-1])])
        force_w = force_w + _across(air.w, mu, between, config)
    none, zero = Sources.zero(air), xp.zeros_like(air.mass[0])
    return ({"sensible heat": none._replace(energy=heat),
             "friction": none._replace(momentum=momentum, force_w=force_w)},
            Ground(-ground_heat, zero, zero, zero, lid_heat))


def between_plates(air, config, params):
    """({process: Sources}, :class:`Ground`) of what the plates do to dry air: "sensible heat", which is conduction, and
    "friction", which is viscosity. They bring no mass. The rest is as in :func:`physics`. Raises ValueError for air
    with water."""
    if len(air.water):
        raise ValueError(f"the air between plates must be dry, but the state has {len(air.water)} water(s)")
    return _plates(air, _layers(air, "dry", params), config, params)


def _evaporation(rate, T_s, air, T, config, planet):
    """The Sources of vapour that crosses the ground at ``rate`` (kg/m2/s, (ny, nx)): upward from rest at the ground's
    temperature ``T_s``, downward, which is dew, with the wind, the temperature ``T`` and the kinetic energy of the
    lowest layer."""
    xp = namespace(rate, T_s, T, air.mass, *air.wind, air.z, *planet)
    up = dycore.sources.from_ground(xp.maximum(rate, 0.), T_s, air, config, planet)
    dew = xp.minimum(rate, 0.)
    aloft = xp.zeros_like(air.mass[:-1])
    mass = xp.concatenate([aloft, dew[None]])
    carried = (dycore.thermo.enthalpies(T, planet)[1] + dycore.energy.kinetic(air, config)[-1]
               + planet.g0 * air.z[-1])
    down = Sources.zero(air)
    down = down._replace(mass=mass, water=(mass, *down.water[1:]),
                         momentum=dycore.sources.with_local_wind(mass, air, config),
                         energy=xp.concatenate([aloft, (dew * carried)[None]]))
    return dycore.sources.add(up, down)


def _imposed_wind(air, config, params):
    """The Sources of a force that takes the horizontal mean wind of each layer, by mass, to ``params.mean_wind`` within
    ``params.tau_wind``. All faces of a layer get the same acceleration, so departures from the mean are left alone. The
    energy is the work on the winds: the force comes from outside and heats nothing."""
    xp = namespace(air.mass, *air.wind, *params.mean_wind, params.tau_wind)
    forces = []
    for u, profile, shift in zip(air.wind, params.mean_wind, config.geometry.shifts, strict=True):
        mass = dycore.config.face_mean(air.mass, shift)
        mean = xp.sum(mass * u, axis=(1, 2)) / xp.sum(mass, axis=(1, 2))
        forces.append(mass * ((profile - mean) / params.tau_wind)[:, None, None])
    none = Sources.zero(air)
    work = dycore.sources.work_on_winds(air, forces, none.force_w, config)
    return none._replace(momentum=tuple(forces), energy=work)


def physics(air, slab, dt, kind, surface, config, params, cloud=None, imposed_wind=False):
    """({process: Sources}, :class:`Ground`) of the processes in the air and at the ground; ``config`` is a
    ``DycoreConfig`` and ``cloud`` that of ``in_air``. In a hydrostatic run the caller has balanced ``air.z``.

    The processes are those of ``in_air``, "sensible heat", "friction" and, with water, "evaporation". ``surface`` is
    "slab" (transfer velocity ``exchange``, temperature of the ``slab``, which never evaporates more than its water in
    ``dt`` seconds), "fixed" (the same at ``t_ground``, and the ground never runs dry) or "plates" (dry air only:
    conduction and no slip at ``t_ground`` and ``t_lid``, ``viscosity`` and ``prandtl`` in the air). With "slab" and
    "fixed" ``lid_heat`` is 0 and ``viscosity`` is not used. The ground books what crosses it whatever ``surface`` is;
    the momentum it takes is not booked. Dew, evaporation below 0, takes the wind, temperature and kinetic energy of the
    lowest layer along.

    With ``imposed_wind`` also "imposed wind", a force from outside that holds the horizontal mean wind at the profile
    ``params.mean_wind``; its energy is its work. Not with "plates".
    """
    if surface not in _SURFACES:
        raise ValueError(f"surface must be one of {_SURFACES}, got {surface!r}")
    if surface == "plates" and _KINDS[kind].waters:
        raise ValueError(f'surface="plates" is for dry air only, got kind={kind!r}; use "slab" or "fixed"')
    if surface == "plates" and imposed_wind:
        raise ValueError(_WIND_AT_PLATES)
    _check_cloud(kind, cloud)
    xp = namespace(air.mass, air.entropy, *air.water, air.z, *slab, dt, *params, *params.planet)
    planet = air_planet(kind, params.planet)
    layers = _layers(air, kind, params)
    out, fallen = _in_air(air, kind, config, params, cloud, layers, dt)
    zero = xp.zeros_like(air.mass[0])

    if surface == "plates":
        acting, ground = _plates(air, layers, config, params)
        return out | acting, ground

    def lowest(flux):
        return xp.concatenate([xp.zeros_like(air.mass[:-1]), flux[None]])

    T_s = slab_temperature(slab, kind, params, air.z[-1]) if surface == "slab" else params.t_ground + zero
    T, cp = layers.T[-1], layers.cp[-1]
    exchange = air.mass[-1] / layers.depth[-1] * params.exchange       # kg/m2/s
    heat = exchange * cp * (T_s - T)
    none = Sources.zero(air)
    out["sensible heat"] = none._replace(energy=lowest(heat))
    out["friction"] = none._replace(momentum=dycore.sources.with_local_wind(lowest(-exchange), air, config))
    if imposed_wind:
        out["imposed wind"] = _imposed_wind(air, config, params)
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
        out["evaporation"] = _evaporation(evaporation, T_s, air, T, config, planet)
        energy = fallen.energy - heat - out["evaporation"].energy[-1]
    return out, Ground(energy, fallen.mass - evaporation, fallen.mass, evaporation, zero)
