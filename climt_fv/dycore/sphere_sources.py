"""What processes bring to the hydrostatic sphere: makers of the ``sources`` of :mod:`climt_fv.dycore.sphere`.

The functions mean the same as those of this name for the box (:mod:`climt_fv.dycore.sources`): a process states the
mass, water, momentum and energy that it brings, positive into the air, and the dycore finds the warming. What differs
is the momentum, a pair here:

- angular momentum per area on the west faces, kg/s2. Air of angular momentum a = R (u + omega R) per mass (R: the
  distance from the axis) brings a times its mass;
- momentum per area on the row edges between the poles, N/m2. Mass that arrives there with the wind v brings
  v (mass x area of the two rows, halved) / (area of the two rows, halved), and not v times the mean of the mass, since
  the rows differ in area.

Rates are kg/m2/s per layer, a scalar or of the layers' shape. Heights and temperatures are those of the balanced state.
"""

from typing import Any, NamedTuple

import numpy as np

from .. import angular_momentum as am
from .. import tracers
from .._xp import namespace
from .config import layer_mean
from .sources import (Fallen, Sources, _check_at_ground, _check_is_sources, _condensate, _converted, _from_above, _need,
                      _per_layer, _placed, _shapes, _sum, _through_bottoms, rain_column)
from .sphere import air, kinetic, rows_of
from .thermo import enthalpies, mixture


class Brought(NamedTuple):
    """What sources bring to the whole globe per second."""

    mass: Any               # kg/s
    water: tuple            # of each water, kg/s
    angular_momentum: Any   # N m
    energy: Any             # W
    tracers: Any            # of each tracer, amount/s; () if none arrives


def zero(state):
    """Sources that bring nothing, shaped for ``state``."""
    nothing = 0 * state.mass
    return Sources(nothing, tuple(nothing for _ in state.water), (nothing, 0 * state.v), nothing, nothing)


def add(first, *others):
    """The sum of the sources, which must be for the same waters, tracers and layers."""
    sources = (first, *others)
    layers = "of the state"         # for the message, if all are scalars
    for name, shape in (each for one in sources for each in _shapes(one)):
        if len(shape) == 3:
            levels, rows, columns = shape
            layers = (levels, rows + 1, columns) if name == "momentum[1]" else shape
            if name != "momentum[1]":
                break
    faces = None if isinstance(layers, str) else (layers, (layers[0], layers[1] - 1, layers[2]))
    return _sum(sources, layers, faces)


def _spin(state):
    """Angular momentum per mass on the west faces, m2/s."""
    return state.angular_momentum / am.u_mass(state.mass)


def _with_wind(mass, state, rows):
    """The momentum of ``mass`` (kg/m2/s, per layer) that has the wind of its layer."""
    along_v = am.v_mass(mass * rows.area) / am.v_mass(rows.area + 0 * mass) * state.v
    return am.u_mass(mass) * _spin(state), along_v


def _rain(out, state, config, planet, column):
    """(mass, momentum, energy, Fallen): what rain of flux ``out`` through the bottom of each layer brings to it. It
    has the condensate's enthalpy, the kinetic energy and the winds of the layer that it leaves, and the potential
    energy of the interface that it crosses."""
    at = air(state, planet, column)
    carried = enthalpies(at.T, planet)[2] + kinetic(state, config, planet)
    mass, energy, to_ground = rain_column(out, carried, at.z, planet.g0)
    moved = _with_wind(out, state, rows_of(config, planet))
    momentum = tuple(_from_above(each) - each for each in moved)
    return mass, momentum, energy, Fallen(out[-1], to_ground, tuple(each[-1] for each in moved))


def conversion(rate, state, out_of, into):
    """The water ``out_of`` becomes the water ``into`` at ``rate``, both given by their place in the state's water.
    Nothing arrives from outside."""
    return zero(state)._replace(water=_converted(rate, state, out_of, into))


def condensation(rate, state, into=None):
    """Vapour becomes condensate, which stays, at ``rate``; negative evaporates. ``into`` is the place of the
    condensate in the state's water; None is for a state with only one."""
    _need(state, 2, "condensation", ", or use leaving or raining_out, which keep no condensate")
    return conversion(rate, state, 0, _condensate(state, into, "into"))


def falling(flux, state, config, planet, column, which=None):
    """(sources, ``Fallen``) of condensate falling with ``flux`` (kg/m2/s, positive down) through the nz + 1
    interfaces; the flux at the lid, ``flux[0]``, is 0 and is not read. ``which`` is the place of the condensate in the
    state's water; None is for a state with only one.

    ``Fallen`` is what reaches the ground per area, its momentum a pair as above: with it mass, angular momentum and
    energy are conserved."""
    _need(state, 2, "falling", ", or use raining_out, which keeps no condensate")
    which = _condensate(state, which, "which")
    mass, momentum, energy, fallen = _rain(_through_bottoms(flux, state), state, config, planet, column)
    water = _placed(state, {which: mass})
    return zero(state)._replace(mass=mass, water=water, momentum=momentum, energy=energy), fallen


def raining_out(rate, state, config, planet, column):
    """(sources, ``Fallen``) of vapour condensing at ``rate`` and falling to the ground within the step.

    A negative ``rate`` evaporates rain from above, so the sum of ``rate`` from the top down to any layer should not be
    negative; this is not checked. With ``Fallen``, mass, angular momentum and energy are conserved."""
    _need(state, 1, "raining_out")
    out = namespace(state.mass, rate).cumsum(_per_layer(rate, state), axis=0)
    mass, momentum, energy, fallen = _rain(out, state, config, planet, column)
    return zero(state)._replace(mass=mass, water=_placed(state, {0: mass}), momentum=momentum, energy=energy), fallen


def leaving(rate, state, config, planet, column):
    """Vapour condenses at ``rate`` and is gone at once, with the condensate's enthalpy and the height, wind and
    kinetic energy of its layer. Nothing is handed to the ground, and the drag of falling rain warms nothing, so this is
    not for rain."""
    _need(state, 1, "leaving")
    rate, at = _per_layer(rate, state), air(state, planet, column)
    carried = enthalpies(at.T, planet)[2] + kinetic(state, config, planet) + planet.g0 * layer_mean(at.z)
    return zero(state)._replace(mass=-rate, water=_placed(state, {0: -rate}), energy=-rate * carried,
                                momentum=_with_wind(-rate, state, rows_of(config, planet)))


def from_ground(rate, t_ground, state, config, planet, column):
    """Vapour from the ground into the lowest layer, at the ground's temperature ``t_ground`` (K) and height.

    ``rate`` (kg/m2/s) and ``t_ground`` are scalars or (rows, columns). The vapour is at rest on the ground, so it turns
    with the planet: it brings the angular momentum omega R2 per mass, and slows the wind.

    ``rate`` must not be negative, which is not checked. Vapour that settles as dew or frost has the wind and the
    temperature of the air, not those of the ground: for it use :func:`leaving` in the lowest layer. A negative rate
    here would leave its momentum behind, and speed the wind up."""
    _need(state, 1, "from_ground")
    _check_at_ground(state, rate=rate, t_ground=t_ground)
    xp, rows = namespace(state.mass, rate, t_ground), rows_of(config, planet)
    rate = rate + 0 * state.mass[-1]

    def lowest(flux):
        return xp.concatenate([0 * state.mass[:-1], flux[None]])

    mass = lowest(rate)
    energy = lowest(rate * (enthalpies(t_ground, planet)[1] + planet.g0 * air(state, planet, column).z[-1]))
    return zero(state)._replace(mass=mass, water=_placed(state, {0: mass}), energy=energy,
                                momentum=(am.u_mass(mass) * planet.omega * rows.R**2, 0 * state.v))


def from_tendencies(dT_dt, dq_dt, state, config, planet, column):
    """Sources of physics that gives rates of temperature (K/s, at fixed pressure) and of each water's share of the
    mass (1/s), counted on layers of fixed mass, as climt's does: ``dq_dt`` has one entry per water of the state.

    The air gains mass x dq/dt of each water, so it loses exactly the rain that such physics reports, and as much total
    mass. The layers warm at ``dT_dt`` whatever their vapour is; the energy brought is mass x cp x dT/dt and, per kg of
    each water, its enthalpy with the height and the kinetic energy of its layer. The mass has the wind it finds, so no
    wind changes. Nothing is handed to the ground.

    The layer loses mass too, so its share q of vapour changes by (1 - q) of the dq asked for. An adjustment to
    saturation leaves the share q of its excess after each step: at q = 0.9 it takes about 22 steps to fall to a tenth.
    For air rich in vapour, solve for the mass that condenses and use :func:`raining_out`."""
    if len(dq_dt) != len(state.water):
        raise ValueError(f"dq_dt has {len(dq_dt)} entries, but the state has {len(state.water)} waters: give one per "
                         "water, 0. for one that does not change")
    at = air(state, planet, column)
    dT_dt = _per_layer(dT_dt, state, "dT_dt")
    water = tuple(state.mass * _per_layer(rate, state, f"dq_dt[{n}]") for n, rate in enumerate(dq_dt))
    _, cp = mixture(state.mass, state.water, planet)
    everywhere = planet.g0 * layer_mean(at.z) + kinetic(state, config, planet)
    h = enthalpies(at.T, planet)[1:]
    energy = state.mass * cp * dT_dt
    for n, arrives in enumerate(water):         # the first is vapour, all others are condensates
        energy = energy + (h[min(n, 1)] + everywhere) * arrives
    mass = sum(water, 0 * state.mass)
    return zero(state)._replace(mass=mass, water=water, energy=energy,
                                momentum=_with_wind(mass, state, rows_of(config, planet)))


def brought(sources, config, planet):
    """The :class:`Brought` of ``sources``: their sums over the globe. A budget compares it with the change of the
    state's own sums."""
    _check_is_sources(sources)
    area = rows_of(config, planet).area + np.zeros(config.shape)

    def total(field):
        return (field * area).sum()

    given = sources.tracers
    of_tracers = () if tracers.none(given) else namespace(*given).stack([total(one) for one in given])
    return Brought(total(sources.mass), tuple(total(water) for water in sources.water), total(sources.momentum[0]),
                   total(sources.energy), of_tracers)
