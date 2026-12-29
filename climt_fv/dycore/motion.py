"""Adiabatic motion: how the winds move mass, entropy, water, momentum and heights, and what drives them.

The forces are differences of the energy's derivatives (:class:`climt_fv.dycore.energy.Slopes`), so the budgets hold
in space to round-off, for any face values:

- *mass and water* move in flux form;
- *momentum* moves in flux form, and the horizontal pressure force is a difference of face values: over flat ground
  the box's momentum along each direction stays, over hills it changes by the pressure on the ground;
- *energy*: the flux form of the pressure force, face values other than the mean and the balanced exchange of heights
  do work that no other term pays for. That work goes back to the layers beside it as heat.

What does not hold: energy is exact in space only, not over a finite time step. The heat and the mixing by the face
values change the entropy. Water can become slightly negative without a limiter or with "colella_sekora"; with
"monotone" it can pass its largest value in the layers next to the lid and the ground. Equation set, section 6;
docs/vertical_slice.md, sections 2 and 3.

Fluxes are positive ahead and downward. "Interfaces" are the nz + 1 of the column, or without the ground nz.
"""

from typing import NamedTuple

from .. import tracers
from .._xp import namespace
from .config import (ahead, behind, face_mean, face_value, layer_mean, level_value, to_layers, tracer_levels,
                     with_ends, with_ground)
from .energy import kinetic
from .state import DycoreState, interface_mass
from .thermo import _more_than_dry, mixture, pressure_temperature

_LEAST_OUTFLOW = 1e-150     # amount/m2/s; see no_more_than


class _Fluxes(NamedTuple):
    """Mass fluxes."""

    face_mass: tuple    # mass on the faces of each direction, kg/m2
    across: tuple       # face mass x wind, kg/m/s
    down: object        # through the nz + 1 interfaces, 0 at the lid and the ground, kg/m2/s


class _Carried(NamedTuple):
    """The transport of entropy or of a water, per unit area."""

    faces: tuple        # amount per unit mass on the faces of each direction
    levels: object      # and on the interior interfaces
    exchange: object    # rate of change from the flux through the interfaces alone
    rate: object        # whole rate of change


class Parts(NamedTuple):
    """What ``motion_and_parts`` computes on the way to the rates."""

    fluxes: tuple       # the mass fluxes: face_mass (kg/m2), across (kg/m/s) and down (kg/m2/s)
    carried: list       # for entropy and each water: faces, levels, exchange and rate of its transport
    p: object           # pressure of the layers, Pa
    T: object           # temperature of the layers, K
    lift: object        # derivative of the energy with an interface's height per unit mass, m/s2; None if hydrostatic
    unpaid_along: tuple  # per direction, the force whose work the transport does less the pressure force, J/kg
    unpaid_down: object  # the difference of energy per unit mass that the flux between layers climbs, J/kg


# ------------------------------------------------------------------ between faces, interfaces and layers


def divergence(across, lattice):
    """Divergence of the fluxes ``across`` the faces of all directions of ``lattice``."""
    return lattice.per_area * sum(ahead(f, shift) - f for f, shift in zip(across, lattice.shifts))


def no_more_than(room, across, down, lattice):
    """(across, down): the flows of a tracer, cut so that no cell loses more than ``room`` (amount/m2/s).

    ``across`` holds the flows across the faces of each direction (amount/m/s) and ``down`` those through the nz + 1
    interfaces (amount/m2/s), 0 at the lid and the ground. All flows out of a cell shrink by one factor (Skamarock
    2006), so what leaves one cell still enters another. Where ``room`` is negative nothing leaves.
    """
    xp = namespace(room, down, *across)
    out = xp.maximum(down[1:], 0) - xp.minimum(down[:-1], 0)
    for flow, shift in zip(across, lattice.shifts):
        out = out + lattice.per_area * (xp.maximum(ahead(flow, shift), 0) - xp.minimum(flow, 0))
    # a hair less than all of it, so that rounding does not leave less than nothing
    room = (1 - 1e-14) * xp.maximum(room, 0)
    short = out > room
    # The gradient divides by out squared, which must not underflow: from so little nothing leaves at all.
    some = short & (out > _LEAST_OUTFLOW)
    share = xp.where(some, room / xp.where(some, out, 1.), xp.where(short, 0., 1.))
    across = tuple(flow * xp.where(flow > 0, behind(share, shift), share)
                   for flow, shift in zip(across, lattice.shifts))
    between = down[1:-1]
    return across, with_ends(between * xp.where(between > 0, share[:-1], share[1:]))


# ------------------------------------------------------------------ mass, entropy and water


def _down(lost, column):
    """The downward flux (kg/m2/s) through the nz + 1 interfaces that leaves each layer its share of the change of the
    column's mass, when the layers lose ``lost`` (kg/m2/s) by other ways."""
    xp = namespace(lost, column.shares)
    uneven = lost - column.shares * xp.sum(lost, axis=0)
    return with_ends(-xp.cumsum(uneven, axis=0)[:-1])


def _mass_fluxes(state, mass_source, lattice, column):
    """(fluxes, rate of mass): continuity, with the downward flux that leaves each layer its share of the change."""
    face_mass = tuple(face_mean(state.mass, shift) for shift in lattice.shifts)
    across = tuple(m * u for m, u in zip(face_mass, state.wind))
    lost = divergence(across, lattice) - mass_source
    down = _down(lost, column)
    return _Fluxes(face_mass, across, down), -lost - (down[1:] - down[:-1])


def by_height(levels, c, depth, limiter):
    """The values ``levels`` of c between layers, which take the layers as evenly spaced, moved to where the interfaces
    are between layers of any ``depth``.

    Between the middles of two layers c is linear in height, so the value of the layer below counts by the depth of
    the one above. The plain mean lets a gravity wave grow in air at rest below a deep top layer
    (docs/vertical_slice.md, section 3). With a ``limiter`` the value goes no further than the two layers and
    ``levels`` do.
    """
    xp = namespace(levels, c, depth)
    of_the_lower = depth[:-1] / (depth[:-1] + depth[1:])
    moved = levels + (of_the_lower - .5) * (c[1:] - c[:-1])
    if limiter is None:
        return moved
    least = xp.minimum(levels, xp.minimum(c[1:], c[:-1]))
    most = xp.maximum(levels, xp.maximum(c[1:], c[:-1]))
    return xp.minimum(xp.maximum(moved, least), most)


def by_mass(heat, mass):
    """The ``heat`` of the interfaces between layers, W/m2, given to the two layers beside each by their ``mass``."""
    per_mass = with_ends(heat / (mass[1:] + mass[:-1]))
    return (per_mass[1:] + per_mass[:-1]) * mass


def _transport(total, mass, fluxes, config, transport, depth=None, *, positive_ends=False):
    """The :class:`_Carried` of ``total`` (entropy or a water), carried as ``transport`` says; its face values are the
    ones the force must use.

    With the ``depth`` of the layers (m) the values between them are those at the interfaces' height; without, the
    layers count as evenly spaced. ``positive_ends`` is that of ``level_value``.
    """
    c, scheme, limiter = total / mass, transport.scheme, transport.limiter
    lattice = config.geometry
    faces = tuple(face_value(c, f, shift, scheme, limiter) for f, shift in zip(fluxes.across, lattice.shifts))
    levels = level_value(c, fluxes.down[1:-1], scheme, limiter, positive_ends=positive_ends)
    if depth is not None:
        levels = by_height(levels, c, depth, limiter)
    down = fluxes.down * with_ends(levels)
    exchange = -(down[1:] - down[:-1])
    across = tuple(f * v for f, v in zip(fluxes.across, faces))
    return _Carried(faces, levels, exchange, exchange - divergence(across, lattice))


def tracer_rates(amounts, mass, across, mass_source, brought, config, column, room=None):
    """Rates of change of the tracers ``amounts`` (n, nz, ny, nx), per area, in layers of ``mass`` (kg/m2).

    They move with ``across``, the mass fluxes across the faces (kg/m/s) that move the air, and with the flux between
    the layers that these and ``mass_source`` (kg/m2/s) leave, each with the mixing ratio on its face. So a tracer in
    proportion to the mass stays so. ``brought`` is what their sources bring, per area and second, (n, nz, ny, nx). With
    ``room`` of the same shape no cell loses more than that by the flows (:func:`no_more_than`) of a tracer whose
    ``Transport`` in ``config.tracers`` has ``positive=True``.
    """
    lattice = config.geometry
    down = _down(divergence(across, lattice) - mass_source, column)

    def rates(how, amounts, brought, *room):
        def rate(amount, source, *room):
            c = amount / mass
            flowing = tuple(f * face_value(c, f, shift, how.scheme, how.limiter)
                            for f, shift in zip(across, lattice.shifts))
            sinking = down * with_ends(tracer_levels(c, down[1:-1], how.scheme, how.limiter))
            if room:
                flowing, sinking = no_more_than(*room, flowing, sinking, lattice)
            return -(sinking[1:] - sinking[:-1]) - divergence(flowing, lattice) + source

        return tracers.each(rate, amounts, brought, *(room if how.positive else ()))

    return tracers.by_choice(rates, config.tracers, amounts, brought, *(() if room is None else (room,)))


# ------------------------------------------------------------------ advection of the winds


def _advect_across(c, across, scheme, lattice):
    """(force, lost): advection of c by the mass fluxes ``across`` the faces of its cells.

    The force is -1/2 sum(flux x difference), whose work is the change of the kinetic energy that the mass brings
    along, and the convergence of flux x (face value - mean). ``lost`` is the kinetic energy the latter removes.
    """
    force = lost = 0.
    for flux, shift in zip(across, lattice.shifts):
        step = c - behind(c, shift)
        extra = flux * (face_value(c, flux, shift, scheme) - face_mean(c, shift))
        cost = extra * step
        force = force - lattice.per_area * (ahead(extra, shift) - extra)
        lost = lost - .5 * lattice.per_area * (cost + ahead(cost, shift))
    return force + _advect_centred(c, across, lattice), lost


def _advect_centred(c, across, lattice):
    """-1/2 sum(flux x difference) over the faces of a cell."""
    force = 0.
    for flux, shift in zip(across, lattice.shifts):
        moved = flux * (c - behind(c, shift))
        force = force - .5 * lattice.per_area * (moved + ahead(moved, shift))
    return force


def _advect_down(c, flux, scheme):
    """As ``_advect_across`` for the n values c of a column and the ``flux`` between them; ``lost`` lies there too."""
    step = c[1:] - c[:-1]
    extra = flux * (level_value(c, flux, scheme) - .5 * (c[1:] + c[:-1]))
    centred, beyond = with_ends(flux * step), with_ends(extra)
    return -layer_mean(centred) - (beyond[1:] - beyond[:-1]), -extra * step


def _momentum_advection(state, fluxes, config):
    """(forces, heat): advection of each wind component, which moves like a tracer of the cells around its faces.

    Forces in N/m2 per direction. The heat, W/m2, is the kinetic energy that the scheme removes, half to each cell
    beside the face.
    """
    lattice, scheme = config.geometry, config.momentum.scheme
    forces, heat = [], 0.
    for u, shift in zip(state.wind, lattice.shifts):
        along, lost = _advect_across(u, [face_mean(f, shift) for f in fluxes.across], scheme, lattice)
        vertical, lost_between = _advect_down(u, face_mean(fluxes.down, shift)[1:-1], scheme)
        lost = lost + layer_mean(with_ends(lost_between))
        forces.append(along + vertical)
        heat = heat + .5 * lattice.weight * (lost + ahead(lost, shift))
    return forces, heat


def _w_advection(state, fluxes, config):
    """(force, heat): advection of w, N/m2 on the interfaces without the ground, and what its scheme removes, W/m2."""
    lattice, scheme = config.geometry, config.momentum.scheme
    along, lost = _advect_across(state.w, [interface_mass(f) for f in fluxes.across], scheme, lattice)
    vertical, lost_in_layers = _advect_down(with_ground(state.w), layer_mean(fluxes.down), scheme)
    return along + vertical[:-1], lost_in_layers + to_layers(lost)


# ------------------------------------------------------------------ forces, J/kg between neighbours


def _workless_force(state, slopes, carried, config):
    """(along, between): the differences of energy per unit mass that the fluxes climb, ahead and downward.

    With them the transport of mass, entropy and water does no net work: the difference of the mass's slope, and of
    each other slope times the face value that its transport used. The kinetic energy is left out, as the centred
    advection of momentum accounts for it.
    """
    shifts = config.geometry.shifts
    static = slopes.mass - kinetic(state, config)
    along = [static - behind(static, shift) for shift in shifts]
    between = static[1:] - static[:-1]
    for moved, slope in zip(carried, (slopes.entropy, *slopes.water), strict=True):
        along = [f + c * (slope - behind(slope, shift)) for f, c, shift in zip(along, moved.faces, shifts)]
        between = between + moved.levels * (slope[1:] - slope[:-1])
    return along, between


def _force_of_moving_heights(z, lift, lattice):
    """What the advection of z adds to (along, between): ``lift``, the derivative of the energy with the interfaces'
    heights per unit mass (m/s2; the force on them is minus this), times the rise of the interfaces ahead, and times
    the depth of the layers downward."""
    along = [-layer_mean(with_ground(face_mean(lift, shift) * (z[:-1] - behind(z[:-1], shift))))
             for shift in lattice.shifts]
    return along, layer_mean(layer_mean(with_ground(lift)) * (z[:-1] - z[1:]))


def _interface_pressure(p, mass, p_top, p_ground):
    """The pressure (Pa) on the nz + 1 interfaces from that in the middle of the layers, ``p_top`` and ``p_ground``.

    Between two layers it is linear in mass, so that in balance it is ``p_top`` plus the weight above, for layers of
    any thickness. Their plain mean is not: where the thickness jumps it makes air at rest move
    (docs/vertical_slice.md, section 3).
    """
    xp = namespace(p, mass, p_top, p_ground)
    between = (mass[1:] * p[:-1] + mass[:-1] * p[1:]) / (mass[1:] + mass[:-1])
    return xp.concatenate([xp.zeros_like(p[:1]) + p_top, between, p_ground[None]])


def _pressure_force(p, mass, z, slopes, face_mass, lattice, column):
    """The pressure force along each direction in flux form, times the distance over the face mass.

    The pressure on the interfaces is that of ``_interface_pressure``, with at the ground the slope of the energy in z
    there: the lowest layer's pressure and the weight of its lower half.
    """
    on_interfaces = _interface_pressure(p, mass, column.p_top, slopes.z[-1])
    column_force = p * (z[:-1] - z[1:])
    out = []
    for on_face, shift in zip(face_mass, lattice.shifts):
        on_slope = face_mean(on_interfaces, shift) * (z - behind(z, shift))
        out.append((column_force - behind(column_force, shift) + on_slope[1:] - on_slope[:-1]) / on_face)
    return out


# ------------------------------------------------------------------ heights


def _exchange_of_heights(state, fluxes, carried, p, T, lift, planet):
    """(balanced, with_the_mass): rates (m/s) at which the exchange of mass between layers moves the interfaces
    without the ground.

    *Balanced*: each layer's depth M R T/p changes with the mass, entropy and water that the exchange brings and with
    the pressure, added up from the ground. Relabelling moves no air, so the pressure in the middle of a layer changes
    by -flux x dp/dm, and dp/dm = g0 - ``lift``: the derivative of the energy with an interface's height per unit
    mass, m/s2, is the part of the weight that the pressure gradient does not carry, a net force downward. At rest
    ``lift`` is 0, the pressure changes as the weight above, and a column in balance stays in balance. *With the
    mass*: the interface moves by flux/density, as advection by the flux has it. The two agree in the limit of thin
    layers, but with the second air at rest has growing sound waves (docs/vertical_slice.md, section 3).
    """
    xp = namespace(state.mass, state.entropy, *state.water, state.z, fluxes.down, p, T, lift, *planet)
    mass, down, depth = state.mass, fluxes.down, state.z[:-1] - state.z[1:]
    R, cp = mixture(mass, state.water, planet)
    mass_rate = -(down[1:] - down[:-1])
    # no lift at the ground, where w stays 0; the flux vanishes there too
    p_rate = -(planet.g0 - layer_mean(with_ground(lift))) * layer_mean(down)
    sigma_rate, *q_rates = [(moved.exchange - total / mass * mass_rate) / mass
                            for total, moved in zip((state.entropy, *state.water), carried, strict=True)]
    R_more, cp_more = _more_than_dry(state.water, planet)
    R_rate = sum(more * rate for more, rate in zip(R_more, q_rates, strict=True))
    cp_rate = sum(more * rate for more, rate in zip(cp_more, q_rates, strict=True))
    log_T_rate = (sigma_rate + R_rate * xp.log(p / planet.p_ref) - cp_rate * xp.log(T / planet.t_ref)) / cp
    depth_rate = depth * (mass_rate / mass + R_rate / R + log_T_rate - (cp - R) / cp * p_rate / p)
    balanced = xp.cumsum(depth_rate[::-1], axis=0)[::-1]
    with_the_mass = interface_mass(layer_mean(down) * depth) / interface_mass(mass)
    return balanced, with_the_mass


# ------------------------------------------------------------------ the whole


def motion(state, slopes, mass_source, config, planet, column, *, return_heat=True):
    """(rates, heat): the rates of change of the state by adiabatic motion, a ``DycoreState`` per second.

    ``slopes`` are those of the energy at this state (``energy.slopes``). ``mass_source`` (kg/m2/s) is mass that
    arrives in the layers: it enters continuity and the rate of mass; the entropy, water and momentum that come with
    it are the caller's. In a hydrostatic run z is taken as given, balanced by the caller, and the rates of z and w
    are 0. The rates of wind and w are accelerations.
    Tracers are left out, and the rates have none: :func:`tracer_rates` moves them.

    ``heat`` (W/m2 per layer) is the work that the discrete transport and forces fail to account for; it is in the
    rate of entropy already, as heat/T. Mass, water and momentum are exact in space, and so is energy with the heat.
    ``return_heat=False`` leaves it out of the entropy: then energy is not conserved. It is for negative controls only.
    """
    rates, heat, _ = motion_and_parts(state, slopes, mass_source, config, planet, column, return_heat=return_heat)
    return rates, heat


def motion_and_parts(state, slopes, mass_source, config, planet, column, *, return_heat=True):
    """(rates, heat, parts): ``motion``, and the :class:`Parts` it computes on the way."""
    xp = namespace(state.mass, state.entropy, *state.water, *state.wind, state.z, state.w, mass_source,
                   column.p_top, column.shares, *planet)
    lattice = config.geometry
    fluxes, mass_rate = _mass_fluxes(state, mass_source, lattice, column)
    depth = state.z[:-1] - state.z[1:]
    carried = [_transport(state.entropy, state.mass, fluxes, config, config.entropy, depth)]
    carried += [_transport(water, state.mass, fluxes, config, config.water,
                           positive_ends=config.water.limiter is not None)
                for water in state.water]
    p, T = pressure_temperature(state.mass, state.entropy, state.water, depth, planet)

    along, between = _workless_force(state, slopes, carried, config)
    forces, heat = _momentum_advection(state, fluxes, config)
    z_rate, w_rate = xp.zeros_like(state.z), xp.zeros_like(state.w)
    lift = None

    if not config.hydrostatic:
        mass = interface_mass(state.mass)
        lift = slopes.z[:-1] / mass
        advection, removed = _w_advection(state, fluxes, config)
        w_rate = advection / mass - lift

        across = [interface_mass(f) for f in fluxes.across]
        balanced, with_the_mass = _exchange_of_heights(state, fluxes, carried, p, T, lift, planet)
        z_rate = with_ground(state.w + _advect_centred(state.z[:-1], across, lattice) / mass + balanced)
        heat = heat + removed - to_layers(slopes.z[:-1] * (balanced - with_the_mass))

        more_along, more_between = _force_of_moving_heights(state.z, lift, lattice)
        along = [f + more for f, more in zip(along, more_along)]
        between = between + more_between

    pressure_force = _pressure_force(p, state.mass, state.z, slopes, fluxes.face_mass, lattice, column)
    unpaid_along = tuple(wanted - force for wanted, force in zip(along, pressure_force))
    for flux, short, shift in zip(fluxes.across, unpaid_along, lattice.shifts):
        unpaid = lattice.per_area * flux * short
        heat = heat - .5 * (unpaid + ahead(unpaid, shift))
    heat = heat - by_mass(fluxes.down[1:-1] * between, state.mass)

    wind_rate = tuple(advection / mass - force / lattice.distance
                      for advection, mass, force in zip(forces, fluxes.face_mass, pressure_force))
    entropy_rate = carried[0].rate + (heat / slopes.entropy if return_heat else 0.)
    rates = DycoreState(wind_rate, mass_rate, entropy_rate, tuple(c.rate for c in carried[1:]), z_rate, w_rate)
    return rates, heat, Parts(fluxes, carried, p, T, lift, unpaid_along, between)
