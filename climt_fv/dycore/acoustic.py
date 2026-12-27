"""The acoustic sub-steps of the non-hydrostatic model (docs/acoustic_substeps.md).

A stage of the Runge-Kutta step starts from the state y at the start of the step and takes sub-steps of

    dy/dt = F(y*) + L (y - y*),

F the whole tendency at the stage's state y*, and L the terms of F that carry sound, linearised about y*. L acts on
the departures y - y*:

- *wind*: the pressure force of the departures of pressure, heights and mass, in flux form;
- *mass, entropy and water*: the mass fluxes of the wind's departure, with the face values that F used, and the
  exchange between layers that they need;
- *entropy*: the heat that these fluxes and this exchange return. It is linear in the wind at rest too: held over a
  stage with the slow terms, it makes sound grow. One part is still held over the stage, the work of the lift when the
  exchange moves the heights; it is 0 in a balanced column;
- *heights*: the departure of w, and what the fluxes do to the heights;
- *w*: the departure of the lift.

A sub-step takes the wind half its way with the old pressure, then everything that the fluxes move with this wind, then
w and the heights together, implicitly in the vertical, so that thin layers do not limit it, and then the wind the other
half with the new pressure. Without off-centring and damping this is symmetric in time. With the whole push at the
start instead, a sub-step would keep not the energy but the energy plus half a sub-step times the work of the pressure
on the winds, and whatever makes this work jump, such as condensation, would leave energy behind. What L leaves out is
in F(y*), one value per stage.

Mass and water are exact, and over flat ground the pressure of the departures pushes no net momentum. Momentum is not
exact over a step all the same: the advection of the wind and of w is held over the stage, so the mass that the wind's
departure moves does not take its momentum along. In a uniform wind this changes nothing. Energy is not exact over a
step either, and the implicit part removes some if ``config.off_centring`` is more than 0.

``config.sound_damping`` damps the convergence of the air, and with it sound: the second push takes the new pressure and
twice that share of what the sub-step added to it. In wind with shear the terms held over a stage feed the waves of
sound that turn half a circle per step, and nothing else stops these (docs/acoustic_substeps.md, section 3).
"""

from typing import NamedTuple

from .._xp import tree_map
from ..tridiagonal import solve
from . import motion
from .config import ahead, behind, face_mean, with_ends, with_ground
from .state import DycoreState, interface_mass
from .thermo import PressureSlopes, pressure_slopes


class Frozen(NamedTuple):
    """What the sub-steps of a stage need from the stage's state."""

    state: DycoreState
    parts: motion.Parts         # of the motion at this state
    heat: object                # that of ``motion.motion``, W/m2 per layer
    pressure: PressureSlopes    # derivatives of the layers' pressure
    ground: object              # pressure at the ground, Pa


class Moved(NamedTuple):
    """What a sub-step moved: the stage's part and that of the departures together."""

    across: tuple   # mass fluxes across the faces of each direction, kg/m/s
    heat: object    # returned to the layers, W/m2


def frozen(state, parts, heat, slopes, planet):
    """The :class:`Frozen` of a stage from its ``energy.slopes`` and what ``motion.motion_and_parts`` returned."""
    depth = state.z[:-1] - state.z[1:]
    pressure = pressure_slopes(state.mass, state.entropy, state.water, depth, parts.p, planet)
    return Frozen(state, parts, heat, pressure, slopes.z[-1])


def _pressure_departure(frozen, departure):
    """Linear departure of the layers' pressure (Pa) for the ``departure`` of the state."""
    slope = frozen.pressure
    return (slope.mass * departure.mass + slope.entropy * departure.entropy
            + sum(s * water for s, water in zip(slope.water, departure.water, strict=True))
            + slope.depth * (departure.z[:-1] - departure.z[1:]))


def wind_departure(frozen, departure, p, config, planet, column):
    """Accelerations (m/s2 per direction) by the pressure of the departures from the stage's state.

    They are the change of ``motion``'s pressure force with ``p``, the departure of the layers' pressure, and with the
    heights and masses of ``departure``, over the stage's face mass.
    """
    lattice, s, stage_p = config.geometry, frozen.state, frozen.parts.p
    m, dm, dz = s.mass, departure.mass, departure.z
    on = motion._interface_pressure(stage_p, m, column.p_top, frozen.ground)
    # the pressure between two layers is a mean weighted by their masses, so it changes with these too
    by_weights = ((stage_p[1:] - on[1:-1]) * dm[:-1] + (stage_p[:-1] - on[1:-1]) * dm[1:]) / (m[1:] + m[:-1])
    on_departure = (motion._interface_pressure(p, m, 0., p[-1] + .5 * planet.g0 * dm[-1]) + with_ends(by_weights))
    column_force = p * (s.z[:-1] - s.z[1:]) + stage_p * (dz[:-1] - dz[1:])
    out = []
    for face_mass, shift in zip(frozen.parts.fluxes.face_mass, lattice.shifts):
        on_slope = (face_mean(on_departure, shift) * (s.z - behind(s.z, shift))
                    + face_mean(on, shift) * (dz - behind(dz, shift)))
        force = column_force - behind(column_force, shift) + on_slope[1:] - on_slope[:-1]
        out.append(-force / face_mass / lattice.distance)
    return tuple(out)


def _returned_heat(frozen, fluxes, lattice):
    """The heat (W/m2 per layer) for the work that the departures' ``fluxes`` do and no force pays for.

    The work of the lift in the exchange of heights is not in it: that stays with the stage's heat, and is 0 in a
    balanced column.
    """
    parts = frozen.parts
    heat = -motion.by_mass(fluxes.down[1:-1] * parts.unpaid_down, frozen.state.mass)
    for flux, short, shift in zip(fluxes.across, parts.unpaid_along, lattice.shifts):
        unpaid = lattice.per_area * flux * short
        heat = heat - .5 * (unpaid + ahead(unpaid, shift))
    return heat


def _moved_by(frozen, wind, config, planet, column):
    """((mass, entropy, water, z), across, heat): what the departure ``wind`` of the wind moves.

    First the rates of change; that of z is on the interfaces without the ground, and w comes on top of it. Then the
    mass fluxes across the faces and the heat that is in the rate of entropy.
    """
    lattice, s, parts = config.geometry, frozen.state, frozen.parts
    fluxes, mass = motion._mass_fluxes(s._replace(wind=wind), 0 * s.mass, lattice, column)
    carried, rates = [], []
    for c in parts.carried:
        down = fluxes.down * with_ends(c.levels)
        exchange = -(down[1:] - down[:-1])
        carried.append(c._replace(exchange=exchange))
        rates.append(exchange - motion.divergence([f * v for f, v in zip(fluxes.across, c.faces)], lattice))
    balanced, _ = motion._exchange_of_heights(s, fluxes, carried, parts.p, parts.T, parts.lift, planet)
    across = [interface_mass(f) for f in fluxes.across]
    z = motion._advect_centred(s.z[:-1], across, lattice) / interface_mass(s.mass) + balanced
    heat = _returned_heat(frozen, fluxes, lattice)
    entropy, *water = rates
    return (mass, entropy + heat / parts.T, tuple(water), z), fluxes.across, heat


def _lift_departure(frozen, p, mass, planet):
    """The departure of the lift (m/s2) for those of the layers' pressure ``p`` and ``mass``; the lid's pressure
    stays."""
    p = with_ends(p)
    weight = (planet.g0 - frozen.parts.lift) * interface_mass(mass)
    return (p[:-2] - p[1:-1] + weight) / interface_mass(frozen.state.mass)


def sub_step(y, slow, frozen, dtau, config, planet, column):
    """(state, :class:`Moved`) after ``dtau`` seconds from the state ``y``.

    ``slow`` is the whole rate of change at the stage's state, sources included, and ``frozen`` that state's
    :class:`Frozen`. In the vertical solve the new values count by the share (1 + ``config.off_centring``)/2 and the
    old ones by the rest.
    """
    s = frozen.state

    def half_pushed(state, before=None):
        """The winds of ``state`` after half a sub-step, its departure from the stage's state and that of p. With
        ``before``, the departure of p before the sub-step, the push is damped."""
        departure = tree_map(lambda a, b: a - b, state, s)
        p = _pressure_departure(frozen, departure)
        pushing = p if before is None else p + 2 * config.sound_damping * (p - before)
        pushes = wind_departure(frozen, departure, pushing, config, planet, column)
        wind = tuple(u + .5 * dtau * (rate + push) for u, rate, push in zip(state.wind, slow.wind, pushes))
        return wind, departure, p

    wind, old, p = half_pushed(y)
    departure = tuple(u - v for u, v in zip(wind, s.wind))
    (mass_rate, entropy_rate, water_rate, z_rate), across, heat = _moved_by(frozen, departure, config, planet, column)
    mass = y.mass + dtau * (slow.mass + mass_rate)
    entropy = y.entropy + dtau * (slow.entropy + entropy_rate)
    water = tuple(q + dtau * (a + b) for q, a, b in zip(y.water, slow.water, water_rate, strict=True))

    # z = free + dtau new w, and w follows from the pressure at that z: put in, one tridiagonal system per column
    new = .5 * (1 + config.off_centring)
    free = y.z + dtau * (slow.z + with_ground(z_rate + (1 - new) * y.w - s.w))
    at_free = tree_map(lambda a, b: a - b, DycoreState(wind, mass, entropy, water, free, y.w), s)
    lift = ((1 - new) * _lift_departure(frozen, p, old.mass, planet)
            + new * _lift_departure(frozen, _pressure_departure(frozen, at_free), at_free.mass, planet))
    # what the pressure of a layer adds to the inertia of the interfaces beside it, kg/m2
    stiff = with_ends(-(dtau * new)**2 * frozen.pressure.depth)
    above, below, m = stiff[:-2], stiff[1:-1], interface_mass(s.mass)
    w = solve(-above / m, 1 + (above + below) / m, -below / m, y.w + dtau * (slow.w - lift))
    state = DycoreState(wind, mass, entropy, water, free + dtau * new * with_ground(w), w)
    state = state._replace(wind=half_pushed(state, p)[0])
    stage = frozen.parts.fluxes.across
    return state, Moved(tuple(a + b for a, b in zip(stage, across)), frozen.heat + heat)
