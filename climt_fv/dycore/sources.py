"""What processes bring to the air of the box, and the one rule that turns it into rates of change (equation set,
section 5). The sphere shares the rule, :func:`heat_left`; its own makers are in :mod:`climt_fv.dycore.sphere_sources`.

A process states the mass, water, momentum and energy that it brings, never a heating: :func:`source_rates` warms a
layer by the energy brought, less what that mass would have at the layer's own temperature, wind and height, less the
work done on the winds. So the energy of the air changes by exactly the stated energy, for any process.

Sources are positive when they bring something to the air. The constructors obey the table of section 5 for rates
that the caller supplies, kg/m2/s per layer and horizontal area (per column from the ground). Kinetic energy K is
that of the layers, with w in a non-hydrostatic run; heights are those of ``state.z``, which in a hydrostatic run
the caller has balanced.
"""

from typing import NamedTuple

import numpy as np

from .. import tracers
from .._xp import namespace
from .config import ahead, face_mean, layer_mean, to_layers
from .energy import balanced_heights, kinetic
from .state import DycoreState, interface_mass
from .thermo import enthalpies, mixture, pressure_temperature, temperature_after

_BUILD = ("build the sources for this state, in the box with Sources.zero(state) or a constructor, on the sphere with "
          "sphere_sources.zero(state) or another maker there")
_SPECIES = ("dry", "(vapour,)", "(vapour, condensate)")   # what to give the state


class Sources(NamedTuple):
    """What arrives per unit area and time; traced under JAX.

    Every array is a scalar, the same in every layer, or of the layers' shape (nz, ny, nx). What arrives at the ground
    goes into the lowest layer: ``xp.concatenate([xp.zeros_like(state.mass[:-1]), flux[None]])``.
    """

    mass: object        # total mass per layer, kg/m2/s
    water: tuple        # of each water of the state, per layer, kg/m2/s
    momentum: tuple     # per lattice direction, on the faces, N/m2, the mass x wind that arrives included
    energy: object      # per layer, W/m2
    force_w: object     # on the interfaces 0 ... nz - 1, N/m2
    tracers: object = ()    # of each tracer of the state, amount/m2/s, stacked or a tuple; () if none arrives

    @classmethod
    def zero(cls, state):
        """Nothing, shaped for ``state``."""
        zero = 0 * state.mass
        return cls(zero, tuple(zero for _ in state.water), tuple(zero for _ in state.wind), zero, zero)


class Forces(NamedTuple):
    """What acts on the air without bringing mass, water or tracers, such as conduction and viscosity: fields of
    :class:`Sources`, with the same meaning. For ``model.step_with_forces``."""

    momentum: tuple     # per lattice direction, on the faces, N/m2
    energy: object      # per layer, W/m2
    force_w: object     # on the interfaces 0 ... nz - 1, N/m2


class Fallen(NamedTuple):
    """What reaches the ground per column and time, (ny, nx)."""

    mass: object        # kg/m2/s
    energy: object      # W/m2
    momentum: tuple     # per lattice direction, on the faces, N/m2


def _check_waters(first, second, what_first, what_second):
    if len(first) != len(second):
        raise ValueError(f"the water tuples differ in length: {len(first)} in {what_first}, {len(second)} in "
                         f"{what_second}; {_BUILD}")


def _need(state, species, process, hint=""):
    """Refuse a state with fewer than ``species`` waters."""
    if len(state.water) < species:
        needed = ("vapour", "condensate")[species - 1]
        raise ValueError(f"{process} needs {needed}, but the state's water is {_SPECIES[len(state.water)]}; "
                         f"give the state water = {_SPECIES[species]}{hint}")


def _condensate(state, which, name):
    """The index of a condensate among the waters of ``state``: ``which``, or the only one if that is None. ``name`` is
    that of the caller's argument."""
    condensates = len(state.water) - 1
    if which is None:
        if condensates > 1:
            raise ValueError(f"the state has {condensates} condensates: say which one, {name}=1 to {condensates}")
        return 1
    if which not in range(1, condensates + 1):
        raise ValueError(f"{name} must be 1 to {condensates}, the place of a condensate in the state's water, got "
                         f"{which!r}")
    return which


def _placed(state, changes):
    """The rates ``changes`` {index of a water: rate} as one entry per water of ``state``, the others 0."""
    return tuple(changes.get(n, 0 * state.mass) for n in range(len(state.water)))


def _check_directions(first, second, what_first, what_second):
    if len(first) != len(second):
        raise ValueError(f"the numbers of wind directions differ: {len(first)} in {what_first}, {len(second)} in "
                         f"{what_second}; {_BUILD}")


def _check_is_sources(given):
    if not isinstance(given, Sources):
        raise TypeError(f"expected Sources, got {type(given).__name__}. raining_out and falling return a pair, "
                        "(sources, fallen): give the first")


def _shapes(sources):
    """(name, shape) of all fields of ``sources``."""
    _check_is_sources(sources)
    fields = [("mass", sources.mass), ("energy", sources.energy), ("force_w", sources.force_w),
              *((f"water[{i}]", field) for i, field in enumerate(sources.water)),
              *((f"momentum[{i}]", field) for i, field in enumerate(sources.momentum))]
    given = sources.tracers
    if isinstance(given, (tuple, list)):
        of_tracers = [np.shape(field) for field in given]
    elif np.ndim(given) == 0:
        raise ValueError("sources.tracers is a scalar, but it needs one entry per tracer of the state, each a scalar "
                         "or per layer, or () if none arrives")
    else:
        of_tracers = [np.shape(given)[1:]] * len(given)
    return ([(name, np.shape(field)) for name, field in fields]
            + [(f"tracers[{i}]", shape) for i, shape in enumerate(of_tracers)])


def _check_tracers(first, second, what_first, what_second):
    """Refuse sources for another number of tracers; those that bring none fit any number."""
    if not tracers.none(second) and len(first) != len(second):
        raise ValueError(f"{what_second} is for {len(second)} tracers, but {what_first} has {len(first)}: give one "
                         "entry per tracer, 0. for one that nothing brings, or () if none arrives")


def _check_fields(sources, layers, faces=None):
    """Refuse a field of ``sources`` that is neither a scalar nor of the shape ``layers``. Reads shapes only. ``faces``
    holds the shape of each entry of ``momentum``; None means ``layers`` for all."""
    on_faces = {} if faces is None else {f"momentum[{i}]": shape for i, shape in enumerate(faces)}
    for name, shape in _shapes(sources):
        wanted = on_faces.get(name, layers)
        if shape not in ((), wanted):
            what = "the layers' shape" if wanted == layers else "the shape of its faces"
            raise ValueError(
                f"sources.{name} has shape {shape}, but it must be a scalar or have {what} "
                f"{wanted} as (nz, ny, nx). Put a flux at the ground into the lowest layer, xp.concatenate(["
                "xp.zeros_like(state.mass[:-1]), flux[None]]); a profile is profile[:, None, None] + 0 * state.mass")


def add(first, *others):
    """The sum of the :class:`Sources`, which must be for the same waters, tracers, lattice and layers. Those without
    tracers add none."""
    sources = (first, *others)
    shapes = [shape for one in sources for _, shape in _shapes(one) if len(shape) == 3]
    return _sum(sources, shapes[0] if shapes else "of the state")


def _sum(sources, layers, faces=None):
    """The sum of ``sources``, whose fields must be scalars or have the shapes of :func:`_check_fields`."""
    first = sources[0]
    for one in sources:
        _check_is_sources(one)
        _check_waters(first.water, one.water, "one source", "another")
        _check_directions(first.momentum, one.momentum, "one source", "another")
        _check_fields(one, layers, faces)
    of_tracers = [one.tracers for one in sources if not tracers.none(one.tracers)]
    for one in of_tracers:
        _check_tracers(of_tracers[0], one, "one source", "another")
    if any(isinstance(one, (tuple, list)) for one in of_tracers):
        summed = tuple(sum(fields) for fields in zip(*of_tracers))
    else:
        if any(np.ndim(one) == 4 for one in of_tracers):    # else one rate per tracer would line up with x
            of_tracers = [one if np.ndim(one) == 4 else one[:, None, None, None] for one in of_tracers]
        summed = sum(of_tracers) if of_tracers else ()
    return Sources(sum(s.mass for s in sources),
                   tuple(sum(w) for w in zip(*(s.water for s in sources))),
                   tuple(sum(m) for m in zip(*(s.momentum for s in sources))),
                   sum(s.energy for s in sources),
                   sum(s.force_w for s in sources), summed)


def with_local_wind(mass, state, config):
    """The momentum (N/m2 per direction) that ``mass`` (kg/m2/s) has if it arrives with the wind it finds."""
    mass = _per_layer(mass, state, "mass")
    return tuple(face_mean(mass, shift) * u for u, shift in zip(state.wind, config.geometry.shifts, strict=True))


def work_on_winds(state, forces, force_w, config):
    """Work (W/m2 per layer) on the winds by ``forces`` (N/m2 per direction) and, non-hydrostatic, by ``force_w``."""
    lattice = config.geometry
    work = 0.
    for u, force, shift in zip(state.wind, forces, lattice.shifts, strict=True):
        work = work + .5 * lattice.weight * (u * force + ahead(u * force, shift))
    if not config.hydrostatic:
        work = work + to_layers(state.w * force_w)
    return work


def heat_left(sources, slopes, work):
    """What is left to warm the layers, T dS/dt in W/m2: the energy that ``sources`` bring, less what their mass and
    waters have at the layers' own temperature, wind and height, less the ``work`` on the winds.

    This is the one rule for the energy, of the box and of the sphere. ``slopes`` has the energy per ``mass`` and per
    ``water`` that arrives, J/kg."""
    heat = sources.energy - slopes.mass * sources.mass - work
    return heat - sum(slope * water for slope, water in zip(slopes.water, sources.water, strict=True))


def source_rates(sources, state, slopes, config):
    """The rates of change of the state by ``sources``, a ``DycoreState`` per second; ``slopes`` from ``energy.slopes``.

    The wind changes by the momentum less the mass that arrives x wind, over the face mass; T dS/dt is the energy less
    ``slopes.mass`` x mass, less ``slopes.water`` x water, less the work on the winds. The rates of mass and z are 0:
    ``sources.mass`` goes to ``motion`` as its ``mass_source``, so it must not be added twice. In a hydrostatic run
    ``force_w`` does nothing, neither a rate of w nor work. The energy changes by ``sources.energy`` (with the mass
    given to ``motion``). Mass that arrives takes the w it finds, so w momentum is not conserved; nor is entropy.
    The rates of the tracers are ``sources.tracers`` and nothing else.

    Raises ValueError for other waters, tracers or directions than the state's, and for a field that is neither
    a scalar nor of the layers' shape: a (ny, nx) flux would otherwise arrive in every layer.
    """
    _check_waters(state.water, sources.water, "the state", "the sources")
    _check_directions(state.wind, sources.momentum, "the state", "the sources")
    _check_fields(sources, np.shape(state.mass))
    _check_tracers(state.tracers, sources.tracers, "the state", "sources.tracers")
    xp = namespace(state.mass, *state.wind, state.w, sources.mass, *sources.water, *sources.momentum,
                   sources.energy, sources.force_w, *sources.tracers)
    forces = [momentum - brought for momentum, brought in zip(
        sources.momentum, with_local_wind(sources.mass, state, config), strict=True)]
    wind_rate = [force / face_mean(state.mass, shift)
                 for force, shift in zip(forces, config.geometry.shifts, strict=True)]
    w_rate = xp.zeros_like(state.w)
    if not config.hydrostatic:
        w_rate = sources.force_w / interface_mass(state.mass)
    heat = heat_left(sources, slopes, work_on_winds(state, forces, sources.force_w, config))
    water_rate = tuple(_per_layer(water, state) for water in sources.water)
    return DycoreState(tuple(wind_rate), xp.zeros_like(state.mass), heat / slopes.entropy, water_rate,
                       xp.zeros_like(state.z), w_rate, _tracer_rate(sources.tracers, state))


def _tracer_rate(given, state):
    """``sources.tracers`` as one array of the shape of the state's tracers; () if it has none."""
    if tracers.none(given) or tracers.none(state.tracers):
        return tracers.each(lambda amount: 0 * amount, state.tracers)
    if isinstance(given, (tuple, list)):
        fields = [_per_layer(one, state) for one in given]
        return namespace(*fields).stack(fields)
    return given if np.ndim(given) == 4 else given[:, None, None, None] + 0 * state.mass[None]


def _spreads(c, levels, state):
    """Whether c has ``levels`` levels, each of the horizontal shape of ``state`` or with 1 in its place."""
    shape = np.shape(c)
    return len(shape) == 3 and shape[0] == levels and all(
        n in (1, m) for n, m in zip(shape[1:], np.shape(state.mass)[1:]))


def _per_layer(rate, state, name="rate"):
    """``rate``, a scalar or per layer, on the layers of ``state``."""
    namespace(rate, state.mass)     # refuses single precision under JAX
    layers = np.shape(state.mass)
    if np.shape(rate) != () and not _spreads(rate, layers[0], state):
        raise ValueError(f"{name} must be a scalar or three-dimensional, {layers} as (nz, ny, nx); got shape "
                         f"{np.shape(rate)}: a profile is {name}[:, None, None], and what enters the lowest layer "
                         "alone needs zeros above it")
    return rate + 0 * state.mass


def _enthalpy_and_kinetic(state, config, planet):
    """h_condensate + K of the layers, J/kg."""
    _, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], planet)
    return enthalpies(T, planet)[2] + kinetic(state, config)


def conversion(rate, state, out_of, into):
    """The water ``out_of`` becomes the water ``into`` at ``rate``, both given by their place in the state's water.

    Nothing arrives from outside, so mass, momentum and energy are those of the air before. From one condensate to
    another nothing changes but the two.
    """
    return Sources.zero(state)._replace(water=_converted(rate, state, out_of, into))


def _converted(rate, state, out_of, into):
    """The rate of each water of ``state`` in :func:`conversion`."""
    _need(state, 2, "conversion")
    waters = range(len(state.water))
    if out_of not in waters or into not in waters or out_of == into:
        raise ValueError(f"out_of and into must be two different waters of the state, 0 to {len(state.water) - 1}, got "
                         f"{out_of!r} and {into!r}")
    rate = _per_layer(rate, state)
    return _placed(state, {out_of: -rate, into: rate})


def condensation(rate, state, into=None):
    """Vapour becomes condensate, which stays, at ``rate``; negative evaporates.

    ``into`` is the place of the condensate in the state's water; None is for a state with only one. Nothing arrives
    from outside, so mass, momentum and energy are those of the air before.
    """
    _need(state, 2, "condensation", ", or use leaving or raining_out, which keep no condensate")
    return conversion(rate, state, 0, _condensate(state, into, "into"))


def condensed(amount, state, config, planet, column, into=None):
    """``state`` once ``amount`` (kg/m2 per layer) of its vapour has become condensate, at once and not over a step;
    below 0 condensate evaporates. ``into`` is as in :func:`condensation`.

    Every layer keeps its mass, winds and energy, whatever ``amount`` is: without hydrostatic balance also its volume,
    with it its pressure, and the heights are balanced again. More than the vapour leaves negative vapour. Where
    ``amount`` is 0 the entropy keeps its bits.
    """
    _need(state, 2, "condensed")
    into = _condensate(state, into, "into")
    xp = namespace(state.mass, state.entropy, *state.water, state.z, amount, *planet)
    amount = _per_layer(amount, state, "amount")
    mass, depth = state.mass, state.z[:-1] - state.z[1:]
    p, T = pressure_temperature(mass, state.entropy, state.water, depth, planet)
    R, cp = mixture(mass, state.water, planet)
    changes = _placed(state, {0: -amount, into: amount})
    water = tuple(w + change for w, change in zip(state.water, changes, strict=True))
    R_new, cp_new = mixture(mass, water, planet)
    # The change of sigma, each term of which is 0 without ``amount``. The new sigma instead of the old one where
    # amount is not 0 would have no gradient where it is, and many cloudy layers are saturated already.
    warm = temperature_after(amount, mass, state.water, T, config.hydrostatic, planet)
    log_T = xp.log1p((warm - T) / T)
    log_p = 0. if config.hydrostatic else xp.log(R_new / R) + log_T
    change = (cp_new * log_T + (cp_new - cp) * xp.log(T / planet.t_ref)
              - R_new * log_p - (R_new - R) * xp.log(p / planet.p_ref))
    entropy = state.entropy + mass * change
    state = state._replace(entropy=entropy, water=water)
    if not config.hydrostatic:
        return state
    return state._replace(z=balanced_heights(mass, entropy, water, state.z[-1], planet, column))


def _from_above(out):
    """What arrives in each layer if ``out`` leaves the layers through their bottoms: nothing in the top layer."""
    xp = namespace(out)
    return xp.concatenate([xp.zeros_like(out[:1]), out[:-1]])


def rain_column(out, carried, z, g0):
    """(mass, energy, energy that reaches the ground): what rain of flux ``out`` (kg/m2/s) through the bottom of each
    layer brings to it, for the box and the sphere. It has the energy ``carried`` (J/kg: the condensate's enthalpy and
    K) of the layer it leaves, and the potential energy of the interface it crosses, one of the nz + 1 heights ``z``."""
    energy_out = out * (carried + g0 * z[1:])
    return _from_above(out) - out, _from_above(energy_out) - energy_out, energy_out[-1]


def _rain(out, state, config, planet):
    """(mass, momentum, energy, Fallen): what rain of flux ``out`` through the bottom of each layer brings to it.

    It carries the condensate's enthalpy, K and wind of the layer it leaves, and the potential energy of the interface
    it crosses. The vertical wind is not carried, though its kinetic energy is in K: mass that arrives takes the w it
    finds, and the difference in kinetic energy goes to heat, of either sign.
    """
    namespace(out, state.mass, state.entropy, *state.water, *state.wind, state.z, *planet)     # refuses float32
    mass, energy, to_ground = rain_column(out, _enthalpy_and_kinetic(state, config, planet), state.z, planet.g0)
    momentum, ground = [], []
    for u, shift in zip(state.wind, config.geometry.shifts, strict=True):
        moved = face_mean(out, shift) * u
        momentum.append(_from_above(moved) - moved)
        ground.append(moved[-1])
    return mass, tuple(momentum), energy, Fallen(out[-1], to_ground, tuple(ground))


def _through_bottoms(flux, state):
    """What crosses the bottom of each layer, of a ``flux`` through the nz + 1 interfaces."""
    nz, ny, nx = np.shape(state.mass)
    if not _spreads(flux, nz + 1, state):
        raise ValueError(f"flux must be three-dimensional, {(nz + 1, ny, nx)} as (nz + 1, ny, nx); got shape "
                         f"{np.shape(flux)}: a profile is flux[:, None, None]")
    return flux[1:] + 0 * state.mass


def falling(flux, state, config, planet, which=None):
    """(sources, :class:`Fallen`) of condensate falling with ``flux`` (kg/m2/s, positive down) through the nz + 1
    interfaces; the flux at the lid, ``flux[0]``, is 0 and is not read. ``which`` is the place of the condensate in the
    state's water; None is for a state with only one.

    Mass, horizontal momentum and energy go down the column and what leaves it is in ``Fallen``: with it they are
    conserved. w momentum is not: mass that arrives takes the w it finds.
    """
    _need(state, 2, "falling", ", or use raining_out, which keeps no condensate")
    which = _condensate(state, which, "which")
    mass, momentum, energy, fallen = _rain(_through_bottoms(flux, state), state, config, planet)
    sources = Sources.zero(state)
    water = _placed(state, {which: mass})
    return sources._replace(mass=mass, water=water, momentum=momentum, energy=energy), fallen


def raining_out(rate, state, config, planet):
    """(sources, :class:`Fallen`) of vapour condensing at ``rate`` and falling to the ground within the step.

    What condenses in a layer leaves through its bottom, so the flux at an interface is the sum of ``rate`` above it.
    A negative ``rate`` evaporates rain from above, so this sum should not be negative anywhere: a negative flux would
    rise from the layer below, or from the ground, with the enthalpy, K and wind of the layer it enters, not of the
    one it leaves. It is not checked.
    Condensate already in the state is not touched. With ``Fallen``, mass, horizontal momentum and energy are
    conserved; w momentum is not: mass that arrives takes the w it finds.
    """
    _need(state, 1, "raining_out")
    xp = namespace(state.mass, rate)
    out = xp.cumsum(_per_layer(rate, state), axis=0)
    mass, momentum, energy, fallen = _rain(out, state, config, planet)
    sources = Sources.zero(state)
    water = (mass, *sources.water[1:])
    return sources._replace(mass=mass, water=water, momentum=momentum, energy=energy), fallen


def leaving(rate, state, config, planet):
    """Vapour condenses at ``rate`` and is gone at once, with the condensate's enthalpy, K, height and wind.

    The mass, water, momentum and energy that leave are not handed to anything: the air does not conserve them. The
    drag of falling rain is not heated, so this is not for rain.
    """
    _need(state, 1, "leaving")
    rate = _per_layer(rate, state)
    carried = _enthalpy_and_kinetic(state, config, planet)
    sources = Sources.zero(state)
    return sources._replace(mass=-rate, water=(-rate, *sources.water[1:]),
                            momentum=with_local_wind(-rate, state, config),
                            energy=-rate * (carried + planet.g0 * layer_mean(state.z)))


def _check_at_ground(state, **given):
    """Refuse a value at the ground that is neither a scalar nor one per column of ``state``."""
    horizontal = np.shape(state.mass)[1:]
    for name, value in given.items():
        if np.shape(value) not in ((), horizontal):
            raise ValueError(f"{name} must be a scalar or have the shape {horizontal} as (ny, nx); got shape "
                             f"{np.shape(value)}: a value per row is {name}[:, None] + 0 * state.mass[-1]; in a "
                             f"slice, {name}[None, :]")


def from_ground(rate, t_ground, state, config, planet):
    """Vapour from the ground into the lowest layer: at rest, at the ground's temperature ``t_ground`` (K) and height.

    ``rate`` (kg/m2/s) and ``t_ground`` are scalars or (ny, nx). It brings mass, water and energy, which the air does
    not conserve and the ground loses; no momentum. ``rate`` must not be negative, which is not checked: dew is not at
    rest, and the air would keep its momentum. For dew use :func:`leaving` in the lowest layer.
    """
    _need(state, 1, "from_ground")
    _check_at_ground(state, rate=rate, t_ground=t_ground)
    xp = namespace(state.mass, state.z, rate, t_ground, *planet)
    rate = rate + 0 * state.mass[-1]
    zero = xp.zeros_like(state.mass[:-1])
    mass = xp.concatenate([zero, rate[None]])
    energy = rate * (enthalpies(t_ground, planet)[1] + planet.g0 * state.z[-1])
    sources = Sources.zero(state)
    return sources._replace(mass=mass, water=(mass, *sources.water[1:]),
                            energy=xp.concatenate([zero, energy[None]]))
