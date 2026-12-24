"""What processes bring to the air, and the one rule that turns it into rates of change (equation set, section 5).

A process states the mass, water, momentum and energy that it brings, never a heating: :func:`source_rates` warms a
layer by the energy brought, less what that mass would have at the layer's own temperature, wind and height, less the
work done on the winds. So the energy of the air changes by exactly the stated energy, for any process.

Sources are positive when they bring something to the air. The constructors obey the table of section 5 for rates
that the caller supplies, kg/m2/s per layer and horizontal area (per column from the ground). Kinetic energy K is
that of the layers, with w in a non-hydrostatic run; heights are those of ``state.z``, which in a hydrostatic run
the caller has balanced.
"""

from typing import NamedTuple

from .._xp import namespace
from .config import ahead, face_mean, layer_mean, to_layers
from .energy import kinetic
from .state import DycoreState, interface_mass
from .thermo import enthalpies, pressure_temperature

_SPECIES = ("dry", "(vapour,)", "(vapour, condensate)")


class Sources(NamedTuple):
    """What arrives per unit area and time; traced under JAX."""

    mass: object        # total mass per layer, kg/m2/s
    water: tuple        # of each water of the state, per layer, kg/m2/s
    momentum: tuple     # per lattice direction, on the faces, N/m2, the mass x wind that arrives included
    energy: object      # per layer, W/m2
    force_w: object     # on the interfaces 0 ... nz - 1, N/m2

    @classmethod
    def zero(cls, state):
        """Nothing, shaped for ``state``."""
        zero = 0 * state.mass
        return cls(zero, tuple(zero for _ in state.water), tuple(zero for _ in state.wind), zero, zero)


class Fallen(NamedTuple):
    """What reaches the ground per column and time, (ny, nx)."""

    mass: object        # kg/m2/s
    energy: object      # W/m2
    momentum: tuple     # per lattice direction, on the faces, N/m2


def _check_waters(first, second, what_first, what_second):
    if len(first) != len(second):
        raise ValueError(f"the water tuples differ in length: {len(first)} in {what_first}, {len(second)} in "
                         f"{what_second}; build the sources for this state, with Sources.zero(state) or a constructor")


def _need(state, species, process, hint=""):
    """Refuse a state with fewer than ``species`` waters."""
    if len(state.water) < species:
        needed = ("vapour", "condensate")[species - 1]
        raise ValueError(f"{process} needs {needed}, but the state's water is {_SPECIES[len(state.water)]}; "
                         f"give the state water = {_SPECIES[species]}{hint}")


def add(first, *others):
    """The sum of the :class:`Sources`, which must be for the same waters and lattice."""
    for other in others:
        _check_waters(first.water, other.water, "one source", "another")
    sources = (first, *others)
    return Sources(sum(s.mass for s in sources),
                   tuple(sum(w) for w in zip(*(s.water for s in sources))),
                   tuple(sum(m) for m in zip(*(s.momentum for s in sources), strict=True)),
                   sum(s.energy for s in sources),
                   sum(s.force_w for s in sources))


def with_local_wind(mass, state, config):
    """The momentum (N/m2 per direction) that ``mass`` (kg/m2/s) has if it arrives with the wind it finds."""
    return tuple(face_mean(mass, shift) * u for u, shift in zip(state.wind, config.geometry.shifts, strict=True))


def _work(state, forces, force_w, config):
    """Work (W/m2 per layer) on the winds by ``forces`` (N/m2 per direction) and, non-hydrostatic, by ``force_w``."""
    lattice = config.geometry
    work = 0.
    for u, force, shift in zip(state.wind, forces, lattice.shifts, strict=True):
        work = work + .5 * lattice.weight * (u * force + ahead(u * force, shift))
    if config.nonhydrostatic:
        work = work + to_layers(state.w * force_w)
    return work


def source_rates(sources, state, slopes, config):
    """The rates of change of the state by ``sources``, a ``DycoreState`` per second; ``slopes`` from ``energy.slopes``.

    The wind changes by the momentum less the mass that arrives x wind, over the face mass; T dS/dt is the energy less
    ``slopes.mass`` x mass, less ``slopes.water`` x water, less the work on the winds. The rates of mass and z are 0:
    ``sources.mass`` goes to ``motion`` as its ``mass_source``, so it must not be added twice. In a hydrostatic run
    ``force_w`` does nothing, neither a rate of w nor work. The energy changes by ``sources.energy`` (with the mass
    given to ``motion``). Mass that arrives takes the w it finds, so w momentum is not conserved; nor is entropy.
    """
    _check_waters(state.water, sources.water, "the state", "the sources")
    xp = namespace(state.mass, *state.wind, state.w, sources.mass, *sources.water, *sources.momentum,
                   sources.energy, sources.force_w)
    forces = [momentum - brought for momentum, brought in zip(
        sources.momentum, with_local_wind(sources.mass, state, config), strict=True)]
    wind_rate = [force / face_mean(state.mass, shift)
                 for force, shift in zip(forces, config.geometry.shifts, strict=True)]
    w_rate = xp.zeros_like(state.w)
    if config.nonhydrostatic:
        w_rate = sources.force_w / interface_mass(state.mass)
    heat = sources.energy - slopes.mass * sources.mass - _work(state, forces, sources.force_w, config)
    heat = heat - sum(slope * water for slope, water in zip(slopes.water, sources.water, strict=True))
    return DycoreState(tuple(wind_rate), xp.zeros_like(state.mass), heat / slopes.entropy, tuple(sources.water),
                       xp.zeros_like(state.z), w_rate)


def _per_layer(rate, state):
    if namespace(rate).ndim(rate) not in (0, 3):
        raise ValueError(f"rate must be a scalar or three-dimensional, {state.mass.shape} as (nz, ny, nx); "
                         f"got shape {rate.shape}: a profile is rate[:, None, None]")
    return rate + 0 * state.mass


def _enthalpy_and_kinetic(state, config, planet):
    """h_condensate + K of the layers, J/kg."""
    _, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], planet)
    return enthalpies(T, planet)[2] + kinetic(state, config)


def condensation(rate, state):
    """Vapour becomes condensate, which stays, at ``rate``; negative evaporates.

    Nothing arrives from outside, so mass, momentum and energy are those of the air before.
    """
    _need(state, 2, "condensation", ", or use leaving or raining_out, which keep no condensate")
    rate = _per_layer(rate, state)
    return Sources.zero(state)._replace(water=(-rate, rate))


def _rain(out, state, config, planet):
    """(mass, momentum, energy, Fallen): what rain of flux ``out`` through the bottom of each layer brings to it.

    It carries the condensate's enthalpy, K and wind of the layer it leaves, and the potential energy of the interface
    it crosses. The vertical wind is not carried, though its kinetic energy is in K: mass that arrives takes the w it
    finds, and the difference in kinetic energy goes to heat, of either sign.
    """
    xp = namespace(out, state.mass, *state.wind)
    carried = _enthalpy_and_kinetic(state, config, planet)
    zero = xp.zeros_like(out[:1])

    def above(c):
        return xp.concatenate([zero, c[:-1]])

    energy_out = out * (carried + planet.g0 * state.z[1:])
    momentum, ground = [], []
    for u, shift in zip(state.wind, config.geometry.shifts, strict=True):
        moved = face_mean(out, shift) * u
        momentum.append(above(moved) - moved)
        ground.append(moved[-1])
    fallen = Fallen(out[-1], energy_out[-1], tuple(ground))
    return above(out) - out, tuple(momentum), above(energy_out) - energy_out, fallen


def falling(flux, state, config, planet):
    """(sources, :class:`Fallen`) of condensate falling with ``flux`` (kg/m2/s, positive down) through the nz + 1
    interfaces; the flux at the lid, ``flux[0]``, is 0 and is not read.

    Mass, horizontal momentum and energy go down the column and what leaves it is in ``Fallen``: with it they are
    conserved. w momentum is not: mass that arrives takes the w it finds.
    """
    _need(state, 2, "falling", ", or use raining_out, which keeps no condensate")
    if namespace(flux).ndim(flux) != 3:
        nz, ny, nx = state.mass.shape
        raise ValueError(f"flux must be three-dimensional, {(nz + 1, ny, nx)} as (nz + 1, ny, nx); got shape "
                         f"{namespace(flux).shape(flux)}: a profile is flux[:, None, None]")
    mass, momentum, energy, fallen = _rain(flux[1:] + 0 * state.mass, state, config, planet)
    sources = Sources.zero(state)
    return sources._replace(mass=mass, water=(sources.water[0], mass), momentum=momentum, energy=energy), fallen


def raining_out(rate, state, config, planet):
    """(sources, :class:`Fallen`) of vapour condensing at ``rate`` and falling to the ground within the step.

    What condenses in a layer leaves through its bottom, so the flux at an interface is the sum of ``rate`` above it.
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


def from_ground(rate, t_ground, state, config, planet):
    """Vapour from the ground into the lowest layer: at rest, at the ground's temperature ``t_ground`` (K) and height.

    ``rate`` (kg/m2/s) and ``t_ground`` are scalars or (ny, nx). It brings mass, water and energy, which the air does
    not conserve and the ground loses; no momentum.
    """
    _need(state, 1, "from_ground")
    xp = namespace(state.mass, state.z, rate, t_ground, *planet)
    rate = rate + 0 * state.mass[-1]
    zero = xp.zeros_like(state.mass[:-1])
    mass = xp.concatenate([zero, rate[None]])
    energy = rate * (enthalpies(t_ground, planet)[1] + planet.g0 * state.z[-1])
    sources = Sources.zero(state)
    return sources._replace(mass=mass, water=(mass, *sources.water[1:]),
                            energy=xp.concatenate([zero, energy[None]]))
