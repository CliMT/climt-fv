"""The compressible Rayleigh-Bénard box: air on the dycore, a slab under it and a ledger of what came and went.

A step evaluates the processes of :mod:`climt_fv.benard.physics` once, at its start, and holds them through the
dycore's step; the slab and the ledger go forward with the same rates. The conduction and viscosity of plates are the
exception if the dycore takes acoustic sub-steps: they are evaluated at every Runge-Kutta stage, and the slab and the
ledger go forward with those of the last, whose rates are the step's. With ``BoxConfig(entropy=True)`` the ledger also
holds the entropy budget of :mod:`climt_fv.benard.entropy`. "cloudy" air is then brought to saturation, which nothing
holds over a step. Arrays are (level, y, x), level 0 at the top, as in the
dycore (the Boussinesq model has level 0 at the bottom).

The air may carry any number of passive tracers, ``state.air.tracers``, as in the dycore, whose configuration
``BoxConfig.dycore`` has their options. No process here brings or takes a tracer: rain leaves it behind and evaporation
brings none, so the amount of each in the box stays the same. Where water has weight, its ratio to the mass of the air
does not: it rises where rain leaves and falls where water arrives.
"""

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from climt_fv import driver, dycore
from climt_fv import tracers as passive
from climt_fv._xp import tree_map
from climt_fv.benard.entropy import Entropy, _from_sources, _zeros
from climt_fv.benard.entropy import total as total_entropy
from climt_fv.benard.physics import (_KINDS, _SURFACES, _WIND_AT_PLATES, Cloud, Slab, _balanced, _check_cloud,
                                     _check_waters, _excess_decay, _fall_rate, air_planet, between_plates, in_air,
                                     physics, saturated)
from climt_fv.dycore import DycoreConfig, DycoreState, namespace

# Rate x dt of the fastest mode of conduction or viscosity must not exceed this: the limit where they are held over a
# step, and a margin where they are not.
_DECAY_LIMIT = 2.


@dataclass(frozen=True)
class BoxConfig:
    """Grid and switches of the box; hashable, so static under ``jit``.

    ``kind`` is "dry", "dilute", "full" or "cloudy" (see :mod:`climt_fv.benard.physics`) and ``surface`` "slab", "fixed"
    or, for dry air only, "plates". ``entropy`` keeps the entropy budget in the ledger, which costs one more evaluation
    of the motion per step; it is not for "dilute".

    The acoustic sub-steps of the dycore, ``DycoreConfig(n_acoustic=4)``, allow longer steps. Between "plates"
    conduction and viscosity are then evaluated at every stage of a step: held over it, as they are without sub-steps,
    they would make sound grow.

    ``cloud``, a :class:`climt_fv.benard.physics.Cloud`, says how rain evaporates and falls, and in "cloudy" air how it
    forms and how much vapour condenses; "full" and "cloudy" need it, the others take None. Parameters of its own go
    into ``BoxParams.cloud``. ``benard.earth_rain`` has the one of the cases with "full" air.

    ``imposed_wind`` holds the horizontal mean wind of every layer near the profile ``BoxParams.mean_wind``, which it
    takes up within ``BoxParams.tau_wind``: a force from outside, whose work the ledger has. Without it convection
    makes a mean wind of its own, in two dimensions of tens of m/s after weeks. Not with "plates".
    """

    dycore: DycoreConfig
    kind: str = "dry"
    surface: str = "slab"
    entropy: bool = False
    cloud: Cloud | None = None
    imposed_wind: bool = False

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {tuple(_KINDS)}, got {self.kind!r}")
        if self.surface not in _SURFACES:
            raise ValueError(f"surface must be one of {_SURFACES}, got {self.surface!r}")
        if self.surface == "plates" and _KINDS[self.kind].waters:
            raise ValueError(f'surface="plates" is for dry air only, got kind={self.kind!r}; use "slab" or "fixed"')
        if not isinstance(self.entropy, (bool, np.bool_)):
            raise ValueError(f"entropy must be True or False, got {self.entropy!r}")
        if self.entropy and _KINDS[self.kind].dilute:
            raise ValueError('entropy=True is not for kind="dilute", whose entropy budget is not closed; use "dry" or '
                             '"full" or "cloudy", or entropy=False')
        _check_cloud(self.kind, self.cloud)
        if not isinstance(self.imposed_wind, (bool, np.bool_)):
            raise ValueError(f"imposed_wind must be True or False, got {self.imposed_wind!r}")
        if self.imposed_wind and self.surface == "plates":
            raise ValueError(_WIND_AT_PLATES)


class Ledger(NamedTuple):
    """Time integrals of box means, per unit area: ``rain`` is positive into the ground, the others into the air."""

    radiation: Any          # J/m2
    lid_heat: Any           # J/m2
    rain: Any               # kg/m2, into the ground
    evaporation: Any        # kg/m2
    returned: Any           # J/m2, the heat ``dycore.step`` returns, already in the air's energy
    work: Any               # J/m2, of the force that holds the mean wind, with ``BoxConfig.imposed_wind``
    entropy: Any            # () or, with entropy=True, an Entropy, J/m2/K


class BoxState(NamedTuple):
    """The air, the slab under it and the ledger; traced under JAX."""

    air: DycoreState
    slab: Slab
    ledger: Ledger


def zero_ledger(config):
    """The :class:`Ledger` of a run of ``config`` that has not started: all zeros."""
    return Ledger(0., 0., 0., 0., 0., 0., _zeros(config) if config.entropy else ())


def _check_ledger(entropy, config):
    """Raise ValueError unless ``entropy``, of a ledger, has the structure that ``zero_ledger(config)`` gives it."""
    if config.entropy:
        same = isinstance(entropy, Entropy) and all(
            set(got) == set(want) for got, want in zip(entropy, zero_ledger(config).entropy))
    else:
        same = isinstance(entropy, tuple) and not entropy
    if not same:
        raise ValueError(f'state.ledger.entropy is not that of entropy={config.entropy} and kind="{config.kind}": '
                         "start from box.zero_ledger(config)")


def _check(state, config):
    """Raise ValueError unless ``state`` has the waters of ``config.kind``, the shapes of ``config.dycore`` and a
    ledger of ``config``. Reads shapes and structure only, so values that JAX traces pass; the passive tracers are
    checked by the dycore."""
    air, slab = state.air, state.slab
    _check_waters(air, config.kind)
    nz, ny, nx = config.dycore.shape
    winds = len(config.dycore.geometry.shifts)
    if len(air.wind) != winds:
        raise ValueError(f"state.air.wind has {len(air.wind)} components, but the lattice needs {winds}")
    layers = [("mass", air.mass), ("entropy", air.entropy), ("w", air.w),
              *((f"wind[{i}]", u) for i, u in enumerate(air.wind)),
              *((f"water[{i}]", m) for i, m in enumerate(air.water))]
    fields = [(f"air.{name}", field, (nz, ny, nx)) for name, field in layers]
    fields += [("air.z", air.z, (nz + 1, ny, nx)), ("slab.energy", slab.energy, (ny, nx)),
               ("slab.water", slab.water, (ny, nx))]
    for name, field, shape in fields:
        if np.shape(field) != shape:
            raise ValueError(f"state.{name} has shape {np.shape(field)}, but config.dycore.shape = "
                             f"{config.dycore.shape} needs {shape}")
    _check_ledger(state.ledger.entropy, config)


def _check_params(config, params):
    """Raise ValueError naming the first parameter in use that is out of its range. Under ``jax.jit`` a parameter has no
    value to compare, and is let through."""
    air, plates = _KINDS[config.kind], config.surface == "plates"
    where = ' with surface="plates"' if plates else ""
    positive = [*(("viscosity", "prandtl", "t_lid") if plates else ()), *(("e_ref",) if air.waters else ()),
                *(("slab_heat",) if config.surface == "slab" else ()), *(("tau_wind",) if config.imposed_wind else ())]
    times = ["tau_rad", *(("tau",) if air.lags else ())]        # without end, the process is only absent
    for name in positive + times + ([] if plates else ["exchange"]):
        value = getattr(params, name)
        try:
            valid = bool(value >= 0 if name == "exchange" else value > 0) and (name in times or bool(value < np.inf))
        except TypeError:
            continue
        if not valid:
            finite = "" if name in times else " and finite"
            raise ValueError(f"{name} must be {'>=' if name == 'exchange' else '>'} 0{finite}{where}, got "
                             f"{_number(value)}")
    if config.imposed_wind:
        shapes, layers = [np.shape(profile) for profile in params.mean_wind], config.dycore.shape[:1]
        if shapes != [layers] * len(config.dycore.geometry.shifts):
            raise ValueError(f"mean_wind must hold {len(config.dycore.geometry.shifts)} profile(s) of shape {layers}, "
                             f"one per direction of the lattice, with imposed_wind=True; got the shapes {shapes}")


def _to_saturation(state, config, params, column):
    """``state`` with its vapour and cloud at saturation and the entropy made booked as "condensation", if
    ``config.kind`` has clouds, else ``state``. The air is balanced if the run is hydrostatic."""
    if not _KINDS[config.kind].clouds:
        return state
    air = saturated(state.air, config.kind, config.cloud, config.dycore, params, column)
    ledger = state.ledger
    if config.entropy:
        made = total_entropy(air, params, config.kind) - total_entropy(state.air, params, config.kind)
        production = ledger.entropy.production
        production = production | {"condensation": production["condensation"] + made}
        ledger = ledger._replace(entropy=ledger.entropy._replace(production=production))
    return state._replace(air=air, ledger=ledger)


def step(state, config, params, column, dt):
    """The :class:`BoxState` after one step of ``dt`` seconds. Raises ValueError for a state that is not of
    ``config``."""
    _check(state, config)
    planet = air_planet(config.kind, params.planet)
    air = _balanced(state.air, config.dycore, planet, column)
    if config.surface == "plates" and config.dycore.n_acoustic is not None:
        new, returned, air, out, ground = _step_between_plates(air, config, params, column, dt)
    else:
        out, ground = physics(air, state.slab, dt, config.kind, config.surface, config.dycore, params, config.cloud,
                              config.imposed_wind)
        new, returned = dycore.step(air, config.dycore, planet, column, dt, dycore.sources.add(*out.values()))
    entropy = state.ledger.entropy
    if config.entropy:
        rates = _from_sources(air, state.slab, out, ground, config, params, column)
        entropy = tree_map(lambda total, rate: total + dt * rate, entropy, rates)
    xp = namespace(air.mass, air.entropy, *ground)
    slab = Slab(state.slab.energy + dt * ground.energy, state.slab.water + dt * ground.water)
    brought = (xp.mean(xp.sum(out["radiation"].energy, axis=0)), xp.mean(ground.lid_heat), xp.mean(ground.rain),
               xp.mean(ground.evaporation), returned,
               xp.mean(xp.sum(out["imposed wind"].energy, axis=0)) if config.imposed_wind else 0.)
    ledger = Ledger(*(total + dt * rate for total, rate in zip(state.ledger[:-1], brought)), entropy)
    return _to_saturation(BoxState(new, slab, ledger), config, params, column)


def _step_between_plates(air, config, params, column, dt):
    """(air after the step, returned heat, air at the last stage, {process: Sources}, Ground) of a step in which the
    plates act at every stage and radiation is held. The last two are the rates of the step: those of the plates are
    from the last stage. The entropy that radiation brings is booked at the temperature of the last stage too, though
    the step brings it at that of the start: the budget misses the difference, which is of first order in ``dt``."""
    held, _ = in_air(air, config.kind, config.dycore, params, config.cloud, dt)

    def forces(stage):
        acting, ground = between_plates(stage, config.dycore, params)
        both = dycore.sources.add(*acting.values())
        return dycore.Forces(both.momentum, both.energy, both.force_w), (stage, acting, ground)

    new, returned, (stage, acting, ground) = dycore.step_with_forces(
        air, config.dycore, params.planet, column, dt, forces, dycore.sources.add(*held.values()))
    return new, returned, stage, held | acting, ground


def _limits(air, config, params, column):
    """The longest steps (s), keyed by what sets them; ``air`` is balanced if the run is hydrostatic."""
    xp = namespace(air.mass, air.entropy, *air.water, air.z, *params, *params.planet)
    limits = {"sound (max_stable_dt of the dycore)":
              dycore.max_stable_dt(air, config.dycore, air_planet(config.kind, params.planet), safety=1.,
                                   column=column)}
    if _KINDS[config.kind].lags:
        faster = xp.max(_excess_decay(air, config.kind, config.dycore.hydrostatic, params))
        limits["tau, the condensation time, over what its heat does to saturation"] = params.tau / faster
    if _KINDS[config.kind].rains:
        rate = _fall_rate(air, config.kind, config.cloud, params)
        xp = namespace(rate)                # ``params.cloud`` may be traced where all else is NumPy
        limits["depth over fall speed of the rain"] = xp.where(rate > 0, 1 / xp.where(rate > 0, rate, 1.), np.inf)
    if config.imposed_wind:
        limits["tau_wind, the time in which the mean wind goes to its profile"] = params.tau_wind
    if config.surface == "plates":
        depth = air.z[:-1] - air.z[1:]
        nu = params.viscosity / xp.min(air.mass / depth)
        # Heat diffuses c / prandtl times as fast as momentum.
        cp, R = params.planet.cp_dry, params.planet.r_dry
        c = 1. if config.dycore.hydrostatic else cp / (cp - R)
        nu = nu * xp.maximum(1., c / params.prandtl)
        lattice = config.dycore.geometry
        # A quarter of the largest eigenvalue of the lattice's Laplacian, as in dycore.max_stable_dt.
        horizontal = lattice.per_area / lattice.distance * {1: 4., 2: 8., 3: 9.}[len(lattice.shifts)] / 4
        decay = 4 * nu * (horizontal + 1 / xp.min(depth)**2)
        limits["viscosity"] = xp.where(decay > 0, _DECAY_LIMIT / xp.where(decay > 0, decay, 1.), np.inf)
    return limits


def max_stable_dt(state, config, params, column, *, safety=0.8):
    """``safety`` times the smallest of the limits on ``dt`` (s), at ``state``:

    - that of sound, ``dycore.max_stable_dt``;
    - where vapour condenses within ``tau`` ("dilute", "full"), the time in which the vapour above saturation is gone.
      It is several times shorter than ``tau``, because condensation warms the air and so raises saturation: about
      tau/4 in hydrostatic and tau/5 in other air at 298 K. Longer steps condense too much;
    - with rain that falls ("full", "cloudy"), the time it takes to fall through a layer;
    - with ``imposed_wind``, ``tau_wind``;
    - between plates, 2 / (4 nu max(1, c/prandtl) (sum 1/dx2 + 1/dz2)) of conduction and viscosity, nu the largest
      ``viscosity`` over density and c = cp/cv of dry air without hydrostatic balance, 1 with it.

    A hydrostatic run is taken at balanced heights and "cloudy" air at saturation, as ``run`` starts it. An estimate,
    not a guarantee. Under JAX the result may be a tracer.

    The 2 is the limit of a forward Euler step, not that of RK3, because conduction and viscosity are held over the
    step; with acoustic sub-steps, where they are not, it is a margin. c is there because heat from a source warms air
    of fixed volume (cp/cv as fast) without hydrostatic balance.

    Raises ValueError unless the parameters in use are in their range: finite and > 0 ``viscosity``, ``prandtl`` and
    ``t_lid`` between plates, ``slab_heat`` with a slab and ``e_ref`` with water; > 0 ``tau_rad`` and, where it is used,
    ``tau``; finite and >= 0 ``exchange``, but between plates; and with ``imposed_wind`` finite and > 0 ``tau_wind`` and
    one profile ``mean_wind`` of nz values per direction of the lattice.
    """
    _check(state, config)
    _check_params(config, params)
    air = _balanced(state.air, config.dycore, air_planet(config.kind, params.planet), column)
    air = _to_saturation(state._replace(air=air), config, params, column).air
    limits = list(_limits(air, config, params, column).values())
    xp = namespace(*limits)
    return safety * xp.min(xp.stack([xp.asarray(limit) for limit in limits]))


def _number(x):
    """``x`` for a message; a tracer of jax.grad can be compared but not converted."""
    try:
        return f"{float(x):.6g}"
    except TypeError:
        return "(traced)"


def _run_step(state, t, dt, traced, static):
    """``step`` in the form ``climt_fv.driver.run`` calls it."""
    return step(state, *static, *traced, dt), ()


def _health(xp, state, traced, static):
    """(whether all fields but the passive tracers are finite and every layer has mass and depth, the largest fall speed
    over depth, whether besides that the tracers are finite)."""
    air, (params, _), (config,) = state.air, traced, static
    healthy = xp.all(air.mass > 0) & xp.all(air.z[:-1] - air.z[1:] > 0)
    for field in (*air.wind, air.mass, air.entropy, *air.water, air.z, air.w, *state.slab):
        healthy = healthy & xp.all(xp.isfinite(field))
    # Of ``healthy``, so that jax.vmap batches it as the others, also without tracers.
    return (healthy, _fall_rate(air, config.kind, config.cloud, params),
            xp.where(healthy, passive.finite(air.tracers), False))


def _guard(n, dt, healthy, fall_rate, tracers_finite):
    if not bool(healthy):
        if n == 0:
            raise FloatingPointError("step 0: the initial state has a field that is not finite, or a layer without "
                                     "mass or depth: correct the state.")
        raise FloatingPointError(f"step {n}: a field is no longer finite, or a layer has no mass or no depth "
                                 f"(t = {_number(n * dt)} s); reduce dt, now {_number(dt)} s.")
    if bool(fall_rate * dt > 1):
        raise FloatingPointError(f"step {n}: the rain's fall speed crosses {_number(fall_rate * dt)} layers in a step "
                                 f"(t = {_number(n * dt)} s); reduce dt, now {_number(dt)} s, below "
                                 f"{_number(1 / fall_rate)} s.")
    if not bool(tracers_finite):
        raise FloatingPointError(f"step {n}: a passive tracer is not finite (t = {_number(n * dt)} s), but the other "
                                 "fields are: check state.air.tracers of the initial state.")


def run(state, config, params, column, dt, nsteps, *, save_every=None, check_every=200):
    """``nsteps`` steps of ``dt`` seconds from ``state``, as a ``climt_fv.driver.RunResult``: ``state``, the final one,
    and ``snapshots``, the states after every ``save_every`` steps, stacked. ``flux`` is empty.

    "cloudy" air is brought to saturation before the first step, as after every other.

    A NumPy state runs a Python loop, a JAX state a jitted scan; ``config`` is compiled in, and runs that differ only
    in ``params``, ``column`` or ``dt`` share the compiled code.

    ``jax.vmap`` of ``run`` over states or ``dt`` fails with a TracerBoolConversionError, because the checks before the
    first step need values. So does ``vmap`` over the parameters that a limit on ``dt`` depends on: ``tau``, ``e_ref``
    and ``planet.latent_ref`` in "dilute" and "full" air; all that ``cloud.condense`` takes in "cloudy" air; between
    plates ``viscosity`` and ``prandtl``; of ``cloud`` those of the fall speed; and of ``planet`` those of the sound
    speed (gas constants, heat capacities, ``t_ref``, ``p_ref``) and, in a hydrostatic run, ``g0`` and the column's
    ``p_top``. ``vmap`` over :func:`step` works for all of them.

    The tracers of ``state.air`` are first made one float64 array (n, nz, ny, nx).

    Raises ValueError before stepping for a state that is not of ``config``, for a tracer that is negative although its
    ``Transport`` has ``positive=True``, for a parameter out of the range that ``max_stable_dt`` gives, unless 0 <
    ``dt``, or for a ``dt`` above a limit of
    ``max_stable_dt(..., safety=1)``; and FloatingPointError if at a check, at step 0 and at least every ``check_every``
    steps, a field is not finite, a layer has no mass or no depth, or the rain falls more than a layer in a step.
    """
    driver.check_schedule(nsteps, save_every, check_every)
    _check(state, config)
    _check_params(config, params)
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {_number(dt)}")
    carried = passive.prepared(state.air.tracers, config.dycore.shape, positive=passive.positive(config.dycore.tracers))
    air = _balanced(state.air, config.dycore, air_planet(config.kind, params.planet), column)
    state = state._replace(air=air._replace(tracers=carried))
    if _KINDS[config.kind].clouds:
        given, state = state, _to_saturation(state, config, params, column)
        xp = namespace(state.air.mass, state.air.entropy)
        if not xp.all(xp.isfinite(state.air.entropy)) and bool(_health(xp, given, (params, column), (config,))[0]):
            raise FloatingPointError("step 0: the initial state is finite, but not once vapour and cloud have come to "
                                     "saturation: correct what cloud.condense returns")
    limits = _limits(state.air, config, params, column)
    exceeded = {name: limit for name, limit in limits.items() if dt > limit}
    if exceeded:
        named = "; ".join(f"the limit of {name} = {_number(limit)} s" for name, limit in exceeded.items())
        raise ValueError(f"dt = {_number(dt)} s exceeds {named}; use max_stable_dt(state, config, params, column)")
    return driver.run(_run_step, state, dt, nsteps, health=_health, guard=_guard, traced=(params, column),
                      static=(config,), save_every=save_every, check_every=check_every, health_takes_inputs=True)


def budget(before, after, config, params, column, time):
    """What is not accounted for between two states of a run, ``time`` seconds apart: {"energy": W/m2, "mass": kg/m2,
    "water": kg/m2}, box means of air and slab; with ``config.entropy`` also "entropy": W/m2/K.

    ``energy`` is the change of the energy of air and slab less the radiation, lid heat and work of the ledger, over
    ``time``: the error of the time step and, with acoustic sub-steps, what their off-centring removes. A dilute vapour
    counts ``latent_ref`` per kg of it in the energy, and dilute water has no weight, so none in ``mass``. ``mass`` and
    ``water`` are round-off. ``entropy`` is the change of the entropy of the air (``entropy.total``) less all exchange
    and production in the ledger, over ``time``: the error of the time step. The production is the change less the
    exchange, so a wrong exchange cancels: a small ``entropy`` checks the time integration and that no process is
    missing, not how the change splits into the two.
    """
    _check(before, config)
    _check(after, config)
    planet = air_planet(config.kind, params.planet)

    def held(state):
        air = _balanced(state.air, config.dycore, planet, column)
        total = dycore.totals(air, config.dycore, planet, column)
        xp = namespace(air.mass, *state.slab)
        energy = total.energy + xp.mean(state.slab.energy)
        if _KINDS[config.kind].dilute:
            energy = energy + params.planet.latent_ref * total.water[0]
        slab_water = xp.mean(state.slab.water)
        mass = total.mass + (slab_water if _KINDS[config.kind].water_weighs else 0.)
        return energy, mass, sum(total.water) + slab_water

    energy, mass, water = (b - a for a, b in zip(held(before), held(after)))
    supplied = (after.ledger.radiation - before.ledger.radiation
                + after.ledger.lid_heat - before.ledger.lid_heat
                + after.ledger.work - before.ledger.work)
    gaps = {"energy": (energy - supplied) / time, "mass": mass, "water": water}
    if config.entropy:
        booked = sum(end[name] - start[name]
                     for start, end in zip(before.ledger.entropy, after.ledger.entropy) for name in start)
        change = total_entropy(after.air, params, config.kind) - total_entropy(before.air, params, config.kind)
        gaps["entropy"] = (change - booked) / time
    return gaps
