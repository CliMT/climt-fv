"""The entropy budget of the compressible Bénard box: what each process brings from outside and what it produces.

The entropy of the air is the state's ``entropy`` plus what that leaves out: the mixing of dry air and vapour and the
constant of the vapour. For every process of :func:`climt_fv.benard.physics.physics`

    change of entropy = entropy brought from outside + production

The change and what comes from outside are computed; the production is what is left. The motion gives two more
productions: "scheme: returned heat", the heat that the dycore returns over T, and "scheme: mixing", the rest of its
change, of either sign. Design, section 6.1.

In "cloudy" air "condensation" is no process of the step but what follows it: its production is the difference of
:func:`total` across it, which the box books, and :func:`terms` has 0 for it.

For all but dilute air, whose budget is not closed (design, choice 9). Arrays are (level, y, x), level 0 at
the top. No function divides by the vapour, which transport can leave slightly negative: there it counts as none, and
its logarithm is that of _SHARE_FLOOR. In such cells this floor sets the size of "scheme: mixing" and of "rain
evaporating", and it can set the sign of the first.
"""

from typing import Any, NamedTuple

from climt_fv import dycore
from climt_fv.benard.physics import (_KINDS, _balanced, _check_waters, _layers, physics, saturation_pressure,
                                     slab_temperature)
from climt_fv.dycore import namespace

_SCHEME = ("scheme: returned heat", "scheme: mixing")
_DILUTE = 'the entropy budget of dilute air is not closed (design, choice 9): use kind="dry", "full" or "cloudy"'
# The smallest share of the molecules whose logarithm is taken. It is far below the round-off of a share (1e-16), so a
# vapour that the run carries is not changed by it, and only none or less is: there the air counts as very dry, and what
# evaporates into it produces, as the second law needs.
_SHARE_FLOOR = 1e-20


class Entropy(NamedTuple):
    """{process: W/m2/K, box means}, the processes those of ``physics``; in a ledger their time integrals, J/m2/K."""

    exchange: Any       # brought from outside; 0 where a process brings none
    production: Any     # produced; with "scheme: returned heat" and "scheme: mixing"


def _zeros(config):
    """The :class:`Entropy` of nothing for a run of the ``BoxConfig`` ``config``, whose air is not dilute."""
    air = _KINDS[config.kind]
    names = ("radiation", *(("condensation",) if air.waters else ()),
             *(("cloud to rain",) if air.clouds else ()),
             *(("rain evaporating", "falling rain") if air.rains else ()), "sensible heat", "friction",
             *(("imposed wind",) if config.imposed_wind else ()), *(("evaporation",) if air.waters else ()))
    return Entropy({name: 0. for name in names}, {name: 0. for name in (*names, *_SCHEME)})


def _log(share):
    """ln of a share of the molecules, at least _SHARE_FLOOR; with a finite gradient under JAX."""
    xp = namespace(share)
    return xp.log(xp.maximum(share, _SHARE_FLOOR))


def _slopes(air, params):
    """(by mass, by each water): derivatives of a layer's entropy, J/kg/K; that by the state's ``entropy`` is 1.

    The entropy is homogeneous of degree 1 in mass, ``entropy`` and water, so their products with these add up to it.
    """
    planet = params.planet
    xp = namespace(air.mass, *air.water, params.e_ref, *planet)
    R, _ = dycore.thermo.mixture(air.mass, air.water, planet)
    q = [w / air.mass for w in air.water]
    if q:
        # R of the gas without negative vapour: with that in it, these would not be the derivatives of ``total`` there.
        R = R + xp.maximum(-q[0], 0.) * planet.r_vap
    by_mass = -planet.r_dry * _log((1 - sum(q)) * planet.r_dry / R)
    if not q:
        return by_mass, ()
    constant = planet.latent_ref / planet.t_ref + planet.r_vap * xp.log(params.e_ref / planet.p_ref)
    vapour = -planet.r_vap * _log(q[0] * planet.r_vap / R) + constant
    return by_mass, (vapour - by_mass, *(-by_mass for _ in q[1:]))      # the vapour first, then what is liquid


def total(air, params, kind):
    """Box mean of the entropy of the air (a ``DycoreState``) of ``kind``, J/m2/K. Raises ValueError for dilute air and
    for air without the waters of ``kind``."""
    if _KINDS[kind].dilute:
        raise ValueError(_DILUTE)
    _check_waters(air, kind)
    xp = namespace(air.mass, air.entropy, *air.water, params.e_ref, *params.planet)
    by_mass, by_water = _slopes(air, params)
    layers = by_mass * air.mass + air.entropy + sum(x * w for x, w in zip(by_water, air.water, strict=True))
    return xp.mean(xp.sum(layers, axis=0))


def _from_sources(air, slab, out, ground, config, params, column):
    """``terms`` for a balanced ``air`` whose ``physics`` over ``slab`` gave ``out`` and ``ground``. Passive tracers
    have no entropy here."""
    air = air._replace(tracers=())
    xp = namespace(air.mass, air.entropy, *air.water, *slab, *ground, *params, *params.planet)
    planet = params.planet
    by_mass, by_water = _slopes(air, params)
    slope = dycore.energy.slopes(air, config.dycore, planet, column)
    T = slope.entropy

    def mean(f):
        return xp.mean(xp.sum(f, axis=0))

    def change(mass, entropy, water):
        return mean(by_mass * mass + entropy + sum(x * w for x, w in zip(by_water, water, strict=True)))

    exchange = {name: 0. for name in out}
    if _KINDS[config.kind].clouds:
        exchange["condensation"] = 0.
    exchange["radiation"] = mean(out["radiation"].energy / T)
    if config.surface == "plates":
        exchange["sensible heat"] = (xp.mean(-ground.energy) / params.t_ground
                                     + xp.mean(ground.lid_heat) / params.t_lid)
    else:
        T_s = slab_temperature(slab, config.kind, params, air.z[-1]) if config.surface == "slab" else params.t_ground
        exchange["sensible heat"] = mean(out["sensible heat"].energy / T_s)
    if _KINDS[config.kind].rains:
        # Rain leaves with the temperature of the lowest layer.
        exchange["falling rain"] = -xp.mean(ground.rain * planet.cp_cond * xp.log(T[-1] / planet.t_ref))
    if _KINDS[config.kind].waters:
        def of_vapour(T, e):
            return (planet.cp_vap * xp.log(T / planet.t_ref) - planet.r_vap * xp.log(e / params.e_ref)
                    + planet.latent_ref / planet.t_ref)

        # Vapour arrives at the ground's temperature, saturated there. Dew leaves as it was in the lowest layer, where
        # its pressure is then above that at the ground, so never 0.
        dew = ground.evaporation < 0
        e = xp.where(dew, _layers(air, config.kind, params).e[-1], params.e_ref)
        brought = xp.where(dew, of_vapour(T[-1], e),
                           of_vapour(T_s, saturation_pressure(T_s, config.kind, params)))
        exchange["evaporation"] = xp.mean(ground.evaporation * brought)

    production = {"condensation": 0.} if _KINDS[config.kind].clouds else {}
    for name, one in out.items():
        rates = dycore.sources.source_rates(one, air, slope, config.dycore)
        production[name] = change(one.mass, rates.entropy, one.water) - exchange[name]

    # The motion: the whole tendency less what the sources hold.
    everything = dycore.sources.add(*out.values())
    held = dycore.sources.source_rates(everything, air, slope, config.dycore)
    rates, heat = dycore.tendency(air, config.dycore, planet, column, everything)
    moved = change(rates.mass - everything.mass, rates.entropy - held.entropy,
                   [a - b for a, b in zip(rates.water, held.water)])
    returned = mean(heat / T)
    production.update(zip(_SCHEME, (returned, moved - returned)))
    return Entropy(exchange, production)


def terms(state, config, params, column, dt):
    """The :class:`Entropy` (W/m2/K) of the processes and the motion at ``state``, a ``BoxState`` of the ``BoxConfig``
    ``config``; ``dt`` is the step that the processes are taken for. Raises ValueError for dilute air and for air
    without the waters of ``config.kind``."""
    if _KINDS[config.kind].dilute:
        raise ValueError(_DILUTE)
    _check_waters(state.air, config.kind)
    air = _balanced(state.air, config.dycore, params.planet, column)
    out, ground = physics(air, state.slab, dt, config.kind, config.surface, config.dycore, params, config.cloud,
                          config.imposed_wind)
    return _from_sources(air, state.slab, out, ground, config, params, column)
