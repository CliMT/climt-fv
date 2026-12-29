"""The simple physics of Reed and Jablonowski (2012, JAMES 4, M04001) on the C grid of the hydrostatic sphere.

Large-scale condensation that rains out at once, surface fluxes of momentum, heat and vapour, and an implicit boundary
layer, one after the other. The formulas and constants are those of climt's ``SimplePhysics``, a port of the DCMIP
Fortran, and on columns with the winds at the centres ``columns`` gives its numbers.

As in the paper, a layer keeps its mass: the vapour that leaves or enters is replaced by dry air. So the budgets of
dry air and energy do not close by this physics; rain that takes its mass along is in
``climt_fv.dycore.sphere_sources``. The winds are mixed on their own faces with the means of the two cells'
coefficients, in flux form: mixing keeps each column's angular momentum, and only the drag at the surface takes it."""

from typing import Any, NamedTuple

from ... import angular_momentum as am
from ... import tracers
from ..._xp import namespace
from ...diffusion import column_diffusion
from ..sphere import air, rows_of, winds
from ..thermo import sigma


class SimplePhysics(NamedTuple):
    """Parameters; the defaults are the paper's, by way of climt's port. Traced under JAX."""

    sea: float = 302.15             # temperature of the sea, K
    latent: float = 2.5e6           # J/kg
    c_heat: float = .0011           # exchange coefficient of heat and vapour
    c_drag_0: float = .0007
    c_drag_1: float = .000065       # s/m
    c_drag_max: float = .002        # from 20 m/s on
    p_mixed: float = 85000.         # top of the boundary layer, Pa
    p_decay: float = 10000.         # decay of the diffusivity above it, Pa


class Mixing(NamedTuple):
    exchange: Any   # dt x conductance between the layers for momentum, kg/m2, on the nz - 1 interfaces
    drag: Any       # dt x C_d |v| / height of the lowest layer's middle
    heat: Any = None    # as ``exchange``, for heat, vapour and all that the air carries


def _solve(mass, exchange, x):
    """x after an implicit step of mixing: mass (x' - x) = differences of exchange x differences of x'."""
    nothing = namespace(mass, exchange, x).zeros((x.shape[0] + 1, *x.shape[1:]))
    return column_diffusion(x, mass, exchange, nothing, 1.)[0]


def _surface_saturation(p_s, sea, eps):
    """Buck (1981) over water, kg/kg."""
    xp = namespace(p_s, sea)
    e = (1.0007 + 3.46e-8 * p_s) * 611.21 * xp.exp(17.966 * (sea - 273.) / (247.15 + (sea - 273.)))
    return eps * e / (p_s - .378 * e)


def columns(speed, T, q, p, p_i, dt, planet, physics):
    """(T, q, :class:`Mixing`, rain in kg/m2/s) after ``dt`` seconds; level 0 at the top. ``speed`` is
    that of the wind in the lowest layer."""
    xp = namespace(speed, T, q, p, p_i, *planet, *physics)
    eps, g, cp, gas, latent = planet.r_dry / planet.r_vap, planet.g0, planet.cp_dry, planet.r_dry, physics.latent
    dp = p_i[1:] - p_i[:-1]
    height = gas / g * T[-1] * (1 + (1 / eps - 1) * q[-1]) * .5 * xp.log(p_i[-1] / p_i[-2])

    saturated = eps * 610.78 / p * xp.exp(-latent / planet.r_vap * (1 / T - 1 / 273.16))
    condensed = xp.maximum(0., q - saturated) / (1 + latent / cp * eps * latent * saturated / (gas * T**2))
    T, q = T + latent / cp * condensed, q - condensed
    rain = xp.sum(condensed * dp, axis=0) / g / dt

    c_drag = xp.where(speed < 20., physics.c_drag_0 + physics.c_drag_1 * speed, physics.c_drag_max)
    warm = physics.c_heat * speed * dt * p[-1] * g / (gas * T[-1] * dp[-1])
    T = xp.concatenate([T[:-1], (T[-1] + warm * (physics.sea - T[-1]))[None]])
    wet = physics.c_heat * speed * dt * p[-1] * g / (gas * T[-1] * dp[-1])
    q = xp.concatenate([q[:-1], (q[-1] + wet * (_surface_saturation(p_i[-1], physics.sea, eps) - q[-1]))[None]])

    inner = p_i[1:-1]
    decay = xp.where(inner >= physics.p_mixed, 1., xp.exp(-((physics.p_mixed - inner) / physics.p_decay)**2))
    density = inner / (gas * .5 * (T[1:] + T[:-1]))
    exchange = dt * g * density**2 * decay * speed * height / (p[1:] - p[:-1])
    exner = (p / 1e5)**(gas / cp)
    heat = physics.c_heat * exchange
    T = exner * _solve(dp / g, heat, T / exner)
    q = _solve(dp / g, heat, q)
    return T, q, Mixing(c_drag * exchange, c_drag * speed * dt / height, heat), rain


def mix_wind(mass, mixing, wind):
    """Drag on the lowest layer, then mixing."""
    xp = namespace(mass, *mixing, wind)
    wind = xp.concatenate([wind[:-1], (wind[-1] / (1 + mixing.drag))[None]])
    return _solve(mass, mixing.exchange, wind)


def mix_amount(mass, mixing, amount):
    """The mixing of an ``amount`` per area that the air carries, such as condensate. Nothing crosses the ground, so
    each column keeps its amount; what has the same share of the mass in all layers stays as it is."""
    return mass * _solve(mass, mixing.heat, amount / mass)


def forcing(physics=SimplePhysics()):
    """The physics as ``climt_fv.dycore.sphere.run`` takes it. Make it once per run: a new function compiles anew.

    It works on the first of the state's waters, the vapour, and raises ValueError if there is none. A
    condensate is only mixed: it neither rains nor evaporates, and its heat capacity goes with it. Tracers are mixed in
    the same way. The planet of its
    thermodynamics is ``cases.sphere.CYCLONE_PLANET``."""

    def apply(state, dt, config, planet, column):
        if not state.water:
            raise ValueError("the simple physics needs vapour, but the state has no water: give it water=(vapour,)")
        xp = namespace(*state[:4], *state.water, *column, *planet, *physics)
        at, R = air(state, planet, column), rows_of(config, planet).R
        u, v = winds(state, config, planet)
        ends = am.with_zeros(v[-1])                             # squares of the winds, as in the kinetic energy
        square = .5 * (u[-1]**2 + xp.roll(u[-1], -1, -1)**2 + ends[1:]**2 + ends[:-1]**2)
        moving = square > 0                                     # the root has no finite gradient at 0
        speed = xp.where(moving, xp.sqrt(xp.where(moving, square, 1.)), 0.)
        T, q, mixing, _ = columns(speed, at.T, state.water[0] / state.mass, at.p, at.p_i, dt, planet, physics)
        m_u, m_v = am.u_mass(state.mass), am.v_mass(state.mass)
        u = mix_wind(m_u, Mixing(*(am.u_mass(c) for c in mixing)), u)
        v = mix_wind(m_v, Mixing(*(am.v_mass(c) for c in mixing)), v)
        water = (state.mass * q, *(mix_amount(state.mass, mixing, w) for w in state.water[1:]))
        mixed = tracers.each(lambda amount: mix_amount(state.mass, mixing, amount), state.tracers)
        return state._replace(angular_momentum=m_u * R * (u + planet.omega * R), v=v, water=water, tracers=mixed,
                              entropy=state.mass * sigma(T, at.p, state.mass, water, planet))

    return apply
