"""Prototype: Wicker-Skamarock RK3 with acoustic sub-steps for the non-hydrostatic box (docs/acoustic_substeps.md).

A stage starts from the state y at the start of the step and adds up sub-steps of

    dy/dt = F(y*) + L (y - y*),

F the whole tendency of the package at the stage's state y*, L the terms of F that carry sound, linearised about y*:

    wind      the pressure force of the departures of p, z and mass
    mass, entropy, water    the fluxes face mass* x (u - u*) with the face values that F used, the exchange between
                            layers that these fluxes need, and the heat that both return (it is linear in the wind
                            at rest too: held with the slow terms it makes sound grow)
    z         w - w*, and what those fluxes do to the heights
    w         minus the departure of the lift, (dp + (g - lift*) dm)/m

Each sub-step takes the wind forward, everything the fluxes move with the new wind, then w and z together, implicit in
the vertical (one tridiagonal system per column). ``offcentre`` = 0 is the trapezoidal rule, 1 backward Euler.
``damping`` extrapolates the pressure that drives the wind, p + damping (p - p of the sub-step before), which damps the
divergence. The waters are carried like the entropy. No hydrostatic switch, no processes.
"""

from typing import NamedTuple

import jax
import numpy as np

from climt_fv._xp import namespace, tree_map
from climt_fv.dycore import motion as M
from climt_fv.dycore.config import ahead, behind, face_mean, with_ends, with_ground
from climt_fv.dycore.energy import slopes
from climt_fv.dycore.sources import source_rates
from climt_fv.dycore.state import DycoreState, interface_mass
from climt_fv.dycore.thermo import mixture, pressure_temperature
from climt_fv.integrate import ws_rk3_substeps


class Frozen(NamedTuple):
    """What the sub-steps need from the stage's state."""

    state: object
    face_mass: tuple
    carried: list       # face values of entropy and waters
    p: object
    T: object
    lift: object
    ground: object      # pressure at the ground
    by_mass: object     # dp / d(mass), entropy, waters and depth
    by_entropy: object
    by_water: tuple
    by_depth: object
    unpaid_along: list  # work per unit mass that the fluxes do and no force pays for, J/kg, ahead and downward
    unpaid_down: object


def minus(a, b):
    return tree_map(lambda x, y: x - y, a, b)


def frozen(s, config, planet, column, mass_source=0.):
    xp, depth = namespace(s.mass, s.z), s.z[:-1] - s.z[1:]
    p, T = pressure_temperature(s.mass, s.entropy, s.water, depth, planet)
    slope = slopes(s, config, planet, column)
    fluxes, _ = M._mass_fluxes(s, mass_source + 0 * s.mass, config.geometry, column)
    for_entropy, for_water = config.limiters
    carried = [M._transport(s.entropy, s.mass, fluxes, config, for_entropy, depth)]
    carried += [M._transport(q, s.mass, fluxes, config, for_water, positive_ends=for_water is not None)
                for q in s.water]
    lift = slope.z[:-1] / interface_mass(s.mass)
    along, between = M._workless_force(s, slope, carried, config)
    more_along, more_between = M._force_of_moving_heights(s.z, lift, config.geometry)
    force = M._pressure_force(p, s.mass, s.z, slope, fluxes.face_mass, config.geometry, column)
    unpaid = [a + b - c for a, b, c in zip(along, more_along, force)]
    R, cp = mixture(s.mass, s.water, planet)
    cv = cp - R
    volume = xp.log(R * planet.t_ref * s.mass / (planet.p_ref * depth))
    # cv dln p = d(entropy/mass) + dcp volume + cp (dR/R + dm/m - dd/d) - ln(p/p_ref) dcv
    R_more = planet.r_vap - planet.r_dry, -planet.r_dry
    cp_more = planet.cp_vap - planet.cp_dry, planet.cp_cond - planet.cp_dry
    each = [c * volume + cp * r / R - xp.log(p / planet.p_ref) * (c - r) for r, c in zip(R_more, cp_more)]
    scale = p / cv / s.mass
    by_water = tuple(scale * e for e, _ in zip(each, s.water))
    q_part = sum(e * q / s.mass for e, q in zip(each, s.water))
    return Frozen(s, fluxes.face_mass, carried, p, T, lift, slope.z[-1],
                  scale * (cp - s.entropy / s.mass - q_part), scale, by_water, -p * cp / cv / depth,
                  unpaid, between + more_between)


def pressure_departure(f, d):
    """Linear departure of p for the departures ``d`` of the state."""
    return (f.by_mass * d.mass + f.by_entropy * d.entropy + sum(b * q for b, q in zip(f.by_water, d.water))
            + f.by_depth * (d.z[:-1] - d.z[1:]))


def wind_departure_rate(f, d, p, lattice, planet, column):
    """Acceleration of the wind by the departures; ``p`` is that of the pressure."""
    s = f.state
    xp = namespace(p, d.z)
    m, pair = s.mass, s.mass[1:] + s.mass[:-1]
    on = M._interface_pressure(f.p, m, column.p_top, f.ground)
    between = (m[1:] * p[:-1] + m[:-1] * p[1:]
               + (f.p[1:] - on[1:-1]) * d.mass[:-1] + (f.p[:-1] - on[1:-1]) * d.mass[1:]) / pair
    on_departure = xp.concatenate([0 * p[:1], between, (p[-1] + .5 * planet.g0 * d.mass[-1])[None]])
    push = p * (s.z[:-1] - s.z[1:]) + f.p * (d.z[:-1] - d.z[1:])
    out = []
    for m_face, shift in zip(f.face_mass, lattice.shifts):
        slope = (face_mean(on_departure, shift) * (s.z - behind(s.z, shift))
                 + face_mean(on, shift) * (d.z - behind(d.z, shift)))
        out.append(-(push - behind(push, shift) + slope[1:] - slope[:-1]) / m_face / lattice.distance)
    return out


def moved_by(f, wind, config, planet, column):
    """(rates of mass, entropy, waters and z without w; mass fluxes across the faces) by the departure of the wind."""
    lattice, s = config.geometry, f.state
    fluxes, mass = M._mass_fluxes(s._replace(wind=wind), 0 * s.mass, lattice, column)
    carried, rates = [], []
    for c in f.carried:
        down = fluxes.down * with_ends(c.levels)
        exchange = -(down[1:] - down[:-1])
        carried.append(c._replace(exchange=exchange))
        rates.append(exchange - M.divergence([a * v for a, v in zip(fluxes.across, c.faces)], lattice))
    balanced, _ = M._exchange_of_heights(s, fluxes, carried, f.p, f.T, f.lift, planet)
    across = [interface_mass(a) for a in fluxes.across]
    z = M._advect_centred(s.z[:-1], across, lattice) / interface_mass(s.mass) + balanced
    heat = -M._by_mass(fluxes.down[1:-1] * f.unpaid_down, s.mass)
    for flux, work, shift in zip(fluxes.across, f.unpaid_along, lattice.shifts):
        lost = lattice.per_area * flux * work
        heat = heat - .5 * (lost + ahead(lost, shift))
    return mass, rates[0] + heat / f.T, tuple(rates[1:]), z, fluxes.across


def tridiagonal(below, diagonal, above, right):
    """x of below x[k-1] + diagonal x[k] + above x[k+1] = right, along axis 0."""
    if isinstance(right, np.ndarray):
        c, x = np.empty_like(right), np.empty_like(right)
        for k in range(len(right)):
            pivot = diagonal[k] - (below[k] * c[k - 1] if k else 0.)
            c[k], x[k] = above[k] / pivot, (right[k] - (below[k] * x[k - 1] if k else 0.)) / pivot
        for k in range(len(right) - 2, -1, -1):
            x[k] -= c[k] * x[k + 1]
        return x

    def down(carry, row):
        c, r = carry
        lo, di, up, b = row
        pivot = di - lo * c
        new = up / pivot, (b - lo * r) / pivot
        return new, new
    zero = 0 * right[0]
    _, (c, r) = jax.lax.scan(down, (zero, zero), (below, diagonal, above, right))
    _, x = jax.lax.scan(lambda x, row: (row[1] - row[0] * x,) * 2, zero, (c, r), reverse=True)
    return x


def sub_step(y, before, slow, f, dtau, config, planet, column, offcentre, damping):
    """(y, p, mass fluxes) after ``dtau``; ``before`` is the pressure departure at the sub-step before this one."""
    s, lattice = f.state, config.geometry
    d = minus(y, s)
    p = pressure_departure(f, d)
    pushes = wind_departure_rate(f, d, p + damping * (p - before), lattice, planet, column)
    wind = tuple(u + dtau * (a + b) for u, a, b in zip(y.wind, slow.wind, pushes))

    mass, entropy, water, z, across = moved_by(f, tuple(u - v for u, v in zip(wind, s.wind)), config, planet, column)
    mass = y.mass + dtau * (slow.mass + mass)
    entropy = y.entropy + dtau * (slow.entropy + entropy)
    water = tuple(q + dtau * (a + b) for q, a, b in zip(y.water, slow.water, water))

    xp = namespace(mass)
    # w = right + dtau new x (-lift of z), z = free + dtau new x w
    new = .5 * (1 + offcentre)
    m = interface_mass(s.mass)
    free = y.z + dtau * (slow.z + with_ground(z + (1 - new) * y.w - s.w))
    d_new = DycoreState(wind, mass - s.mass, entropy - s.entropy, tuple(a - b for a, b in zip(water, s.water)),
                        free - s.z, y.w)

    def lift(p, mass):
        above = xp.concatenate([0 * p[:1], p[:-1]])
        return (above - p + (planet.g0 - f.lift) * interface_mass(mass)) / m
    right = y.w + dtau * (slow.w - (1 - new) * lift(p, d.mass) - new * lift(pressure_departure(f, d_new), d_new.mass))
    stiff = -(dtau * new)**2 * f.by_depth
    stiff_above = xp.concatenate([0 * stiff[:1], stiff[:-1]])
    below_next = xp.concatenate([stiff[:-1], 0 * stiff[:1]])       # w is 0 at the ground
    w = tridiagonal(-stiff_above / m, 1 + (stiff_above + stiff) / m, -below_next / m, right)
    z = free + dtau * new * with_ground(w)
    return DycoreState(wind, mass, entropy, water, z, w), p, across


def whole_rate(s, config, planet, column, mass_source=0.):
    return M.motion(s, slopes(s, config, planet, column), mass_source + 0 * s.mass, config, planet, column)[0]


def stage(y, at, dtau, count, config, planet, column, offcentre, damping, mass_source, held):
    """``count`` sub-steps from ``y`` with the slow terms and the linearisation of the state ``at``."""
    slow, f = whole_rate(at, config, planet, column, mass_source), frozen(at, config, planet, column, mass_source)
    if held is not None:
        slow = tree_map(lambda a, b: a + b, slow, held)
    before = pressure_departure(f, minus(y, at))

    def body(carry, _):
        y, p, _ = sub_step(*carry, slow, f, dtau, config, planet, column, offcentre, damping)
        return (y, p), None
    return jax.lax.scan(body, (y, before), None, length=count)[0][0]


def step(y, config, planet, column, dt, n, offcentre=.1, damping=.1, sources=None):
    """One step of ``dt`` with ``n`` sub-steps in the last stage; ``sources`` are held over it."""
    mass_source, held, at = 0., None, y
    if sources is not None:
        mass_source, held = sources.mass, source_rates(sources, y, slopes(y, config, planet, column), config)
    for count, fraction in ws_rk3_substeps(n):
        at = stage(y, at, fraction * dt, count, config, planet, column, offcentre, damping, mass_source,
                   held)
    return at
