"""The hydrostatic sphere core with its polar filter on the mass flux instead of the wind: the repair of
docs/sphere_gate.md, section 3, in the core's own terms (third-order faces, vapour, limiters). Prototype, not library code.

With S the filter, m the mass and c entropy or water per unit mass:

    mass flux       F = S(m u)               the core: m S(u)
    flux of c       S(m u face(S(c)))        the core: m S(u) face(c); both are F c if c is uniform
    acceleration    S(mass x all of it)      the core: S(pressure and turning) alone
    limiter         no cell gives more water than it holds, but in the filtered rows, where air crosses several cells
                    in a step, that holds for the row, and a flux along it mends cells that would become negative
    heat            the work that S withholds from the winds, summed over a row and spread over it by mass
"""

import jax
from climt_fv import angular_momentum as am
from climt_fv._xp import namespace
from climt_fv.dycore import sphere as core
from climt_fv.dycore.config import layer_mean, level_value, with_ends
from climt_fv.dycore.motion import by_height, by_mass
from climt_fv.dycore.thermo import gibbs
from climt_fv.integrate import ws_rk3

_west, _north, _to_cells = core._west, core._north, core._to_cells


def _mend(after):
    """The flux along each row (kg/s, on the west faces) after which no cell of ``after`` is negative: the row's
    positive cells pay in proportion to what they hold. 0 in rows without a negative cell."""
    xp = namespace(after)
    positive = xp.maximum(after, 0)
    whole, paid = xp.sum(after, -1, keepdims=True), xp.sum(positive, -1, keepdims=True)
    outflow = after - positive * xp.maximum(whole, 0) / xp.where(paid > 0, paid, 1.)
    flux = xp.cumsum(outflow, -1) - outflow                 # the outflow of cell i is flux[i + 1] - flux[i]
    return flux - xp.mean(flux, -1, keepdims=True)


def tendency(state, config, planet, column, *, room=None, spread=True, filter_tracers=True, by_row=True):
    """As ``core.tendency``. ``spread`` and ``filter_tracers`` False take one half of the repair away each,
    ``by_row`` False the limiter's exception for the filtered rows."""
    xp = namespace(state.mass, state.entropy, state.v, *state.water, *planet)
    rows = core.rows_of(config, planet)
    area, mass, v, S = rows.area, state.mass, state.v, rows.smooth
    at = core.air(state, planet, column)
    depth = at.z[:-1] - at.z[1:]
    u, cell = core.winds(state, config, planet)[0], mass * area
    m_u, m_v = am.u_mass(cell), am.v_mass(cell)

    F0, G0 = m_u * u / rows.dx, m_v * v / rows.dy                       # before the filter
    F, G_in = S(F0), S(G0)
    G = am.with_zeros(G_in)
    lost, down = core._exchange(F, G, area, column)
    mass_rate = -lost - (down[1:] - down[:-1])

    g_dry, *g_water = gibbs(at.T, at.p, planet)
    static = planet.g0 * layer_mean(at.z) + g_dry
    paid_x, paid_y, climb_z = F * (static - _west(static)), G_in * _north(static), static[1:] - static[:-1]
    rates, scheme = [], config.scalar_scheme
    slopes = (at.T, *(g - g_dry for g, _ in zip(g_water, state.water)))
    for n, (total, slope) in enumerate(zip((state.entropy, *state.water), slopes)):
        c, limiter = total / mass, config.limiters[n > 0]
        if filter_tracers:
            broad = S(c)
            J_x = S(F0 * core._face_x(broad, F0, scheme, limiter))
            J_y = S(G0 * core._face_y(broad, G0, scheme, limiter))
        else:
            J_x, J_y = F * core._face_x(c, F, scheme, limiter), G_in * core._face_y(c, G_in, scheme, limiter)
        levels = level_value(c, down[1:-1], scheme, limiter, positive_ends=n > 0 and limiter is not None)
        if n == 0:
            levels = by_height(levels, c, depth, limiter)
        elif limiter is not None and room is not None:
            held_now, sink = room[n - 1] * area, down[1:-1] * levels * area
            narrow = by_row * (abs(config.latitudes) > config.lat_cut)[:, None]
            cut = core._no_more_than(held_now, J_x * (1 - narrow), J_y, sink)
            J_x, J_y, levels = J_x * cut[0], J_y * cut[1], levels * cut[2]
            sink = with_ends(sink * cut[2])
            J_x = J_x + narrow * _mend(held_now - am.outflow(J_x, am.with_zeros(J_y)) - (sink[1:] - sink[:-1]))
        paid_x = paid_x + J_x * (slope - _west(slope))
        paid_y = paid_y + J_y * _north(slope)
        climb_z = climb_z + levels * (slope[1:] - slope[:-1])
        sinking = with_ends(down[1:-1] * levels)
        rates.append(-am.outflow(J_x, am.with_zeros(J_y)) / area - (sinking[1:] - sinking[:-1]))

    flow = am.advect(cell, u, v, F, G, planet.omega, rows, config.upwind)
    a_down, removed_u = core._carry_u_down(u, am.u_mass(down * area)[1:-1], planet.omega, rows, config)
    v_down, removed_v = core._carry_down(v, am.v_mass(down * area)[1:-1], config)
    removed = flow.removed + _to_cells(layer_mean(with_ends(removed_u)), layer_mean(with_ends(removed_v)))

    column_force = at.p * depth
    on_slope = .5 * (at.p_i + _west(at.p_i)) * (at.z - _west(at.z))
    force_x = (column_force - _west(column_force) + on_slope[1:] - on_slope[:-1]) / am.u_mass(mass)
    on_slope_y = am.v_mass(at.p_i) * _north(at.z)
    force_y = (_north(column_force) + on_slope_y[1:] - on_slope_y[:-1]) / am.v_mass(mass)
    torque, push = -m_u * force_x / rows.dlam, flow.turning - m_v * force_y / rows.dy

    # what the winds should gain from the flow as it is, and what the filtered acceleration gives them
    moved_a, moved_v = flow.angular_momentum + a_down, flow.v_momentum + v_down
    from_mass = rows.R * (u + planet.omega * rows.R) * am.u_mass(mass_rate * area)      # what is left at fixed velocity
    new_a, new_v = S(moved_a + torque - from_mass) + from_mass, S(moved_v + push)
    held_x = (u * (moved_a - new_a) + F * rows.dx / m_u * torque) / rows.R
    held_y = v * (moved_v - new_v) + G_in * rows.dy / m_v * push
    held = _to_cells(held_x, held_y)
    if spread:
        held = xp.sum(held, axis=-1, keepdims=True) * cell / xp.sum(cell, axis=-1, keepdims=True)

    unpaid = _to_cells(paid_x - F * force_x, paid_y - G_in * force_y)
    heat = (removed + held - unpaid) / area - by_mass(down[1:-1] * climb_z, mass)
    rates[0] = rates[0] + heat / at.T
    new = core.SphereState(mass_rate, new_a / area, new_v / m_v, rates[0], tuple(rates[1:]))
    return new, core.Report(F, G, down, heat, removed / area, -xp.sum(on_slope[-1] * area) / rows.dlam)


FORMS = {"wind": core.tendency, "flux": tendency,
         "flux, heat left beside the edges": lambda *a, **k: tendency(*a, spread=False, **k),
         "flux, tracers not filtered": lambda *a, **k: tendency(*a, filter_tracers=False, **k),
         "flux, limiter by cell": lambda *a, **k: tendency(*a, by_row=False, **k)}


def advance(state, form, config, planet, column, dt, steps):
    """The state after ``steps`` RK3 steps, as in ``core.step``."""
    def one(state, _):
        room = tuple(water / dt for water in state.water)
        return ws_rk3(state, lambda y: FORMS[form](y, config, planet, column, room=room), dt)[0], None
    return jax.lax.scan(one, state, None, length=steps)[0]
