"""Prototype of the hydrostatic dycore on the sphere, written to become ``climt_fv/dycore/sphere.py``.

The horizontal transport of mass and momentum is ``climt_fv.angular_momentum``, unchanged; the column is the box's
(``climt_fv.dycore``). Shallow atmosphere, explicit steps, NumPy and JAX. Level 0 is at the top, row 0 in the south.

Every work that a flux does and no force pays for goes back to the air as heat, so energy is exact in space, and
angular momentum in space and time but for the push of the ground.
"""

import functools
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from climt_fv import angular_momentum as am
from climt_fv import driver
from climt_fv._xp import namespace
from climt_fv.dycore.config import _LIMITERS, layer_mean, level_value, with_ends
from climt_fv.dycore.motion import _by_height, _by_mass
from climt_fv.dycore.thermo import balanced_temperature, enthalpies, gibbs, mixture, sigma
from climt_fv.grids import LatLonGrid
from climt_fv.integrate import ws_rk3
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import HALO, SCHEMES, edge_pairs


@functools.lru_cache(maxsize=32)
def _grid(rows, columns):
    """The grid of radius 1. One object per shape: the polar filter keeps its response by the grid's identity."""
    lat = -np.pi / 2 + (np.arange(rows) + .5) * np.pi / rows
    return LatLonGrid.from_latitudes(np.degrees(lat), columns, radius=1.)


@dataclass(frozen=True)
class SphereConfig:
    """Shape and scheme choices; static under ``jit``. ``columns`` is even: a row is continued across the pole.

    ``upwind`` scales the damping part of the winds' face values. ``force_v`` is "energy", the pressure force on v
    whose work the fluxes do exactly, or "flux", a difference of face values as on u, with the difference as heat.

    ``limiter`` is that of the box's ``DycoreConfig``: None, "monotone", "colella_sekora", which spares smooth peaks, or a
    pair of these, one for entropy and one for the waters. The default limits the waters alone. With either limiter for the
    waters a step also takes no more out of a cell than was there at its start, so that no water becomes negative."""

    levels: int
    rows: int
    columns: int
    upwind: float = 1.
    scalar_scheme: str = "upwind3"
    limiter: str | tuple = (None, "monotone")
    lat_cut: float = np.pi / 4
    force_v: str = "flux"
    return_heat: bool = True        # False is for negative controls: energy leaks

    def __post_init__(self):
        for name, least in (("levels", 4), ("rows", 4), ("columns", 4)):
            value = getattr(self, name)
            if isinstance(value, bool) or value != int(value) or value < least:
                raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.columns % 2:
            raise ValueError(f"columns must be even, so that a row goes on half way around beyond a pole; got {self.columns}")
        if not 0 <= self.upwind <= 1:
            raise ValueError(f"upwind must lie between 0 (centred) and 1 (third-order upwind), got {self.upwind!r}")
        if self.scalar_scheme not in SCHEMES or self.scalar_scheme == "weno5js":
            raise ValueError(f"scalar_scheme must be one of {[s for s in SCHEMES if s != 'weno5js']}, "
                             f"got {self.scalar_scheme!r}")
        if isinstance(self.limiter, list):
            object.__setattr__(self, "limiter", tuple(self.limiter))
        if len(self.limiters) != 2 or any(name not in _LIMITERS for name in self.limiters):
            raise ValueError(f"limiter must be one of {_LIMITERS} or a pair of them, for entropy and for the waters, got "
                             f"{self.limiter!r}")
        if not 0 < self.lat_cut <= np.pi / 2:
            raise ValueError(f"lat_cut must lie in (0, pi/2] radians, got {self.lat_cut!r}")

    @property
    def limiters(self):
        """The names of the limiters of (entropy, waters)."""
        return self.limiter if isinstance(self.limiter, tuple) else (self.limiter, self.limiter)

    @property
    def grid(self):
        return _grid(self.rows, self.columns)

    @property
    def latitude_edges(self):
        """Latitudes of the row edges between the poles, radians."""
        return self.grid.lat_edges[1:-1]

    @property
    def shape(self):
        return self.levels, self.rows, self.columns


class Column(NamedTuple):
    p_top: Any      # pressure at the lid, Pa
    shares: Any     # share of each layer in a change of the column's mass, (nz, 1, 1)
    ground: Any     # height of the ground, m, () or (ny, nx)


class State(NamedTuple):
    """Per unit area; traced under JAX."""

    mass: Any               # kg/m2
    angular_momentum: Any   # mass of a u-cell times R (u + Omega R), on the west faces, kg/s
    v: Any                  # on the row edges between the poles, (nz, ny - 1, nx), m/s
    entropy: Any            # mass x sigma, J/K/m2
    water: tuple = ()       # kg/m2


class Air(NamedTuple):
    """What hydrostatic balance gives."""

    p: Any      # in the layers, Pa
    p_i: Any    # on the nz + 1 interfaces, Pa
    T: Any      # K
    z: Any      # of the interfaces, m


class Report(NamedTuple):
    """What a tendency knows besides the rates."""

    F: Any          # eastward mass flux through the west faces, kg/s
    G: Any          # northward through all row edges, kg/s
    down: Any       # downward through the interfaces, kg/m2/s
    heat: Any       # returned to the air, W/m2 per layer
    removed: Any    # the part of it that is kinetic energy removed by the upwind faces, W/m2 per layer
    torque: Any     # push of the ground on the air, N m


# ------------------------------------------------------------------ state


def rows_of(config, planet):
    return am.Rows.of(config.grid, planet.radius, config.lat_cut)


def from_winds(mass, u, v, T, water, config, planet, column):
    """The state of layers of ``mass`` (kg/m2) with winds on the faces and temperatures ``T`` (K)."""
    xp = namespace(mass, u, v, T, *water)
    R = rows_of(config, planet).R
    p_i = interface_pressure(mass, planet, column)
    s = sigma(T, .5 * (p_i[1:] + p_i[:-1]), mass, water, planet)
    return State(xp.asarray(mass), am.u_mass(mass) * R * (u + planet.omega * R), xp.asarray(v), mass * s, tuple(water))


def wind_u(state, config, planet):
    R = rows_of(config, planet).R
    return state.angular_momentum / (am.u_mass(state.mass) * R) - planet.omega * R


def interface_pressure(mass, planet, column):
    xp = namespace(mass, column.p_top, planet.g0)
    return column.p_top + planet.g0 * xp.concatenate([xp.zeros_like(mass[:1]), xp.cumsum(mass, axis=0)])


def air(state, planet, column):
    """Pressure, temperature and heights in hydrostatic balance: explicit, no iteration."""
    xp = namespace(state.mass, state.entropy, *state.water, column.ground, *planet)
    p_i = interface_pressure(state.mass, planet, column)
    p = .5 * (p_i[1:] + p_i[:-1])
    T = balanced_temperature(state.mass, state.entropy, state.water, p, planet)
    depth = mixture(state.mass, state.water, planet)[0] * T / p * state.mass
    z = xp.concatenate([xp.cumsum(depth[::-1], axis=0)[::-1], xp.zeros_like(depth[:1])]) + column.ground
    return Air(p, p_i, T, z)


# ------------------------------------------------------------------ helpers


def _west(q):
    return namespace(q).roll(q, 1, -1)


def _east(q):
    return namespace(q).roll(q, -1, -1)


def _north(q):
    """Differences between neighbouring rows, on the edges between them."""
    return q[..., 1:, :] - q[..., :-1, :]


def _to_cells(x, y):
    """Amounts on the west faces and on the row edges between the poles, half to each cell beside."""
    y = am.with_zeros(y)
    return .5 * (x + _east(x) + y[..., 1:, :] + y[..., :-1, :])


def _upwind(below, above, flux):
    xp = namespace(below, above, flux)
    return xp.where(flux > 0, below, xp.where(flux < 0, above, .5 * (below + above)))


def _edges(padded, scheme, limiter):
    left, right = edge_pairs(padded, scheme)
    return apply_limiter(padded, left, right, limiter)


def _face_x(c, F, scheme, limiter):
    xp = namespace(c, F)
    left, right = _edges(xp.concatenate([c[..., -HALO:], c, c[..., :HALO]], axis=-1), scheme, limiter)
    return _upwind(_west(right), left, F)


def _face_y(c, G, scheme, limiter):
    """c on the row edges between the poles. Beyond a pole a row goes on half way around the globe."""
    xp = namespace(c, G)
    over = xp.roll(c, c.shape[-1] // 2, -1)
    padded = xp.concatenate([over[..., :HALO, :][..., ::-1, :], c, over[..., -HALO:, :][..., ::-1, :]], axis=-2)
    left, right = [xp.swapaxes(q, -1, -2) for q in _edges(xp.swapaxes(padded, -1, -2), scheme, limiter)]
    return _upwind(right[..., :-1, :], left[..., 1:, :], G)


def _no_more_than(room, x, y, down):
    """Factors in [0, 1] for the flows of a tracer on the west faces, the row edges between the poles and the interfaces
    between layers, so that no cell loses more than ``room``. Each flow is scaled by the cell it leaves (Skamarock 2006;
    ``climt_fv.positivity`` for a plain grid). All in kg/s."""
    xp = namespace(room, x, y, down)
    wide, deep = am.with_zeros(y), with_ends(down)
    out = (xp.maximum(_east(x), 0) - xp.minimum(x, 0) + xp.maximum(wide[..., 1:, :], 0) - xp.minimum(wide[..., :-1, :], 0)
           + xp.maximum(deep[1:], 0) - xp.minimum(deep[:-1], 0))
    short = out > room
    # a hair less than all of it, so that rounding does not leave less than nothing
    share = xp.where(short, (1 - 1e-14) * xp.maximum(room, 0) / xp.where(short, out, 1.), 1.)
    return (xp.where(x > 0, _west(share), share), xp.where(y > 0, share[..., :-1, :], share[..., 1:, :]),
            xp.where(down > 0, share[:-1], share[1:]))


# ------------------------------------------------------------------ motion


def tendency(state, config, planet, column, *, room=None):
    """(rates, :class:`Report`). ``room`` has the most of each water that may leave a cell, kg/m2/s."""
    xp = namespace(state.mass, state.entropy, state.v, *state.water, *planet)
    rows = rows_of(config, planet)
    area, mass, v = rows.area, state.mass, state.v
    at = air(state, planet, column)
    depth = at.z[:-1] - at.z[1:]
    u, cell = wind_u(state, config, planet), mass * area

    # mass
    F, G = am.mass_fluxes(cell, u, v, rows)
    G_in = G[..., 1:-1, :]
    lost = am.outflow(F, G) / area
    uneven = lost - column.shares * xp.sum(lost, axis=0)
    down = with_ends(-xp.cumsum(uneven, axis=0)[:-1])
    mass_rate = -lost - (down[1:] - down[:-1])

    # entropy and water, with the energy that their fluxes and that of the mass climb
    g_dry, *g_water = gibbs(at.T, at.p, planet)
    static = planet.g0 * layer_mean(at.z) + g_dry
    climb_x, climb_y, climb_z = static - _west(static), _north(static), static[1:] - static[:-1]
    rates = []
    slopes = (at.T, *(g - g_dry for g, _ in zip(g_water, state.water)))
    for total, slope in zip((state.entropy, *state.water), slopes):
        c, scheme, limiter = total / mass, config.scalar_scheme, config.limiters[bool(rates)]
        on_x, on_y = _face_x(c, F, scheme, limiter), _face_y(c, G_in, scheme, limiter)
        levels = level_value(c, down[1:-1], scheme, limiter, positive_ends=bool(rates and limiter))
        if not rates:
            levels = _by_height(levels, c, depth, limiter)
        elif limiter and room is not None:
            # before the energy is counted, so that the budget closes with the flows as they are
            cut = _no_more_than(room[len(rates) - 1] * area, F * on_x, G_in * on_y, down[1:-1] * levels * area)
            on_x, on_y, levels = on_x * cut[0], on_y * cut[1], levels * cut[2]
        climb_x = climb_x + on_x * (slope - _west(slope))
        climb_y = climb_y + on_y * _north(slope)
        climb_z = climb_z + levels * (slope[1:] - slope[:-1])
        across = am.outflow(F * on_x, am.with_zeros(G_in * on_y)) / area
        sinking = with_ends(down[1:-1] * levels)
        rates.append(-across - (sinking[1:] - sinking[:-1]))

    # advection of the winds
    flow = am.advect(cell, u, v, F, G, planet.omega, rows, config.upwind)
    a_rate, removed_u = _carry_u_down(u, am.u_mass(down * area)[1:-1], planet.omega, rows, config)
    v_force, removed_v = _carry_down(v, am.v_mass(down * area)[1:-1], config)
    removed = flow.removed + _to_cells(layer_mean(with_ends(removed_u)), layer_mean(with_ends(removed_v)))

    # pressure: on u a difference of face values, so that only the ground exerts a torque
    column_force = at.p * depth
    m_u, m_v = am.u_mass(mass), am.v_mass(mass)
    on_slope = .5 * (at.p_i + _west(at.p_i)) * (at.z - _west(at.z))
    force_x = (column_force - _west(column_force) + on_slope[1:] - on_slope[:-1]) / m_u
    unpaid_x = F * (climb_x - force_x)
    if config.force_v == "flux":
        on_slope_y = am.v_mass(at.p_i) * _north(at.z)
        force_y = (_north(column_force) + on_slope_y[1:] - on_slope_y[:-1]) / m_v
    else:
        force_y = climb_y
    unpaid_y = G_in * (climb_y - force_y)

    heat = (removed - _to_cells(unpaid_x, unpaid_y)) / area - _by_mass(down[1:-1] * climb_z, mass)
    if config.return_heat:
        rates[0] = rates[0] + heat / at.T

    torque = -am.u_mass(cell) * force_x / rows.dlam
    push_v = flow.turning - am.v_mass(cell) * force_y / rows.dy
    new = State(mass_rate, (flow.angular_momentum + a_rate + rows.smooth(torque)) / area,
                (flow.v_momentum + v_force + rows.smooth(push_v)) / am.v_mass(cell), rates[0], tuple(rates[1:]))
    return new, Report(F, G, down, heat, removed / area, -xp.sum(on_slope[-1] * area) / rows.dlam)


def _carry_down(c, flux, config):
    """(force, energy removed on the interfaces) of c on layers moved by ``flux`` (kg/s, down) between them."""
    step, extra = _extra(c, flux, config)
    centred, beyond = with_ends(flux * step), with_ends(extra)
    return -layer_mean(centred) - (beyond[1:] - beyond[:-1]), -extra * step


def _carry_u_down(u, flux, omega, rows, config):
    """The same for the angular momentum per unit mass, in flux form, from the wind u: R is that of the row."""
    step, extra = _extra(u, flux, config)
    carried = with_ends(rows.R * (.5 * flux * (u[1:] + u[:-1]) + extra) + flux * omega * rows.R**2)
    return -(carried[1:] - carried[:-1]), -extra * step


def _extra(c, flux, config):
    """(difference of the layers, flux x (face value - mean))."""
    mean = .5 * (c[1:] + c[:-1])
    return c[1:] - c[:-1], config.upwind * flux * (level_value(c, flux, "upwind3") - mean)


# ------------------------------------------------------------------ time


def step(state, config, planet, column, dt):
    """(state, :class:`Report` of the last stage) after one Wicker-Skamarock RK3 step."""
    room = tuple(water / dt for water in state.water)       # every stage starts from here and goes no further than dt
    return ws_rk3(state, lambda stage: tendency(stage, config, planet, column, room=room), dt)


def max_stable_dt(state, config, planet, column, *, safety=.8):
    """As in shallow water on the sphere, with the speed of sound for that of the gravity waves."""
    u, v = wind_u(state, config, planet), state.v
    xp = namespace(state.mass, *planet)
    rows = rows_of(config, planet)
    R, cp = mixture(state.mass, state.water, planet)
    sound = xp.max(xp.sqrt(cp / (cp - R) * R * air(state, planet, column).T))
    dx_cut = planet.radius * np.cos(config.lat_cut) * rows.dlam
    speed_v = am.with_zeros(abs(v)) / rows.dy
    wind = abs(rows.smooth(u)) / rows.dx + xp.maximum(speed_v[..., 1:, :], speed_v[..., :-1, :])
    return safety * 3**.5 / (xp.max(wind) + 2 * sound * xp.sqrt(1 / dx_cut**2 + 1 / rows.dy**2))


def _step(state, t, dt, traced, static):
    config, forcing = static
    planet, column = traced
    new, report = step(state, config, planet, column, dt)
    return (new if forcing is None else forcing(new, dt, config, planet, column)), report


def _health(xp, state):
    healthy = xp.all(state.mass > 0)
    for field in (*state[:4], *state.water):
        healthy = healthy & xp.all(xp.isfinite(field))
    return (healthy,)


def _guard(n, dt, healthy):
    if not bool(healthy):
        raise FloatingPointError(f"step {n}: a field is no longer finite or a layer has no mass (t = {n * dt:.6g} s)")


def run(state, config, planet, column, dt, nsteps, *, forcing=None, save_every=None, check_every=100, snapshot=None):
    """``forcing(state, dt, config, planet, column) -> state`` acts after each step."""
    return driver.run(_step, state, dt, nsteps, health=_health, guard=_guard, traced=(planet, column),
                      static=(config, forcing), save_every=save_every, check_every=check_every, snapshot=snapshot)


# ------------------------------------------------------------------ budgets


class Totals(NamedTuple):
    mass: Any               # kg
    water: tuple            # kg
    wind: Any               # angular momentum of the winds, kg m2/s
    rotation: Any           # and of the planet's rotation
    kinetic: Any            # J
    rest: Any               # internal and potential energy with the work against the lid, J


def totals(state, config, planet, column):
    xp = namespace(state.mass, state.entropy, state.v, *state.water, *planet)
    rows, at = rows_of(config, planet), air(state, planet, column)
    u, m_u, m_v = wind_u(state, config, planet), am.u_mass(state.mass) * rows.area, am.v_mass(state.mass * rows.area)
    gas = mixture(state.mass, state.water, planet)[0]
    h_dry, *h_water = enthalpies(at.T, planet)
    rest = state.mass * (planet.g0 * layer_mean(at.z) + h_dry - gas * at.T)
    rest = rest + sum(m * (h - h_dry) for m, h in zip(state.water, h_water))
    return Totals(xp.sum(state.mass * rows.area), tuple(xp.sum(w * rows.area) for w in state.water),
                  xp.sum(m_u * rows.R * u), planet.omega * xp.sum(m_u * rows.R**2),
                  .5 * (xp.sum(m_u * u**2) + xp.sum(m_v * state.v**2)),
                  xp.sum(rest * rows.area) + column.p_top * xp.sum(at.z[0] * rows.area))
