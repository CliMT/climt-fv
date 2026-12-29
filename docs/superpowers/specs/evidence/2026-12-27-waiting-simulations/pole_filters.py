"""Issue 33: two ways to damp the short waves of the depth beside the poles, in place of the tendency of shallow_water/sphere.py.

``use("twice")``: the filter S acts on the winds, as in the library, and again on the mass that they carry: F = S(m S(u)) / dx. The forces take
the transpose, S(m S(force / m)), so the work of the pressure and the energy close as before.
``use("fluxes")``: as SphereConfig(polar_filter="fluxes") of the hydrostatic model (pull request 138): F = S(m u) / dx, and the whole
acceleration is filtered but for what a change of mass brings at the same wind. The work withheld is lost: shallow water has no heat.
Without tracers. Imported by strong.py and pole_accuracy.py."""
from climt_fv import angular_momentum as am
from climt_fv.shallow_water import sphere


def use(kind):
    def tendency(state, config, planet, ground=0., *, tracer_room=None):
        u, v = sphere.winds(state, config, planet)
        rows = sphere._rows(config, planet)
        S, mass = rows.smooth, state.h * rows.area
        m_u, m_v = am.u_mass(mass), am.v_mass(mass)
        if kind == "twice":
            F, G = S(m_u * S(u)) / rows.dx, am.with_zeros(S(m_v * S(v)) / rows.dy)
        else:
            F, G = S(m_u * u) / rows.dx, am.with_zeros(S(m_v * v) / rows.dy)
        flow = am.advect(mass, u, v, F, G, planet.omega, rows, config.upwind)
        torque, force = am.push(mass, planet.g0 * (state.h + ground), rows)
        change = -am.outflow(F, G)
        if kind == "twice":
            new_a = flow.angular_momentum + S(m_u * S(torque / m_u))
            new_v = flow.v_momentum + S(m_v * S((flow.turning + force) / m_v))
        else:
            with_mass = rows.R * (u + planet.omega * rows.R) * am.u_mass(change)
            new_a = S(flow.angular_momentum + torque - with_mass) + with_mass
            new_v = S(flow.v_momentum + flow.turning + force)
        return (sphere.SphereState(change / rows.area, new_a / rows.area, new_v / m_v, state.tracers),
                sphere.StepFlux(F, G, flow.removed))
    if kind not in ("twice", "fluxes"):
        raise ValueError(kind)
    sphere.tendency = tendency
