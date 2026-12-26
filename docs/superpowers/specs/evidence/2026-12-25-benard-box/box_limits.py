"""More checks of box_on_dycore.py: python box_limits.py entropy | thin full|hydrostatic CELLS"""

import sys

import box_checks as K
import box_on_dycore as B
import jax
import jax.numpy as jnp
import numpy as np

from climt_fv.dycore import Column, DycoreConfig, DycoreState, Planet, Sources, balanced_heights, max_stable_dt, thermo
from climt_fv.dycore import step as dycore_step
from climt_fv.dycore.config import ahead, behind


def total_entropy(box, c):
    """Box mean of the entropy of the air, J/K/m2 (dry, or vapour and condensate)."""
    air, p = box.air, c.planet
    X_M, _, X_W = B.entropy_slopes(air, p, c)       # homogeneous of degree 1 in the masses: the sum is the entropy
    return jnp.mean(jnp.sum(X_M * air.mass + air.entropy + sum(x * w for x, w in zip(X_W, air.water)), axis=0))


def entropy_in_time():
    """The change of entropy over 200 s against the terms taken at the start of every step, or of every 10th or 40th."""
    c = B.Physics(Planet.earth(), exchange=.05)
    for kind in ("dry", "full"):
        config, column, box = B.start(kind, (12, 12, 12), 8e3 / 12, c, t_ground=305., lapse=9e-3, humidity=.9)
        box = K.advance(box, kind, config, c, column, .8, 1500)
        for dt in (.8, .4):
            n = round(200 / dt)

            @jax.jit
            def go(box):
                def one(b, _):
                    ex, pr, _ = B.entropy_budget(b, kind, config, c, column, dt)
                    return B.step(b, kind, config, c, column, dt)[0], (ex, pr)
                return jax.lax.scan(one, box, None, length=n)

            end, (ex, pr) = go(box)
            change = float(total_entropy(end, c) - total_entropy(box, c)) / 200
            size = sum(float(abs(jnp.mean(v))) for d in (ex, pr) for v in d.values())
            gaps = [change - sum(float(jnp.mean(v[::k])) for d in (ex, pr) for v in d.values()) for k in (1, 10, 40)]
            print(f"{kind:5s} dt {dt}: change {1e3 * change:10.4f} mW/m2/K, sizes of terms {1e3 * size:.1f}; gap with "
                  + ", ".join(f"every {k}: {1e3 * g:+.4f}" for k, g in zip((1, 10, 40), gaps)), flush=True)
            if dt == .4:
                print("   production " + ", ".join(f"{k} {1e3 * float(jnp.mean(v)):.2f}" for k, v in pr.items()))


def molecular(air, config, planet, mu, T_top, T_ground):
    """Conduction and viscosity mu (kg/m/s), Prandtl number 1, between no-slip plates; (Sources, heat into the air at
    the lid, W/m2). The work of the forces is not stated: the dycore finds the heat of friction itself."""
    xp = B.namespace(air.mass)
    lat = config.geometry
    dz = air.z[:-1] - air.z[1:]
    _, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, dz, planet)
    di = .5 * (dz[1:] + dz[:-1])

    def across(f, k, depth):
        total = 0. * f
        for s in lat.shifts:
            flux = -k * .5 * (depth + behind(depth, s)) * (f - behind(f, s)) / config.spacing
            total = total - lat.per_area * (ahead(flux, s) - flux)
        return total

    def layers(f, k, top, ground):
        inside = k * (f[1:] - f[:-1]) / di                                      # upward flux between layers
        lid = 2 * k * (f[:1] - top) / dz[:1]
        floor = 2 * k * (ground - f[-1:]) / dz[-1:]
        up = xp.concatenate([lid, inside, floor])
        return up[1:] - up[:-1] + across(f, k, dz), -lid[0]

    energy, lid = layers(T, mu * planet.cp_dry, T_top, T_ground)
    momentum = tuple(layers(u, mu, 0., 0.)[0] for u in air.wind)
    w = xp.concatenate([air.w, 0. * air.w[:1]])
    strain = mu * (w[1:] - w[:-1]) / dz                                         # downward index, one value per layer
    force_w = strain - xp.concatenate([0. * strain[:1], strain[:-1]])
    depth = xp.concatenate([.5 * dz[:1], di])
    force_w = force_w + across(air.w, mu, depth)
    return Sources.zero(air)._replace(energy=energy, momentum=momentum,
                                      force_w=0. * air.w if config.hydrostatic else force_w), lid


def thin(model, cells):
    """Steady dry rolls in a square, k = 2 pi, Pr 1, against Boussinesq: Nu less the part along the adiabat."""
    hydro, n, T0, adiabatic = model == "hydrostatic", int(cells), 300., .5
    planet, Ra = Planet.earth(), 2e3 if hydro else 1e4
    g, cp, R = planet.g0, planet.cp_dry, planet.r_dry
    for contrast in (.2, .1):
        excess = contrast * T0
        depth, total = adiabatic * excess * cp / g, (1 + adiabatic) * excess
        z = np.linspace(depth, 0, n + 1)
        T_i = T0 + total * (.5 - z / depth)
        interfaces = planet.p_ref * (T_i / T_i[-1])**(g * depth / (R * total))
        rho = .5 * (interfaces[0] + interfaces[-1]) / (R * T0)
        mu = rho * (g * excess * depth**3 / (T0 * Ra))**.5
        config = DycoreConfig((n, 1, n), depth / n, hydrostatic=hydro, scalar_scheme="centred2",
                              momentum_scheme="centred2")
        x = (np.arange(n) + .5) / n
        s = .5 * (z[1:] + z[:-1]) / depth
        T = (.5 * (T_i[1:] + T_i[:-1]))[:, None, None] + .1 * excess * (
            np.sin(np.pi * s)[:, None, None] * np.cos(2 * np.pi * x))
        mass = np.diff(interfaces)[:, None, None] / g * np.ones(config.shape)
        entropy = mass * thermo.sigma(T, .5 * (interfaces[1:] + interfaces[:-1])[:, None, None], mass, (), planet)
        column = Column(float(interfaces[0]), (np.diff(interfaces) / (interfaces[-1] - interfaces[0]))[:, None, None])
        heights = balanced_heights(mass, entropy, (), np.zeros((1, n)), planet, column)
        air = DycoreState((0 * mass,), mass, entropy, (), heights, 0 * mass)
        air = jax.tree.map(jnp.asarray, air)
        dt = float(max_stable_dt(air, config, planet))
        fall = depth / (g * contrast * depth)**.5

        def one(air, _):
            air = B.balanced(air, config, planet, column)
            brought, lid = molecular(air, config, planet, mu, T0 - total / 2, T0 + total / 2)
            return dycore_step(air, config, planet, column, dt, brought)[0], -jnp.mean(lid)

        steps = int((90 if hydro else 60) * fall / dt)
        air, out = jax.jit(lambda a: jax.lax.scan(one, a, None, length=steps))(air)
        k = mu * cp
        Nu = [(float(jnp.mean(o)) * depth / k - (total - excess)) / excess
              for o in (out[-200:], out[-steps // 4:-steps // 4 + 200])]
        print(f"{model} Ra {Ra:.0f} {n}^2 contrast {contrast}: depth {depth:.0f} m, {steps} steps of {dt:.3f} s, "
              f"Nu {Nu[0]:.4f} (a quarter of the run earlier {Nu[1]:.4f})", flush=True)


if __name__ == "__main__":
    entropy_in_time() if sys.argv[1] == "entropy" else thin(*sys.argv[2:])
