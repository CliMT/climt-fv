"""Write the golden fixtures: ``python -m tests.golden.make_golden``.

Six float64 .npz files beside this module hold the outputs of the
shallow-water core, its C-grid operators (with their inputs), an LCS run, the
RK3 integrators, the compressible dycore and the compressible Bénard box, for
fixed inputs. A refactor that moves this code is
checked against them (``tests/test_golden.py``). Each file's ``commit`` entry
is the hash of the code the fixtures were made from (HEAD at generation time).
An existing file is never overwritten, only the missing ones are written: do
not regenerate a fixture to make a refactor pass.

The states are deliberately not balanced, so that no tendency is a small
residual of large terms.
"""

import subprocess
from pathlib import Path

import numpy as np

from climt_fv.benard import box
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.model import step as dycore_step
from climt_fv.dycore.model import tendency as dycore_tendency
from climt_fv.integrate import ssp_rk3, ws_rk3
from climt_fv.lcs import MODE1, Domain, h_from_p, run_modes
from climt_fv.planet import Planet
from climt_fv.shallow_water import (
    SpongeSpec,
    SWParams,
    SWState,
    WindSpec,
    geometry,
    max_stable_dt,
    rest_state,
    run,
    tendency,
)
from climt_fv.shallow_water.operators import (
    corner_vorticity,
    divergence,
    h_at_q,
    h_at_u,
    h_at_v,
    pv_flux,
    viscous,
)
from tests.benard_box_helpers import PARAMS, start
from tests.dycore_helpers import held_source, rough_state

HERE = Path(__file__).resolve().parent
NAMES = ("shallow_water", "operators", "lcs", "integrators", "dycore", "benard_box")

_N = 24
_DAY = 86400.0

SW_CASES = {
    "linear_noslip": SWParams(nx=_N, ny=_N),
    "linear_freeslip": SWParams(nx=_N, ny=_N, walls="free-slip"),
    "channel": SWParams(nx=_N, ny=_N, periodic_x=True),
    "nonlinear_energy": SWParams(nx=_N, ny=_N, nonlinear=True),
    "nonlinear_enstrophy": SWParams(nx=_N, ny=_N, nonlinear=True, pv_scheme="enstrophy"),
    "sponge_winds": SWParams(
        nx=_N, ny=_N, wind="none",
        sponges=(SpongeSpec("east", ((500.0e3, 1.0 / 86.2e3), (1500.0e3, 1.0 / 750.0e3))),),
        winds=(WindSpec("x", 0.1, x_m=8.0e5, dx=1.2e6, y_m=1.1e6, dy=1.0e6,
                        time="sin", period=10 * _DAY),)),
}

# dx = 100 km, dy = 150 km.
_OPERATOR_GRID = dict(nx=12, ny=9, Lx=1.2e6, Ly=1.35e6)
OPERATOR_DOMAINS = {
    "closed": SWParams(**_OPERATOR_GRID),
    "channel": SWParams(**_OPERATOR_GRID, periodic_x=True),
    "periodic": SWParams(**_OPERATOR_GRID, periodic_x=True, periodic_y=True, beta=0.0),
}


def unbalanced_state(p):
    """u, v (amplitude 0.1 m/s) and h (H ± 0.1 H) as products of cosines in x
    and y with different wavenumbers and phases; u, v = 0 on wall faces."""
    g = geometry(p)

    def wave(x, y, kx, ky, px, py):
        return (np.cos(2.0 * np.pi * kx * x / p.Lx + px)[None, :]
                * np.cos(2.0 * np.pi * ky * y / p.Ly + py)[:, None])

    u = 0.1 * wave(g.x_f, g.y_c, 1, 2, 0.3, 1.1)
    v = 0.1 * wave(g.x_c, g.y_f, 2, 1, 0.7, 0.2)
    h = p.H * (1.0 + 0.1 * wave(g.x_c, g.y_c, 3, 2, 1.3, 0.5))
    u[:, g.wall_u] = 0.0
    v[g.wall_v, :] = 0.0
    return SWState(u, v, h)


def shallow_water():
    """Per case: the tendency at t = 0 and a 50-step run with two snapshots."""
    out = {}
    for name, p in SW_CASES.items():
        state = unbalanced_state(p)
        tend, (U, V) = tendency(state, p, t=0.0)
        res = run(state, p, max_stable_dt(p), 50, save_every=25)
        arrays = {
            "tend_u": tend.u, "tend_v": tend.v, "tend_h": tend.h, "tend_flux_U": U, "tend_flux_V": V,
            "final_u": res.state.u, "final_v": res.state.v, "final_h": res.state.h,
            "step_flux_U": res.flux[0], "step_flux_V": res.flux[1],
            "snap_u": res.snapshots.u, "snap_v": res.snapshots.v, "snap_h": res.snapshots.h,
        }
        out.update({f"{name}.{key}": value for key, value in arrays.items()})
    return out


def operator_inputs(p):
    """Seeded random u, v, h, mass fluxes U, V and corner field q for ``p``."""
    rng = np.random.default_rng(20261223)
    g = geometry(p)
    nxu, nyv = g.x_f.size, g.y_f.size

    def uniform(scale, shape):
        return scale * rng.uniform(-1.0, 1.0, shape)

    return {
        "u": uniform(0.1, (p.ny, nxu)),
        "v": uniform(0.1, (nyv, p.nx)),
        "h": p.H + uniform(0.1 * p.H, (p.ny, p.nx)),
        "U": uniform(50.0, (p.ny, nxu)),
        "V": uniform(50.0, (nyv, p.nx)),
        "q": 2.0e-7 + uniform(1.0e-7, (nyv, nxu)),
    }


def operators():
    """Per domain: the inputs and every operator's output on them."""
    out = {}
    for name, p in OPERATOR_DOMAINS.items():
        g = geometry(p)
        arrays = operator_inputs(p)
        u, v, h, U, V, q = (arrays[k] for k in ("u", "v", "h", "U", "V", "q"))
        arrays["h_at_u"] = h_at_u(h, p)
        arrays["h_at_v"] = h_at_v(h, p)
        arrays["h_at_q"] = h_at_q(h, p)
        arrays["divergence"] = divergence(U, V, p, g)
        for walls in ("no-slip", "free-slip"):
            pw = SWParams(**{**p.__dict__, "walls": walls})
            arrays[f"corner_vorticity_{walls}"] = corner_vorticity(u, v, pw, g)
            arrays[f"viscous_u_{walls}"], arrays[f"viscous_v_{walls}"] = viscous(u, v, pw, g)
        for scheme in ("energy", "enstrophy"):
            ps = SWParams(**{**p.__dict__, "pv_scheme": scheme})
            arrays[f"pv_flux_u_{scheme}"], arrays[f"pv_flux_v_{scheme}"] = pv_flux(q, U, V, ps)
        out.update({f"{name}.{key}": value for key, value in arrays.items()})
    return out


LCS_DOMAIN = Domain(0.0, 10.0, -5.0, 5.0, 0.5, "beta")


def lcs_initial_state():
    """MODE1 at rest but for a 0.5 m² s⁻² pressure bump of radius 200 km."""
    p = LCS_DOMAIN.params(MODE1)
    g = geometry(p)
    x0, y0 = LCS_DOMAIN.x_of(5.0), LCS_DOMAIN.y_of(0.0)
    r = np.hypot(g.x_c[None, :] - x0, g.y_c[:, None] - y0)
    R = 2.0e5
    pres = np.where(r < R, 0.5 * 0.5 * (1 + np.cos(np.pi * r / R)), 0.0)
    s = rest_state(p, phys=MODE1.phys(0.0))
    return SWState(s.u, s.v, h_from_p(pres, MODE1))


def lcs():
    """Two daily full-state frames of MODE1 (NumPy) and its time step."""
    res = run_modes(LCS_DOMAIN, [MODE1], [lcs_initial_state()], frame_interval=_DAY, n_frames=2,
                    backend="numpy", snapshot=lambda state: state)
    frames = res.frames[0]
    return {"u": frames.u, "v": frames.v, "h": frames.h, "dt": np.asarray(res.dt, dtype=np.float64)}


def integrator_state():
    """Two seeded 16-element arrays."""
    rng = np.random.default_rng(20261223)
    return rng.uniform(0.5, 1.5, 16), rng.uniform(0.5, 1.5, 16)


def integrators():
    """One step of each RK3 on y' = (−k y₁y₂, sin y₁), flux y₁y₂."""
    k, dt = 0.7, 0.1

    def rhs(y):
        y1, y2 = y
        return (-k * y1 * y2, np.sin(y1)), y1 * y2

    state = integrator_state()
    out = {}
    for name, integrator in (("ssp_rk3", ssp_rk3), ("ws_rk3", ws_rk3)):
        (y1, y2), flux = integrator(state, rhs, dt)
        out.update({f"{name}.y1": y1, f"{name}.y2": y2, f"{name}.flux": flux})
    return out


# (config, number of waters)
DYCORE_CASES = {
    "slice": (DycoreConfig((6, 1, 8), 2e3, scalar_scheme="upwind3", momentum_scheme="upwind3", limiter=None), 2),
    "squares_dry": (DycoreConfig((6, 5, 8), 2e3, scalar_scheme="centred2", momentum_scheme="centred2",
                                 limiter=None), 0),
    "hexagons": (DycoreConfig((5, 6, 6), 2e3, "hexagons", scalar_scheme="weno5z", momentum_scheme="weno5z",
                              limiter="monotone"), 2),
    "hydrostatic": (DycoreConfig((6, 5, 8), 2e3, limiter=None, hydrostatic=True), 1),
}
# The steps (s) the fixture was made with, half of ``max_stable_dt`` then. The rule for a hydrostatic run has changed
# since.
DYCORE_STEPS = {"slice": 0.850970606364299, "squares_dry": 0.7636116473363062, "hexagons": 0.9195929796951654,
                "hydrostatic": 1.3323963800665206}


def _state_arrays(prefix, state):
    """The fields of a dycore state, named ``prefix`` and the field."""
    out = {f"{prefix}_wind{i}": u for i, u in enumerate(state.wind)}
    out.update({f"{prefix}_water{i}": m for i, m in enumerate(state.water)})
    out.update({f"{prefix}_{field}": getattr(state, field) for field in ("mass", "entropy", "z", "w")})
    return out


def dycore():
    """Per case: the tendency with its heat and one explicit step, both with held sources."""
    planet = Planet.earth()
    out = {}
    for name, (config, species) in DYCORE_CASES.items():
        state, column = rough_state(config, planet, species, hills=200.)
        sources = held_source(state)
        rates, heat = dycore_tendency(state, config, planet, column, sources)
        dt = DYCORE_STEPS[name]
        new, returned = dycore_step(state, config, planet, column, dt, sources)
        arrays = {**_state_arrays("tend", rates), "heat": heat, **_state_arrays("step", new),
                  "returned": np.asarray(returned, dtype=np.float64)}
        out.update({f"{name}.{key}": value for key, value in arrays.items()})
    return out


# (kind, surface, hydrostatic, lattice, n_acoustic, whether the ledger has the entropy)
BOX_CASES = {
    "plates_slice": ("dry", "plates", False, "slice", None, True),
    "plates_squares": ("dry", "plates", False, "squares", None, False),
    "plates_hexagons": ("dry", "plates", False, "hexagons", None, False),
    "plates_hydrostatic": ("dry", "plates", True, "squares", None, True),
    "slab_full": ("full", "slab", False, "squares", None, True),
    "slab_full_sub_steps": ("full", "slab", False, "squares", 4, True),
}


def benard_box():
    """Per case: three steps of the compressible box in wind, with all of the ledger."""
    params = PARAMS._replace(exchange=.05, tau_rad=86400., viscosity=10., prandtl=.7, t_lid=230.)
    out = {}
    for name, (kind, surface, hydrostatic, lattice, n_acoustic, entropy) in BOX_CASES.items():
        shape = (8, 1, 6) if lattice == "slice" else (8, 6, 6)
        given, column, state = start(kind, shape, params=params, surface=surface, hydrostatic=hydrostatic, wind=5.,
                                     rain=2e-3, humidity=1.)
        lattice = "squares" if lattice == "slice" else lattice
        grid = DycoreConfig(shape, 1000., lattice=lattice, hydrostatic=hydrostatic, limiter=None, n_acoustic=n_acoustic,
                            sound_damping=0.)
        config = box.BoxConfig(grid, kind=kind, surface=surface, entropy=entropy, cloud=given.cloud)
        if lattice == "hexagons":
            state = state._replace(air=state.air._replace(wind=(*state.air.wind, -state.air.wind[0])))
        state = state._replace(ledger=box.zero_ledger(config))
        for _ in range(3):
            state = box.step(state, config, params, column, .5)
        # Terms of one unit together, so that each is compared with the largest: some are small differences.
        ledger = state.ledger
        arrays = {**_state_arrays("air", state.air), "slab_energy": state.slab.energy, "slab_water": state.slab.water,
                  "ledger_heat": np.array([ledger.radiation, ledger.lid_heat, ledger.returned], dtype=np.float64),
                  "ledger_water": np.array([ledger.rain, ledger.evaporation], dtype=np.float64)}
        if entropy:
            arrays["ledger_entropy"] = np.array([booked[process] for booked in ledger.entropy
                                                 for process in sorted(booked)])
        out.update({f"{name}.{key}": value for key, value in arrays.items()})
    return out


def _head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    paths = {name: HERE / f"{name}.npz" for name in NAMES}
    missing = {name: path for name, path in paths.items() if not path.exists()}
    if not missing:
        raise FileExistsError(f"refusing to overwrite golden fixtures: {', '.join(map(str, paths.values()))}")
    commit = _head()
    for name, path in missing.items():
        np.savez_compressed(path, commit=commit, **globals()[name]())
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
