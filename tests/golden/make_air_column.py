"""Write ``air_column.npz`` from climt, where the mixing of an air column was before climt-fv had it.

    PYTHONPATH=<climt at a318dc43>:$PWD python -m tests.golden.make_air_column

It holds the inputs, and what climt's ``layer_heights``, ``louis_column`` (the density), ``mix_column`` and
``air_response`` made of them: 80 columns of 28 layers, far from balanced, with nonlocal fluxes and two tracers. The
file is not overwritten: do not write it again to make a refactor pass.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

FILE = Path(__file__).resolve().parent / "air_column.npz"
COMMIT = "climt a318dc43"
ENDS = ("exchange", "flux", "none")
CONSTANTS = {"Rd": 287.05, "g": 9.80665, "eps_v": 0.608, "cp": 1004.64, "dt": 600.}


def inputs(n=28, ncol=80):
    rng = np.random.default_rng(27)
    ps = rng.uniform(0.7e5, 1.04e5, ncol)
    sigma = np.linspace(1., 0., n + 1)[:, None]**1.5
    p_int = sigma * ps
    p = 0.5 * (p_int[1:] + p_int[:-1])

    def rough(low, high, *shape):
        return rng.uniform(low, high, shape or (n, ncol))

    def between(size):
        return size * rng.uniform(-1., 1., (n - 1, ncol))

    return {
        "p": p, "p_int": p_int, "ps": ps, "T": 210. + 85. * (p / ps)**0.3 + rough(-3., 3.),
        "q": 0.015 * (p / ps)**3 * rough(0.5, 1.), "u": rough(-20., 30.), "v": rough(-15., 15.),
        "tracers": rough(0., 1e-3, 2, n, ncol),
        "K_heat": 10.**rough(-2., 2., n - 1, ncol), "K_scalar": 10.**rough(-2., 2., n - 1, ncol),
        "K_momentum": 10.**rough(-2., 2., n - 1, ncol),
        "heat": between(0.05), "vapour": between(2e-5), "momentum_u": between(0.02), "momentum_v": between(0.02),
        "exchange": rough(0.001, 0.05, ncol), "drag": rough(0.001, 0.05, ncol),
        "surface_T": rough(270., 310., ncol), "surface_q": rough(0.002, 0.025, ncol),
        "sensible": rough(-100., 300., ncol), "evaporation": rough(-1e-5, 2e-4, ncol)}


def outputs(x):
    from climt._components.stable_boundary_layer.diffusivity import layer_heights
    from climt._components.ysu_boundary_layer.mixing import air_response, mix_column

    from climt_fv import column_diffusion

    c = SimpleNamespace(**CONSTANTS)
    z, z_interface = layer_heights(x["T"], x["q"], x["p"], x["p_int"], x["ps"], c.Rd, c.g, c.eps_v, np)
    middle_T, middle_q = (0.5 * (x[name][:-1] + x[name][1:]) for name in ("T", "q"))
    rho = x["p_int"][1:-1] / (c.Rd * (1. + c.eps_v * middle_q) * middle_T)      # as in louis_column
    column = SimpleNamespace(z=z, z_interface=z_interface, rho=rho)
    closure = SimpleNamespace(**{name: x[name] for name in (
        "K_heat", "K_scalar", "K_momentum", "heat", "vapour", "momentum_u", "momentum_v")})
    ends = {"exchange": ((0., x["exchange"], x["surface_T"]), (0., x["exchange"], x["surface_q"]), x["drag"]),
            "flux": ((x["sensible"], 0., 0.), (x["evaporation"], 0., 0.), x["drag"]),
            "none": ((0., 0., 0.), (0., 0., 0.), 0.)}
    out = {"z": z, "z_interface": z_interface, "rho": rho,
           "response": air_response(x["p"], x["p_int"], column, x["K_heat"], c.g, c.dt, column_diffusion, np)}
    for kind in ENDS:
        for friction in (True, False):
            mixed = mix_column(x["T"], x["q"], x["u"], x["v"], list(x["tracers"]), x["p"], x["p_int"], column, closure,
                               *ends[kind], c.cp, c.g, c.dt, friction, column_diffusion, np)._asdict()
            # friction heat moves the temperature and its flux alone
            for name in mixed if friction else ("T", "sensible"):
                out[f"{kind}.{friction}.{name}"] = np.asarray(mixed[name])
    return out


if __name__ == "__main__":
    if FILE.exists():
        raise SystemExit(f"{FILE} exists and is not written again")
    given = inputs()
    np.savez_compressed(FILE, commit=COMMIT, **{f"in.{k}": v for k, v in given.items()},
                        **{f"out.{k}": v for k, v in outputs(given).items()})
