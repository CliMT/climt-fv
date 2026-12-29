"""Write ``layers.npz`` from climt, where the transport of the ocean's heat was before climt-fv had it.

    PYTHONPATH=<climt at d6b46528>:$PWD python -m tests.golden.make_layers

It holds two layers of an ocean with 30 % land on a 16 x 32 Gaussian grid, far from balanced: the temperatures, the
mass fluxes of climt's ``wind_mass_fluxes`` and ``gm_mass_flux`` and the conductances of its diffusion, through whole
faces and in climt-fv's order of faces, and what ``transport_tendencies``, ``diffusion_tendencies`` and
``max_stable_substep`` made of them. The file is not overwritten: do not write it again to make a refactor pass.
"""

from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "layers.npz"
COMMIT = "climt d6b46528"
PROCESSES = ("ekman", "gent_mcwilliams")
RADIUS, ROTATION = 6.371e6, 7.292e-5


def inputs(nlat=16, nlon=32):
    rng = np.random.default_rng(28)
    lat = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(nlat)[0]))
    lat, lon = np.meshgrid(lat, 360. * np.arange(nlon) / nlon, indexing="ij")
    surface = 273. + 27. * np.cos(np.radians(lat))**2 + rng.uniform(-3., 3., lat.shape)
    return {"lat": lat, "lon": lon, "sea": (rng.random(lat.shape) >= 0.3).astype(float),
            "q": np.stack([surface, surface - rng.uniform(-2., 12., lat.shape)]),
            "tau_x": rng.uniform(-0.2, 0.2, lat.shape), "tau_y": rng.uniform(-0.2, 0.2, lat.shape)}


def outputs(x):
    from climt._components.codron_ocean import kernels
    from climt._components.codron_ocean.geometry import build_ocean_grid

    grid = build_ocean_grid(x["lat"], x["lon"], np.where(x["sea"] > 0, "sea", "land"), RADIUS, ROTATION)
    params = kernels.OceanParameters(sea_water_density=1027., sea_water_heat_capacity=3985.)
    fluxes = kernels.wind_mass_fluxes(x["tau_x"], x["tau_y"], grid, params)
    eddies = kernels.gm_mass_flux(*x["q"], grid, params)

    def both_layers(faces):
        return np.stack([faces, -faces], axis=1)

    east = np.stack([fluxes[1], np.zeros_like(fluxes[1])]) * grid.len_z[:, None]
    north = np.stack([fluxes[0], eddies]) * grid.len_m[:, None]
    transport = kernels.transport_tendencies(*x["q"], x["tau_x"], x["tau_y"], grid, params)
    diffusivity = kernels._effective_diffusivity(params)
    depths = np.array([params.mixed_layer_depth, params.deep_layer_depth])[:, None, None]
    return {
        # climt's face i lies between cells i and i + 1, climt-fv's between i - 1 and i
        "flux_x": np.roll(both_layers(east), 1, axis=-1), "flux_y": both_layers(north),
        "mass": params.sea_water_density * depths * grid.area,
        "transport": np.stack([np.stack(transport[name]) for name in PROCESSES]),
        "upward": transport["upward_mass_flux"] * grid.area,
        "area": grid.area,
        "conductance_x": np.roll((diffusivity * grid.len_z / grid.dx_z)[:, None] * grid.open_z, 1, axis=-1),
        "conductance_y": (diffusivity * grid.len_m / grid.dy_m)[:, None] * grid.open_m,
        "diffusion": np.stack(kernels.diffusion_tendencies(*x["q"], grid, params)),
        "max_stable_dt": kernels.max_stable_substep(grid, params),
        "dx": grid.dx_z, "dy": grid.dy_m, "len_x": grid.len_z, "len_y": grid.len_m,
    }


if __name__ == "__main__":
    if FILE.exists():
        raise SystemExit(f"{FILE} exists and is not written again")
    given = inputs()
    np.savez_compressed(FILE, commit=COMMIT, **given, **outputs(given))
