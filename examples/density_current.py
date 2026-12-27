"""The cold bubble of Straka et al. (1993) falling and spreading, in the dycore's box.

A slice of 51.2 x 6.4 km with cells and layers of ``spacing`` m and a viscosity of 75 m2/s. Printed after
``duration`` s: the front (where theta' = -1 K in the lowest layer, m from the middle), the lowest theta' (K) and the
relative change of mass. The published models put the front between 14 533 and 17 070 m at 900 s; theirs have a rigid
lid, this one a lid of constant pressure (docs/vertical_slice.md). Runs under JAX if it is installed, else NumPy.

    python examples/density_current.py --spacing 200 --plot

``--substeps 4`` moves sound in four acoustic sub-steps, so that a step can be about four times longer
(docs/dycore_box.md, "How long a step may be"). Without it the step is explicit.
"""

import argparse
import os
from dataclasses import replace

import numpy as np

from climt_fv.dycore import max_stable_dt, run, thermo
from climt_fv.dycore.cases.slice import density_current, diffusion, front


def main(spacing=400., duration=900., plot=False, substeps=None):
    config, planet, column, state = density_current(spacing)
    config = replace(config, n_acoustic=substeps)
    nsteps = int(np.ceil(duration / max_stable_dt(state, config, planet, column=column)))
    start = state
    os.environ.setdefault("JAX_PLATFORMS", "cpu")       # jax-metal has no float64
    try:
        import jax
    except ImportError:
        pass
    else:
        import jax.numpy as jnp

        from climt_fv._xp import tree_map

        jax.config.update("jax_enable_x64", True)
        start = tree_map(jnp.asarray, state)
    end = run(start, config, planet, column, duration / nsteps, nsteps, processes=diffusion(75.)).state

    depth = end.z[:-1] - end.z[1:]
    p, T = thermo.pressure_temperature(end.mass, end.entropy, end.water, depth, planet)
    excess = np.asarray(T * (p / planet.p_ref)**(-planet.r_dry / planet.cp_dry)) - 300.
    try:
        position = front(end, config, planet)
    except ValueError:      # the cold air has not reached the ground yet
        position = float("nan")
    out = {"front": position, "lowest_theta": float(excess.min()),
           "mass_drift": float(np.sum(np.asarray(end.mass)) / np.sum(state.mass) - 1)}
    print(f"after {duration:g} s: front {out['front']:.0f} m, lowest theta' {out['lowest_theta']:.2f} K, "
          f"mass drift {out['mass_drift']:.1e}")

    if plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("no plot: matplotlib is not installed")
            return out
        x = (np.arange(config.shape[2]) + .5) * spacing - .5 * config.shape[2] * spacing
        height = .5 * np.asarray(end.z[1:] + end.z[:-1])[:, 0]
        fig, ax = plt.subplots(figsize=(10, 3))
        cs = ax.contourf(np.broadcast_to(x, height.shape) / 1e3, height / 1e3, excess[:, 0], levels=20)
        fig.colorbar(cs, ax=ax, label="theta' (K)")
        ax.set(xlabel="x (km)", ylabel="height (km)", title=f"density current, {duration:g} s")
        plt.show()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spacing", type=float, default=400., help="cells and layers, m")
    parser.add_argument("--duration", type=float, default=900., help="s")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--substeps", type=int, metavar="N",
                        help="acoustic sub-steps, an even number (default: none, the explicit step)")
    args = parser.parse_args()
    main(spacing=args.spacing, duration=args.duration, plot=args.plot, substeps=args.substeps)
