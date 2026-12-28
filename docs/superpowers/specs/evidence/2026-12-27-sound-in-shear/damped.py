"""Issue 136: does damping of sound inside the sub-steps stop its growth in wind with shear?

    PYTHONPATH=$PWD python damped.py KIND STRENGTH "KEY=VALUE ..." ...      (words of resonance.py)

KIND p: the second push of a sub-step takes p' + 2 STRENGTH (p' - p' before the sub-step), which is a damping of the divergence in three dimensions.
KIND h: it adds STRENGTH dx^2 / dtau x the gradient of the horizontal divergence of the departure of the wind. KIND 0: as it is."""
import inspect, os, sys, textwrap
import jax
jax.config.update("jax_enable_x64", True)
from climt_fv.dycore import acoustic, model, motion
KIND, STRENGTH = sys.argv[1], float(sys.argv[2])
source = inspect.getsource(acoustic.sub_step)
last = "    state = state._replace(wind=half_pushed(state)[0])\n"
assert source.count(last) == 1
new = {"0": last, "p": '''
    departure = tree_map(lambda a, b: a - b, state, s)
    p_new = _pressure_departure(frozen, departure)
    pushes = wind_departure(frozen, departure, p_new + 2 * STRENGTH * (p_new - p), config, planet, column)
    state = state._replace(wind=tuple(u + .5 * dtau * (r + q) for u, r, q in zip(state.wind, slow.wind, pushes)))
''', "h": '''
    lattice = config.geometry
    pushed = half_pushed(state)[0]
    spread = motion.divergence([u - v for u, v in zip(pushed, s.wind)], lattice)
    state = state._replace(wind=tuple(u + STRENGTH * lattice.distance * (spread - behind(spread, shift))
                                      for u, shift in zip(pushed, lattice.shifts)))
'''}[KIND]
exec(compile(source.replace(last, new), "damped", "exec"), vars(acoustic) | {"STRENGTH": STRENGTH}, space := {})
acoustic.sub_step = space["sub_step"]; model.sub_step = space["sub_step"]
if __name__ == "__main__":
    folder = os.environ["SCRIPTS"]
    words, sys.argv = sys.argv[3:], [sys.argv[0]]
    sys.path.insert(0, folder)
    import importlib; module = importlib.import_module(os.environ.get("MOD", "resonance")); go = getattr(module, "scan", None) or module.case
    for w in words:
        print(KIND, STRENGTH, w, go(**dict(q.split("=") for q in w.split())) or "", flush=True)
