"""Runs of the compressible Bénard box to the radiative-convective equilibrium of Pauluis and Held (2002), for days
of model time, which can be stopped and go on. The case is ``cases.pauluis_held``: two-dimensional, 128 columns 2 km
apart and 40 levels, dry or with rain that falls and evaporates ("full"), "upwind3" faces. The four runs:

    PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py full --days 60 \\
        --out debug_data/benard/equilibrium/full-hydrostatic
    PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py full --non-hydrostatic --days 60 \\
        --out debug_data/benard/equilibrium/full
    PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py dry --days 40 \\
        --out debug_data/benard/equilibrium/dry-hydrostatic
    PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py dry --non-hydrostatic --days 40 \\
        --out debug_data/benard/equilibrium/dry

A run goes in blocks of 6 hours of model time (--block, in s). After each it writes the whole state to DIR/state.npz
and appends a line with the means of the block to DIR/blocks.jsonl. --days counts from the start of the run: the same
command goes on from the state, a larger --days goes further, and a run that has got there does nothing. The kind,
hydrostatic or not, --columns, --levels, --block and the options of the scheme must be those of the state. A stop
loses the block that is running.

Options of the scheme: --water-limiter monotone keeps vapour and rain from falling below zero, which the entropy
budget needs; --n-acoustic 4 takes acoustic sub-steps, without hydrostatic balance only; --longest-step 2 caps the
step at 2 s, to see what a shorter one changes.

--imposed-wind starts with the mean wind of Pauluis and Held and holds it. Without it the mean wind drifts: after weeks
of rain it was 20 m/s one way low down and as much the other way aloft.

The step is chosen at the start of a block from ``box.max_stable_dt``, so that a run in parts is the run in one, bit
for bit. A block that fails is tried again with half the step, at most three times; then the run exits and keeps the
state of the block before.

A line holds, as means over the block: sensible and latent heat and radiation in W/m2; rain in kg/m2/s; every exchange
and production of the entropy budget in W/m2/K; the work of the force that holds the mean wind (W/m2); the change of the
energy of air and slab and the energy gap (W/m2), the entropy gap (W/m2/K) and the mass and water gaps (kg/m2) of
``box.budget``. From 6 snapshots per block (every hour for blocks of 6 h): the largest horizontal wind and w (m/s; w
only if not hydrostatic), the mean wind of each layer from the top down (m/s), and for vapour and for rain the most
negative mass fraction and the box mean of the negative mass (kg/m2).

--table A-B prints the means of the blocks that end after day A and by day B, and of their first and second half: heat
in W/m2, exchanges and productions times a temperature, also W/m2. It exits unless the lines hold each block of days
A to B once:

    PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py full --out DIR --table 40-60
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

# CPU: no other backend here has float64.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from climt_fv import Transport, dycore  # noqa: E402
from climt_fv.benard import box, cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCHEME = "upwind3"
BLOCK = 21600.                  # s
CHECK_EVERY = 100               # steps between the checks of a run; its compiled chunk
SNAPSHOTS = 6                   # per block
RESTARTS = 3
TEMPERATURE = {"full": 281.3, "dry": 298.15}       # K, of the table of the design, section 6.1


def _commit():
    """The commit of ROOT, "unknown" without git or a repository."""
    try:
        done = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=ROOT, capture_output=True,
                              text=True)
    except OSError:
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def block_steps(state, config, params, column, block, longest=None):
    """Steps of a block of ``block`` seconds from ``state``: stable there, no longer than ``longest`` seconds, and a
    multiple of SNAPSHOTS x CHECK_EVERY, so that all chunks of a run have one length."""
    unit = SNAPSHOTS * CHECK_EVERY
    stable = float(box.max_stable_dt(state, config, params, column))
    if longest is not None:
        stable = min(stable, longest)
    return unit * math.ceil(block / stable / unit)


def advance(state, config, params, column, block, longest=None):
    """(``box.run`` over ``block`` seconds from ``state``, steps, restarts). Raises FloatingPointError, or the
    ValueError of a step that is too long, if it fails RESTARTS + 1 times."""
    steps = block_steps(state, config, params, column, block, longest)
    for restarts in range(RESTARTS + 1):
        try:
            result = box.run(state, config, params, column, block / steps, steps, check_every=CHECK_EVERY,
                             save_every=steps // SNAPSHOTS)
            return result, steps, restarts
        except (FloatingPointError, ValueError) as error:
            too_long = str(error).startswith("dt = ")
            if restarts == RESTARTS or not (isinstance(error, FloatingPointError) or too_long):
                raise
            steps *= 2


def below_zero(water, mass):
    """(most negative mass fraction or 0, box mean in kg/m2 of the negative part) of a water; both (time, level, y, x)
    in kg/m2."""
    water, mass = np.asarray(water), np.asarray(mass)
    return float(min((water / mass).min(), 0.)), float(np.minimum(water, 0.).sum(axis=1).mean())


def measure(before, result, config, params, column, block):
    """The means of the block of ``block`` seconds from ``before``, whose ledger is zero, to ``result``."""
    after = result.state
    ledger = after.ledger

    def rate(total):
        return float(total) / block

    exchange, production = ({name: rate(value) for name, value in part.items()} for part in ledger.entropy)
    gaps = box.budget(before, after, config, params, column, block)
    air = result.snapshots.air
    line = {
        # Exact: the ground is held at t_ground.
        "sensible_heat": exchange["sensible heat"] * float(params.t_ground),
        "latent_heat": float(dycore.thermo.latent_heat(params.t_ground, params.planet)) * rate(ledger.evaporation),
        "radiation": rate(ledger.radiation),
        "rain": rate(ledger.rain),
        "exchange": exchange,
        "production": production,
        "imposed_work": rate(ledger.work),
        "energy_change": rate(ledger.radiation + ledger.lid_heat + ledger.work) + float(gaps["energy"]),
        "energy_gap": float(gaps["energy"]),
        "entropy_gap": float(gaps["entropy"]),
        "mass_gap": float(gaps["mass"]),
        "water_gap": float(gaps["water"]),
        "largest_wind": max(float(abs(u).max()) for u in air.wind),
        "largest_w": None if config.dycore.hydrostatic else float(abs(air.w).max()),
        "mean_wind": [round(float(u), 3) for u in np.asarray(air.wind[0]).mean(axis=(0, 2, 3))],
        "min_vapour": None,
        "negative_vapour_mass": None,
        "min_rain": None,
        "negative_rain_mass": None,
    }
    if config.kind != "dry":
        vapour, rain = air.water
        line["min_vapour"], line["negative_vapour_mass"] = below_zero(vapour, air.mass)
        line["min_rain"], line["negative_rain_mass"] = below_zero(rain, air.mass)
    return line


def _named(state):
    """({name: leaf}, structure) of a state."""
    paths, structure = jax.tree_util.tree_flatten_with_path(state)
    return {jax.tree_util.keystr(path): leaf for path, leaf in paths}, structure


def _sync(out):
    """Has what was written to the open file ``out`` on the disk."""
    out.flush()
    os.fsync(out.fileno())


def save(file, state, arguments, block, line):
    """Writes ``file`` under another name and renames it, so that it is never half written."""
    half_written = file.with_name("state.tmp.npz")
    with half_written.open("wb") as out:
        np.savez(out, arguments=json.dumps(arguments), block=block, line=line,
                 **{name: np.asarray(leaf) for name, leaf in _named(state)[0].items()})
        _sync(out)
    os.replace(half_written, file)


def load(file, template, arguments):
    """(state, block, line of that block) from ``file``; the state has the structure of ``template``.

    Exits if the file was made with other arguments."""
    with np.load(file) as saved:
        made_with = json.loads(str(saved["arguments"]))
        differ = [f"{name} {made_with.get(name)!r} there, {value!r} here"
                  for name, value in arguments.items() if made_with.get(name) != value]
        if differ:
            sys.exit(f"{file} was made with other arguments: {'; '.join(differ)}. Give the same, or another --out.")
        names, structure = _named(template)
        # Every block starts from a ledger of zeros, so a state saved before the ledger had an entry goes on.
        state = jax.tree_util.tree_unflatten(structure, [
            leaf if name.startswith(".ledger.") and name not in saved.files else saved[name]
            for name, leaf in names.items()])
        return state, int(saved["block"]), str(saved["line"])


def _append(file, line):
    with file.open("a") as out:
        out.write(line + "\n")
        _sync(out)


def _whole_lines(text):
    """The lines of ``text`` that end in a newline."""
    return text[:text.rfind("\n") + 1].splitlines(keepends=True)


def repair(file, block, line):
    """Drop from ``file`` a half-written last line and the lines of blocks after ``block``, that of the state, and
    append ``line``, that of ``block``, if it is not there."""
    text = file.read_text() if file.exists() else ""
    kept = [one for one in _whole_lines(text) if json.loads(one)["block"] <= block]
    if "".join(kept) != text:
        half_written = file.with_name("blocks.tmp.jsonl")
        with half_written.open("w") as out:
            out.write("".join(kept))
            _sync(out)
        os.replace(half_written, file)
    if not kept or json.loads(kept[-1])["block"] < block:
        _append(file, line)


def simulate(kind, hydrostatic, columns, levels, block, days, out, water_limiter=None, n_acoustic=None, longest=None,
             imposed_wind=False):
    """Blocks of the run in the folder ``out`` until it has ``days`` days."""
    config, params, column, initial = cases.pauluis_held(kind, columns, levels, SCHEME, hydrostatic, imposed_wind)
    water = Transport(SCHEME, water_limiter)
    config = replace(config, dycore=replace(config.dycore, water=water, n_acoustic=n_acoustic))
    arguments = {"kind": kind, "hydrostatic": hydrostatic, "columns": columns, "levels": levels, "block": block,
                 "scheme": SCHEME, "check_every": CHECK_EVERY, "water_limiter": water_limiter,
                 "n_acoustic": n_acoustic, "longest_step": longest,
                 "imposed_wind": imposed_wind or None}          # None without, as in a state from before the option
    state_file, lines_file = out / "state.npz", out / "blocks.jsonl"
    done, state = 0, initial
    if state_file.exists():
        state, done, line = load(state_file, initial, arguments)
        repair(lines_file, done, line)
    elif lines_file.exists():
        sys.exit(f"{lines_file} is there, but state.npz is not: give another --out.")
    last = math.ceil(days * 86400 / block - 1e-9)
    commit = _commit()
    if done < last:
        # A folder that cannot be made shows before the first block is computed.
        out.mkdir(parents=True, exist_ok=True)
    state = jax.tree.map(jax.numpy.asarray, state)
    for number in range(done + 1, last + 1):
        started = time.time()
        before = state._replace(ledger=jax.tree.map(jax.numpy.asarray, box.zero_ledger(config)))
        try:
            result, steps, restarts = advance(before, config, params, column, block, longest)
        except (FloatingPointError, ValueError) as error:
            if isinstance(error, ValueError) and not str(error).startswith("dt = "):
                raise
            kept = (f"The state in {state_file} is that of the block before" if state_file.exists()
                    else "There is no state yet")
            sys.exit(f"block {number} failed with {RESTARTS} restarts: {error}. {kept}.")
        measured = measure(before, result, config, params, column, block)
        state = result.state
        line = json.dumps({"block": number, "days": number * block / 86400, "kind": kind, **measured,
                           "dt": block / steps, "restarts": restarts, "seconds": round(time.time() - started, 3),
                           "commit": commit})
        save(state_file, state, arguments, number, line)
        _append(lines_file, line)
        print(f"block {number} of {last}: day {number * block / 86400:g}, dt {block / steps:.3g} s, "
              f"{time.time() - started:.0f} s", flush=True)


def table(lines, first_day, last_day, temperature):
    """Markdown of the means of the ``lines`` of the blocks that end after ``first_day`` and by ``last_day``, and of
    their halves: heat in W/m2, exchanges and productions times ``temperature`` (K).

    Exits unless the lines hold each of these blocks once."""
    if not lines:
        sys.exit("there is no line yet")
    length = lines[0]["days"] / lines[0]["block"]                                  # days of a block
    chosen = [line for line in lines if first_day + 1e-9 < line["days"] <= last_day + 1e-9]
    wanted = range(math.floor(first_day / length + 1e-6) + 1, math.floor(last_day / length + 1e-6) + 1)
    end = max(line["days"] for line in lines)
    if end < last_day - 1e-9 or [line["block"] for line in chosen] != list(wanted):
        sys.exit(f"the lines do not hold every block of days {first_day:g} to {last_day:g} once: the last one there is "
                 f"ends at day {end:g}")
    if len(chosen) < 2:
        sys.exit(f"days {first_day:g} to {last_day:g} hold {len(chosen)} blocks; the halves need 2")
    spans = [chosen, chosen[:len(chosen) // 2], chosen[len(chosen) // 2:]]

    def row(name, value):
        return [name, *(f"{np.mean([value(line) for line in span]):.2f}" for span in spans)]

    rows = [row(name.replace("_", " "), lambda line: line[name])
            for name in ("sensible_heat", "latent_heat", "radiation", "imposed_work")
            if name in chosen[0]]                               # lines from before the option have no work
    for part in ("exchange", "production"):
        rows += [row(f"{part}: {name}", lambda line: temperature * line[part][name]) for name in chosen[0][part]]
    rows.append(row("production: total", lambda line: temperature * sum(line["production"].values())))
    head = ["W/m2", "mean", "first half", "second half"]
    return "\n".join([f"days {first_day:g} to {last_day:g}, {len(chosen)} blocks, entropy x {temperature:g} K", ""]
                     + ["| " + " | ".join(cells) + " |" for cells in [head, ["---"] * 4, *rows]])


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["dry", "full"])
    parser.add_argument("--out", type=Path, required=True, help="the folder of the run")
    parser.add_argument("--days", type=float, help="model time to reach, from the start of the run")
    parser.add_argument("--non-hydrostatic", action="store_true")
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--levels", type=int, default=40)
    parser.add_argument("--block", type=float, default=BLOCK, help="s of model time per line (default: 6 h)")
    parser.add_argument("--water-limiter", choices=["monotone", "colella_sekora"], help="default: none")
    parser.add_argument("--n-acoustic", type=int, help="acoustic sub-steps, with --non-hydrostatic; default: none")
    parser.add_argument("--longest-step", type=float, help="s; default: as long as is stable")
    parser.add_argument("--imposed-wind", action="store_true", help="hold the mean wind of the paper")
    parser.add_argument("--table", metavar="A-B", help="print the means of days A to B and run nothing")
    parser.add_argument("--temperature", type=float, help="K, for --table (default: 281.3 full, 298.15 dry)")
    options = parser.parse_args(arguments)
    if options.table:
        first_day, last_day = map(float, options.table.split("-"))
        # A line that a run is writing has no newline yet.
        lines = [json.loads(line) for line in _whole_lines((options.out / "blocks.jsonl").read_text())]
        if lines and lines[0]["kind"] != options.kind:
            sys.exit(f"the run in {options.out} is {lines[0]['kind']}, not {options.kind}")
        print(table(lines, first_day, last_day, options.temperature or TEMPERATURE[options.kind]))
        return
    if options.days is None:
        parser.error("give --days, or --table")
    if options.n_acoustic is not None:
        if not options.non_hydrostatic:
            parser.error("--n-acoustic needs --non-hydrostatic")
        if options.n_acoustic < 2 or options.n_acoustic % 2:
            parser.error(f"--n-acoustic must be an even number of at least 2, got {options.n_acoustic}")
    if options.longest_step is not None and not 0 < options.longest_step < math.inf:
        parser.error(f"--longest-step must be positive and finite, got {options.longest_step}")
    simulate(options.kind, not options.non_hydrostatic, options.columns, options.levels, options.block, options.days,
             options.out, options.water_limiter, options.n_acoustic, options.longest_step, options.imposed_wind)


if __name__ == "__main__":
    main()
