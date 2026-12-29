"""Parts of the comparison with CAM-FV (issues 37 and 38), several at a time, one thread each.

    PYTHONPATH=$PWD python .../camfv.py PART FOLDER

PART is a key of PARTS; NPROC says how many go at once. The numbers go to validation/results/<commit>.json, the output
of each piece to FOLDER, and a piece that has ended there is not run again. pytest calls a number worse than CAM-FV's a
failure, so look at the output for what went wrong otherwise.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIMITERS = ("monotone", "colella_sekora")
SMOOTH = ("--ours-limiter", "colella_sekora")
COARSE = [f"test_suite1 and -{grid}-cn{courant}]" for grid, courant in (
    ("0.75", 0.2), ("1", 0.2), ("1.5", 0.2), ("1", 0.8), ("0.75", 1.2), ("1.5", 1.2), ("1", 1.2), ("2", 0.2),
    ("2", 0.8), ("2", 1.2))] + ["test_suite3"]
FINE = [f"test_suite1 and -{grid}-cn{courant}]" for grid, courant in (
    ("0.125", 1.2), ("0.25", 0.2), ("0.25", 0.8), ("0.5", 0.8), ("0.5", 0.2), ("0.25", 1.2), ("0.5", 1.2))]
PARTS = {
    "1-1": [("test_suite2 and 2a-", "--ours-limiter", name) for name in LIMITERS],
    "1-2": [("test_suite2 and 2b- and -1]", "--ours-limiter", name) for name in LIMITERS],
    "1-2-half-degree": [("test_suite2 and 2b- and -0.5]", "--ours-limiter", name) for name in LIMITERS],
    "coarse": [(test, *SMOOTH, *scheme) for scheme in ((), ("--ours-scheme", "centred6")) for test in COARSE],
    "fine": [(test, *SMOOTH) for test in FINE],
}


def piece(folder, chosen):
    name = "".join(c if c.isalnum() or c in ".-_" else "_" for c in " ".join(chosen).replace("--ours-", ""))
    done, log = folder / f"{name}.done", folder / f"{name}.txt"
    if not done.exists():
        with open(log, "w") as out:
            command = [sys.executable, "-m", "pytest", "tests/validation", "-m", "validation", "-q", "--tb=line",
                       "--override-ini", "addopts=", "-k", *chosen]
            code = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT,
                                  env={**os.environ, "OMP_NUM_THREADS": "1"}).returncode
        if code not in (0, 1):
            return f"{name}: pytest ended with {code}"
        done.touch()
    print(name, log.read_text().strip().splitlines()[-1], flush=True)
    return ""


def main(part, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(int(os.environ.get("NPROC", 1))) as pool:
        wrong = [text for text in pool.map(lambda chosen: piece(folder, chosen), PARTS[part]) if text]
    sys.exit("\n".join(wrong) or 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
