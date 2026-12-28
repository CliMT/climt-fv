"""Errors of the waves with 40 layers: python wavecost.py DAMPING"""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
import tests.test_dycore_acoustic_gates as g
for nz, dts in ((40, (1.5, .75, .5, .375)), (20, (3.,)), (10, (6.,))):
    for dt in dts:
        config, planet, column, state = g._split(g.wave(nz))
        case = replace(config, sound_damping=float(sys.argv[1])), planet, column, state
        end, _, _ = g._advance(case, 1200., dt=dt)
        print(sys.argv[1], nz, dt, " ".join(f"{e:.5f}" for e in g._wave_errors(end, case, False)), flush=True)
