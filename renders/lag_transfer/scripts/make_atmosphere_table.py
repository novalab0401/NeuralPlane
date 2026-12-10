"""
Tabulate JSBSim's standard atmosphere (the one LAG's F-16 flies in) every 10 ft from 0 to 60,000 ft altitude ASL:
temperature (R), pressure (psf), density (slug/ft3), speed of sound (ft/s). LAGF16 interpolates this table, which at
this spacing reproduces JSBSim to about 1e-9 relative.
    python renders/lag_transfer/scripts/make_atmosphere_table.py   (writes envs/models/F16/lag_match/std_atmosphere.npz)
"""
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'envs'))
from models.jsbsim_f16_model import LAG_DATA, _quiet  # noqa: E402
import jsbsim  # noqa: E402

with _quiet():
    f = jsbsim.FGFDMExec(LAG_DATA)
    f.set_debug_level(0)
    f.load_model('f16')
f.set_dt(1 / 60)
f['ic/lat-geod-deg'], f['ic/long-gc-deg'], f['ic/u-fps'] = 60.0, 120.0, 700.0
alt = np.arange(0.0, 60000.0 + 1, 10.0)
rows = []
for h in alt:
    f['ic/h-sl-ft'] = h
    f.run_ic()
    assert abs(f['position/h-sl-ft'] - h) < 1e-6
    rows.append((f['atmosphere/T-R'], f['atmosphere/P-psf'], f['atmosphere/rho-slugs_ft3'], f['atmosphere/a-fps']))
rows = np.array(rows)
out = os.path.join(ROOT, 'envs', 'models', 'F16', 'lag_match', 'std_atmosphere.npz')
np.savez(out, alt=alt, T=rows[:, 0], P=rows[:, 1], rho=rows[:, 2], a=rows[:, 3])
print('wrote', out, rows.shape, 'at 25000 ft:', rows[2500])
