"""Step 1 follow-up: is the bulk-P precursor at the far ring points set by the common time step?
Compares the healthy large-domain ring precursor (before the bulk-P time) for Q5-2.5 at dt and dt/2 and Q5-2.0 at dt.
python -m examples.q5_recess_halfdt
"""
import json
from pathlib import Path

import numpy as np

import examples.q5_recess_large as L

Q = L.Q


def precursor(out, name, mode, fc, a):
    rec, dt, lab = Q.load(Path(out), f'{name}_healthy_{mode}'); n = len(rec); t = np.arange(n)*dt
    xr = Q.C[0]+Q.RING_R*np.cos(np.radians(a)); tP = (xr-Q.XS)/Q.bulk_speeds()[0]
    ids = [lab.index(f'ring{a}-top'), lab.index(f'ring{a}-bot')]; H = Q.conv(rec[:, :, ids].reshape(n, -1), dt, fc)
    return float(abs(H[t < tP]).max()/abs(H).max())


rows = []
for mode in ('S0', 'A0'):
    for fc in Q.FREQS:
        for a in Q.ANGLES:
            r = dict(incident=mode, frequency_hz=fc, angle=int(a), coarse_dt=precursor('outputs/q5-recess-large', 'Q5-2.5', mode, fc, a),
                     coarse_half_dt=precursor('outputs/q5-recess-large-halfdt', 'Q5-2.5', mode, fc, a),
                     fine_dt=precursor('outputs/q5-recess-large', 'Q5-2.0', mode, fc, a))
            rows.append(r)
Path('docs/research-results/q5-recess-causes').mkdir(parents=True, exist_ok=True)
Path('docs/research-results/q5-recess-causes/halfdt_precursor.json').write_text(json.dumps(rows, indent=1))
for r in rows:
    if r['frequency_hz'] in (50e3, 300e3): print(r['incident'], int(r['frequency_hz']/1e3), r['angle'],
                                                  'coarse dt %.2e | coarse dt/2 %.2e | fine dt %.2e' % (r['coarse_dt'], r['coarse_half_dt'], r['fine_dt']))
