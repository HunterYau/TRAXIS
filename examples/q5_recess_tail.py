"""Step 1 follow-up (diagnostic only; metrics keep the Hann burst): is the near-front bulk-P precursor set by the
Hann burst's slowly decaying spectral tail (sidelobes ~ f^-3, reaching frequencies neither mesh resolves)?
Repeats the ring causality check with a 5-cycle sin^4-windowed burst (sidelobes ~ f^-5).
python -m examples.q5_recess_tail
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

import examples.q5_recess_large as L

Q = L.Q; cL = Q.bulk_speeds()[0]; rows = []


def burst4(t, fc, cycles=5):
    Tb = cycles/fc; ins = (t >= 0) & (t <= Tb); return np.where(ins, np.sin(np.pi*t/Tb)**4*np.sin(2*np.pi*fc*t), 0.)


data = {(n, m): Q.load(Path('outputs/q5-recess-large'), f'{n}_healthy_{m}') for n in Q.MESHES for m in ('S0', 'A0')}
for mode in ('S0', 'A0'):
    for fc in Q.FREQS:
        for a in Q.ANGLES:
            row = dict(incident=mode, frequency_hz=fc, angle=int(a))
            tP = (Q.C[0]+Q.RING_R*np.cos(np.radians(a))-Q.XS)/cL
            for name in Q.MESHES:
                rec, dt, lab = data[name, mode]; n = len(rec); t = np.arange(n)*dt
                ids = [lab.index(f'ring{a}-top'), lab.index(f'ring{a}-bot')]; R = rec[:, :, ids].reshape(n, -1)
                b = burst4(np.arange(int(np.ceil(5/fc/dt))+1)*dt, fc)[:, None]; H = fftconvolve(R, b, axes=0)[:n]
                row[name] = float(abs(H[t < tP]).max()/abs(H).max())
            row['below_limit'] = max(row['Q5-2.5'], row['Q5-2.0']) < L.CAUSAL_LIMIT; row['finer_smaller'] = row['Q5-2.0'] < row['Q5-2.5']
            rows.append(row)
Path('docs/research-results/q5-recess-causes/tail_causality.json').write_text(json.dumps(rows, indent=1))
print('sin^4 burst: below 1e-6', sum(r['below_limit'] for r in rows), '/', len(rows), '| finer smaller', sum(r['finer_smaller'] for r in rows), '/', len(rows))
for r in rows:
    if not r['finer_smaller'] or (r['frequency_hz'] == 300e3 and r['angle'] in (0, 15, 90, 135)):
        print(' ', 'FAIL' if not r['finer_smaller'] else 'ok  ', r['incident'], int(r['frequency_hz']/1e3), r['angle'], 'coarse %.2e fine %.2e' % (r['Q5-2.5'], r['Q5-2.0']))
