"""Step 1 follow-up: bulk-P causality with the discrete source/probe supports.
The line source (Lagrange weights on the source element's nodes) and each interpolated probe touch nodes up to one
element away from their nominal positions; the earliest possible discrete bulk-P arrival is therefore
min over (forward-most source node, probe support nodes) of distance / c_L. Reports both bounds.
python -m examples.q5_recess_support
"""
import json
from pathlib import Path

import numpy as np

import examples.q5_recess_large as L
from traxis.recess_slab import line_source

Q = L.Q; cL = Q.bulk_speeds()[0]; res = dict(meshes={}, rows=[])
sup = {}
for name in Q.MESHES:
    mesh = Q.mesh_for(name); ns = len(mesh.points); f = line_source(mesh, Q.XS, 'S0')
    src = np.flatnonzero(np.any(f.reshape(3, ns) != 0, axis=0)); xs_max = float(mesh.points[src, 0].max())
    pts = Q.points(); pr = Q.probes(mesh, pts); lab = [l for l, _ in pts]
    sup[name] = dict(xs_max=xs_max, probe_xmin={l: float(mesh.points[ids[w != 0], 0].min()) for l, (ids, w) in zip(lab, pr)})
    res['meshes'][name] = dict(source_nominal_x=Q.XS, source_support_xmax=xs_max)
    del mesh
for mode in ('S0', 'A0'):
    for fc in Q.FREQS:
        for a in Q.ANGLES:
            row = dict(incident=mode, frequency_hz=fc, angle=int(a))
            for name in Q.MESHES:
                rec, dt, lab = Q.load(Path('outputs/q5-recess-large'), f'{name}_healthy_{mode}'); n = len(rec); t = np.arange(n)*dt
                ids = [lab.index(f'ring{a}-top'), lab.index(f'ring{a}-bot')]; H = Q.conv(rec[:, :, ids].reshape(n, -1), dt, fc)
                s = sup[name]; xmin = min(s['probe_xmin'][f'ring{a}-top'], s['probe_xmin'][f'ring{a}-bot'])
                tP = (Q.C[0]+Q.RING_R*np.cos(np.radians(a))-Q.XS)/cL; tPd = max(xmin-s['xs_max'], 0.)/cL
                row[name] = dict(t_bulkP_s=tP, t_bulkP_discrete_s=tPd, nominal=float(abs(H[t < tP]).max()/abs(H).max()),
                                 discrete=float(abs(H[t < tPd]).max()/abs(H).max()) if tPd > 0 else 0.)
            c, f_ = row['Q5-2.5'], row['Q5-2.0']
            row['discrete_below_limit'] = max(c['discrete'], f_['discrete']) < L.CAUSAL_LIMIT
            row['discrete_finer_smaller'] = f_['discrete'] < c['discrete']
            res['rows'].append(row)
Path('docs/research-results/q5-recess-causes/support_causality.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res['meshes']))
fails = [r for r in res['rows'] if not r['discrete_finer_smaller']]
print('discrete bound: below 1e-6', sum(r['discrete_below_limit'] for r in res['rows']), '/', len(res['rows']),
      '| finer smaller', len(res['rows'])-len(fails), '/', len(res['rows']))
for r in fails: print('  fail', r['incident'], int(r['frequency_hz']/1e3), r['angle'], '%.2e %.2e' % (r['Q5-2.5']['discrete'], r['Q5-2.0']['discrete']))
for r in res['rows']:
    if r['frequency_hz'] == 300e3 and r['angle'] in (0, 90, 135): print(r['incident'], r['angle'], {k: r[k] for k in Q.MESHES})
