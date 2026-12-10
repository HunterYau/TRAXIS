"""Step 1 rerun: Q5 2.5 vs 2.0 recess patch on a large interior (340 x 340 mm about the symmetry plane)
with the flat layer interface at z = 1.5 mm, so the Phase 2 windowed metric applies at 150-300 kHz.
Redefined causality / pre-recess checks (bulk-P time, limit 1e-6 and finer < coarser).

python -m examples.q5_recess_large setup|analyze <out> ;  run <out> <Q5-2.5|Q5-2.0>
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples import q5_recess_patch as Q

# geometry (m): the Step 1 layout (source 25 mm before the recess, ring 25 mm) in a larger interior
Q.LX, Q.LY, Q.W = .44, .22, .05; Q.X_IN = (.05, .39); Q.Y_IN = .17
Q.C = np.array([.22, 0.]); Q.XS = .18; Q.PRE_X = (.185, .19, .195, .2); Q.T_REC = 90e-6
Q.INTERFACE_Z = Q.DEPTH
Q.MESHES = {'Q5-2.5': (5, .0025, .0175, 3, 4), 'Q5-2.0': (5, .002, .018, 4, 5)}
Q.DOCS = Path('docs/research-results/q5-recess-large')
CAUSAL_LIMIT = 1e-6


def stage_analyze(out):
    from traxis.mesh_pass_metrics import defect_induced
    res = dict(setup=json.loads((out/'setup.json').read_text()), runs={})
    for p in sorted(out.glob('*.json')):
        if p.name != 'setup.json': res['runs'][p.stem] = json.loads(p.read_text())
    cL = Q.bulk_speeds()[0]; R_ = {}
    for name in Q.MESHES:
        for plate in ('healthy', 'defect'):
            for mode in ('S0', 'A0'): R_[name, plate, mode] = Q.load(out, f'{name}_{plate}_{mode}')
    rec0, dt, lab = R_['Q5-2.0', 'healthy', 'S0']; n = len(rec0); t = np.arange(n)*dt
    taper = np.ones(n); m5 = int(round(5e-6/dt)); taper[-m5:] = .5*(1+np.cos(np.pi*np.arange(1, m5+1)/m5))
    # (1) windowed Phase 2 scattered-field comparison
    scat = {}
    for name in Q.MESHES:
        for inc in ('S0', 'A0'):
            d = Q.ring_channels(R_[name, 'defect', inc][0], lab); h = Q.ring_channels(R_[name, 'healthy', inc][0], lab)
            for k in d:
                for fc in Q.FREQS: scat[name, inc, k, fc] = (Q.conv(d[k]*taper, dt, fc), Q.conv(h[k]*taper, dt, fc))
    rows = []
    for inc in ('S0', 'A0'):
        for fc in Q.FREQS:
            for ch in ('S0', 'A0', 'SH0'):
                ringmax = max(Q.env(scat['Q5-2.0', inc, (a, ch), fc][0]-scat['Q5-2.0', inc, (a, ch), fc][1]).max() for a in Q.ANGLES)
                for a in Q.ANGLES:
                    if ch == 'SH0' and a in (0, 180): continue
                    dc, hc = scat['Q5-2.5', inc, (a, ch), fc]; df, hf = scat['Q5-2.0', inc, (a, ch), fc]
                    r = defect_induced(t, dc, hc, df, hf, fc, Q.window_end(fc, inc, a))
                    rows.append(dict(incident=inc, frequency_hz=fc, channel=ch, angle=int(a), window_end_s=r['window_end_s'],
                                     arrival_difference_periods=r.get('arrival_difference_periods'), arrival_pass=r.get('arrival_pass'),
                                     inside=r['direct_packet_inside_window'], envelope_relative=r['envelope_relative'],
                                     phase_periods=r['phase_periods'], windowed_pass=r['windowed_pass'],
                                     fine_peak_over_ring_peak=float(Q.env(df-hf).max()/ringmax),
                                     full_record_envelope_relative=float(np.linalg.norm(Q.env(dc-hc)-Q.env(df-hf))/np.linalg.norm(Q.env(df-hf)))))
    res['scattered_windowed'] = rows
    # (2) redefined causality (ring, healthy total field) and pre-recess defect - healthy, bulk-P times
    caus, pre = [], []
    for inc in ('S0', 'A0'):
        for fc in Q.FREQS:
            for a in Q.ANGLES:
                xr = Q.C[0]+Q.RING_R*np.cos(np.radians(a)); tP = (xr-Q.XS)/cL; v = {}
                for name in Q.MESHES:
                    h = R_[name, 'healthy', inc][0]; ids = [lab.index(f'ring{a}-top'), lab.index(f'ring{a}-bot')]
                    Hb = Q.conv(h[:, :, ids].reshape(n, -1), dt, fc); v[name] = float(abs(Hb[t < tP]).max()/abs(Hb).max())
                caus.append(dict(incident=inc, frequency_hz=fc, angle=int(a), t_bulkP_s=tP, coarse=v['Q5-2.5'], fine=v['Q5-2.0'],
                                 below_limit=v['Q5-2.0'] < CAUSAL_LIMIT and v['Q5-2.5'] < CAUSAL_LIMIT, finer_smaller=v['Q5-2.0'] < v['Q5-2.5']))
            for x in Q.PRE_X:
                ids = [lab.index(f'pre{x*1e3:.0f}-top'), lab.index(f'pre{x*1e3:.0f}-bot')]
                tP = (Q.C[0]-Q.R-Q.XS)/cL+(Q.C[0]-Q.R-x)/cL; v = {}
                for name in Q.MESHES:
                    d, h = R_[name, 'defect', inc][0], R_[name, 'healthy', inc][0]
                    Db, Hb = Q.conv((d-h)[:, :, ids].reshape(n, -1), dt, fc), Q.conv(h[:, :, ids].reshape(n, -1), dt, fc)
                    v[name] = float(abs(Db[t < tP]).max()/abs(Hb).max())
                pre.append(dict(incident=inc, frequency_hz=fc, x_m=x, t_bulkP_s=tP, coarse=v['Q5-2.5'], fine=v['Q5-2.0'],
                                below_limit=v['Q5-2.0'] < CAUSAL_LIMIT and v['Q5-2.5'] < CAUSAL_LIMIT, finer_smaller=v['Q5-2.0'] < v['Q5-2.5']))
    res['causality_bulkP'] = caus; res['pre_recess_bulkP'] = pre
    # (3) SH0 conversion (fine mesh) for the record
    conv_rows = []
    for name in Q.MESHES:
        for inc in ('S0', 'A0'):
            hin = R_[name, 'healthy', inc][0]; i, j = lab.index('pre185-top'), lab.index('pre185-bot')
            inc_ch = (hin[:, 0, i]+hin[:, 0, j])/2 if inc == 'S0' else (hin[:, 2, i]+hin[:, 2, j])/2
            for fc in Q.FREQS:
                pk = {ch: max(Q.env(scat[name, inc, (a, ch), fc][0]-scat[name, inc, (a, ch), fc][1]).max() for a in Q.ANGLES) for ch in ('S0', 'A0', 'SH0')}
                ainc = float(Q.env(Q.conv(inc_ch, dt, fc)).max())
                conv_rows.append(dict(mesh=name, incident=inc, frequency_hz=fc, **{f'{c}_over_incident': pk[c]/ainc for c in pk}))
    res['sh0_conversion'] = conv_rows
    Q.DOCS.mkdir(parents=True, exist_ok=True); (Q.DOCS/'results.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2])
    if stage == 'setup': Q.stage_setup(out)
    elif stage == 'run': Q.stage_run(out, sys.argv[3])
    else: stage_analyze(out)
