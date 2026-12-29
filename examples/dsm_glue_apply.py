"""Step 4 of the glue test (docs/dsm-glue-protocol.md): M0, M1, M2 on the direct 30 um signals from P1, and the comparison with the direct glue runs.

  python -m examples.dsm_glue_apply shares     S0/A0 parts of the recess signals from the plate calculation (fits, wall and table of recess Z, all 30 um)
  python -m examples.dsm_glue_apply predict    signals of all methods from 30 um data and the table only; saved with SHA256
  python -m examples.dsm_glue_apply compare    once; refuses unless the prediction and the code are committed
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

OWN_DATA = 'TRAXIS_DATA' not in os.environ and not Path('dataset510/local.cfg').exists()
if OWN_DATA: os.environ['TRAXIS_DATA'] = str(Path('outputs/dsm/glue/data').resolve())          # read when dsm_data is imported; filled by data_folder() unless a dataset folder is already set
from examples import dsm_glue as g, dsm_glue_table as gt

RX = tuple(f'P{i}' for i in range(2, 9)); CLASS = {'sym': (0, 2), 'anti': (1,)}; KEEP = 54; Z = (82.5, 182.5); DATA = g.OUT/'data'; F = gt.F


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def times(n, dt): return (np.arange(n//KEEP)+1)*KEEP*dt


# ------------------------------------------------------------------------------------------------------------ parts of the recess signal
def data_folder():
    """tables/ as dsm_data expects it, made of hard links to the local tables (no copy, no change)."""
    if not OWN_DATA: return
    m = DATA/'tables/material'; m.mkdir(parents=True, exist_ok=True)
    for src, dst in [(p, m/p.name) for p in Path('outputs/dsm/plate_fast/material').glob('all_*.npy')]+[(Path('dataset510/tables/CW.npy'), DATA/'tables/CW.npy')]:
        if not dst.exists(): os.link(src, dst)


def shares():
    data_folder()
    from examples import dsm_dataset_plate as dp, dsm_full_method as fm, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_plate_run as pr, dsm_ram as ram, dsm_symmetry as sy, dsm_wall_matrix as wm
    ram.wait(1.8, 'parts of the recess signal'); mat = pf.Material(); z = np.load('dataset510/tables/scattering/D30_d0.75.npz'); S = {'Z': dict(pos=np.array(Z)/1e3, a=.015, T=z['T'], nT=z['nT'])}; h = gt.Run('Z_healthy', Path('outputs/dsm/sim30'))
    C = np.load(f'outputs/dsm/dataset/fits/x{Z[0]:g}_y{Z[1]:g}.npy', mmap_mode='r'); keys = [(m, q) for m in dp.ALL for q in (False, True)]; fit = {('Z', *k): np.array(C[i]) for i, k in enumerate(keys) if k[1] or k[0] == 'P1'}
    j, x, y = dp.wall_class(Z, Z); W = wm.WallM.load(dp.wall_path('outputs/dsm/dataset/walls40', x, y, dp.wall_limits(mat))); W = sy.wall_image(W, j) if j else W

    def calc(f, jmax): return pl.plate(S, f, h.volt, h.ids, h.dt, lambda *a: W, pr.cw_table(mat.f, h.dt), mat, cols=('P1',), keep=False, jmax=jmax)
    r = calc(fit, fm.JMAX); full = r['spectra'][0]; J = r['J']; fm.LIMIT = -1.; parts = {}

    def only(v, c): o = np.zeros_like(v); o[..., list(CLASS[c])] = v[..., list(CLASS[c])]; return o
    for m in CLASS:
        for n in CLASS: parts[(m, n)] = calc({k: only(v, n if k[2] else m) for k, v in fit.items()}, J)['spectra'][0]; print(m, n, float(np.linalg.norm(parts[(m, n)])/np.linalg.norm(full)), flush=True)
    e = float(np.linalg.norm(sum(parts.values())-full)/np.linalg.norm(full)); print('bounces', J, 'sum of parts against the whole', e)
    if e > 1e-4: raise ArithmeticError('parts do not add up')
    np.savez(g.OUT/'shares_Z.npz', full=full, parts=np.stack([[parts[(m, n)] for n in CLASS] for m in CLASS]), rx=np.array(r['rx']), bounces=J, frequency_hz=mat.f)


# ------------------------------------------------------------------------------------------------------------ corrections (spectra on the 807 frequencies)
def healthy_parts(run, T, constants):
    """X (rx, 2, nf): S0 and A0 part of the 30 um voltage at every receiver, from the rings around it."""
    out = {}
    for r in [q for q in run.ids if q != run.tx]: R, s, a = run.field(r); am, mis = R.amplitudes(s, a); out[r] = T.R30*am[:, :, 1].T*np.array(constants)[:, None]
    return out


def m2_healthy(X, s, r): return ((s*r-1)*X).sum(0)


def m2_defect(P, Pself, s, r, r_self, H, dH, Rw):
    """Change of the recess spectrum. P, Pself (2, 2, nf): parts sent as m, received as n, at the receiver and back at the transmitter; H, dH: 30 um healthy spectrum and its change."""
    f = s[:, None]*r[None]; rho = Rw*Pself.sum((0, 1)); rho2 = Rw*(s[:, None]*r_self[None]*Pself).sum((0, 1)); return Rw*((f-1)*P).sum((0, 1))-(rho2*(H+dH)-rho*H)


def predict():
    from examples import dsm_causal_band5 as c5, dsm_response as rs
    from examples.dsm_glue_full import GLUE
    T = gt.Table(); sim = Path('outputs/dsm/sim30'); h, d, R30 = gt.Run('Z_healthy', sim), gt.Run('Z_defect', sim), gt.Run('R30'); same = float(np.abs(R30.volt-h.volt).max()/np.abs(h.volt).max()); print('1b: R30 against Z_healthy, bit-identical', np.array_equal(R30.volt, h.volt), 'largest relative difference', same)
    if same > 1e-9: raise SystemExit('check 1b failed')
    dt, n = h.dt, len(h.volt); t = times(n, dt); S = gt.burst_filters(dt); sc = 2*dt/gt.PERIOD; Rw = c5.R_window(F); con = [complex(x) for x in json.loads((g.RES/'pair.json').read_text())['split_at_B']['constants']]; X = healthy_parts(R30, T, con)
    z = np.load(g.OUT/'shares_Z.npz'); P = z['parts']; ix = z['rx'].tolist(); s = T.send(GLUE['P1']); s1 = T.single(GLUE['P1'], 'send'); out = {}; info = {}; syn = lambda q: rs.rebuild(q[None], S, F, t, sc)[0]
    for r in RX:
        i = h.ids.index(r); vh = h.volt[:, i]; vd = d.volt[:, i]-vh; H, D = rs.dft(vh, F, dt), rs.dft(vd, F, dt); w = T.receive(GLUE[r]); c = s1*T.single(GLUE[r], 'receive'); dH = m2_healthy(X[r], s, w); k = ix.index(r); dD = m2_defect(P[:, :, k], P[:, :, ix.index('P1')], s, w, T.receive(GLUE['P1']), H, dH, Rw)
        b = lambda v: np.stack([y[KEEP-1::KEEP] for y in c5.direct_b(v, dt, gt.BURSTS).values()]); bh, bd = b(vh), b(vd); out[r] = np.stack([[bh, syn(H*c), bh+syn(dH)], [bd, syn(D*c), bd+syn(dD)]]); sh = syn(X[r].sum(0)); W = t <= 4e-4; q = np.linalg.norm
        calc = syn(Rw*P[:, :, k].sum((0, 1))-Rw*P[:, :, ix.index('P1')].sum((0, 1))*H); info[r] = dict(split_sum_against_healthy=(q((sh-bh)[:, W], axis=1)/q(bh[:, W], axis=1)).tolist(), S0_share_healthy=(q(syn(X[r][0])[:, W], axis=1)/q(bh[:, W], axis=1)).tolist(), calculation_against_direct_recess_signal=(q((calc-bd)[:, W], axis=1)/q(bd[:, W], axis=1)).tolist()); print(r, {k: np.round(v, 3).tolist() for k, v in info[r].items()}, flush=True)
    p = g.OUT/'prediction.npz'; np.savez(p, y=np.stack([out[r] for r in RX]).astype(np.float32), t=t, rx=np.array(RX), bursts=np.array(gt.BURSTS)); gt.dump('prediction.json', dict(sha256=sha(p), table_sha256=sha(g.OUT/'table.npz'), glue_um=GLUE, order='(receiver, healthy/defect, M0/M1/M2, burst, time)', check_1b=dict(bit_identical=bool(np.array_equal(R30.volt, h.volt)), largest=same), split=info)); print('saved', sha(p))


# ------------------------------------------------------------------------------------------------------------ comparison, once
def best_factor(y, s, W):
    """Best single complex factor of y (one burst) fitted to the answer s."""
    from scipy.signal import hilbert
    a = hilbert(y); B = np.stack([a.real, -a.imag], 1); x = np.linalg.lstsq(B[W], s[W], rcond=None)[0]; return B@x


def compare():
    import subprocess
    from examples import dsm_causal_band5 as c5, dsm_rw_e as re
    if (g.RES/'comparison.json').exists(): raise SystemExit('already compared: one comparison only')
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, check=True).stdout.strip(); pj = g.RES/'prediction.json'
    if git('status', '--porcelain', '--', 'examples', 'traxis', 'docs') or not git('ls-files', str(pj)): raise SystemExit('commit the prediction and the code first')
    if sha(g.OUT/'prediction.npz') != json.loads(pj.read_text())['sha256']: raise SystemExit('the prediction file has changed')
    A, B = gt.Run('G_healthy'), gt.Run('G_defect'); z = np.load(g.OUT/'prediction.npz'); t = z['t']; W = t <= 4e-4; res = {}; rows = []; true = []
    if not all(json.loads((g.OUT/x/'result.json').read_text())['accepted'] for x in ('G_healthy', 'G_defect')): raise SystemExit('runs not accepted')
    for i, r in enumerate(RX):
        k = A.ids.index(r); b = lambda v: np.stack([y[KEEP-1::KEEP] for y in c5.direct_b(v, A.dt, gt.BURSTS).values()]); S = (b(A.volt[:, k]), b(B.volt[:, k]-A.volt[:, k])); true.append(S)
        for q, kind in enumerate(('healthy', 'defect')):
            Y = {m: z['y'][i, q, j].astype(float) for j, m in enumerate(('M0', 'M1', 'M2'))}; Y['best single factor'] = np.stack([best_factor(y, s, W) for y, s in zip(Y['M0'], S[q])])
            for m, y in Y.items():
                for fc, (e, p), a, s in zip(gt.BURSTS, gt.compare(y, S[q], t, 4e-4), y, S[q]): x = re.row_metrics(a, s, t, fc); rows.append(dict(signal=kind, method=m, rx=r, kHz=fc/1e3, envelope=e, phase_periods=p, arrival_periods=x['arrival_diff_periods'], raw=x['raw_error'], amplitude=x['amplitude_error']))
    for kind in ('healthy', 'defect'):
        for m in ('M0', 'M1', 'M2', 'best single factor'):
            R = [r for r in rows if r['signal'] == kind and r['method'] == m]; e = max(R, key=lambda r: r['envelope']); p = max(R, key=lambda r: r['phase_periods']); a = max(R, key=lambda r: abs(r['arrival_periods'])); res[f'{kind} {m}'] = dict(signals=len(R), worst_envelope=e['envelope'], at=f"{e['rx']} {e['kHz']:g} kHz", median_envelope=float(np.median([r['envelope'] for r in R])), worst_timing=p['phase_periods'], timing_at=f"{p['rx']} {p['kHz']:g} kHz", median_timing=float(np.median([r['phase_periods'] for r in R])), worst_arrival=abs(a['arrival_periods']), worst_raw=max(r['raw'] for r in R), within_limits=sum(r['envelope'] <= .05 and r['phase_periods'] <= .01 for r in R), passed=bool(e['envelope'] <= .05 and p['phase_periods'] <= .01))
            print(f'{kind:8s}{m:20s}', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[f'{kind} {m}'].items()}, flush=True)
    np.savez(g.OUT/'truth.npz', y=np.array(true).astype(np.float32), t=t); gt.dump('comparison.json', dict(commit=git('rev-parse', 'HEAD'), limits=dict(envelope=.05, timing=.01), summary=res, passed={m: bool(res[f'healthy {m}']['passed'] and res[f'defect {m}']['passed']) for m in ('M0', 'M1', 'M2')}, rows=rows)); print({m: res[f'healthy {m}']['passed'] and res[f'defect {m}']['passed'] for m in ('M0', 'M1', 'M2')})


if __name__ == '__main__': dict(shares=shares, predict=predict, compare=compare)[sys.argv[1]]()
