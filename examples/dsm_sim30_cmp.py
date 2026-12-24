"""G1: 30 x 0.75 mm at Z = (82.5, 182.5) mm, method L2f against the direct run.

  python -m examples.dsm_sim30_cmp predict     from the healthy run and the table only; saves the signals and their SHA256
  python -m examples.dsm_sim30_cmp compare     once; refuses unless the prediction is committed and unchanged
"""
import hashlib
import json
import subprocess
import sys

import numpy as np

from examples import dsm_dataset_json as dj, dsm_fits_fast as ff, dsm_fits_quick as fq, dsm_final_holdout as fh, dsm_holdout4_cmp as hc, dsm_assemble as da, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_plate_run as pr, dsm_ram as ram, dsm_sim as ds, dsm_stage6 as s6, dsm_wall_lean as wl

NODES, DROP, FMAX = 160, 3e-3, 440e3; SIG = ds.OUT/'prediction.npz'; PRE = 'G1_prediction.json'; FINAL = 'G1_comparison.json'


def table(D, d):
    """Top-convention table (807, NMAX+1, 3, 3) of any nominal recess, and its order limit per bin."""
    if (D, d) == (40, 2.): T = hc.table_full('S1')
    else: hc.SHAPE['any'] = (D, d); T = _generic(D, d)
    return T, np.array([hc.n_table(x) for x in T])


def _generic(D, d):
    from examples import dsm_rw_walls as rw
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import apply_conv, conv_table, load_T
    F = rw.grid_freqs('g1800'); st, T1 = load_T(tag(D, d)+hc.D20_LABEL)
    if 'N' not in st: raise RuntimeError(f'table {D} x {d} is not complete')
    c, q = conv_table(D, d, False, hc.D20_LABEL); fr = np.array(st['freqs_hz']); T = np.zeros((len(fr), da.NMAX+1, 3, 3), complex)
    for n, Tn in apply_conv(T1, c).items():
        if n <= da.NMAX: T[:, n] = np.nan_to_num(Tn[:, :3, :3])
    if len(fr) != len(F) or np.abs(fr-F).max() > 1e-3: raise RuntimeError('table bins differ from the grid')
    return T


def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def predict():
    ram.wait(2.5, 'prediction'); run = da.load_run(ds.OUT/'Z_healthy'); mat = pf.Material(); T, nT = table(30, .75); c = np.array(ds.Z)/1e3; fit = {}; tab = fq.Tables(); X = []; E = fq.kernels(run, tab.F, run['map_meta']['samples']); plain = ff.Plain()
    for m in ('P3', 'P5', 'P7'): _, j = s6.source_of(m); y, p = ff.load_patch(run, hc.group_at(run, s6.g_inv(j, ds.Z)), pr.transform(j)); X.append(fq.spectra(tab, E, y, p, c)[1])
    for m, z in zip(('P3', 'P5', 'P7'), tab.solve(X)): fit[('Z', m, True)] = z
    own = ff.fit(plain, [(run, (False, True))], 'Z', c, t_split=s6.T_SPLIT)[0]; fit[('Z', 'P1', False)], fit[('Z', 'P1', True)] = own; info = {}
    S = {'Z': dict(pos=c, a=.015, T=T, nT=nT)}; r = pl.plate(S, fit, run['volt'], run['ids'], run['dt'], lambda s, q, a, b: wl.build(mat, c, c, a, b, NODES, DROP, .015, FMAX, info), pr.cw_table(mat.f, run['dt']), mat, cols=('P1',))
    Y = r['signals']; np.savez(SIG, y=np.stack(list(Y.values())), keys=np.array([f'{k[1]}|{k[2]}' for k in Y])); out = dict(spot_mm=ds.Z, recess=(30, .75), method='L2f', nodes=NODES, drop=DROP, fmax=FMAX, bounces=r['J'], rule_met=r['met'], change=r['change'], sha256=sha(SIG), wall=info, table_orders=int(nT.max()))
    dj.dump(PRE, out); print(json.dumps(out, default=float)); return out


def direct():
    from examples import dsm_causal_band5 as c5, dsm_compare as dc
    d, h = dc.load_records(ds.OUT/'Z_defect'), dc.load_records(ds.OUT/'Z_healthy'); n = min(len(d['volt']), len(h['volt']))
    if d['dt'] != h['dt'] or d['ids'] != h['ids']: raise RuntimeError('records do not pair')
    return {(m, fc): y for m in hc.RX for fc, y in c5.direct_b(d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)], d['dt'], c5.BURSTS).items()}, d['dt']


def compare():
    if (dj.RES/FINAL).exists(): raise SystemExit('already compared: one comparison only')
    p = json.loads((dj.RES/PRE).read_text()); git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, check=True).stdout.strip()
    if git('status', '--porcelain', '--', 'examples', 'traxis', 'docs') or not git('ls-files', str(dj.RES/PRE)): raise SystemExit('commit the prediction and the code first')
    if sha(SIG) != p['sha256']: raise SystemExit('the prediction file has changed')
    if not all(json.loads((ds.OUT/x/'result.json').read_text())['accepted'] for x in ('Z_healthy', 'Z_defect')): raise SystemExit('runs not accepted')
    z = np.load(SIG); Y = {(a, float(b)): y.astype(float) for (a, b), y in zip((str(k).split('|') for k in z['keys']), z['y'])}; D, dt = direct(); res = fh.judge(Y, D, dt, '30x0.75 at Z'); dj.dump(FINAL, dict(commit=git('rev-parse', 'HEAD'), **res)); print(json.dumps(res['verdicts'], default=float)); print({k: v for k, v in res['by_receiver'].items()}, res['metrics']); return res


if __name__ == '__main__': dict(predict=predict, compare=compare)[sys.argv[1]]()
