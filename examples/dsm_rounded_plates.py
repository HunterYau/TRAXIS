"""The real plates P02 to P06 with rounded inside corners, their glue parts, and sharp against rounded. Plan: docs/dsm-rounded-corner-protocol.md. CPU only, one process.

  python -m examples.dsm_rounded_plates same       P05 with the stored SHARP tables again (plate and glue parts), against the stored files: shows that everything but the table is the same
  python -m examples.dsm_rounded_plates make       plates, glue parts, proof for every plate -> real_plate_rounded_corners
  python -m examples.dsm_rounded_plates compare    sharp against rounded: total change, strength, timing, absolute difference

Walls, position data and healthy signals are only read; a missing one stops the program, it is never built here.
"""
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
H = Path('/mnt/nvme/hunter'); os.environ['TRAXIS_DATA'] = str(H/'dataset-1700')

import numpy as np

from examples import dsm_rounded as ro

CALC = H/'TRAXIS-adaptive-calculation'; SHARP = H/'real_plate_predictions'; OUT = H/'real_plate_rounded_corners'; NAMES = ('P02', 'P03', 'P04', 'P05', 'P06'); KHZ = (100, 150, 200, 250, 300); T_END = 400e-6; WEAK = .1; PLATE_SAME = 1e-5
LABEL = 'testing only, never for training and never for choosing settings'


def plan(): P = {p['plate']: p for p in json.loads((SHARP/'R06_plan.json').read_text())['plates']}; return {n: P[n] for n in NAMES}


def ready(D, d):
    """The checked rounded table of this size exists."""
    try: ro.load(D, d); return True
    except (OSError, ValueError, KeyError): return False


def new_name(n): return f'{n}_rho{ro.RHO_MM:g}'


def bench():
    """Read only: every needed wall and position file must be there, and building is switched off."""
    from examples import dsm_dataset_plate as dp, dsm_dataset_run as dr, dsm_store as st
    def never(*a, **k): raise RuntimeError('a wall or position file is missing; nothing is built in the read-only folders')
    dp.build_wall = never; dp.ft.Map = never; L = dp.wall_limits(dp.pf.Material()); need = []
    for p in plan().values():
        pts = [dr.pt(q) for q in p['defects']]; need += [CALC/f'fits/x{a[0]:g}_y{a[1]:g}.npy' for a in pts]+[dp.wall_path(CALC/'walls', *dp.wall_class(a, b)[1:], L) for a in pts for b in pts]
    if (m := [str(p) for p in need if not st.ready(p)]): raise SystemExit(f'missing: {m}')
    return dp, dp.Bench(CALC/'walls', CALC/'fits', sealed=True, shared=CALC/'shared'), sorted({str(p) for p in need})


def glue(plate, folder, table_of):
    from examples import dsm_glue_tool as gt
    return gt.parts(plate, CALC/'fits', CALC/'walls', folder, table_of=table_of)


def same():
    dp, b, _ = bench(); d = ro.WORK/'same_sharp'; shutil.rmtree(d, ignore_errors=True); p = plan()['P05']; r = dp.make(b, 'P05', p['defects'], d/'plates'); assert r['accepted'], r['problems']; f = d/'plates/P05.npz'; q, _ = glue(f, d/'glue', lambda D, e: np.load(dp.table_path(D, e))); e = {}
    for new, old, keys in ((f, SHARP/'plates/P05.npz', ('y', 't', 'response', 'response_direct', 'response_drive')), (q, SHARP/'glue_parts/P05.parts.npz', ('parts',))):
        with np.load(new) as x, np.load(old) as y: e.update({k: float(np.abs(x[k]-y[k]).max()/np.abs(y[k]).max()) for k in keys})
    ok = max(e.values()) <= PLATE_SAME; ro.dump(ro.RES/'same_plate_sharp.json', dict(plate='P05', largest_relative_difference=e, limit=PLATE_SAME, passed=ok)); print('same plate from the sharp tables', 'PASSED' if ok else 'FAILED', e); return ok


def make():
    """Makes every plate whose rounded tables are ready. A plate already made from the same tables, with its file unchanged and its proof passed, is left as it is."""
    dp, b, used = bench(); info = {}; proof = {}; kept = json.loads((OUT/'PROOF.json').read_text())['plates'] if (OUT/'PROOF.json').exists() else {}
    def table_of(D, d): T, n, i = ro.load(D, d); info[(float(D), float(d))] = i; return T, n
    for k in ('plates', 'glue_parts', 'tables'): (OUT/k).mkdir(parents=True, exist_ok=True)
    (OUT/'README.txt').write_text('real_plate_rounded_corners: simulated signals of the real plates P02 to P06; every hole has a 0.25 mm rounded inside corner between wall and floor, the rim at the surface is sharp.\nFOR TESTING ONLY. NEVER for training, and never for choosing settings.\nplates/ signals, glue_parts/ S0 and A0 parts for other glue thicknesses, tables/ the rounded tables used, comparison/ sharp against rounded, PROOF.json one record per plate.\nThe sharp versions are in real_plate_predictions. Everything except the scattering table is the same.\n'+(f'EXCEPTION in the 40 x 2.0 table (plates P04 and P05): {ro.EXCEPTION[(40, 2.)]["text"]}\n' if ready(40, 2.) else '')+(f'NOISE FIX in the 40 x 2.0 table (plates P04 and P05): {(z := ro.load(40, 2.)[2]["noise_fix"])["what"]}. Why: {z["why"]}. Effect: {z["effect"]}. {z["accepted"]} The original table and the first P04 are in {z["original_kept_in"]}.\n' if ready(40, 2.) and 'noise_fix' in ro.load(40, 2.)[2] else ''))
    have = [s for s in ro.LEVEL if ready(*s)]; missing = {}
    for s in have: T, n, i = ro.load(*s); [shutil.copy2(q, OUT/'tables') for x in ('.npz', '.json') if not (o := OUT/'tables'/(q := ro.TABLES/f'{Path(i["file"]).stem}{x}').name).exists() or ro.sha(o) != ro.sha(q)]
    for n, p in plan().items():
        if (m := [f'{q["diameter"]:g} x {q["depth"]:g}' for q in p['defects'] if not ready(q['diameter'], q['depth'])]): missing[n] = f'no checked rounded table for {", ".join(m)}'; print(n, 'NOT MADE:', missing[n], flush=True); continue
        f = OUT/f'plates/{new_name(n)}.npz'; g = OUT/f'glue_parts/{new_name(n)}.parts.npz'; info.clear(); [ro.load(q['diameter'], q['depth']) for q in p['defects']]; tab = [dict(ro.load(q['diameter'], q['depth'])[2], hole=i+1) for i, q in enumerate(p['defects'])]; old = SHARP/f'plates/{n}.npz'
        if (k := kept.get(n)) and k['passed'] and f.exists() and g.exists() and ro.sha(f) == k['sha256'] and [t['sha256'] for t in k['tables']] == [t['sha256'] for t in tab]: proof[n] = k; print(n, 'already made', flush=True); continue
        for x in (f, g): x.unlink(missing_ok=True)
        extra = dict({k: p[k] for k in ('split', 'group')}, kind='real_plate_rounded', use=LABEL, training_allowed=False, defect_kind=f'flat round recess, bottom face, inside corner rounded {ro.RHO_MM:g} mm (wall/floor), rim at the surface sharp', corner_radius_mm=ro.RHO_MM, scattering_tables=tab, real_plate=n, sharp_version=dict(file=str(old), sha256=ro.sha(old)))
        if (x := [t['accepted_exception'] for t in tab if 'accepted_exception' in t]): extra['accepted_exception'] = x[0]
        if (y := [t['noise_fix'] for t in tab if 'noise_fix' in t]): extra['noise_fix'] = y[0]
        r = dp.make(b, new_name(n), p['defects'], OUT/'plates', refused=OUT/'refused', extra=extra, table_of=table_of)
        if not r['accepted']: missing[n] = f'refused: {r["problems"]}'; print(n, 'NOT MADE:', missing[n], flush=True); continue
        q, err = glue(f, OUT/'glue_parts', lambda D, d: dict(zip(('T', 'nT'), ro.load(D, d))))
        with np.load(f) as z, np.load(old) as o, np.load(q) as gp:
            m = json.loads(str(z['meta'])); mo = json.loads(str(o['meta'])); ys, yr = o['y'].astype(float), z['y'].astype(float); ch = np.linalg.norm(yr-ys, axis=-1)/np.linalg.norm(ys, axis=-1); c = dict(used_the_rounded_tables=info == {(float(t['diameter']), float(t['depth'])): {k: v for k, v in t.items() if k != 'hole'} for t in tab}, table_hash_in_file=[t['sha256'] for t in m['scattering_tables']] == [ro.sha(ro.TABLES/t['file']) for t in tab], corner_radius_in_file=m['corner_radius_mm'] == ro.RHO_MM, same_holes=m['defects'] == mo['defects'], same_healthy=m['healthy_sha256'] == mo['healthy_sha256'], same_pairs_times_bursts=all(np.array_equal(z[k], o[k]) for k in ('t', 'transmitter', 'receiver', 'burst_hz')), every_signal_differs=bool((ch > 1e-4).all()), glue_parts_belong_to_it=str(gp['plate_sha256']) == ro.sha(f), glue_parts_differ=float(np.abs(gp['parts']-np.load(SHARP/f'glue_parts/{n}.parts.npz')['parts']).max()) > 0, never_training=m['training_allowed'] is False)
            if x: c['exception_in_file'] = m['accepted_exception'] == x[0] and 'Accepted by Hunter' in m['accepted_exception']['text']
            if y: c['noise_fix_in_file'] = m['noise_fix'] == y[0] and 'Accepted by Hunter' in m['noise_fix']['accepted']
        proof[n] = dict(file=str(f), sha256=ro.sha(f), tables=tab, corner_radius_mm=ro.RHO_MM, smallest_change=float(ch.min()), median_change=float(np.median(ch)), largest_change=float(ch.max()), glue_parts_error_of_sum=err, checks=c, passed=all(c.values())); print(n, 'PASSED' if proof[n]['passed'] else 'FAILED', json.dumps({k: v for k, v in proof[n].items() if k != 'tables'}), flush=True)
    ok = all(p['passed'] for p in proof.values()) and bool(proof); o = dict(plates=proof, not_made=missing, read_only_inputs=used, commit=dp.st.commit(), passed=ok, complete=len(proof) == 5); ro.dump(OUT/'PROOF.json', o); ro.dump(ro.RES/'plates_proof.json', o); print('plates', 'PASSED' if ok else 'FAILED'); return ok


def timing(a, b, dt, f):
    """Delay of b against a in periods of f (positive: later): highest point of the cross-correlation within half a period, between samples by a parabola."""
    from scipy.signal import fftconvolve
    up = 8; n = len(a)*up; from scipy.signal import resample
    x, y = resample(a, n), resample(b, n); c = fftconvolve(y, x[::-1]); m = n-1; w = int(.5/f/dt*up); s = c[m-w:m+w+1]; i = int(np.argmax(s)); o = 0.
    if 0 < i < 2*w: l, k, r = s[i-1:i+2]; o = .5*(l-r)/(l-2*k+r)
    return (i-w+o)*dt/up*f


def compare():
    """Window 0-400 us as in the plate checks. weak: strength below 10 % of the strongest pair of the same plate and frequency."""
    rows = []; out = {}; made = [n for n in NAMES if (OUT/f'plates/{new_name(n)}.npz').exists()]
    for n in made:
        with np.load(SHARP/f'plates/{n}.npz') as o, np.load(OUT/f'plates/{new_name(n)}.npz') as z: t = o['t']; hz = o['burst_hz']; tx, rx = o['transmitter'].astype(str), o['receiver'].astype(str); W = t <= T_END; ys, yr = o['y'][:, :, W].astype(float), z['y'][:, :, W].astype(float)
        dt = t[1]-t[0]
        for f in KHZ:
            b = int(np.flatnonzero(np.isclose(hz, f*1e3))[0]); L = np.linalg.norm; s, r, d = L(ys[:, b], axis=1), L(yr[:, b], axis=1), L(yr[:, b]-ys[:, b], axis=1); top = s.max()
            for i in range(56): rows.append(dict(plate=n, khz=f, transmitter=tx[i], receiver=rx[i], change_percent=100*d[i]/s[i], strength_percent=100*(r[i]/s[i]-1), timing_periods=timing(ys[i, b], yr[i, b], dt, f*1e3), sharp_largest_volt=np.abs(ys[i, b]).max(), largest_difference_volt=np.abs(yr[i, b]-ys[i, b]).max(), strength_against_strongest_pair_percent=100*s[i]/top, difference_against_strongest_pair_percent=100*d[i]/top, weak=bool(s[i] < WEAK*top)))
            Q = rows[-56:]
            for R in sorted(set(rx)):
                i = np.flatnonzero(rx == R); q = [Q[k] for k in i]; strong = [x for x in q if not x['weak']]; weak = [x for x in q if x['weak']]
                out[f'{n}|{f}|{R}'] = dict(plate=n, khz=f, receiver=R, change_percent=100*L(d[i])/L(s[i]), strength_percent=100*(L(r[i])/L(s[i])-1), timing_periods_median=float(np.median([x['timing_periods'] for x in strong])) if strong else '', timing_periods_largest=max((x['timing_periods'] for x in strong), key=abs) if strong else '', worst_pair_change_percent=max(x['change_percent'] for x in q), weak_pairs=len(weak), weak_largest_difference_volt=max((x['largest_difference_volt'] for x in weak), default=''), weak_difference_against_strongest_pair_percent=max((x['difference_against_strongest_pair_percent'] for x in weak), default=''))
    C = OUT/'comparison'; C.mkdir(exist_ok=True)
    for f, T in (('every_pair.csv', rows), ('per_receiver.csv', list(out.values()))):
        for d in (C, ro.RES):
            with open(d/f, 'w', newline='') as h: w = csv.DictWriter(h, list(T[0])); w.writeheader(); w.writerows([{k: f'{v:.4g}' if isinstance(v, (float, np.floating)) else v for k, v in x.items()} for x in T])
    S = {}
    for n in (*made, 'all'):
        for f in KHZ:
            q = [x for x in rows if x['khz'] == f and n in ('all', x['plate'])]; st = [x for x in q if not x['weak']]; we = [x for x in q if x['weak']]; a = lambda k, X: np.array([x[k] for x in X])
            S[f'{n} {f} kHz'] = dict(change_percent_median=np.median(a('change_percent', q)), change_percent_largest_strong=a('change_percent', st).max(), change_percent_largest=a('change_percent', q).max(), strength_percent_median=np.median(a('strength_percent', st)), strength_percent_range=[a('strength_percent', st).min(), a('strength_percent', st).max()], timing_periods_median=np.median(a('timing_periods', st)), timing_periods_range=[a('timing_periods', st).min(), a('timing_periods', st).max()], weak_pairs=len(we), weak_difference_volt_largest=a('largest_difference_volt', we).max() if we else None, weak_difference_against_strongest_percent=a('difference_against_strongest_pair_percent', we).max() if we else None)
    ro.dump(ro.RES/'comparison.json', S); ro.dump(C/'summary.json', S)
    for k, v in S.items(): print(k, json.dumps(v, default=lambda x: round(float(x), 4)))
    F = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt'); (OUT/'SHA256SUMS.txt').write_text(''.join(f'{ro.sha(p)}  {p.relative_to(OUT)}\n' for p in F)); return bool(made) and len(rows) == len(made)*5*56


if __name__ == '__main__': os.chdir(ro.ROOT); sys.exit(0 if dict(same=same, make=make, compare=compare)[sys.argv[1]]() else 1)
