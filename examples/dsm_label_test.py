"""H1-H3 (docs/dsm-stage6-ray-walls-protocol.md): are the labels of the generated plates true? Files of the plate generator against the direct simulations.

  python -m examples.dsm_label_test run      plates from labels only (true, wrong, and the copied positions of H2)
  python -m examples.dsm_label_test judge    H1, once: refuses uncommitted code and a second run
  python -m examples.dsm_label_test copies   H2
  python -m examples.dsm_label_test blind    H3: the pilot's blind arrival check on the direct simulations
"""
import json
import shutil
import sys

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_dataset_run as dr, dsm_symmetry as sy

OUT = dp.OUT/'label_test'; q = lambda D, d, x, y: dict(x=float(x), y=float(y), diameter=D, depth=d); K = dp.KEEP
TRUE = dict(B=[q(40, 2., 300, 150)], S1=[q(40, 2., 100, 60)], S2=[q(20, 2., 170, 300)], S1S3=[q(40, 2., 100, 60), q(20, 2., 145, 85)], Z=[q(30, .75, 82.5, 182.5)])
CASES = (('B', 'P1'), ('B', 'P2'), ('S1', 'P1'), ('S2', 'P1'), ('S1S3', 'P1'), ('Z', 'P1'))                                                        # direct runs that exist
swap = lambda D: [dict(a, x=a['y'], y=a['x']) for a in D]; mirror = lambda D: [dict(a, x=500.-a['x']) for a in D]
SIZE = {40: 30, 20: 30, 30: 40}; DEPTH = {2.: 1.5, .75: 1.5}
diameter = lambda D: [dict(D[0], diameter=SIZE[D[0]['diameter']])]+D[1:]; depth = lambda D: [dict(a, depth=DEPTH[a['depth']]) for a in D]
WRONG = dict(swapped=swap, mirrored=mirror, diameter=diameter, depth=depth); COPIES = (('S1S3', 2), ('S1S3', 5), ('S2', 1), ('Z', 4), ('B', 3))       # (plate, operation of dsm_stage6.OPS)


def plates():
    P = dict(TRUE); P |= {f'{c}_{w}': f(D) for c, D in TRUE.items() for w, f in WRONG.items()}; P['S1S3_depthS3'] = [TRUE['S1S3'][0], dict(TRUE['S1S3'][1], depth=1.5)]
    P |= {f'{c}_op{j}': sy.defects(TRUE[c], j) for c, j in COPIES}; return P


def run():
    OUT.mkdir(parents=True, exist_ok=True); L = dp.wall_limits(dp.pf.Material()); store = dp.OUT/'walls40'; store.mkdir(exist_ok=True); S = dict(S1=(100., 60.), S2=(170., 300.), S3=(145., 85.), Z=(82.5, 182.5))
    for a, b in (('S1', 'S1'), ('S2', 'S2'), ('S3', 'S3'), ('Z', 'Z'), ('S1', 'S3'), ('S3', 'S1')):                                                    # already built at the 40 mm limits by the wall reuse test (same builder and settings)
        p = dp.wall_path(store, S[a], S[b], L); o = f'outputs/dsm/wall_reuse/{a}-{b}_at40.npz'; z = np.load(o)
        if not (np.array_equal(z['Nin'], L) and np.array_equal(z['Nout'], L)): raise RuntimeError('order limits differ')
        if not p.exists(): shutil.copy(o, p)
    out, T = dr.run(plates(), OUT, rim_pzt=39.5); bad = {n: r.get('error') or r['result']['problems'] for n, r in out.items() if not r['ok'] or not r['result']['accepted']}
    dj.dump('H1_plates.json', dict(timing=T, not_accepted=bad, plates={n: r.get('result') for n, r in out.items()})); print(json.dumps(T, indent=1, default=float)); print('not accepted', bad)


def _refused(n):
    B = dp.Bench(); r = dp.make(B, n, plates()[n], OUT/'refused', save=False, rim_pzt=39.5); Y = {k: v.astype(np.float32) for k, v in r['signals'].items()}
    dp.write(OUT/f'refused/{n}.npz', n, r['defects'], dict(signals=Y, J=r['bounces']), B.healthy.dt, dict(REFUSED=r['problems'])); return n, r['problems']


def refused():
    """Amendment H1a: signals of the plates that the generator refuses, for the label test only (folder `refused`, marked in the file)."""
    import multiprocessing as mp
    from examples import dsm_ram as ram
    N = [n for n in plates() if not (OUT/f'{n}.npz').exists()]; w = max(1, ram.workers(1.45, 3)); print(len(N), 'plates', w, 'workers', flush=True)
    with mp.get_context('spawn').Pool(w, maxtasksperchild=1) as P: [print(*r, flush=True) for r in P.imap_unordered(_refused, N, chunksize=1)]
    print('refused done')


def load(n):
    p = OUT/f'{n}.npz'; f = np.load(p if p.exists() else OUT/f'refused/{n}.npz'); return {(a, r, fc): f['y'][i, j].astype(float) for i, (a, r) in enumerate(zip(f['transmitter'].tolist(), f['receiver'].tolist())) for j, fc in enumerate(f['burst_hz'].tolist())}, json.loads(str(f['meta']))


def direct(c, tx):
    from examples import dsm_holdout4_cmp as hc, dsm_rw_assemble as ra, dsm_sim30_cmp as sc
    D, dt = ra.direct(tx, [m for m in dp.ALL if m != tx]) if c == 'B' else sc.direct() if c == 'Z' else hc.direct(c); return {k: v[K-1::K] for k, v in D.items()}, dt*K


def verdict(Y, c, tx, D, dt, label, shift=0):
    from examples import dsm_holdout4_cmp as hc, dsm_rw_assemble as ra, dsm_rw_e as re
    N = dp.ALL; s = lambda m: N[(N.index(m)+shift) % 8]; sig = {(m, fc): Y[(s(tx), s(m), fc)] for m, fc in D}
    rr = ra.rows(sig, D, dt, tx, sorted({m for m, _ in D}), label) if c == 'B' else hc.rows(sig, D, dt, label); return re.verdicts(ra.summary(rr))


def judge():
    if (dj.RES/'H1_labels.json').exists(): raise SystemExit('already judged: one run only')
    if dp.git('status', '--porcelain', '--', 'examples', 'traxis', 'docs/dsm-stage6-ray-walls-protocol.md'): raise SystemExit('commit first')
    out = {}
    for c, tx in CASES:
        D, dt = direct(c, tx); Y, m = load(c); assert m['defects'] == TRUE[c]; v = dict(true=verdict(Y, c, tx, D, dt, c)); v['sensors'] = verdict(Y, c, tx, D, dt, c, 1)
        for w in WRONG: Y, m = load(f'{c}_{w}'); assert m['defects'] == plates()[f'{c}_{w}']; v[w] = verdict(Y, c, tx, D, dt, w)
        if c == 'S1S3': v['depthS3 (report only)'] = verdict(load('S1S3_depthS3')[0], c, tx, D, dt, 'depthS3')
        t = v['true']; r = dict(true_training=t['training_grade'], wrong={w: dict(training=x['training_grade'], median_ratio=x['median_envelope']/t['median_envelope'], clearly_worse=bool(not x['training_grade'] and x['median_envelope'] >= 3*t['median_envelope'])) for w, x in v.items() if w != 'true'})
        r['refused_by_generator'] = [n for n in (c, *(f'{c}_{w}' for w in WRONG)) if not (OUT/f'{n}.npz').exists()]; r['passed'] = bool(r['true_training'] and all(x['clearly_worse'] for w, x in r['wrong'].items() if 'report' not in w)); out[f'{c} from {tx}'] = dict(verdicts=v, **r)
        print(f'{c} from {tx}', 'PASS' if r['passed'] else 'FAIL', f"| true: worst {t['worst_envelope']:.2%} median {t['median_envelope']:.2%} phase {t['worst_phase']:.4f} training {t['training_grade']} 1% {t['one_percent_test']} |", {w: (f"{v[w]['median_envelope']:.0%}", f"x{x['median_ratio']:.0f}", x['clearly_worse']) for w, x in r['wrong'].items()}, flush=True)
    dj.dump('H1_labels.json', dict(commit=dp.git('rev-parse', 'HEAD'), cases=out, passed_all_comparisons=all(x['passed'] for x in out.values()), true_plate_refused=[c for c, x in out.items() if c.split()[0] in x['refused_by_generator']])); print('H1 all comparisons', 'PASS' if all(x['passed'] for x in out.values()) else 'FAIL', '| true plate refused by the generator:', [c for c, x in out.items() if c.split()[0] in x['refused_by_generator']])


def copies():
    out = {}; t = np.load(OUT/'B.npz')['t']; W = t <= dp.T_END; e = lambda a, b: max(float(np.linalg.norm((a[k]-b[k])[W])/np.linalg.norm(b[k][W])) for k in b)
    for c, j in COPIES:
        n = f'{c}_op{j}'; src = OUT/f'{c}.npz'; p = sy.copy_file(src if src.exists() else OUT/f'refused/{c}.npz', OUT/f'{c}_copy{j}.npz', j); Y, m = load(p.stem); G, g = load(n); X, _ = load(c); worst = e(Y, G); med = float(np.median([np.linalg.norm((Y[k]-G[k])[W])/np.linalg.norm(G[k][W]) for k in G]))
        out[n] = dict(worst=worst, median=med, labels_equal=m['defects'] == g['defects'] == sy.defects(TRUE[c], j), keys_equal=set(Y) == set(G) and len(Y) == 392, control_sensors_not_renumbered=e(X, G)); r = out[n]
        r['passed'] = bool(worst <= 5e-3 and r['labels_equal'] and r['keys_equal'] and r['control_sensors_not_renumbered'] > 5e-2); print(n, json.dumps(r), flush=True)
    dj.dump('H2_copies.json', dict(limit=5e-3, copies=out, passed=all(r['passed'] for r in out.values()))); print('H2', 'PASS' if all(r['passed'] for r in out.values()) else 'FAIL')


def blind():
    """The pilot's check, unchanged: onset at 200 kHz, spread about the median offset, over the pairs that a direct run has. Candidates: the 10 pilot plates and the 5 true cases."""
    from examples import dsm_pilot as pi
    C = {**pi.PLATES, **TRUE}; key = lambda D: tuple((a['diameter'], a['x'], a['y']) for a in D); out = {}
    for c, tx in CASES:
        D, dt = direct(c, tx); G, _ = load(c); ms = sorted({m for m, _ in D}); n = len(next(iter(D.values()))); t = (np.arange(n)+1)*dt; r = {}
        for lab, get in (('direct', lambda m: D[(m, 2e5)]), ('generator', lambda m: G[(tx, m, 2e5)][:n])):
            o = pi.onset(np.stack([get(m) for m in ms]), t); s = {k: float(np.median(np.abs((o-a)-np.median(o-a)))*1e6) for k, D2 in C.items() for a in [np.array([dp.arrival(D2, tx, m) for m in ms])]}; b = min(s, key=s.get); r[lab] = dict(best=b, own=key(C[b]) == key(C[c]), own_spread_us=s[c], best_spread_us=s[b], onset_us=(o*1e6).round(1).tolist())
        out[f'{c} from {tx}'] = r; print(c, tx, f'{len(ms)} pairs', {k: (v['best'], v['own'], round(v['best_spread_us'], 1), round(v['own_spread_us'], 1)) for k, v in r.items()}, flush=True)
    dj.dump('H3_blind_on_direct.json', dict(cases=out, passed_on_direct=all(r['direct']['own'] for r in out.values()))); print('own positions best on every direct run:', all(r['direct']['own'] for r in out.values()))


if __name__ == '__main__': dict(run=run, judge=judge, copies=copies, blind=blind, refused=refused)[sys.argv[1]]()
