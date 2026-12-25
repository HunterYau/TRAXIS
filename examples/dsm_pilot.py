"""G2 (thin-map checks) and G3 (pilot of 10 plates) of docs/dsm-stage6-ray-walls-protocol.md.

  python -m examples.dsm_pilot maps              G2: healthy records, fits and signals at spot B, spot Z
  python -m examples.dsm_pilot all [workers]     the ten plates
  python -m examples.dsm_pilot cold T2|T3        repeat with walls built from nothing (bitwise), with the plate's own order limits, and from the labels in the file
  python -m examples.dsm_pilot labels            read back, blind position check, depths
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_ram as ram

q = lambda D, d, x, y: dict(x=x, y=y, diameter=D, depth=d); U, V = (152.5, 330.), (340., 187.5)
PLATES = dict(A1=[q(20, .75, 80., 422.5)], A2=[q(30, 1.5, 135., 55.)], A3=[q(40, .75, 397.5, 262.5)], A4=[q(20, 1.5, 217.5, 312.5)], T1=[q(30, .75, *U), q(20, 2., *V)], T2=[q(30, 2., *U), q(20, .75, *V)],
              T3=[q(30, 1.5, *U), q(20, 1.5, *V)], T4=[q(40, 1.5, 235., 180.), q(20, 1.5, 265., 220.)], T5=[q(40, 2., 125., 205.), q(30, 2., 355., 375.)], T6=[q(40, .75, 305., 110.), q(40, 2., 115., 360.)])
ORDER = ('T1', 'T4', 'T5', 'T6', 'A1', 'A2', 'A3', 'A4', 'T2', 'T3'); PLATE_GB = 1.55                  # T1 first: T2 and T3 use its walls
_B = None
for _p in PLATES.values(): dp.check_plate(_p)
assert {(x['diameter'], x['depth']) for p in PLATES.values() for x in p} == set(dp.SIZES)


def _init():
    global _B
    _B = dp.Bench()


def _one(name):
    r = dp.make(_B, name, PLATES[name]); r.pop('signals', None); r['pid'] = os.getpid(); r['ended'] = time.time(); r['free_gb_at_end'] = ram.free_gb(); return r


def everything(workers=4):
    """As many workers as the 3 GB rule allows. If less than 3 GB is free for 3 s, the own workers are ended and the unfinished plates start again later."""
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    from examples import dsm_table_build as tb
    tb.watch(); t = time.time(); R = {}; low = 99.; W = []; again = 0
    while len(R) < len(ORDER):
        ram.wait(PLATE_GB, 'pilot'); w = ram.workers(PLATE_GB, int(workers)); W.append(w); print(f'{time.strftime("%H:%M:%S")} {w} workers (asked {workers}), free {ram.free_gb():.2f} GB', flush=True)
        try:
            with ProcessPoolExecutor(w, mp_context=mp.get_context('spawn'), initializer=_init) as P:
                left = {P.submit(_one, n): n for n in ORDER if n not in R}
                while left:
                    low = min(low, ram.free_gb()); time.sleep(.5)
                    for a in [a for a in left if a.done()]: r = a.result(); left.pop(a); R[r['plate']] = r; print(r['plate'], 'ACCEPTED' if r['accepted'] else 'REJECTED', r['problems'], f'{r["wall_s"]:.0f} s, {r["cpu_s"]:.0f} CPU-s, {r["peak_ram_gb"]} GB, bounces {r.get("bounces")}, walls {r.get("walls")}', r.get('checks'), flush=True)
        except BrokenProcessPool: again += 1; print('workers ended for memory; unfinished plates start again', flush=True); time.sleep(10)
    out = dict(workers=W, asked=int(workers), restarts=again, wall_s=time.time()-t, cpu_s=sum(r['cpu_s'] for r in R.values()), lowest_free_ram_gb=low, plates=[R[n] for n in ORDER]); dj.dump('G3_pilot.json', out); print(f'{len(R)} plates in {out["wall_s"]:.0f} s with {W} workers, {out["cpu_s"]:.0f} CPU-s, lowest free RAM {low:.2f} GB', flush=True)


def _diff(a, b, dt):
    W = (np.arange(len(next(iter(a.values()))))+1)*dt <= dp.T_END; return max(float(np.linalg.norm((a[k]-b[k])[W])/np.linalg.norm(b[k][W])) for k in b)


def cold(name):
    """Stored walls against walls from nothing; and against walls with the plate's own order limits; inputs read from the labels of the saved file."""
    import shutil
    ram.wait(PLATE_GB, name); D = json.loads(str(np.load(dp.OUT/f'pilot/{name}.npz')['meta']))['defects']; tmp = dp.OUT/f'cold_{name}'; shutil.rmtree(tmp, ignore_errors=True); B = dp.Bench(); warm = dp.make(B, name, D, tmp/'x', save=False); C = dp.Bench(tmp/'walls'); c = dp.make(C, name, D, tmp/'x', save=False)
    O = dp.Bench(tmp/'own'); T = {x['diameter']: dp.table(x['diameter'], x['depth'])[1] for x in D}; O.order_limits = lambda d: dp.pf.mask(O.mat.k, d/2e3, T[d])[1]; o = dp.make(O, name, D, tmp/'x', save=False)
    f = np.load(dp.OUT/f'pilot/{name}.npz'); same = all(np.array_equal(warm['signals'][(dp.ALL.index(a), r, fc)][dp.KEEP-1::dp.KEEP], f['y'][i, j]) for i, (a, r) in enumerate(zip(f['transmitter'], f['receiver'])) for j, fc in enumerate(dp.c5.BURSTS))
    out = dict(plate=name, walls_warm=warm['walls'], walls_cold=c['walls'], identical=all(np.array_equal(warm['signals'][k], c['signals'][k]) for k in warm['signals']), worst_difference=_diff(warm['signals'], c['signals'], B.healthy.dt), own_limits_worst=_diff(warm['signals'], o['signals'], B.healthy.dt), file_matches_labels=bool(same), cpu_s=dict(warm=warm['cpu_s'], cold=c['cpu_s'], own=o['cpu_s']))
    shutil.rmtree(tmp, ignore_errors=True); dj.dump(f'G3_cold_{name}.json', out); print(json.dumps(out), flush=True)


def onset(y, t, frac=.02):
    """First time the burst's envelope exceeds frac of its largest value in 0-400 us, minus half the burst length."""
    from scipy.signal import hilbert
    w = np.cos(np.pi/2*np.clip((t-dp.T_END)/(t[-1]-dp.T_END), 0, 1))**2                 # signal at the record end must not wrap to t = 0 (first run failed on this)
    e = np.abs(hilbert(y*w, N=4*len(t), axis=-1))[..., :len(t)]; return t[np.argmax(e > frac*e[..., t <= dp.T_END].max(-1, keepdims=True), axis=-1)]


def labels():
    """The defect echo starts at the S0 travel time by the shortest way over a recess: fitted speed and offset are common to all plates; the position set that explains a file best must be its own."""
    F = {n: np.load(dp.OUT/f'pilot/{n}.npz') for n in PLATES if (dp.OUT/f'pilot/{n}.npz').exists()}; out = {}; sets = {n: tuple((x['diameter'], x['x'], x['y']) for x in PLATES[n]) for n in PLATES}
    for n, f in F.items():
        m = json.loads(str(f['meta'])); D = m['defects']; dp.check_plate(D); t = onset(f['y'][:, 2], f['t']); score = {}
        for k, D2 in PLATES.items():
            a = np.array([dp.arrival(D2, x, r) for x, r in zip(f['transmitter'], f['receiver'])]); score[k] = float(np.median(np.abs((t-a)-np.median(t-a)))*1e6)
        best = min(score, key=score.get); out[n] = dict(labels_equal_plan=[{k: x[k] for k in x} for x in D] == PLATES[n], best_match=best, own=sets[best] == sets[n], spread_us=score, shape=list(f['y'].shape), finite=bool(np.isfinite(f['y']).all()))
    T = [k for k in ('T1', 'T2', 'T3') if k in F]; dif = {f'{a}-{b}': float(np.linalg.norm(F[a]['y']-F[b]['y'])/np.linalg.norm(F[b]['y'])) for i, a in enumerate(T) for b in T[i+1:]}; dj.dump('G3_labels.json', dict(plates=out, depth_differences=dif))
    for n, r in out.items(): print(n, 'labels', r['labels_equal_plan'], 'best match', r['best_match'], 'own' if r['own'] else 'WRONG', {k: round(v, 1) for k, v in sorted(r['spread_us'].items(), key=lambda x: x[1])[:3]})
    print('relative differences for other depths', dif)


def locate():
    """Extra blind test: delay-and-sum image (A0, 200 kHz) of each file, made without its labels; then the distance of its peaks to the labelled centres."""
    from scipy.signal import hilbert
    P = lambda m: np.array(dp.s6.PZT8[m], float); g = np.arange(60., 440.1, 2.5); X = np.stack(np.meshgrid(g, g, indexing='ij'), -1); out = {}
    for n in PLATES:
        f = np.load(dp.OUT/f'pilot/{n}.npz'); t = f['t']; y = f['y'][:, 2].astype(float); w = np.cos(np.pi/2*np.clip((t-dp.T_END)/(t[-1]-dp.T_END), 0, 1))**2; e = np.abs(hilbert(y*w, N=4*len(t), axis=-1))[:, :len(t)]; e /= e[:, t <= dp.T_END].max(-1, keepdims=True); I = 0
        for a, r, q in zip(f['transmitter'], f['receiver'], e): I = I+np.interp((np.linalg.norm(X-P(a), axis=-1)+np.linalg.norm(X-P(r), axis=-1))/3.13e6+25e-6, t, q)/len(e)
        D = json.loads(str(f['meta']))['defects']; C = np.array([(x['x'], x['y']) for x in D]); p1 = X[np.unravel_index(I.argmax(), I.shape)]; far = np.linalg.norm(X-p1, axis=-1) > 50; p2 = X[np.unravel_index(np.where(far, I, -1).argmax(), I.shape)]; d1 = np.linalg.norm(C-p1, axis=1); k = int(d1.argmin()); r = dict(peak=p1.tolist(), off_mm=float(d1[k]), passed=bool(d1[k] <= 30))
        if len(D) == 2: r |= dict(second=p2.tolist(), second_off_mm=float(np.linalg.norm(C[1-k]-p2))); r['passed'] = bool(r['passed'] and (n == 'T4' or r['second_off_mm'] <= 30))
        o = onset(f['y'][:, 2], t); s0 = np.array([dp.arrival(D, a, x) for a, x in zip(f['transmitter'], f['receiver'])]); r['onset_over_S0_time'] = np.round(np.percentile((o-np.median(o-s0))/s0, [10, 50, 90]), 2).tolist(); r['onset_minus_S0_us'] = np.round(np.percentile(o-s0, [10, 25, 50, 75, 90])*1e6, 1).tolist(); r['onset_minus_A0_us'] = np.round(np.percentile(o-s0*dp.C_S0/3130., [10, 25, 50, 75, 90])*1e6, 1).tolist(); out[n] = r; print(n, json.dumps(r), flush=True)
    dj.dump('G3_locate.json', out)


def recompute():
    """Each saved plate computed again from nothing but the labels in its file (stored walls): the signals must be identical."""
    ram.wait(PLATE_GB, 'recompute'); B = dp.Bench(); out = {}
    for n in PLATES:
        ram.wait(1., n); f = np.load(dp.OUT/f'pilot/{n}.npz'); y = f['y']; r = dp.make(B, n, json.loads(str(f['meta']))['defects'], dp.OUT/f'recompute_{n}', save=False); Y = np.stack([[r['signals'][(dp.ALL.index(a), x, fc)][dp.KEEP-1::dp.KEEP] for fc in f['burst_hz'].tolist()] for a, x in zip(f['transmitter'], f['receiver'])]).astype(np.float32)
        out[n] = dict(identical=bool(np.array_equal(Y, y)), worst=float((np.linalg.norm(Y-y, axis=-1)/np.linalg.norm(y, axis=-1)).max()), cpu_s=r['cpu_s'], walls=r['walls']); print(n, json.dumps(out[n], default=float), flush=True); dj.dump('G3_recompute.json', out)
    print('all identical', all(x['identical'] for x in out.values()))


def maps():
    from examples import dsm_holdout4_cmp as hc, dsm_l2_cached as l2
    B = dp.Bench(); ck = dp.pl.Clock(); out = {}; ram.wait(1.6, 'maps')
    for s in ('P1', 'P2'):
        from examples import dsm_stage6 as s6
        o = s6.run(f'healthy_{s}_map'); n = B.runs[s]; m = min(len(o['volt']), len(n['volt'])); a, b = ({r: dp.c5.direct_b(x['volt'][:m, x['ids'].index(r)], x['dt']) for r in dp.ALL if r != s} for x in (o, n)); out[f'healthy_{s}'] = max(float(np.linalg.norm(a[r][f]-b[r][f])/np.linalg.norm(a[r][f])) for r in a for f in a[r])
    z = np.load('outputs/dsm/plate_fast/plateB_fits.npz'); T = hc.table_full('S1'); S = {'B': dict(pos=np.array((.3, .15)), a=.02, T=T, nT=np.array([hc.n_table(x) for x in T]))}; W = {}
    def wall(s, r, a, b):
        if not W: W[0] = dp.wl.build(B.mat, S['B']['pos'], S['B']['pos'], a, b, dp.NODES, dp.DROP, .02, dp.FMAX, {})
        return W[0]
    R = B.runs['P1']; go = lambda fit: dp.pl.plate(S, fit, R['volt'], R['ids'], B.healthy.dt, wall, B.CW, B.mat, healthy=B.healthy)
    full = go({('B', m, bool(c)): z[f'{m}_{c}'].astype(np.complex64) for m in dp.ALL for c in (0, 1)}); thin = go({('B', *k): v for k, v in B.fits((300., 150.), ck).items()}); W_ = (np.arange(len(R['volt']))+1)*B.healthy.dt <= dp.T_END
    e = {k: float(np.linalg.norm((thin['signals'][k]-full['signals'][k])[W_])/np.linalg.norm(full['signals'][k][W_])) for k in full['signals']}; k = max(e, key=e.get); out['B_thin_against_full_rings'] = dict(worst=e[k], at=[dp.ALL[k[0]], *k[1:]], median=float(np.median(list(e.values()))), bounces=thin['J'], met=thin['met'])
    for c in ('P1', 'P2'): Y, J = l2.stored(f'B_{c}'); i = dp.ALL.index(c); out[f'B_{c}_against_L2'] = max(float(np.linalg.norm((thin['signals'][(i, *k)]-Y[k])[W_])/np.linalg.norm(Y[k][W_])) for k in Y)
    b, m = dp.checks([dict(x=300., y=150., diameter=40, depth=2.)], thin, B.healthy.dt); out['B_checks'] = dict(problems=b, **m)
    out['passed'] = bool(out['B_thin_against_full_rings']['worst'] <= .002 and max(out['B_P1_against_L2'], out['B_P2_against_L2']) <= .005); dj.dump('G2_maps.json', out); print(json.dumps(out, indent=1, default=float), flush=True)


def spotZ():
    from examples import dsm_sim30_cmp as sc
    B = dp.Bench(); r = dp.make(B, 'Z', [dict(x=82.5, y=182.5, diameter=30, depth=.75)], dp.OUT/'spotZ', save=False); z = np.load(sc.SIG); W = (np.arange(z['y'].shape[1])+1)*B.healthy.dt <= dp.T_END; e = {}
    for k, y in zip(z['keys'], z['y']): m, fc = str(k).split('|'); x = r['signals'][(0, m, float(fc))]; e[str(k)] = float(np.linalg.norm((x-y)[W])/np.linalg.norm(y[W]))
    out = dict(worst=max(e.values()), at=max(e, key=e.get), median=float(np.median(list(e.values()))), problems=r['problems'], checks=r['checks']); dj.dump('G2_spotZ.json', out); print(json.dumps(out, default=float))


if __name__ == '__main__': dict(all=everything, cold=cold, labels=labels, locate=locate, recompute=recompute, maps=maps, spotZ=spotZ)[sys.argv[1]](*sys.argv[2:])
