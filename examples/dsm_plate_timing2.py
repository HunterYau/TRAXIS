"""CPU time of a two-defect plate (S1 + S3, 8 transmitter columns, one thread), measured in separate parts so that one wall
operator is in memory at a time (the all-in-one run of dsm_plate_timing was stopped at low system memory). Timing only.

  python -m examples.dsm_plate_timing2 fits | rest | wall S1 S3 | sum

One pass of each part is timed; `sum` multiplies by the number of calls of the frozen method with J bounces:
  walls: set-up once, J applications each;  dress 2 J;  time window J - 1;  signals J + 1.  Maps exist for 4 transmitters, so
  fits = 2 x those 4 and the 8 columns repeat 4 (rest) or 1 (walls: P1).
"""
import json
import os
import sys
import threading
import time

import numpy as np
import psutil

from examples import dsm_full_method as fm, dsm_fits_fast as ff, dsm_plate_fast as pf, dsm_plate_run as pr, dsm_rw_assemble as ra, dsm_stage6 as s6, dsm_holdout4_cmp as hc, dsm_assemble as da

SITES = ('S1', 'S3'); TX = ('P1', 'P3', 'P5', 'P7'); C = 8; GB = 2.**30


def guard(floor=1.5):
    if psutil.virtual_memory().available < 4*GB: sys.exit('not started: less than 4 GB free')
    def f():
        while True:
            if psutil.virtual_memory().available < floor*GB: print('STOPPED: low memory', flush=True); os._exit(3)
            time.sleep(1)
    threading.Thread(target=f, daemon=True).start()


def save(name, **r):
    r['peak_gb'] = psutil.Process().memory_info().peak_wset/GB; fm.jdump(f'timing_two_{name}.json', r); print(name, json.dumps(r, default=float), flush=True)


def main(a):
    now = time.process_time
    if a[0] == 'sum':
        g = lambda n: json.load(open(fm.RES/f'timing_two_{n}.json')); J = json.load(open(fm.RES/'build_S1S3.json'))['J']; W = {f'{s}_{r}': g(f'wall_{s}_{r}') for s in SITES for r in SITES}; f, r = g('fits'), g('rest')
        p = dict(fits=2*f['cpu_4tx_s'], wall_setup=sum(w['setup_s'] for w in W.values()), wall_application=J*sum(w['apply_s'] for w in W.values()), interaction=r['build_s']+2*J*r['dress_s'], time_window=(J-1)*r['window_s'], signals=(J+1)*r['signals_s'], loading=r['loading_s'])
        t = sum(p.values()); fm.jdump('timing_two.json', dict(J=J, parts_s=p, cpu_s=t, cpu_h=t/3600, peak_gb_parts={'fits': f['peak_gb'], 'rest': r['peak_gb'], **{k: w['peak_gb'] for k, w in W.items()}})); print(json.dumps(p, indent=1), t, t/3600); return
    guard(); c = now()
    if a[0] == 'fits':
        runs = {'P1': hc.hrun()}; plain = ff.Plain(); plain.pinvs(); load = now()-c; keep = s6.group_at; s6.group_at = hc.group_at; ft = []; c = now()
        for s in SITES: pr.fits(plain, runs, tuple(hc.SITES[s][0]), {m: (False, True) for m in TX}, ft)
        s6.group_at = keep; save('fits', loading_s=load, cpu_4tx_s=now()-c, fits=ft); return
    i = fm.inputs('S1S3'); K, F, mat = i['k'], i['f'], i['mat']; inc = {s: np.repeat(i['inc'][s].sum(1)[:, None], C, 1) for s in SITES}; load = now()-c
    if a[0] == 'wall':
        s, r = a[1:3]; m = {x: pf.mask(K, fm.A[x], i['nT'][x]) for x in (s, r)}; y = m[s][0][:, None, :, None, :]*da.scatter(i['T'][s], inc[s]); c = now()
        M = pf.Wall(mat, np.array(fm.POS[s]), np.array(fm.POS[r]), m[s][1], m[r][1], nodes=fm.NODES, drop=fm.DROP, kaR=max(fm.A[s], fm.A[r])); t0 = now()-c; c = now(); M.apply(y); save(f'wall_{s}_{r}', setup_s=t0, apply_s=now()-c); return
    from examples import dsm_causal_band5 as c5, dsm_fast_signals as fs
    c = now(); D = fm.Dress(i); tb = now()-c; c = now(); b = D(inc); td = now()-c; Pi = ra.Pi(F, ra.period_of(pf.GRID), **fm.WIN); c = now()
    for s in SITES: np.stack([Pi(b[s][:, q]) for q in range(C)], 1)
    tw = now()-c; R = c5.R_window(F); rh = i['rh']; h = rh['volt']; V = {x: h[:, j] for j, x in enumerate(rh['ids'])}; G = lambda s, r: i['Gs'][s] if r == 'P1' else i['G'][s][TX[pr.ALL.index(r) % 4]] if TX[pr.ALL.index(r) % 4] != 'P1' else i['Gs'][s]; c = now()
    for q in range(C):
        me = pr.ALL[q]; X = {r: R*sum(da.pair(i['CW'], b[s][:, q], G(s, r).sum(1)) for s in SITES) for r in pr.ALL}
        fs.series(F, {r: X[r] for r in pr.ALL if r != me}, X[me], {r: V[r] for r in pr.ALL if r != me}, i['dt'], ra.period_of(pf.GRID))
    save('rest', loading_s=load, build_s=tb, dress_s=td, window_s=tw, signals_s=now()-c)


if __name__ == '__main__': main(sys.argv[1:])
