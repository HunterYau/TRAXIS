"""Steps 3 and 4: one complete plate, all 8 transmitters, everything included, one thread: tables, 16 (or 8) quick fits, interaction, walls, bounces by
the rule, 392 signals, file on disk. Memory and CPU time per stage.

  python -m examples.dsm_plate_full <one|two> <cold|warm> <nodes> <drop> <fmax or 0> [out name]

Timing and memory only. The holdout map has 4 usable transmitters (P1, P3, P5, P7), so S1 + S3 uses each of them for two columns; the quick fits are really
run for 8 transmitters x defects, on the plain patches that exist (cycled), so their cost is that of 8 distinct transmitters. The fits used for the signals are the
stored ones (transmitters whose patch crosses the finer mesh around S1 have no thin counterpart in this map). A dataset plate has plain mesh everywhere.
"""
import json
import os
import sys
import time

import numpy as np

T0 = (time.time(), time.process_time())
from examples import dsm_dataset_json as dj, dsm_fits_fast as ff, dsm_fits_quick as fr, dsm_full_method as fm, dsm_holdout4_cmp as hc, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_plate_run as pr, dsm_stage6 as s6, dsm_wall_lean as wl, dsm_wall_matrix as wm      # noqa: E402


def quick_fits(clock, n):
    """n transmitters x both charges from plain healthy patches; the coefficients of a plain patch are returned for a check."""
    run = hc.hrun(); tab = fr.Tables(); E = fr.kernels(run, tab.F, 1967); clock('fits: set-up'); L = [(c, m) for c in ((100, 60), (145, 85), (170, 300)) for m in ('P3', 'P5', 'P7')]; X = []; C = []
    for i in range(n):
        c, m = L[i % len(L)]; _, j = s6.source_of(m); y, p = ff.load_patch(run, hc.group_at(run, s6.g_inv(j, c)), pr.transform(j)); clock('fits: read patches'); X += fr.spectra(tab, E, y, p, np.array(c)/1e3); del y; clock('fits: spectra')
        if len(X) == 8 or i == n-1: C += tab.solve(X); X = []; clock('fits: solve')                          # in batches: 35 MB of spectra per fit
    return C


def main(which, state, nodes, drop, fmax, name=''):
    ck = pl.Clock(); ck.c = T0[1]; ck('imports'); two = which == 'two'; sites = ('S1', 'S3') if two else ('B',); mat = pf.Material(); quick_fits(ck, 8*len(sites)); case = 'S1S3' if two else 'B_P1'
    T = {s: hc.table_full('S1' if s == 'B' else s) for s in sites}; S = {s: dict(pos=fm.POS[s], a=fm.A[s], T=T[s], nT=np.array([hc.n_table(x) for x in T[s]])) for s in sites}; run = hc.hrun(); CW = pr.cw_table(mat.f, run['dt']); fit = {}
    if two:
        z = np.load(fm.OUT/'fits_S1S3.npz'); tx = ['P1', 'P3', 'P5', 'P7']; have = {k: z[k] for k in z.files}
        for s in sites:
            for i, m in enumerate(pl.ALL):
                for c in (0, 1): q = next((k for k in (f'{s}_{tx[i % 4]}_{c}', f'{s}_{tx[i % 4]}_1') if k in have)); fit[(s, m, bool(c))] = have[q].astype(np.complex64)
    else:
        z = np.load('outputs/dsm/plate_fast/plateB_fits.npz')
        for m in pl.ALL:
            for c in (0, 1): k = f'{m}_{c}'; fit[('B', m, bool(c))] = (z[k] if k in z.files else z[f'{m}_1']).astype(np.complex64)
    ck('tables of the defects'); file = lambda s, r: f'outputs/dsm/wall_lean_test/{s}_{r}_{nodes}_{drop}_{fmax}.npz'

    def wall(s, r, a, b):
        if state == 'warm': return wm.WallM.load(file(s, r))
        W = wl.build(mat, np.array(fm.POS[s]), np.array(fm.POS[r]), a, b, int(nodes), float(drop), max(fm.A[s], fm.A[r]), None if fmax == '0' else float(fmax), {}); W.save(file(s, r)); return W
    r = pl.plate(S, fit, run['volt'], run['ids'], run['dt'], wall, CW, mat, clock=ck); Y = r['signals']; os.makedirs('outputs/dsm/plate_full', exist_ok=True); np.savez('outputs/dsm/plate_full/last.npz', y=np.stack(list(Y.values())), keys=np.array(['|'.join(map(str, k)) for k in Y])); ck('write')
    cpu = time.process_time(); peak = max(m[1] for m in ck.m.values()); com = max(m[2] for m in ck.m.values()); assert len(Y) == 392 and all(np.isfinite(v).all() for v in Y.values())
    out = dict(plate=which, state=state, nodes=nodes, drop=drop, fmax=fmax, bounces=r['J'], change=r['change'], signals=len(Y), cpu_s=cpu, wall_s=time.time()-T0[0], peak_ram_gb=peak, peak_commit_gb=com, parts_s=ck.t, memory_gb=ck.m)
    print(json.dumps(out, default=float), flush=True); dj.dump(f'S4_plate_{which}_{state}_{nodes}_{drop}_{fmax}{name}.json', out)


if __name__ == '__main__': main(*sys.argv[1:])
