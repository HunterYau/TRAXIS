"""Dataset plates with method L2f and thin healthy maps: limits, fits, stored walls, checks, labels, files.

Healthy maps: thin ("1 in 4", fit V1). They FAILED the full 0.2 % test and are accepted by the user (2026-12-24) for defect centres on the 2.5 mm mesh grid only;
check_plate() rejects every other centre. A plate that does not converge, has bad values or fails causality is logged in rejected.jsonl and never saved as data.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from examples import dsm_causal_band5 as c5, dsm_dataset_json as dj, dsm_fits_quick as fq, dsm_fits_thin as ft, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_plate_run as pr, dsm_stage6 as s6, dsm_wall_lean as wl, dsm_wall_matrix as wm

OUT = Path('outputs/dsm/dataset'); NODES, DROP, FMAX = 160, 3e-3, 440e3; KEEP = 54; L_MM = 500.; RPZT = 3.5; C_S0 = 5400.; PRE = 5e-3; T_END = 400e-6
SIZES = tuple((D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)); RIM_EDGE, RIM_PZT, RIM_RIM = 40., 40., 20.; ALL = pl.ALL


class BadPlate(ValueError): pass


def check_plate(D):
    """D: [dict(x, y, diameter, depth)] in mm. Grid, sizes and distances (rim to plate edge, rim to PZT edge, rim to rim)."""
    if len(D) not in (1, 2): raise BadPlate('one or two defects')
    for q in D:
        ft.check_centre((q['x'], q['y'])); a = q['diameter']/2
        if (q['diameter'], q['depth']) not in SIZES: raise BadPlate(f'no table for {q["diameter"]} x {q["depth"]} mm')
        e = min(q['x'], q['y'], L_MM-q['x'], L_MM-q['y'])-a; p = min(np.hypot(q['x']-x, q['y']-y) for x, y in s6.PZT8.values())-a-RPZT
        if e < RIM_EDGE-1e-9: raise BadPlate(f'rim {e:.2f} mm from a plate edge (limit {RIM_EDGE:g})')
        if p < RIM_PZT-1e-9: raise BadPlate(f'rim {p:.2f} mm from a PZT (limit {RIM_PZT:g})')
    if len(D) == 2:
        g = np.hypot(D[0]['x']-D[1]['x'], D[0]['y']-D[1]['y'])-(D[0]['diameter']+D[1]['diameter'])/2
        if g < RIM_RIM-1e-9: raise BadPlate(f'rims {g:.2f} mm apart (limit {RIM_RIM:g})')


# ------------------------------------------------------------------------------------------------------------ inputs
def table(D, d):
    """(T, nT) top convention, converted once."""
    p = OUT/f'tables/D{D}_d{d:g}.npz'
    if not p.exists():
        from examples import dsm_sim30_cmp as sc
        T, n = sc.table(D, d); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(f'.{os.getpid()}.npz'); np.savez(t, T=T, nT=n); os.replace(t, p)
    z = np.load(p); return z['T'], z['nT']


class Healthy:
    """Healthy records of all 8 transmitters from the P1 and P2 runs by the symmetry of the plate."""

    def __init__(self, runs): self.r = runs; self.dt = runs['P1']['dt']; assert runs['P2']['dt'] == self.dt; self.k = {a: s6.source_of(a) for a in ALL}

    def __call__(self, a, r):
        s, j = self.k[a]; q = next(y for y in ALL if np.allclose(s6.g_apply(j, s6.PZT8[y]), s6.PZT8[r])); R = self.r[s]; return R['volt'][:, R['ids'].index(q)]


class Bench:
    """Everything that is shared by the plates of one process."""

    def __init__(self, store=None):
        from examples import dsm_assemble as da
        self.mat = pf.Material(); self.runs = {s: da.load_run(ft.BIG/f'thin_{s}') for s in ('P1', 'P2')}; self.healthy = Healthy(self.runs); self.CW = pr.cw_table(self.mat.f, self.healthy.dt); self.store = Path(store or OUT/'walls'); self.nt = {}; self.maps = None

    def order_limits(self, D):
        """Order limits of the stored walls: the largest of the three depths, so that a stored wall depends on positions and diameters only."""
        if D not in self.nt: self.nt[D] = pf.mask(self.mat.k, D/2e3, np.max([table(D, d)[1] for d in (.75, 1.5, 2.)], 0))[1]
        return self.nt[D]

    def fits(self, c, clock):
        """{(m, charge): (nb, 2, NMAX+1, 2, 3)} of one position, 8 PZTs; stored, reusable for any recess there."""
        c = ft.check_centre(c); p = OUT/f'fits/x{c[0]:g}_y{c[1]:g}.npy'; keys = [(m, q) for m in ALL for q in (False, True)]
        if not p.exists():
            if self.maps is None: self.maps = {s: ft.Map(s) for s in ('P1', 'P2')}; self.tab = ft.Tables(); self.E = {s: fq.kernels(self.runs[s], ft.F, self.maps[s].shape[1]) for s in self.maps}
            X = []; clock('fits: set-up'); ph = ft.phase(c)
            for m in ALL: s, j = s6.source_of(m); y = self.maps[s].patch(c, j); clock('fits: read map'); X += ft.project(self.tab, self.E[s], y, ph); del y; clock('fits: spectra')
            C = np.stack(self.tab.solve(X)); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(f'.{os.getpid()}.npy'); np.save(t, C); os.replace(t, p); clock('fits: solve')
        C = np.load(p); clock('fits: load'); return dict(zip(keys, C))

    def wall(self, P, s, r, info):
        a, b = P[s], P[r]; Ni, No = self.order_limits(a['diameter']), self.order_limits(b['diameter']); x, y = (np.array([q['x'], q['y']])/1e3 for q in (a, b)); kaR = max(a['diameter'], b['diameter'])/2e3
        p = self.store/f'{wm.key(x, y, Ni, No, NODES, DROP, kaR, extra=f"L2f-{FMAX}")}.npz'; info[f'{s}-{r}'] = 'stored' if p.exists() else 'built'
        if not p.exists(): wl.build(self.mat, x, y, Ni, No, NODES, DROP, kaR, FMAX, {}).save(p.with_name(f'{p.stem}.{os.getpid()}.npz')); os.replace(p.with_name(f'{p.stem}.{os.getpid()}.npz'), p)
        return wm.WallM.load(p)


# ------------------------------------------------------------------------------------------------------------ checks
def arrival(D, a, r):
    """Earliest possible arrival (s) of any defect signal: PZT rim -> recess rim -> PZT rim at 5400 m/s (bound of the earlier causality tests)."""
    P = lambda m: np.array(s6.PZT8[m], float); return min(max(np.hypot(*(P(a)-(q['x'], q['y'])))-q['diameter']/2-RPZT, 0)+max(np.hypot(*(P(r)-(q['x'], q['y'])))-q['diameter']/2-RPZT, 0) for q in D)/1e3/C_S0


def checks(D, res, dt):
    """Problems (empty = accept) and the measured values."""
    Y = res['signals']; bad = []; n = len(next(iter(Y.values()))); t = (np.arange(n)+1)*dt; W = t <= T_END; pre = {}
    if not res['met']: bad.append(f'bounces did not converge: last changes {[f"{x:.2%}" for x in res["change"][-2:]]}')
    if len(Y) != 392: bad.append(f'{len(Y)} signals instead of 392')
    if not all(np.isfinite(y).all() for y in Y.values()): return bad+['non-finite values'], {}
    if min(float(np.linalg.norm(y[W])) for y in Y.values()) == 0: return bad+['empty signal'], {}
    for (c, r, fc), y in Y.items(): pre[(ALL[c], r, fc)] = float(np.linalg.norm(y[t < arrival(D, ALL[c], r)-10e-6])/np.linalg.norm(y[W]))
    k = max(pre, key=pre.get)
    if pre[k] > PRE: bad.append(f'causality: {pre[k]:.2e} of the signal before the first possible arrival at {k} (limit {PRE:g}); {sum(v > PRE for v in pre.values())} signals')
    return bad, dict(pre_arrival_worst=pre[k], pre_arrival_at=list(k), largest=float(max(np.abs(y).max() for y in Y.values())))


def reciprocity(res, f, dt, n):
    """Reported, no limit: path a -> b against b -> a (direct part without the drive correction of the transmitter), 0-400 us, all bursts. The method is not
    symmetric by construction, so this tests the transmitters against each other. (The raw spectra also hold content after 400 us and do not agree: about 20 %.)"""
    from examples import dsm_fast_signals as fs, dsm_rw_assemble as ra
    P = res['spectra']*c5.R_window(f); x = {m: i for i, m in enumerate(res['rx'])}; z = np.zeros(n); W = (np.arange(n)+1)*dt <= T_END; Y = {}
    for i, a in enumerate(ALL): Y.update({(a, b, q): y[W] for (b, q), y in fs.series(f, {b: P[i, x[b]] for b in ALL if b != a}, 0*P[i, 0], {b: z for b in ALL if b != a}, dt, ra.period_of(pf.GRID)).items()})
    e = [float(np.linalg.norm(Y[(a, b, q)]-Y[(b, a, q)])/np.linalg.norm(Y[(a, b, q)])) for i, a in enumerate(ALL) for b in ALL[i+1:] for q in c5.BURSTS]; return dict(reciprocity_worst=max(e), reciprocity_median=float(np.median(e)))


def git(*a): return subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()


def make(bench, name, D, folder=None, save=True):
    """One plate. Returns the log record; the file <name>.npz exists only if every check passed."""
    folder = Path(folder or OUT/'pilot'); folder.mkdir(parents=True, exist_ok=True); ck = pl.Clock(); t0 = time.time(); c0 = time.process_time(); D = [{k: float(q[k]) for k in ('x', 'y', 'diameter', 'depth')} for q in D]; D = [dict(q, diameter=int(q['diameter'])) for q in D]; rec = dict(plate=name, defects=D); info = {}
    try:
        check_plate(D); P = {f'D{i+1}': q for i, q in enumerate(D)}; S = {}; fit = {}
        for s, q in P.items(): T, n = table(q['diameter'], q['depth']); S[s] = dict(pos=np.array([q['x'], q['y']])/1e3, a=q['diameter']/2e3, T=T, nT=n); fit.update({(s, *k): v for k, v in bench.fits((q['x'], q['y']), ck).items()})
        R1 = bench.runs['P1']; r = pl.plate(S, fit, R1['volt'], R1['ids'], bench.healthy.dt, lambda s, q, a, b: bench.wall(P, s, q, info), bench.CW, bench.mat, clock=ck, healthy=bench.healthy); bad, m = checks(D, r, bench.healthy.dt); ck('checks')
        if save and m: m.update(reciprocity(r, bench.mat.f, bench.healthy.dt, len(R1['volt']))); ck('reciprocity (report only)')
        rec.update(bounces=r['J'], change=[float(x) for x in r['change']], interaction_radius=float(r['radius']), walls=info, checks=m)
        if not bad and save: rec['file'] = write(folder/f'{name}.npz', name, D, r, bench.healthy.dt, m); ck('write')
        rec['signals'] = r['signals'] if not save else None
    except (BadPlate, ft.OffGrid, ArithmeticError, np.linalg.LinAlgError) as e: bad = [f'{type(e).__name__}: {e}']
    rec.update(accepted=not bad, problems=bad, cpu_s=time.process_time()-c0, wall_s=time.time()-t0, parts_s=ck.t, peak_ram_gb=max(v[1] for v in ck.m.values()) if ck.m else None, peak_commit_gb=max(v[2] for v in ck.m.values()) if ck.m else None)
    if bad:
        with open(folder/'rejected.jsonl', 'a') as f: f.write(json.dumps({k: v for k, v in rec.items() if k != 'signals'}, default=float)+'\n')
    return rec


def write(p, name, D, r, dt, m):
    """Signals (56 pairs, 7 bursts, samples) float32 every 54th step (0.249 us; the bursts end at 455 kHz), with their labels."""
    pairs = [(c, x) for c in range(8) for x in ALL if x != ALL[c]]; y = np.stack([[r['signals'][(c, x, fc)][KEEP-1::KEEP] for fc in c5.BURSTS] for c, x in pairs]).astype(np.float32); n = y.shape[2]
    meta = dict(plate=name, defects=D, defect_kind='flat round recess, bottom face, sharp corner', units='mm', plate_mm=[500, 500, 3.175], method='L2f', nodes=NODES, drop=DROP, fmax_hz=FMAX, bounces=r['J'], checks=m, commit=git('rev-parse', 'HEAD'), signal='defect minus healthy voltage, burst drive, band filter h5b',
                healthy_maps='thin maps, 1 in 4 nodes: failed the full 0.2 % test, accepted for centres on the 2.5 mm mesh grid only', accuracy='generation checks only: accuracy at this position was not tested against a direct simulation')
    t = p.with_name(p.stem+'.tmp.npz'); np.savez(t, y=y, t=(np.arange(n)+1)*KEEP*dt, transmitter=np.array([ALL[c] for c, _ in pairs]), receiver=np.array([x for _, x in pairs]), burst_hz=np.array(c5.BURSTS), meta=json.dumps(meta, default=float)); os.replace(t, p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
