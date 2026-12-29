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

from examples import dsm_causal_band5 as c5, dsm_data as dd, dsm_dataset_json as dj, dsm_fits_quick as fq, dsm_fits_thin as ft, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_plate_run as pr, dsm_response as rs, dsm_stage6 as s6, dsm_store as st, dsm_symmetry as sy, dsm_wall_lean as wl, dsm_wall_matrix as wm

OUT = Path('outputs/dsm/dataset'); NODES, DROP, FMAX = 160, 3e-3, 440e3; KEEP = 54; L_MM = 500.; RPZT = 3.5; C_S0 = 5400.; PRE = 5e-3; T_END = 400e-6
SIZES = tuple((D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)); RIM_EDGE, RIM_PZT, RIM_RIM = 40., 40., 20.; ALL = pl.ALL; WALL_A = .020          # all walls are stored at the 40 mm order limits

NEW_SIZES = ((25, 1.4), (35, 1.4), (30, 1.1), (20, 1.1), (40, 1.1), (22.5, 1.75), (37.5, 1.75), (30, 1.75))          # extra plates, 2026-12-25; the 510-plate plan uses SIZES only
RESERVED = ((25, 1.), (25, 1.75), (35, 1.), (35, 1.75))                                                              # only for the final test on unseen shapes: never in these plates


class BadPlate(ValueError): pass



def usable():
    """The nine sizes and every new size whose finished table is in the data folder."""
    return SIZES+tuple(s for s in NEW_SIZES if table_path(*s).exists())


def number(v): return int(v) if float(v).is_integer() else float(v)                    # 20.0 -> 20, 22.5 stays 22.5


def check_plate(D, rim_pzt=RIM_PZT):
    """D: [dict(x, y, diameter, depth)] in mm. Grid, sizes and distances (rim to plate edge, rim to PZT edge, rim to rim)."""
    if len(D) not in (1, 2): raise BadPlate('one or two defects')
    for q in D:
        ft.check_centre((q['x'], q['y'])); a = q['diameter']/2
        if (q['diameter'], q['depth']) not in usable(): raise BadPlate(f'no table for {q["diameter"]} x {q["depth"]} mm')
        e = min(q['x'], q['y'], L_MM-q['x'], L_MM-q['y'])-a; p = min(np.hypot(q['x']-x, q['y']-y) for x, y in s6.PZT8.values())-a-RPZT
        if e < RIM_EDGE-1e-9: raise BadPlate(f'rim {e:.2f} mm from a plate edge (limit {RIM_EDGE:g})')
        if p < rim_pzt-1e-9: raise BadPlate(f'rim {p:.2f} mm from a PZT (limit {rim_pzt:g})')
    if len(D) == 2:
        g = np.hypot(D[0]['x']-D[1]['x'], D[0]['y']-D[1]['y'])-(D[0]['diameter']+D[1]['diameter'])/2
        if g < RIM_RIM-1e-9: raise BadPlate(f'rims {g:.2f} mm apart (limit {RIM_RIM:g})')


# ------------------------------------------------------------------------------------------------------------ inputs
def table_path(D, d): return dd.TABLES/f'scattering/D{D:g}_d{d:g}.npz'


def table(D, d):
    """(T, nT) top convention, converted once."""
    p = table_path(D, d)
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

    def __init__(self, store=None, fits=None, sealed=False, shared=None):
        from examples import dsm_assemble as da
        self.fit_dir = Path(fits or OUT/'fits'); self.sealed = sealed                                # sealed: every wall and fit has version and checksum, checked at every use
        if shared: p = Path(shared)/rs.HEALTHY; self.healthy_sha = st.check(p)['sha256']; self.shared = dict(np.load(p))
        self.mat = pf.Material(); self.runs = {s: da.load_run(ft.BIG/f'thin_{s}') for s in ('P1', 'P2')}; self.healthy = Healthy(self.runs); self.CW = pr.cw_table(self.mat.f, self.healthy.dt); self.store = Path(store or OUT/'walls40'); self.maps = None
        self.limits = wall_limits(self.mat)

    def order_limits(self, D):
        """Order limits of the stored walls: those of a 40 mm recess, without any table limit. They cover every diameter up to 40 mm at any depth (checked per plate in `wall`)."""
        if D > 2e3*WALL_A+1e-9: raise BadPlate(f'{D} mm recess: the stored walls cover diameters up to {2e3*WALL_A:g} mm')
        return self.limits

    def fits(self, c, clock, No=None):
        """{(m, charge): (nb, 2, NMAX+1, 2, 3)} of one position, 8 PZTs; stored, reusable for any recess there. No: orders read (default all)."""
        c = ft.check_centre(c); p = self.fit_dir/f'x{c[0]:g}_y{c[1]:g}.npy'; keys = [(m, q) for m in ALL for q in (False, True)]
        if not (st.ready(p) if self.sealed else p.exists()):
            if self.maps is None: self.maps = {s: ft.Map(s) for s in ('P1', 'P2')}; self.tab = ft.Tables(); self.E = {s: fq.kernels(self.runs[s], ft.F, self.maps[s].shape[1]) for s in self.maps}
            Y = None; clock('fits: set-up'); ph = ft.phase(c)
            for i, m in enumerate(ALL):                                                              # spectra go straight into the array of the solve: no second copy
                s, j = s6.source_of(m); y = self.maps[s].patch(c, j); clock('fits: read map')
                for l, (_, x) in enumerate(ft.project(self.tab, self.E[s], y, ph)):
                    if Y is None: Y = [np.empty((4*len(ALL), *v.shape[1:]), v.dtype) for v in x]
                    for e in (0, 1): Y[e][4*i+2*l:4*i+2*l+2] = x[e]
                del x, y; clock('fits: spectra')
            C = np.stack(self.tab.solve_one(ph, Y)); del Y; p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(f'.{os.getpid()}.npy'); np.save(t, C); os.replace(t, p); clock('fits: solve')
            if self.sealed: st.seal(p, **fit_info(c))
        elif self.sealed: st.check(p)
        C = np.load(p) if No is None else np.array(np.load(p, mmap_mode='r')[:, :, :, :No]); clock('fits: load'); return dict(zip(keys, C))

    def wall(self, P, s, r, info):
        self.order_limits(max(P[s]['diameter'], P[r]['diameter'])); j, x, y = wall_class(*((P[q]['x'], P[q]['y']) for q in (s, r))); p = wall_path(self.store, x, y, self.limits); ok = st.ready(p) if self.sealed else p.exists(); info[f'{s}-{r}'] = ('stored' if ok else 'built')+(f', image {j}' if j else '')
        if not ok: build_wall(self.mat, self.limits, p, x, y, self.sealed)
        elif self.sealed: st.check(p)
        W = wm.WallM.load(p); return sy.wall_image(W, j) if j else W


def wall_class(x, y):
    """(j, x0, y0): the wall x -> y is the image g_j of the stored wall x0 -> y0. One stored wall per symmetry class: x0 lies between P1, P2 and the plate centre."""
    c = []
    for i in range(8): u, v = (tuple(float(q) for q in s6.g_apply(i, p)) for p in (x, y)); c.append((not u[1] <= u[0] <= L_MM/2, v, u, i))
    _, v, u, _ = min(c); j = next(i for i in range(8) if np.allclose(s6.g_apply(i, u), x) and np.allclose(s6.g_apply(i, v), y)); return j, u, v


def wall_limits(mat): return pf.mask(mat.k, WALL_A, np.full(len(mat.k), pf.NM-1))[1]


def wall_path(store, x, y, limits):
    """File of the 40 mm wall from centre x to centre y (mm)."""
    return Path(store)/f'{wm.key(np.array(x)/1e3, np.array(y)/1e3, limits, limits, NODES, DROP, WALL_A, extra=f"L2f-{FMAX}")}.npz'


def wall_info(x, y): return dict(kind='wall', wall_version=wm.VERSION, method='L2f', from_mm=list(x), to_mm=list(y), nodes=NODES, drop=DROP, fmax_hz=FMAX, max_diameter_mm=2e3*WALL_A, symmetry='serves the 8 mirrored and rotated positions', reusable_for='any recess up to 40 mm, any depth or filling, any PZT bond')


def fit_info(c): return dict(kind='fit', fit_version='V1', method='L2f', centre_mm=list(c), maps='thin, 1 in 4 nodes', maps_sha256={k: v['sha256'] for k, v in json.loads((dj.RES/'healthy_maps.json').read_text(encoding='utf-8'))['files'].items()}, bond='salol 30 um', reusable_for='any recess up to 40 mm, any depth or filling; NOT another PZT bond: that needs new healthy maps')


def build_wall(mat, limits, p, x, y, sealed=False):
    t = p.with_name(f'{p.stem}.{os.getpid()}.npz'); wl.build(mat, np.array(x)/1e3, np.array(y)/1e3, limits, limits, NODES, DROP, WALL_A, FMAX, {}).save(t); os.replace(t, p)
    if sealed: st.seal(p, **wall_info(x, y))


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


def git(*a): return subprocess.run(['git', *a], capture_output=True, text=True, cwd=dd.ROOT).stdout.strip()


def make(bench, name, D, folder=None, save=True, rim_pzt=RIM_PZT, refused=None, extra=None, table_of=table):
    """One plate. Returns the log record; the file <name>.npz exists only if every check passed. rim_pzt: other values only for the label test (S1 is 39.75 mm from P1).
    refused: folder for the signals of a refused plate, with labels and the failed check. extra: more labels for the file (split, kind).
    table_of: other tables than the stored sharp ones, (D, d) -> (T, nT); used by examples/dsm_rounded_plates.py only."""
    folder = Path(folder or OUT/'pilot'); folder.mkdir(parents=True, exist_ok=True); ck = pl.Clock(); t0 = time.time(); c0 = time.process_time(); D = [{k: float(q[k]) for k in ('x', 'y', 'diameter', 'depth')} for q in D]; D = [dict(q, diameter=number(q['diameter'])) for q in D]; rec = dict(plate=name, defects=D); info = {}
    try:
        check_plate(D, rim_pzt); P = {f'D{i+1}': q for i, q in enumerate(D)}; S = {}; fit = {}
        for s, q in P.items(): T, n = table_of(q['diameter'], q['depth']); S[s] = dict(pos=np.array([q['x'], q['y']])/1e3, a=q['diameter']/2e3, T=T, nT=n)
        No = int(max(v['nT'].max() for v in S.values()))+1
        for s, q in P.items(): fit.update({(s, *k): v for k, v in bench.fits((q['x'], q['y']), ck, No).items()})
        for s, v in S.items():
            if (pf.mask(bench.mat.k, v['a'], v['nT'])[1] > bench.limits).any(): raise BadPlate(f'{s}: needs orders that the stored walls do not hold')
        R1 = bench.runs['P1']; r = pl.plate(S, fit, R1['volt'], R1['ids'], bench.healthy.dt, lambda s, q, a, b: bench.wall(P, s, q, info), bench.CW, bench.mat, clock=ck, healthy=bench.healthy); bad, m = checks(D, r, bench.healthy.dt); ck('checks')
        if save and m: m.update(reciprocity(r, bench.mat.f, bench.healthy.dt, len(R1['volt']))); ck('reciprocity (report only)')
        rec.update(bounces=r['J'], change=[float(x) for x in r['change']], interaction_radius=float(r['radius']), walls=info, checks=m)
        if save and m and (not bad or refused):
            new = rs.plate_fields(r['spectra'], bench.healthy, bench.mat.f, pl.ra.period_of(pf.GRID), len(R1['volt']), bench.healthy.dt) if hasattr(bench, 'shared') else {}; ck('responses'); p = Path(refused if bad else folder)/f'{name}.npz'; p.parent.mkdir(parents=True, exist_ok=True)
            rec['file'] = write(p, name, D, r, bench.healthy.dt, m, new, dict(extra or {}, accepted=not bad, **(dict(refused=bad) if bad else {}), **(dict(format=rs.FORMAT, rebuild=rs.TEXT, healthy_sha256=bench.healthy_sha) if new else {}))); ck('write')
            if new: rec['rebuilt'] = verify(p, name, D, bench); ck('rebuild check')
        rec['signals'] = r['signals'] if not save else None
    except (BadPlate, ft.OffGrid, ArithmeticError, np.linalg.LinAlgError) as e: bad = [f'{type(e).__name__}: {e}']
    rec.update(accepted=not bad, problems=bad, cpu_s=time.process_time()-c0, wall_s=time.time()-t0, parts_s=ck.t, peak_ram_gb=max(v[1] for v in ck.m.values()) if ck.m else None, peak_commit_gb=max(v[2] for v in ck.m.values()) if ck.m else None)
    if bad:
        with open(folder/'rejected.jsonl', 'a') as f: f.write(json.dumps({k: v for k, v in rec.items() if k != 'signals'}, default=float)+'\n')
    return rec


def verify(p, name, D, bench):
    """The finished file, read back: labels, pairs, and bursts rebuilt from the saved response."""
    with np.load(p) as z:
        m = json.loads(str(z['meta'])); e = rs.check(z, bench.shared)
        if m['defects'] != D or m['plate'] != name: raise st.BadFile(f'{p}: labels differ from the plan')
        if len(set(zip(z['transmitter'].tolist(), z['receiver'].tolist()))) != 56 or z['y'].shape[:2] != (56, 7): raise st.BadFile(f'{p}: not 56 pairs with 7 bursts')
    if not max(e.values()) <= rs.LIMIT: raise st.BadFile(f'{p}: rebuilt bursts differ by {max(e.values()):.1e} (limit {rs.LIMIT:g})')
    return e


def write(p, name, D, r, dt, m, new=None, extra=None):
    """Signals (56 pairs, 7 bursts, samples) float32 every 54th step (0.249 us; the bursts end at 455 kHz), with their labels."""
    pairs = [(c, x) for c in range(8) for x in ALL if x != ALL[c]]; y = np.stack([[r['signals'][(c, x, fc)][KEEP-1::KEEP] for fc in c5.BURSTS] for c, x in pairs]).astype(np.float32); n = y.shape[2]
    meta = dict(plate=name, defects=D, defect_kind='flat round recess, bottom face, sharp corner', units='mm', plate_mm=[500, 500, 3.175], method='L2f', nodes=NODES, drop=DROP, fmax_hz=FMAX, bounces=r['J'], checks=m, commit=st.commit(), signal='defect minus healthy voltage, burst drive, band filter h5b',
                healthy_maps='thin maps, 1 in 4 nodes: failed the full 0.2 % test, accepted for centres on the 2.5 mm mesh grid only', accuracy='generation checks only: accuracy at this position was not tested against a direct simulation'); meta.update(extra or {})
    t = p.with_name(p.stem+'.tmp.npz'); np.savez(t, y=y, t=(np.arange(n)+1)*KEEP*dt, transmitter=np.array([ALL[c] for c, _ in pairs]), receiver=np.array([x for _, x in pairs]), burst_hz=np.array(c5.BURSTS), meta=json.dumps(meta, default=float), **(new or {})); os.replace(t, p)
    return dict(path=f'{p.parent.name}/{p.name}', bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
