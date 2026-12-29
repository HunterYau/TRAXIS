"""Own glue thickness for every PZT of a finished plate (docs/dsm-glue-protocol.md, step 5). Plate files are only read; no existing file is overwritten.

  python -m examples.dsm_glue_tool split                                             S0/A0 parts of the 30 um healthy signals, once for all plates -> outputs/dsm/glue/split_30um.npz
  python -m examples.dsm_glue_tool parts <plate.npz> <fits> <walls> <folder>         S0/A0 parts of the recess signals, once per plate            -> <folder>/<plate>.parts.npz
  python -m examples.dsm_glue_tool adjust <plate.npz> <healthy_response.npz> <parts.npz or M1> <out.npz> <um P1> ... <um P8>

  python -m examples.dsm_glue_tool check --data <dataset folder> --only F001,F291     test of single plates: parts add up, 30 um changes nothing, plate file untouched
  python -m examples.dsm_glue_tool split-all --data <dataset folder> [--workers N]     parts of all plates with several processes; finished ones are skipped, so the same command continues

  The dataset folder holds plates, fits, walls, tables, shared; the parts go to <dataset folder>/glue_parts. Other places: --plates --fits --walls --out. Run from the repository folder.

M2 (parts given): S0 and A0 corrected separately. M1: one factor per PZT and frequency, needs no parts, larger error.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if '--data' in sys.argv:          # before numpy and dsm_data are imported
    os.environ['TRAXIS_DATA'] = str(Path(sys.argv[sys.argv.index('--data')+1]).resolve())
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import numpy as np

from examples import dsm_glue_apply as ga, dsm_glue_table as gt

ALL = tuple(f'P{i}' for i in range(1, 9)); PAIRS = [(c, r) for c in range(8) for r in range(8) if r != c]; F = gt.F; CL = list(ga.CLASS.values()); LIMIT = 1e-5


def sha(p): return ga.sha(p)


# ------------------------------------------------------------------------------------------------------------ healthy split, once
def split(runs=('R30', 'R30_P2')):
    """(56, 2, nf): S0 and A0 part of the healthy voltage at 30 um. P3-P8 as transmitters by the symmetry of the plate."""
    from examples import dsm_stage6 as s6
    T = gt.Table(); con = [complex(x) for x in json.loads((gt.g.RES/'pair.json').read_text())['split_at_B']['constants']]; X = {}
    for n in runs: R = gt.Run(n); X[R.tx] = ga.healthy_parts(R, T, con)
    out = []
    for c, r in PAIRS: s, j = s6.source_of(ALL[c]); q = next(y for y in ALL if np.allclose(s6.g_apply(j, s6.PZT8[y]), s6.PZT8[ALL[r]])); out.append(X[s][q])
    p = gt.g.OUT/'split_30um.npz'; np.savez(p, parts=np.stack(out).astype(np.complex64), transmitter=np.array([ALL[c] for c, _ in PAIRS]), receiver=np.array([ALL[r] for _, r in PAIRS]), frequency_hz=F, runs=json.dumps({n: sha(gt.g.OUT/n/'records.npz') for n in runs})); return p


# ------------------------------------------------------------------------------------------------------------ recess parts, once per plate
def calculate(S, fit, wall, CW, mat, J):
    """(8 senders, 2, 8 receivers, 2, nf): the steps of dsm_plate_lean.plate with J bounces, wave classes kept apart. S {name: dict(pos, a, T, nT)}, wall(s, r) -> operator."""
    from examples import dsm_assemble as da, dsm_full_method as fm, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_rw_assemble as ra
    K = np.asarray(mat.k); names = list(S); m = {s: pf.mask(K, v['a'], v['nT']) for s, v in S.items()}; No = int(max(v['nT'].max() for v in S.values()))+1; cw = CW[:, :No]; w = {s: m[s][0][:, None, :No, None, :] for s in names}; D = pl.Dress(S, K, No); nb = len(K)
    W = {(s, r): wall(s, r) for s in names for r in names}; Pi = ra.Pi(mat.f, ra.period_of(pf.GRID), **fm.WIN); g2 = {(s, r): fit[(s, r, True)][:, :, :No] for s in names for r in ALL}; g1 = {k: v.sum(1) for k, v in g2.items()}; inc = {}
    for s in names:
        x = np.zeros((nb, 16, 2, No, 2, 3), complex)
        for c, a in enumerate(ALL):
            for i, cl in enumerate(CL): x[:, 2*c+i][..., list(cl)] = fit[(s, a, False)][:, :, :No][..., list(cl)]
        inc[s] = x
    cla = lambda z: np.stack([z[..., list(cl)].sum(-1) for cl in CL], 1); tot = np.zeros((16, 8, 2, nb), complex)

    def pad(b): return np.concatenate([b, np.zeros(b.shape[:2]+(da.NMAX+1-No,)+b.shape[3:], b.dtype)], 2)

    def bounce(b):
        a = {s: 0. for s in names}
        for (s, r), O in W.items(): a[r] = a[r]+O.apply(pad(b[s]))[:, :, :No]
        return a

    def receive(b):
        for j, r in enumerate(ALL): tot[:, j] += np.moveaxis(sum(cla(np.einsum('bni,bcnfi,bnfi->cbi', cw, b[s], g1[(s, r)], optimize=True)) for s in names), 1, 1)
    y0 = {s: inc[s].sum(2) for s in names}
    for s in names:
        b = np.einsum('bnij,bcpnfj->bcpnfi', D.T[s], inc[s], optimize=True)
        for j, r in enumerate(ALL): tot[:, j] += cla(np.einsum('bni,bcnfi,bnfi->cbi', cw, b[:, :, 0], g1[(s, r)], optimize=True)+np.einsum('bni,bcnfi,bnfi->cbi', cw, b[:, :, 1], g2[(s, r)][:, 0], optimize=True))
    del inc, b; b0 = D(y0)
    if len(names) > 1: receive({s: b0[s]-np.einsum('bnij,bcnfj->bcnfi', D.T[s], y0[s], optimize=True) for s in names})
    a = bounce({s: w[s]*b0[s] for s in names})
    for j in range(1, J+1):
        receive(D({s: w[s]*a[s] for s in names}))
        if j == J: break
        x = {}
        for s in names: q = np.sqrt(w[s]); z = q*a[s]; x[s] = np.where(w[s] > 0, np.stack([Pi(pad(z[:, c:c+1])[:, 0])[:, :No] for c in range(16)], 1), 0.)
        b = D(x); a = bounce({s: np.sqrt(w[s])*b[s] for s in names})
    return tot.reshape(8, 2, 8, 2, nb)


def scattering(D, d):
    from examples import dsm_data as dd
    p = [Path(x)/f'scattering/D{D:g}_d{d:g}.npz' for x in (dd.TABLES, 'dataset510/tables')]; return np.load(next((x for x in p if x.exists()), p[0]))


def parts(plate, fits, walls, folder, table_of=scattering):
    """Parts of one finished plate; the sum must give the response_direct and response_drive stored in the plate file."""
    ga.data_folder()
    from examples import dsm_dataset_plate as dp, dsm_plate_fast as pf, dsm_plate_run as pr, dsm_symmetry as sy, dsm_wall_matrix as wm
    z = np.load(plate); meta = json.loads(str(z['meta'])); mat = pf.Material(); lim = dp.wall_limits(mat); S = {}; fit = {}; keys = [(m, q) for m in ALL for q in (False, True)]
    for i, q in enumerate(meta['defects']):
        t = table_of(q['diameter'], q['depth']); S[f'D{i+1}'] = dict(pos=np.array([q['x'], q['y']])/1e3, a=q['diameter']/2e3, T=t['T'], nT=t['nT']); C = np.load(Path(fits)/f'x{q["x"]:g}_y{q["y"]:g}.npy', mmap_mode='r'); No = int(t['nT'].max())+1
        fit.update({(f'D{i+1}', *k): C[l] for l, k in enumerate(keys)})
    nmax = int(max(v['nT'].max() for v in S.values()))+1; fit = {k: np.array(v[:, :, :nmax]) for k, v in fit.items()}

    def wall(s, r): j, x, y = dp.wall_class(*((S[q]['pos']*1e3).round(6) for q in (s, r))); O = wm.WallM.load(dp.wall_path(walls, x, y, lim)); return sy.wall_image(O, j) if j else O
    if (Path(folder)/(Path(plate).stem+'.parts.npz')).exists(): raise FileExistsError(f'{folder}: parts of {Path(plate).stem} exist')
    P = calculate(S, fit, wall, pr.cw_table(mat.f, 4.6118600513066685e-09), mat, int(meta['bounces'])); tot = P.sum((1, 3)); a = np.stack([tot[c, r] for c, r in PAIRS]); e = max(ga_error(a, z['response_direct']), ga_error(np.stack([tot[c, c] for c in range(8)]), z['response_drive']))
    if e > LIMIT: raise ArithmeticError(f'{plate}: parts differ from the stored spectra by {e:.1e} (limit {LIMIT:g})')
    out = Path(folder)/(Path(plate).stem+'.parts.npz'); out.parent.mkdir(parents=True, exist_ok=True); t = out.with_name(out.stem+'.tmp.npz'); np.savez(t, parts=P.astype(np.complex64), plate_sha256=sha(plate), plate=meta['plate'], sum_error=e); os.replace(t, out); return out, e


def ga_error(a, b): return float((np.linalg.norm(a-b, axis=-1)/np.linalg.norm(b, axis=-1)).max())


# ------------------------------------------------------------------------------------------------------------ adjust, any number of times
class Glue:
    def __init__(self, healthy, split_file=None, table=None):
        """healthy: healthy_response.npz of the dataset (30 um)."""
        from examples import dsm_causal_band5 as c5
        self.h = dict(np.load(healthy)); self.T = gt.Table(table); own = gt.g.OUT/'split_30um.npz'; self.X = np.load(split_file or (own if own.exists() else 'dataset510/glue/split_30um.npz'))['parts']; self.Rw = c5.R_window(F)
        if self.h['transmitter'].tolist() != [ALL[c] for c, _ in PAIRS] or not np.allclose(self.h['frequency_hz'], F): raise ValueError('healthy file has other pairs or frequencies')

    def adjust(self, plate, parts_file, um):
        """um: {PZT: thickness in um} for P1-P8; parts_file None: M1. Returns the complex responses (healthy and recess part) and the thicknesses."""
        if set(um) != set(ALL): raise ValueError('eight thicknesses P1-P8 needed')
        z = np.load(plate); q = np.load(parts_file) if parts_file else None
        if q and str(q['plate_sha256']) != sha(plate): raise ValueError('the parts belong to another plate file')
        if z['transmitter'].tolist() != self.h['transmitter'].tolist() or z['receiver'].tolist() != self.h['receiver'].tolist(): raise ValueError('plate file has other pairs')
        s, r = [self.T.send(um[p]) for p in ALL], [self.T.receive(um[p]) for p in ALL]; H, D = self.h['response'], z['response']; P = q['parts'].astype(complex) if q else None; Hn, Dn = np.array(H, complex), np.array(D, complex)
        if q is None:
            s1, r1 = [self.T.single(um[p], 'send') for p in ALL], [self.T.single(um[p], 'receive') for p in ALL]; c = np.stack([s1[a]*r1[b] for a, b in PAIRS]); Hn *= c; Dn *= c
        else:
            for i, (a, b) in enumerate(PAIRS): dH = ga.m2_healthy(self.X[i], s[a], r[b]); Hn[i] += dH; Dn[i] += ga.m2_defect(P[a, :, b], P[a, :, a], s[a], r[b], r[a], H[i], dH, self.Rw)
        return dict(response_healthy=Hn.astype(np.complex64), response=Dn.astype(np.complex64), glue_um=np.array([um[p] for p in ALL], float), pzt=np.array(ALL), transmitter=z['transmitter'], receiver=z['receiver'], frequency_hz=F, meta=json.dumps(dict(json.loads(str(z['meta'])), glue_um={p: float(um[p]) for p in ALL}, glue_method='M2: S0 and A0 corrected separately' if q else 'M1: one factor per PZT and frequency', source_plate_sha256=sha(plate))))

    def signals(self, a):
        """Bursts (56, 7, times): healthy and recess part."""
        from examples import dsm_response as rs
        k = [self.h[x] for x in ('burst_filter', 'frequency_hz', 't', 'scale')]; return rs.rebuild(a['response_healthy'], *k), rs.rebuild(a['response'], *k)


# ------------------------------------------------------------------------------------------------------------ many plates
def folders(a):
    d = Path(a.data); f = dict(plates=Path(a.plates or d/'plates'), fits=Path(a.fits or d/'fits'), walls=Path(a.walls or d/'walls'), out=Path(a.out or d/'glue_parts'))
    for k in ('plates', 'fits', 'walls'):
        if not f[k].is_dir(): raise SystemExit(f'{f[k]}: no such folder')
    if f['out'].resolve() == f['plates'].resolve(): raise SystemExit('the parts must not go into the folder of the plates')
    return f


def finished(plate, out):
    q = out/f'{plate.stem}.parts.npz'
    if not q.exists(): return False
    with np.load(q) as z: return str(z['plate_sha256']) == sha(plate)


def peak_gb():
    """Largest memory of this process so far; peak_wset exists on Windows only, ru_maxrss is in KiB on Linux."""
    if sys.platform == 'win32': import psutil; return psutil.Process().memory_info().peak_wset/2**30
    import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20


def one(job):
    plate, f = job; t = time.time()
    try:
        if finished(plate, f['out']): return dict(plate=plate.stem, ok=True, skipped=True)
        q = f['out']/f'{plate.stem}.parts.npz'
        if q.exists(): raise ValueError('parts of another version of this plate exist; move them away first')
        _, e = parts(plate, f['fits'], f['walls'], f['out']); return dict(plate=plate.stem, ok=True, sum_error=e, seconds=round(time.time()-t, 1), peak_gb=round(peak_gb(), 2))
    except Exception as e: return dict(plate=plate.stem, ok=False, error=f'{type(e).__name__}: {e}'[:400])


def split_all(a):
    import multiprocessing as mp
    from examples import dsm_ram as ram
    f = folders(a); P = sorted(p for p in f['plates'].glob('*.npz') if not a.only or p.stem in a.only.split(',')); f['out'].mkdir(parents=True, exist_ok=True); log = f['out']/'split_log.jsonl'; t = time.time(); bad = []; n = 0
    w = ram.workers(a.gb, a.workers or max(1, os.cpu_count()//2)); print(f'{len(P)} plates, {w} processes, free RAM {ram.free_gb():.1f} GB', flush=True)
    if not w: raise SystemExit(f'not enough free RAM: {a.gb} GB per process + {ram.RESERVE_GB:g} GB')
    if sys.platform == 'win32': import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)          # no automatic sleep during the run
    with mp.get_context('spawn').Pool(w) as pool, open(log, 'a', encoding='utf-8') as g:
        for r in pool.imap_unordered(one, [(p, f) for p in P]):
            n += 1; g.write(json.dumps(r)+'\n'); g.flush()
            if not r['ok']: bad.append(r); print('NOT DONE', r, flush=True)
            if n % 20 == 0 or n == len(P): print(f'{time.strftime("%H:%M:%S")} {n} of {len(P)}, {len(bad)} not done, {(time.time()-t)/60:.1f} min, free RAM {ram.free_gb():.1f} GB', flush=True)
    print('ALL DONE' if not bad else f'{len(bad)} plates NOT done: {[r["plate"] for r in bad]}'); return not bad


def check(a):
    f = folders(a); G = Glue(a.healthy or Path(a.data)/'shared/healthy_response.npz'); rng = np.random.default_rng(1); good = True
    for name in a.only.split(','):
        p = f['plates']/f'{name}.npz'; h0 = sha(p); r = one((p, f)); q = f['out']/f'{name}.parts.npz'
        if not r['ok']: print(name, 'FAILED', r['error']); good = False; continue
        z = np.load(p); D = [(q['x'], q['y'], q['diameter'], q['depth']) for q in json.loads(str(z['meta']))['defects']]; x = G.adjust(p, q, {k: 30. for k in ALL}); e30 = max(ga_error(x['response_healthy'], G.h['response']), ga_error(x['response'], z['response'])); u = {k: float(v) for k, v in zip(ALL, rng.uniform(10, 60, 8).round(1))}
        t = time.time(); hy, dy = G.signals(G.adjust(p, q, u)); t = time.time()-t; ok = e30 <= 1e-6 and sha(p) == h0 and np.isfinite(hy).all() and np.isfinite(dy).all(); good &= ok; y = z['y'].astype(float); L = lambda v: np.linalg.norm(v, axis=-1)
        print(name, 'PASS' if ok else 'FAIL', dict(defects=D, parts=r, change_at_30um=e30, plate_file_unchanged=sha(p) == h0, seconds_per_glue_set=round(t, 2), example_glue=list(u.values()), typical_change_of_defect_signals=round(float(np.median(L(dy-y)/L(y))), 3)), flush=True)
    print('ALL PASS' if good else 'NOT ALL PASSED'); return good


def main(a):
    if a[0] in ('check', 'split-all'):
        p = argparse.ArgumentParser(prog=f'dsm_glue_tool {a[0]}'); p.add_argument('--data', required=True); p.add_argument('--only', required=a[0] == 'check'); p.add_argument('--workers', type=int); p.add_argument('--gb', type=float, default=2., help='RAM per process')
        for k in ('plates', 'fits', 'walls', 'out', 'healthy'): p.add_argument(f'--{k}')
        raise SystemExit(0 if dict(check=check, **{'split-all': split_all})[a[0]](p.parse_args(a[1:])) else 1)
    if a[0] == 'split': print(split()); return
    if a[0] == 'parts': print(*parts(*a[1:5])); return
    plate, healthy, q, out = a[1:5]; um = dict(zip(ALL, map(float, a[5:]), strict=True)); out = Path(out)
    if out.exists(): raise SystemExit(f'{out} exists; nothing is overwritten')
    G = Glue(healthy); r = G.adjust(plate, None if q == 'M1' else q, um); h, d = G.signals(r); out.parent.mkdir(parents=True, exist_ok=True); np.savez(out, **r, y_healthy=h.astype(np.float32), y=d.astype(np.float32), t=G.h['t'], burst_hz=G.h['burst_hz']); print(out)


if __name__ == '__main__': main(sys.argv[1:])
