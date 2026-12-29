"""Do the signs of S0 and A0 in the 21 stored sharp tables match the stored position data, at all 807 frequencies? Asked for by Hunter, 2026-12-28. Only tables are read; no plate, no test result.
One thread, waits while less than 14.5 GB of RAM are free, while the table run is paused, or while it uses all 12 threads.

  python -m examples.dsm_sign_check data [steps] [waves]   the stored position tables (4 grid positions)
  python -m examples.dsm_sign_check sizes [D_d ...]   the tables
  python -m examples.dsm_sign_check rule D_d ...      Hunter's rule, value by value (docs/dsm-sign-check-results.md)
  python -m examples.dsm_sign_check verdict           all 21 sizes and the position data together; writes SIGN_OK.txt only if everything is OK

What decides (a common sign of all modes cancels in a table; what counts are the signs of the entries between two modes, S0-A0, A0-SH0, S0-SH0):
  a  modes of the table mesh after the correction against the modes of the position data, both surfaces, all 807 frequencies: difference <= 1 %;
  b  fresh calculation of order 1 at 17 frequencies, split AND corrected with the same mode object: nearer to the stored entry than 1 % of the difference to the entry with the wrong sign;
  c  between neighbouring frequencies no entry pair turns its sign: with b this covers all 807;
  d  where the raw orders are on this computer (13 sizes): stored table = raw table x factors calculated now, all orders, all 807, <= 1e-5 of the largest entry (the project's proof limit; first set to 1e-9, which 20 x 2.0 missed with 3.5e-9 only because its stored table came from the old computer and the raw orders were made again here; a wrong sign gives about 1).
"""
import json
import os
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise SystemExit('set CUDA_VISIBLE_DEVICES=""')
H = Path('/mnt/nvme/hunter'); os.environ['TRAXIS_DATA'] = str(H/'dataset-1700')

import numpy as np
import psutil

from examples import dsm_rounded as ro

TRAIN = ((20, .75), (20, 1.1), (20, 1.5), (20, 2.), (22.5, 1.75), (25, 1.4), (30, .75), (30, 1.1), (30, 1.5), (30, 1.75), (30, 2.), (35, 1.4), (37.5, 1.75), (40, .75), (40, 1.1), (40, 1.5), (40, 2.)); UNSEEN = ((25, 1.), (25, 1.75), (35, 1.), (35, 1.75))
RAW = H/'TRAXIS-extra/outputs/dataset-step2/fdtables'; CHECKS = H/'TRAXIS-extras/tables/checks'; OUT = ro.RES/'sign_check'; ANCHORS = np.unique(np.linspace(0, 806, 17).astype(int)); PAIRS = {'S0-A0': (0, 1), 'A0-SH0': (1, 2), 'S0-SH0': (0, 2)}


def hold(gb=14.5):
    """Waits for memory and for the table run; the AI's speed measurement with my work paused must see no work of mine."""
    while True:
        busy = False
        for p in psutil.process_iter(['cmdline', 'status']):
            c = p.info['cmdline'] or []
            if 'examples.dsm_rounded' in c and 'order' in c: k = c[c.index('order')+3:]; busy |= p.info['status'] == psutil.STATUS_STOPPED or int(k[0])*int(k[1]) > 11
        if not busy and psutil.virtual_memory().available/2**30 >= gb: return
        time.sleep(3)


def reference():
    from examples import dsm_fits_fast as ff
    return np.array([[np.stack([w.prof[j][-1], w.prof[j][0]]) for j in range(3)] for w in (ff.waves(float(f)) for f in ro.grid())])


def forget(p):
    """Takes a file that was read out of the file cache again: large reads must not push other programs into swap."""
    f = os.open(p, os.O_RDONLY); os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED); os.close(f)


def data(*only):
    """The stored position tables P themselves. steps: no row turned between neighbouring frequencies, all 807. waves: P times freshly calculated wave columns (present rule) must give +1 for every wave, at 3 frequencies."""
    from examples import dsm_fits_fast as ff, dsm_fits_thin as ft
    F = ro.grid(); good = True
    for p in range(4):
        if 'steps' in only or not only:
            last = {}; turned = {0: 0, 1: 0, 2: 0}; low = 1.
            for q0 in range(0, 807, 50):
                hold(); z = np.load(ft.OUT/f'P{p}_{q0//50:02d}.npz')
                for q in range(q0, min(q0+50, 807)):
                    now = {}
                    for s in (0, 1):
                        P, k = z[f'{q}_{s}'], z[f'k{q}_{s}']
                        for i in np.unique(k[:, 2]): m = (k[:, 2] == i) & (k[:, 0] <= 3); now[int(i)] = {tuple(x): y for x, y in zip(k[m][:, :2].tolist(), P[m])}
                    for i, a in now.items():
                        if i in last: u = [(y, last[i][x]) for x, y in a.items() if x in last[i]]; c = sum(float(x@y) for x, y in u)/np.sqrt(sum(float(x@x) for x, _ in u)*sum(float(y@y) for _, y in u)); turned[i] += c <= 0; low = min(low, c)
                    last = now
                forget(ft.OUT/f'P{p}_{q0//50:02d}.npz')
            r = dict(position=ft.PHASES[p], sign_steps={('S0', 'A0', 'SH0')[i]: int(v) for i, v in turned.items()}, smallest_correlation_of_neighbours=float(low), passed=not sum(turned.values())); ro.dump(OUT/f'position_{p}_steps.json', r); good &= r['passed']; print(r, flush=True)
        if 'waves' in only or not only:
            hold(); S = ft._scalar(p); M = np.load(ft.OUT/f'Q{p}.npz')['Q'].T.astype(float)@S.Q; ends = {}          # stored basis x present basis
            for q in (0, 403, 806):
                hold(); f = ft.OUT/f'P{p}_{q//50:02d}.npz'; z = np.load(f); w = ff.waves(float(F[q])); N = [0, 0, 0]
                for s in (0, 1): k = z[f'k{q}_{s}']; N = [max(N[i], int(k[k[:, 2] == i][:, 0].max(initial=0))) for i in range(3)]
                for s, (A, kk) in enumerate(S.matrix(w, N)):
                    k = z[f'k{q}_{s}']; at = {tuple(x): j for j, x in enumerate(kk.tolist())}; A = A.imag[:, [at[tuple(x)] for x in k.tolist()]]; A = np.concatenate([M@A[j*S.r:(j+1)*S.r] for j in range(3)]); g = -np.einsum('ij,ji->i', z[f'{q}_{s}'].astype(float), A)
                    for i in np.unique(k[:, 2]): ends[f'{("S0", "A0", "SH0")[i]} {F[q]/1e3:.1f} kHz'] = [float(g[k[:, 2] == i].min()), float(g[k[:, 2] == i].max())]
                forget(f)
            r = dict(position=ft.PHASES[p], stored_times_fresh_waves_smallest_and_largest=ends, passed=bool(all(abs(x-1) < .01 for v in ends.values() for x in v))); ro.dump(OUT/f'position_{p}_waves.json', r); good &= r['passed']; print(r, flush=True)
    print('position data', 'RIGHT' if good else 'NOT PROVEN', flush=True); return good


class Sharp:
    """Sharp table mesh as in dataset_step2_tables.Shape, without its files."""

    def __init__(self, D, d, dt):
        from examples.dataset_step2_axisym import T_PLATE
        from examples.dataset_step2_tables import LAYER, fit_nodes, geometry, sources
        from traxis import axisym_harmonic as ax, axisym_waves as aw
        self.R, self.dd, re_, ze, self.fit1, self.fit2, rs, ls, self.hp = geometry(D, d, False, T_PLATE); self.mesh = m = ax.build(re_, ze, recess=(self.R, self.dd), layer_start=ls, layer_m=LAYER, material=(ax.E_PA, ax.NU, ax.RHO)); n = fit_nodes(m, self.fit1); self.nz = len(n[0]); self.nodes = np.concatenate(n)
        self.F = sources(m, rs, T_PLATE); self.dt = dt; self.aw = aw; self.cells = {k: aw.cell(5, self.hp, ze, m.lam, m.mu, m.rho, k) for k in ('lamb', 'sh')}

    def modes(self, f): return self.aw.ModeSet(self.cells, self.hp, float(f), self.dt)

    def factors(self, ms):
        """Sign factors S0, A0, SH0 to the rule of the position data."""
        return np.array([ms.prof[ms.index(l)][-1, k]/abs(ms.prof[ms.index(l)][-1, k]) for l, k in (('S0', 0), ('A0', 0), ('SH0', 1))])

    def order1(self, freqs):
        """(nf, 3, 3): order 1 with the solver of the sharp tables; order 1 has no clamp."""
        from traxis import axisym_fd as fd, pardiso_mkl as pm
        pm.set_threads(1); g = np.array([3*j+c for j in self.nodes for c in range(3)]); X = {}
        for w in (False, True):
            hold(); s = self.mesh.system(1, defect=w, clamp_r=0.); self.mesh._cache.clear(); x = []
            for f in freqs: hold(13.); x.append(fd.solve(s, [2*np.pi*f], self.dt, self.F, g)[0][0])
            X[w] = np.array(x); s._pardiso.release(); del s
        T = np.zeros((len(freqs), 3, 3), complex)
        for i, f in enumerate(freqs):
            ms = self.modes(f); c = self.factors(ms); a, b = (X[w][i].reshape(-1, 6) for w in (False, True)); r = self.aw.split(ms, 1, self.fit1, np.arange(self.nz), a, b-a); k = [r['labels'].index(l) for l in ('S0', 'A0', 'SH0')]; T[i] = r['T'][np.ix_(k, k)]*c[:, None]/c[None, :]
        return T


def step_of(D, d):
    for n in (f'table_D{D:g}_d{d:g}_g1800.json', f'table_D{D:g}_d{d:g}_mid1800.json'):
        if (CHECKS/n).exists(): return json.loads((CHECKS/n).read_text())['dt_s']
    raise SystemExit(f'time step of {D} x {d} not on record')


def one(D, d, P):
    F = ro.grid(); p = H/f'dataset-1700/tables/scattering/D{D:g}_d{d:g}.npz'
    with np.load(p) as z: T = z['T']
    hold(); s = Sharp(D, d, step_of(D, d)); C = np.zeros((807, 3), complex); e = 0.
    for i, f in enumerate(F):
        ms = s.modes(f); C[i] = c = s.factors(ms); q = np.stack([np.stack([ms.prof[ms.index(l)][-1], ms.prof[ms.index(l)][0]])/c[j] for j, l in enumerate(('S0', 'A0', 'SH0'))]); e = max(e, float((np.linalg.norm((q-P[i]).reshape(3, -1), axis=1)/np.linalg.norm(P[i].reshape(3, -1), axis=1)).max()))
    A = s.order1(F[ANCHORS]); S = T[ANCHORS, 1]; b, st = {}, {}
    for n, (i, j) in PAIRS.items():
        u, v = (np.stack([x[:, i, j], x[:, j, i]], 1) for x in (A, S)); b[n] = float((np.linalg.norm(u-v, axis=1)/np.linalg.norm(u+v, axis=1)).max())
        w = np.concatenate([T[:, :, i, j], T[:, :, j, i]], 1); st[n] = float((np.linalg.norm(w[1:]-w[:-1], axis=1)/np.linalg.norm(w[1:]+w[:-1], axis=1)).max())
    r = dict(size=[D, d], training=(D, d) in TRAIN, table_sha256=ro.sha(p), raw_sign_reversed={l: int((C[:, j].real < 0).sum()) for j, l in enumerate(('S0', 'A0', 'SH0'))}, a_modes_largest_difference=e, b_fresh_order_1_difference_right_over_wrong_sign=b, b_largest_difference_over_largest_entry=float(np.abs(A-S).max()/np.abs(S).max()), c_largest_step_right_over_turned_sign=st); f = RAW/f'D{D:g}_d{d:g}_g1800'
    if f.exists():
        m = 0.; old = np.load(f/'conv_top.npz')['c'][:, :3]
        for q in f.glob('n*.npz'): n = int(q.stem[1:]); R = np.nan_to_num(np.load(q)['T1'][:, :3, :3])*C[:, :, None]/C[:, None, :]; m = max(m, float(np.abs(R-T[:, n]).max()))
        r.update(d_raw_times_factors_against_stored=m/float(np.abs(T).max()), factors_same_as_used_then=bool(np.abs(old-C).max() < 1e-6))
    r['right'] = bool(e <= 1e-2 and max(b.values()) < 1e-2 and max(st.values()) < 1 and r.get('d_raw_times_factors_against_stored', 0.) <= 1e-5); return r


def sizes(only=()):
    P = reference(); ok = True
    for D, d in TRAIN+UNSEEN:
        if only and f'{D:g}_{d:g}' not in only: continue
        t = time.time(); r = one(D, d, P); ro.dump(OUT/f'D{D:g}_d{d:g}.json', r); ok &= r['right']; print(('RIGHT  ' if r['right'] else 'LOOK!  ')+json.dumps(r), f'{time.time()-t:.0f} s', flush=True)
    return ok



CLEAR, SAME, SIZE = 1e-3, 1e-5, 1e-2          # Hunter's rule: values that count, "OK", "OK but listed"


def judge(new, old, F, top=None):
    """New against stored, first axis frequency. Only values of at least 0.1 % of the largest stored value at that frequency count."""
    old = old.reshape(len(F), -1); new = new.reshape(len(F), -1); top = np.abs(old).max(1) if top is None else top; k = np.abs(old) >= CLEAR*top[:, None]; q = np.where(k, new/np.where(k, old, 1), 1.); e = np.abs(q-1); o = k & ~(q.real > 0); big = k & ~o & ~(e <= SIZE); mid = k & ~o & ~big & (e > SAME); at = lambda m: [round(float(f), 1) for f in F[m.any(1)]]
    return dict(values=int(k.sum()), frequencies=int(k.any(1).sum()), opposite=int(o.sum()), opposite_hz=at(o), over_1_percent=int(big.sum()), over_1_percent_hz=at(big), listed_1e5_to_1_percent=int(mid.sum()), largest_difference=float(e.max()), at_hz=float(F[e.max(1).argmax()]))


def rule(*only):
    P = reference(); F = ro.grid()
    for D, d in TRAIN+UNSEEN:
        if f'{D:g}_{d:g}' not in only: continue
        t = time.time(); p = H/f'dataset-1700/tables/scattering/D{D:g}_d{d:g}.npz'
        with np.load(p) as z: T = z['T']
        hold(); s = Sharp(D, d, step_of(D, d)); C = np.zeros((807, 3), complex); M = np.zeros_like(P)
        for i, f in enumerate(F): ms = s.modes(f); C[i] = c = s.factors(ms); M[i] = [np.stack([ms.prof[ms.index(l)][-1], ms.prof[ms.index(l)][0]])/c[j] for j, l in enumerate(('S0', 'A0', 'SH0'))]
        top = np.abs(T).reshape(807, -1).max(1); f = RAW/f'D{D:g}_d{d:g}_g1800'
        if f.exists():
            R = np.zeros_like(T); have = np.zeros(T.shape[1], bool)
            for q in f.glob('n*.npz'): n = int(q.stem[1:]); R[:, n] = np.nan_to_num(np.load(q)['T1'][:, :3, :3])*C[:, :, None]/C[:, None, :]; have[n] = True; forget(q)
            a = judge(R, T, F, top); a.update(against='raw orders times factors calculated now, all orders', orders=int(have.sum()), clear_values_without_raw_order=int((np.abs(T[:, ~have]) >= CLEAR*top[:, None, None, None]).sum()))
        else: a = judge(s.order1(F), T[:, 1], F, top); a.update(against='fresh calculation of order 1, split and corrected now')
        b = judge(M, P, F); good = lambda x: not (x['opposite'] or x['over_1_percent']) and x['frequencies'] == 807 and not x.get('clear_values_without_raw_order')
        r = dict(size=[D, d], training=(D, d) in TRAIN, table_sha256=ro.sha(p), raw_sign_reversed={l: int((C[:, j].real < 0).sum()) for j, l in enumerate(('S0', 'A0', 'SH0'))}, recalculated=a, convention=b, ok=bool(good(a) and good(b))); ro.dump(OUT/f'rule_D{D:g}_d{d:g}.json', r); print('OK    ' if r['ok'] else 'LOOK! ', json.dumps(r)[:1500], f'{time.time()-t:.0f} s', flush=True)
    return True


def verdict():
    """A missing or failed result is never written as SIGN_PROBLEM.txt here: it must first be checked a second way."""
    R = [json.loads((OUT/f'rule_D{D:g}_d{d:g}.json').read_text()) for D, d in TRAIN+UNSEEN]; Q = [json.loads((OUT/f'position_{p}_{k}.json').read_text()) for p in range(4) for k in ('steps', 'waves')]; w = max(abs(x-1) for q in Q if 'stored_times_fresh_waves_smallest_and_largest' in q for v in q['stored_times_fresh_waves_smallest_and_largest'].values() for x in v)
    if not (all(r['ok'] and r['table_sha256'] == ro.sha(H/f'dataset-1700/tables/scattering/D{r["size"][0]:g}_d{r["size"][1]:g}.npz') for r in R) and all(q['passed'] for q in Q)): print('NOT OK:', [r['size'] for r in R if not r['ok']], [q for q in Q if not q['passed']]); return False
    g = lambda x: f'{x["largest_difference"]:.1e}'+(' (listed)' if x['listed_1e5_to_1_percent'] else ''); L = ['size mm      used for   raw A0 reversed  values      recalculated: largest diff.   convention: largest diff.   compared with']
    L += [f'{r["size"][0]:g} x {r["size"][1]:g}'.ljust(13)+('training' if r['training'] else 'unseen').ljust(11)+f'{r["raw_sign_reversed"]["A0"]} of 807'.ljust(17)+str(r['recalculated']['values']).ljust(12)+g(r['recalculated']).ljust(30)+g(r['convention']).ljust(28)+r['recalculated']['against'] for r in R]
    (H/'SIGN_OK.txt').write_text(f'SIGN CHECK: ALL OK ({time.strftime("%Y-%m-%d %H:%M")})\n\nAll 21 sizes and the stored position data have the right signs of S0 and A0 at all 807 frequencies. No opposite sign, no difference over 1 %.\nOnly values of at least 0.1 % of the largest one at the same frequency count. "listed" means: same sign, largest difference between 1e-5 and 1 %, which is OK.\n\n'+'\n'.join(L)+f'\n\nStored position data (4 grid positions): no sign turned between neighbouring frequencies, all 807; stored rows times freshly calculated waves = +1 at 21.1, 245.0 and 468.9 kHz, largest difference {w:.1e}.\n"convention" compares the surface displacements of the waves in the mesh of each table, after the correction, with those of the position data.\nOnly tables were read, no plates and no test results. Rule and details: TRAXIS-rounded/docs/dsm-sign-check-results.md\n'); print((H/'SIGN_OK.txt').read_text()); return True


if __name__ == '__main__': os.chdir(ro.ROOT); sys.exit(0 if dict(data=data, sizes=lambda *a: sizes(a), rule=rule, verdict=verdict)[sys.argv[1]](*sys.argv[2:]) else 1)
