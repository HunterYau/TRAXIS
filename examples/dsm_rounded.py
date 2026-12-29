"""Scattering tables for recesses with a rounded inside corner (0.25 mm, wall/floor only). Plan: docs/dsm-rounded-corner-protocol.md. CPU only.

  python -m examples.dsm_rounded repeat D d n W      one order of a stored SHARP table again, in its own folder, against the stored table
  python -m examples.dsm_rounded modes [D d]         signs and sizes of the modes of the three rounded meshes against the position data's own modes
  python -m examples.dsm_rounded order D d W T [n]   the next missing order (or order n) with W workers x T threads. Exit 0: one order done, 3: all orders done
  python -m examples.dsm_rounded finish D d          checks and the finished table file

Same as the sharp tables: grid (807 bins, 1800 us), time step, clamp radii, sources, fit radii, mode split, order rule C1. Different: mesh and corner.
The files are never in a folder or under a name of a sharp table: <size>_rho0.25_<mesh>_g1800.
"""
import ctypes
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise SystemExit('set CUDA_VISIBLE_DEVICES="" : this work never uses the graphics card')

import numpy as np

RHO_MM = .25; LEVEL = {(20, .75): ('fillet', 2), (30, 1.5): ('local_z750_750_w187.5', 2), (40, 2.): ('fillet', 1)}
DT = {(20, .75): 1.0390515736848249e-08, (30, 1.5): 1.7101902525118415e-08, (40, 2.): 1.4804060908051502e-08}          # of the stored sharp tables (table_*.json)
ROOT = Path(__file__).resolve().parents[1]; WORK = ROOT/'outputs/rounded'; ORDERS = WORK/'orders'; TABLES = WORK/'tables'; RES = ROOT/'docs/research-results/dsm/rounded'
SAME = 1e-5; RESIDUAL = 1e-9; C7 = 1e-2; C4_ABS = 1e-4; MODE_LIMIT = 1e-2; SCALE = 2.**-37


def mesh_name(D, d): k, l = LEVEL[(D, d)]; return f'{"global" if k == "fillet" else k}_L{l}'


def name(D, d): return f'D{D:g}_d{d:g}_rho{RHO_MM:g}_{mesh_name(D, d)}_g1800'


def size(D, d): return (int(float(D)) if float(D).is_integer() else float(D)), float(d)


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(p, o): p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name+'.tmp'); t.write_text(json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))); os.replace(t, p)


def grid():
    from examples import dsm_rw_walls as rw
    F = rw.grid_freqs('g1800'); assert len(F) == 807; return F


def sharp(D, d):
    """Stored sharp table (top convention), read only."""
    from examples import dsm_dataset_plate as dp
    p = dp.table_path(D, d); z = np.load(p); return z['T'], z['nT'], p


# ------------------------------------------------------------------------------------------------------------ sharp, a small part again
def repeat(D, d, n, W):
    from examples import dataset_step2_fdtables as ft, dataset_step2_tables_queue as tq
    from examples.dataset_step2_tables import tag
    from traxis import axisym_fd as fd
    label = '_repeat_g1800'; pool = fd.Pool(W, 'pardiso', 1); t = time.time(); sh = ft.FDShape(D, d, freqs=grid(), pool=pool, label=label)
    dt_rel = sh.dt/DT[(D, d)]-1; sh.run_order(n); pool.close(); c, _ = tq.conv_table(D, d, False, label); _, T1 = tq.load_T(tag(D, d)+label); S, _, p = sharp(D, d)
    A = np.nan_to_num(tq.apply_conv(T1, c)[n][:, :3, :3]); e = np.abs(A-S[:, n]); r = dict(size=[D, d], order=n, time_step_relative_difference=dt_rel, largest_difference_over_largest_entry=float(e.max()/np.abs(S).max()), largest_difference_over_largest_entry_of_this_order=float(e.max()/np.abs(S[:, n]).max()), limit=SAME, table=str(p), seconds=time.time()-t)
    r['passed'] = r['largest_difference_over_largest_entry'] <= SAME; dump(RES/f'repeat_sharp_D{D:g}_d{d:g}_n{n}.json', r); print(json.dumps(r)); return r['passed']


# ------------------------------------------------------------------------------------------------------------ rounded
class Rounded:
    """Same steps as dataset_step2_fdtables.FDShape on a rounded mesh."""

    def __init__(self, D, d):
        from examples import dataset_step2_fillet as fl, dataset_step2_fdtables as ft          # importing fillet installs its solver with iterative refinement
        from examples.dataset_step2_tables import fit_nodes, sources
        from traxis import axisym_waves as aw
        self.ft, self.fl, self.aw = ft, fl, aw; self.D, self.d = D, d; kind, level = LEVEL[(D, d)]; T = fl.T_PLATE; assert fl.RHO_F == RHO_MM/1e3
        self.spec = ('examples.dataset_step2_fillet:study_mesh', (kind, D, d, level, fl.RHO_F, T)); self.mesh = m = fl.study_mesh(kind, D, d, level, fl.RHO_F, T)
        _, _, _, _, self.fit1, self.fit2, rs, _ = fl.fillet_edges(D, d, fl.RHO_F, level, T); n1, n2 = fit_nodes(m, self.fit1), fit_nodes(m, self.fit2); self.nz = len(n1[0]); self.n1 = len(self.fit1)*self.nz; nodes = np.concatenate(n1+n2)
        self.F = sources(m, rs, T); self.hp = fl.H; self.cells = {k: aw.cell(5, self.hp, m.z_edges, m.lam, m.mu, m.rho, k) for k in ('lamb', 'sh')}
        self.scaled = {k: (v[0]*SCALE, v[1]*SCALE, *v[2:]) for k, v in self.cells.items()}; self.gather = np.array([3*j+c for j in nodes for c in range(3)]); self.freqs = grid(); self.nb = len(self.freqs); self.dt = DT[(D, d)]; self._mf = {}
        self.dir = ORDERS/name(D, d); self.dir.mkdir(parents=True, exist_ok=True); st = self.dir/'state.json'
        new = dict(name=name(D, d), dt_s=self.dt, rho_mm=RHO_MM, mesh=[kind, level], dofs_full=m.info['dofs_full'], freqs_hz=self.freqs.tolist(), orders={}); self.state = json.loads(st.read_text()) if st.exists() else new
        if any(self.state[k] != new[k] for k in ('name', 'dt_s', 'rho_mm', 'mesh', 'dofs_full', 'freqs_hz')): raise RuntimeError(f'{self.dir}: made with other settings')

    def modes_f(self, f, dt):
        k = round(f, 6)
        if k not in self._mf:
            m = self._mf[k] = self.aw.ModeSet(self.scaled, self.hp, float(f), dt)          # stiffness and mass both times SCALE: the same waves, without 1 next to 1e11 in the eigenvalue problem
            for j in np.flatnonzero(m.prop): m.prof[j] = m.prof[j]*SCALE**.5                  # unit power of the unscaled cell again
        return self._mf[k]

    def clamp(self, n):
        """Clamp radius of the SHARP table (its mesh, its time step): the same physical radius here."""
        from traxis import axisym_harmonic as ax
        return ax.clamp_radius(self.fl.sharp_mesh(self.D, self.d, 1), n, self.dt, safety=self.ft.CLAMP_SAFETY) if n >= 2 else 0.

    def run_order(self, n, W, T):
        from traxis import axisym_fd as fd
        tick = time.time(); rc = self.clamp(n); fd._MESH[self.spec] = self.mesh; fd._SYS.clear()
        for w in (False, True): fd._SYS[(self.spec, n, w, rc)] = self.mesh.system(n, defect=w, clamp_r=rc); self.mesh._cache.clear(); gc.collect()          # both matrices built once, shared by the worker processes; the rest is given back
        ctypes.CDLL('libc.so.6').malloc_trim(0)
        pool = fd.Pool(W, 'pardiso', T); om = 2*np.pi*self.freqs; X = {}; M = []
        for which, (x, m) in zip(('healthy', 'defect'), pool.map_jobs([(self.spec, n, w == 'defect', rc, self.dt, om, self.F, self.gather) for w in ('healthy', 'defect')])): X[which] = x; M += m
        pool.close(); fd._SYS.clear(); t = time.time(); r = self.ft.FDShape.split_fd(self, n, X, self.dt); s = time.time(); fd.atomic_savez(self.dir/f'n{n}.npz', **r, clamp_r=rc, dt=self.dt)
        self.state['orders'][str(n)] = dict(clamp_r_m=rc, wall_s=s-tick, split_s=s-t, cpu_s=sum(m['cpu_s'] for m in M), max_residual=max(m['residual'] for m in M), fallbacks=sum(m['pardiso_mtype13']+m['superlu_fallback'] for m in M), worker_rss_gb=max(m['rss'] for m in M)/2**30, workers=W, threads=T, finished=time.strftime('%Y-%m-%d %H:%M:%S')); dump(self.dir/'state.json', self.state)
        o = self.state['orders'][str(n)]; print(f'{time.strftime("%H:%M:%S")} {name(self.D, self.d)} n={n}: {o["wall_s"]:.0f} s wall, {o["cpu_s"]:.0f} CPU-s, {W} x {T}, residual {o["max_residual"]:.1e}, worker {o["worker_rss_gb"]:.2f} GB, clamp {rc*1e3:.2f} mm, fit misfit {np.nanmax(r["res_h"][:, 0]):.1e}', flush=True)

    def next(self):
        """Order rule C1 of the sharp tables: stop after 3 further orders whose largest entry at 468.9 kHz is below 1e-4 of the largest so far."""
        i = int(np.argmin(abs(self.freqs-self.ft.F_RULE))); mx = {}; small = n = 0
        while True:
            p = self.dir/f'n{n}.npz'
            if not p.exists(): return n
            mx[n] = float(np.nanmax(abs(np.load(p)['T1'][i, :3, :3]))); small = small+1 if mx[n] < self.ft.C1_TOL*max(mx.values()) else 0
            if small >= self.ft.C1_EXTRA: self.state.update(N=n-self.ft.C1_EXTRA, last=n, max_entry_at_rule_frequency=mx); dump(self.dir/'state.json', self.state); return None
            n += 1


def order(D, d, W, T, n=None):
    s = Rounded(D, d); n = s.next() if n is None else n
    if n is None: print(name(D, d), 'all orders done, N =', s.state['N'], flush=True); return 3
    if not (s.dir/f'n{n}.npz').exists(): s.run_order(n, W, T)
    return 0


def top_factors(s):
    """Unit factors (nf, 5) to the convention of the position data: in-plane displacement at the top surface real positive; and |u_top|/max|u|."""
    c = np.full((s.nb, 5), np.nan+0j); q = np.full((s.nb, 5), np.nan)
    for i, f in enumerate(s.freqs):
        ms = s.modes_f(f, s.dt)
        for j, lab in enumerate(ms.labels):
            if lab in s.ft.LAB: k = 0 if ms.kind[j] == 'lamb' else 1; u = ms.prof[j][-1, k]; a = s.ft.LAB.index(lab); c[i, a] = u/abs(u); q[i, a] = abs(u)/np.abs(ms.prof[j][:, k]).max()
    return c, q


def modes(*only):
    """Compared for S0, A0, SH0 at all 807 frequencies: displacement at the top and bottom surface of every mode after the sign rule, against dsm_fits_fast.waves, the modes with which the stored position data were made."""
    from examples import dsm_fits_fast as ff
    F = grid(); P = np.zeros((len(F), 3, 2, 3), complex); out = {}; ok = True; L3 = ('S0', 'A0', 'SH0')
    for i, f in enumerate(F): w = ff.waves(float(f)); P[i] = np.stack([np.stack([w.prof[j][-1], w.prof[j][0]]) for j in range(3)])
    inplane = np.stack([P[:, 0, 0, 0], P[:, 1, 0, 0], P[:, 2, 0, 1]], 1); rule = bool((inplane.real > 0).all() and (abs(inplane.imag) < 1e-9*abs(inplane)).all())
    for D, d in (only or LEVEL):
        s = Rounded(D, d); c, q = top_factors(s); Q = np.zeros_like(P)
        for i, f in enumerate(F):
            ms = s.modes_f(f, s.dt)
            for j, l in enumerate(L3): v = ms.prof[ms.index(l)]/c[i, j]; Q[i, j] = np.stack([v[-1], v[0]])
        e = np.linalg.norm((Q-P).reshape(len(F), 3, -1), axis=-1)/np.linalg.norm(P.reshape(len(F), 3, -1), axis=-1); flips = {l: int((c[:, j].real < 0).sum()) for j, l in enumerate(L3)}
        r = dict(largest_difference={l: float(e[:, j].max()) for j, l in enumerate(L3)}, at_khz={l: float(F[e[:, j].argmax()]/1e3) for j, l in enumerate(L3)}, frequencies_with_a_flipped_raw_sign=flips, factors_are_plus_or_minus_one=float(np.nanmax(abs(abs(c[:, :3].real)-1))), smallest_top_displacement=float(np.nanmin(q[:, :3])), limit=MODE_LIMIT)
        r['passed'] = bool(rule and e.max() <= MODE_LIMIT and r['smallest_top_displacement'] > .1); ok &= r['passed']; out[name(D, d)] = r; print(name(D, d), json.dumps(r), flush=True)
    dump(RES/f'modes{"".join(f"_D{D:g}_d{d:g}" for D, d in only)}.json', dict(position_data_rule_top_surface_positive=rule, meshes=out, passed=ok)); print('modes', 'PASSED' if ok else 'FAILED'); return ok


def finish(D, d):
    """Existing checks (C1, residual, finite entries, C4, C7, C8), then the file in the form of the plate tables, with its origin inside."""
    from examples import dataset_step2_fdtables as ft, dataset_step2_tables_queue as tq, dsm_assemble as da, dsm_holdout4_cmp as hc
    s = Rounded(D, d)
    if (p := TABLES/f'{name(D, d)}.npz').exists() and 'noise_fix' in json.loads(str(np.load(p)['meta'])): raise SystemExit('this table has the accepted noise fix; it is not written again')
    if s.next() is not None: raise SystemExit('orders missing')
    st = s.state; N = range(st['last']+1); Z = {n: dict(np.load(s.dir/f'n{n}.npz')) for n in N}; T1, T2 = ({n: Z[n][k] for n in N} for k in ('T1', 'T2')); bad = []; c7 = c8 = 0.; fm = tq.freq_max(T1, N)
    for n in N:
        for i, f in enumerate(s.freqs):
            p = int(Z[n]['nprop'][i]); A = T1[n][i][:p, :p]
            if not (np.isfinite(A).all() and np.isfinite(T2[n][i][:p, :p]).all()): bad.append(f'n={n} {f:.0f} Hz not finite'); continue
            S = np.eye(p)+2*A; c7 = max(c7, float(np.linalg.norm(S.conj().T@S-np.eye(p), 2))); c8 = max(c8, float(abs(A-A.T).max()/fm[i]))
    c4 = tq.judged_measure(T2, T1, N, tq.C4_LIMIT, s.freqs, top=50); x = EXCEPTION[size(D, d)] if only_the_exception(*size(D, d), c4) else None; res = max(o['max_residual'] for o in st['orders'].values()); log = WORK/'run.log'
    flags = sorted({l.strip() for l in log.read_text(errors='replace').splitlines() if l.startswith('FLAG')}) if log.exists() else []
    if len(st['orders']) != len(N): bad.append('orders and state differ')
    bad += [f'{k} {v:.1e} above {l:g}' for k, v, l in (('residual', res, RESIDUAL), *(() if x else (('C4', c4['worst'], tq.C4_LIMIT),)), ('C7', c7, C7), ('C4 absolute', c4['worst_abs_rel_freq_max'], C4_ABS)) if not v <= l]
    c, q = top_factors(s); np.savez(s.dir/'conv_top.npz', c=c, q=q); U = tq.apply_conv(T1, c); T = np.zeros((s.nb, da.NMAX+1, 3, 3), complex)
    for n in N: T[:, n] = np.nan_to_num(U[n][:, :3, :3])
    nT = np.array([hc.n_table(x) for x in T]); S, nS, ps = sharp(D, d); g = np.abs(S).reshape(len(S), -1).max(1); change = np.abs(T-S).reshape(len(S), -1).max(1)/g; X = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], bool); w = np.abs(S[:, :, X]).reshape(len(S), -1).max(1); as_is, turned = (np.abs(T[:, :, X]-v*S[:, :, X]).reshape(len(S), -1).max(1)/w for v in (1, -1))          # the entries between A0 and the others
    at = {f'{k} kHz': float(change[np.argmin(abs(s.freqs-k*1e3))]) for k in (50, 100, 150, 200, 250, 300, 350, 400, 450)}
    if not (as_is < .5*turned).all(): bad.append('sign of A0: at some frequency the table is not clearly nearer to the sharp one than to the sharp one with A0 turned round')
    if float(np.abs(T-S).max()) == 0.: bad.append('identical to the sharp table')
    r = dict(table=name(D, d), N=st['N'], orders=len(N), N_sharp_plate_form=int(nS.max()), max_residual=res, fallbacks=sum(o['fallbacks'] for o in st['orders'].values()), C4=c4['worst'], C4_median=c4['median'], C4_absolute=c4['worst_abs_rel_freq_max'], C7=c7, C8=c8, flags_all_sizes_in_log=len(flags), largest_change_against_sharp_over_largest_entry=at, A0_entries_largest_change=float(as_is.max()), A0_entries_smallest_change_if_turned_round=float(turned.min()), largest_change=float(change.max()), wall_h=sum(o['wall_s'] for o in st['orders'].values())/3600, problems=bad, passed=not bad)
    if x: r.update(C4_values_over_limit=c4['worst_entries'], accepted_exception=x, passed='with the accepted exception' if not bad else False)
    if not bad:
        TABLES.mkdir(parents=True, exist_ok=True); p = TABLES/f'{name(D, d)}.npz'; meta = dict(kind='rounded', corner_radius_mm=RHO_MM, corner='wall/floor only; rim at the surface sharp', diameter_mm=D, depth_mm=d, mesh=LEVEL[(D, d)], grid='g1800, 807 frequencies', dt_s=s.dt, convention='top surface, as the position data', sharp_table_sha256=sha(ps), checks={k: r[k] for k in ('max_residual', 'C4', 'C7', 'C8', 'N')}, **(dict(accepted_exception=x) if x else {}))
        t = p.with_name(p.stem+'.tmp.npz'); np.savez(t, T=T, nT=nT, meta=json.dumps(meta)); os.replace(t, p); r['sha256'] = sha(p); r['file'] = str(p); dump(TABLES/f'{name(D, d)}.json', r)
    dump(RES/f'table_{name(D, d)}.json', r); print(json.dumps(r, indent=1)); return not bad


EXCEPTION = {(40, 2.): dict(check='C4 (table from two fit rings, at most 1e-3 per judged value)', values=6, order=4, entry='A0 to S0', kHz=[23.33, 23.89, 24.44, 25.0, 25.56, 26.11], largest=1.62e-3, limit=1e-3,
    text='6 values at order 4, A0 to S0, 23-26 kHz, differ by up to 0.16 % instead of 0.1 %. Accepted by Hunter on 2026-12-29 AFTER seeing the result. The limit stays the same for everything else.')}


def only_the_exception(D, d, c4):
    """True if the values over the C4 limit are exactly the ones accepted by Hunter, not larger than seen then, and nothing else."""
    x = EXCEPTION.get((D, d)); h = c4['worst_entries']
    return bool(x) and c4['nonfinite_judged'] == 0 and c4['over_limit'] == len(h) == x['values'] and all(q['order'] == x['order'] and (q['i'], q['j']) == (0, 1) and q['err'] <= x['largest'] for q in h) and sorted(round(q['f_hz']/1e3, 2) for q in h) == x['kHz']


NOISE = {(40, 2.): dict(floor=1e-9, original_sha256='c1b997b5aba8770e660dc4abe2fa3a1b320fecbce5799cfb9606afff62abd7b4', what='values below one billionth (1e-9) of the largest value at the same frequency set to zero, in this table only',
    why='rounding noise in values that should be almost zero (S0 at high orders, mainly order 15); the plate calculation amplifies it at 100 kHz, and P05 was refused for 0.69 % of the signal before the first possible arrival (limit 0.5 %)',
    effect='signal before the first arrival: P05 0.69 % -> 0.19 %, P04 0.29 % -> 0.16 %; change of the final signals at 100 kHz: P05 typically 0.7 %, at most 2.0 %, P04 typically 0.2 %, at most 0.6 %; from 150 kHz up at most 0.07 %',
    accepted='Accepted by Hunter on 2026-12-29 AFTER seeing the result. All checks and limits are unchanged.', original_kept_in='/mnt/nvme/hunter/real_plate_rounded_corners_before_noise_fix')}


def denoise(D, d):
    """The noise fix accepted by Hunter: reads the kept original, never the table in use, and writes the table in use."""
    x = NOISE[(D, d)]; f = f'{name(D, d)}.npz'; q = Path(x['original_kept_in'])/'tables'/f; p = TABLES/f
    if sha(q) != x['original_sha256']: raise SystemExit('the kept original is not the table that was judged')
    from examples import dsm_holdout4_cmp as hc
    z = np.load(q); T = z['T'].copy(); m = json.loads(str(z['meta'])); r = json.loads(q.with_suffix('.json').read_text()); g = np.abs(T).reshape(len(T), -1).max(1); c = (np.abs(T) < x['floor']*g[:, None, None, None]) & (T != 0); T[c] = 0; nT = np.array([hc.n_table(v) for v in T]); S = sharp(D, d)[0]
    X = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], bool); a, b = (np.abs(T[:, :, X]-v*S[:, :, X]).reshape(len(S), -1).max(1) for v in (1, -1)); k = dict(same_orders_used=bool((nT == z['nT']).all()), sign_of_A0=bool((a < .5*b).all()), all_other_values_identical=bool((T[~c] == z['T'][~c]).all()), largest_value_removed_over_largest=float((np.abs(z['T'])*c/g[:, None, None, None]).max()))
    if not (k['same_orders_used'] and k['sign_of_A0'] and k['all_other_values_identical'] and k['largest_value_removed_over_largest'] < x['floor']): raise SystemExit(f'noise fix refused: {k}')
    n = dict(x, values_set_to_zero=int(c.sum()), values_not_zero_before=int((z['T'] != 0).sum()), checks=k); m['noise_fix'] = n; t = p.with_name(p.stem+'.tmp.npz'); np.savez(t, T=T, nT=nT, meta=json.dumps(m)); os.replace(t, p); r.update(noise_fix=n, sha256=sha(p)); dump(p.with_suffix('.json'), r); dump(RES/f'table_{name(D, d)}.json', r); print(json.dumps(n, indent=1)); return True


def load(D, d):
    """The finished rounded table of this size: (T, nT, info). Refuses everything that is not marked as rounded with this radius, mesh and size."""
    D, d = size(D, d); p = TABLES/f'{name(D, d)}.npz'; i = json.loads((TABLES/f'{name(D, d)}.json').read_text()); h = sha(p); z = np.load(p); m = json.loads(str(z['meta']))
    if h != i['sha256'] or not i['passed'] or m['kind'] != 'rounded' or m['corner_radius_mm'] != RHO_MM or (m['diameter_mm'], m['depth_mm']) != (D, d) or tuple(m['mesh']) != LEVEL[(D, d)]: raise ValueError(f'{p}: not the checked rounded table')
    return z['T'], z['nT'], dict(diameter=D, depth=d, corner_radius_mm=RHO_MM, mesh=mesh_name(D, d), file=p.name, sha256=h, **{k: m[k] for k in ('accepted_exception', 'noise_fix') if k in m})


if __name__ == '__main__':
    c, *a = sys.argv[1:]; os.chdir(ROOT)
    if c == 'denoise': sys.exit(0 if denoise(*size(*a[:2])) else 1)
    if c == 'repeat': D, d = size(*a[:2]); sys.exit(0 if repeat(D, d, int(a[2]), int(a[3])) else 1)
    if c == 'modes': sys.exit(0 if modes(*([size(*a)] if a else [])) else 1)
    if c == 'order': D, d = size(*a[:2]); sys.exit(order(D, d, int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else None))
    if c == 'finish': D, d = size(*a[:2]); sys.exit(0 if finish(D, d) else 1)
    raise SystemExit(__doc__)
