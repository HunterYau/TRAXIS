"""Dataset step 2c by direct CD-consistent frequency-domain solves (protocol amendment 1, section 1).

python -m examples.dataset_step2_fdtables pilot-layouts | pilot-orders     # PARDISO pilot (amendment 4), each part <= 15 min
python -m examples.dataset_step2_fdtables c3 [workers]                     # C3': FD == CD time stepping
python -m examples.dataset_step2_fdtables shape D d [--refine] [--orders 0,1] [--clamp-half] [--workers W]
python -m examples.dataset_step2_fdtables checks                           # C1/C2/C4/C5/C7/C8 summary
Bins f_k = k / 900 us, k = 19..422 (21.1-468.9 kHz; W4 > 0; amendment 5); the order rule at the top bin 468.9 kHz. Geometry, sources, fit annuli, the
CD-exact Bloch basis and the split are those of examples.dataset_step2_tables (protocol), with the same dt per shape.
"""
import argparse
import json
import math
import time

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT, T_PLATE, jdump as _jdump
from examples.dataset_step2_tables import C1_EXTRA, C1_TOL, LAB, LAYER, SHAPES, Shape, geometry, tag
from traxis import axisym_fd as fd, axisym_harmonic as ax, axisym_waves as aw

BINS = np.arange(19, 423)/900e-6          # amendment 5: 900 us spacing, k = 19..422 (amendment 4: k/450 us, 10..211; amendment 1: 10..224 + 500 kHz)
F_RULE = float(BINS[-1])                  # amendment 4: the order rule / C1 at the top bin, 468.89 kHz


def jdump(path, obj):
    """Atomic JSON write (same format as dataset_step2_axisym.jdump)."""
    import os
    tmp = path.with_name(path.name+'.tmpw'); _jdump(tmp, obj); os.replace(tmp, path)
F500 = 500e3
CLAMP_SAFETY = 1.0        # amendment 3: dt <= stable(n, clamped); the shape's dt already carries the 0.9 margin
FDIR = OUT/'fdtables'


def table_mesh(D, d, refine, material, T):
    R, dd, re, ze, *_ = geometry(D, d, refine, T)
    return ax.build(re, ze, recess=(R, dd), layer_start=R+.08, layer_m=LAYER, material=material)


class FDShape(Shape):
    def __init__(self, D, d, refine=False, clamp_half=False, material=None, T=T_PLATE, freqs=BINS, extra=(), pool=None, label='', fields_orders=()):
        super().__init__(D, d, refine, 500, clamp_half, material, T)
        self.tag = self.tag+label; self.fdir = FDIR/self.tag; self.fdir.mkdir(parents=True, exist_ok=True); self.pool = pool
        self.freqs = np.r_[np.asarray(freqs, float), np.asarray(extra, float)]; self.nb = len(freqs)
        st = self.fdir/'state.json'
        self.fstate = json.loads(st.read_text()) if st.exists() else dict(tag=self.tag, dt_s=self.dt, dofs_full=self.mesh.info['dofs_full'],
                                                                          freqs_hz=self.freqs.tolist(), orders={})
        self.dt = self.fstate['dt_s']        # a resumed shape keeps the dt its cached orders were solved with
        if not np.allclose(self.fstate['freqs_hz'], self.freqs, rtol=0, atol=1e-6): raise RuntimeError(f'{self.tag}: cached frequency set differs')
        self.spec = ('examples.dataset_step2_fdtables:table_mesh', (D, d, refine, tuple(self.mat), T))
        self.gather = np.array([3*j+c for j in self.nodes for c in range(3)]); self._mf = {}; self.fields_orders = set(fields_orders)

    def save(self):
        jdump(self.fdir/'state.json', self.fstate)

    def modes_f(self, f, dt):
        key = (round(f, 6), dt)
        if key not in self._mf: self._mf[key] = aw.ModeSet(self.cells, self.hp, float(f), dt)
        return self._mf[key]

    def run_order(self, n):
        path = self.fdir/f'n{n}.npz'
        if path.exists(): return np.load(path)
        tick = time.perf_counter(); dt = self.dt; rc = ax.clamp_radius(self.mesh, n, dt, safety=CLAMP_SAFETY) if n >= 2 else 0.
        if self.clamp_half and rc > 0:
            rc = rc/2; dt = .9*min(ax.stable_dt(self.mesh.system(n, defect=df, clamp_r=rc))[0] for df in (False, True))
        om = 2*np.pi*self.freqs; X = {}; meta = {}
        res2 = self.pool.map_jobs([(self.spec, n, which == 'defect', rc, dt, om, self.F, self.gather) for which in ('healthy', 'defect')])
        for which, (x_, m_) in zip(('healthy', 'defect'), res2): X[which], meta[which] = x_, m_
        t_split = time.perf_counter(); res = self.split_fd(n, X, dt); t_split = time.perf_counter()-t_split
        fields = dict(Xh=X['healthy'].astype(np.complex64), Xs=(X['defect']-X['healthy']).astype(np.complex64)) if n in self.fields_orders else {}
        fd.atomic_savez(path, **res, clamp_r=rc, dt=dt, **fields)   # amendment 5: fit-node fields only for the C9 orders
        allm = meta['healthy']+meta['defect']
        self.fstate['orders'][str(n)] = dict(clamp_r_m=rc, dt_s=dt, wall_s=time.perf_counter()-tick, cpu_s=sum(m['wall_s'] for m in allm),
                                             peak_worker_commit=max(m.get('peak_commit', 0) for m in allm), n_freq=len(self.freqs),
                                             max_residual=max(m['residual'] for m in allm), peak_worker_rss=max(m['rss'] for m in allm),
                                             retries=sum(m.get('retries', 0) for m in allm), split_s=t_split, solver=self.pool.solver,
                                             workers=self.pool.workers, threads=self.pool.threads, solve_cpu_s=sum(m.get('cpu_s', 0) for m in allm),
                                             fallbacks=sum(m.get('pardiso_mtype13', 0)+m.get('superlu_fallback', 0) for m in allm))
        self.save(); return np.load(path)

    def split_fd(self, n, X, dt):
        nf = len(self.freqs); out = {k: np.full((nf, 5, 5), np.nan+0j) for k in ('T1', 'T2')}
        diag = {k: np.zeros((nf, 2)) for k in ('res_h', 'res_s', 'cond', 'ret', 'svmin', 'svmax')}; nprop = np.zeros(nf, int)
        for i, f in enumerate(self.freqs):
            ms = self.modes_f(f, dt)
            for a, radii in enumerate((self.fit1, self.fit2)):
                sl = slice(0, self.n1) if a == 0 else slice(self.n1, None)
                Yh = X['healthy'][i].reshape(-1, 3, 6)[sl].reshape(-1, 6); Yd = X['defect'][i].reshape(-1, 3, 6)[sl].reshape(-1, 6)
                r = aw.split(ms, n, radii, np.arange(self.nz), Yh, Yd-Yh); idx = [LAB.index(l) for l in r['labels']]
                (out['T1'] if a == 0 else out['T2'])[i][np.ix_(idx, idx)] = r['T']; sv = np.linalg.svd(r['A'], compute_uv=False)
                for k, v in (('res_h', r['residual_healthy']), ('res_s', r['residual_scattered']), ('cond', r['cond_A']), ('ret', r['incoming_return_rel']),
                             ('svmin', sv[-1]), ('svmax', sv[0])): diag[k][i, a] = v
                nprop[i] = len(idx)
        return dict(**out, **diag, nprop=nprop, freqs=self.freqs)


def run_shape(D, d, *, refine=False, orders=None, clamp_half=False, material=None, T=T_PLATE, pool=None, rule_f=F_RULE, rule='block',
              freqs=BINS, extra=(), label='', fields_orders=()):
    sh = FDShape(D, d, refine, clamp_half, material, T, freqs, extra, pool, label, fields_orders); tick = time.perf_counter()
    print(f'{sh.tag} (FD): {sh.mesh.info["dofs_full"]:,} DOFs, dt {sh.dt*1e9:.3f} ns, {len(sh.freqs)} frequencies', flush=True)
    i5 = int(np.argmin(abs(sh.freqs-rule_f))); mx = {}; small = 0; n = 0; seq = list(orders) if orders is not None else None
    while True:
        if seq is not None:
            if not seq: break
            n = seq.pop(0)
        r = sh.run_order(n); blk = r['T1'][i5, :3, :3] if rule == 'block' else r['T1'][i5, :1, :1]; mx[n] = float(np.nanmax(abs(blk)))
        o = sh.fstate['orders'][str(n)]
        print(f'  n={n}: max|T|({sh.freqs[i5]/1e3:.1f} kHz) {mx[n]:.3e}, clamp {o["clamp_r_m"]*1e3:.2f} mm, {o["wall_s"]:.0f} s wall / {o["cpu_s"]:.0f} s CPU, '
              f'res {np.nanmax(r["res_h"][:sh.nb, 0]):.1e}/{np.nanmax(r["res_s"][:sh.nb, 0]):.1e}, retries {o["retries"]}', flush=True)
        if seq is None:
            small = small+1 if mx[n] < C1_TOL*max(mx.values()) else 0
            if small >= C1_EXTRA: sh.fstate['N'] = n-C1_EXTRA; break
            n += 1
    sh.fstate['max_entry_at_rule_frequency'] = {str(k): v for k, v in mx.items()}; sh.fstate['rule_frequency_hz'] = float(sh.freqs[i5]); sh.fstate['rule'] = rule
    sh.fstate['shape_wall_s'] = sh.fstate.get('shape_wall_s', 0)+time.perf_counter()-tick; sh.save()
    if 'N' in sh.fstate: print(f'{sh.tag}: N = {sh.fstate["N"]}', flush=True)
    return sh


# -------------------------------------------------------------------------------------------------- pilot, C3'
def pilot(part='layouts'):
    """Pilot (amendment 4; each part <= 15 min), PARDISO. Labels '_pilot4*' are never mixed with the real cache.
    part 'layouts': 30 x 1.5, order 8, all 202 bins, per (workers, threads) layout: wall, solve/split split, commit;
    part 'orders' : the order decay at 468.9 kHz (orders 0..40 step 8, 12 bins + top bin), one refined (C2) order,
                    one check (b) A3 order on the real-frequency grid, the incident-rule contributions of A0 (estimate of N_x),
                    and a re-run (resumability: no solves)."""
    from examples.dataset_step2_queue import _shape_nnz
    path = DOCS/'fd_pilot_v4.json'; out = json.loads(path.read_text()) if path.exists() else dict(cores=dict(physical=12, performance=8, efficiency=4, threads=20))
    if part == 'layouts':
        nnz = _shape_nnz(30, 1.5); out['layouts'] = {}
        for W, T in ((10, 1), (6, 2), (4, 3), (3, 4)):
            if fd.workers_for(nnz, W, 'pardiso') < W: print(f'layout {W}x{T}: does not fit the commit headroom, skipped', flush=True); continue
            fd.swap_check('pilot'); pool = fd.Pool(W, 'pardiso', T); t0 = time.perf_counter()
            sh = run_shape(30, 1.5, orders=[8], pool=pool, label=f'_pilot4b_{W}x{T}'); pool.close(); o = sh.fstate['orders']['8']
            r = dict(workers=W, threads=T, order_wall_s=o['wall_s'], split_s=o['split_s'], solve_wall_s=o['wall_s']-o['split_s'], solve_cpu_s=o['solve_cpu_s'],
                     n_solves=2*len(sh.freqs), peak_worker_commit=o['peak_worker_commit'], peak_worker_rss=o['peak_worker_rss'], max_residual=o['max_residual'],
                     fallbacks=o['fallbacks'], total_s=time.perf_counter()-t0)
            out['layouts'][f'{W}x{T}'] = r; print(f'layout {W}x{T}: {r}', flush=True); jdump(path, out)
        best = min(out['layouts'].values(), key=lambda r: r['solve_wall_s']); out['best_layout'] = [best['workers'], best['threads']]
        out['split_s_per_freq'] = float(np.mean([r['split_s'] for r in out['layouts'].values()]))/202
    else:
        fd.LAYOUT = tuple(out['best_layout']); nnz = _shape_nnz(30, 1.5); W, T = fd.layout_for(nnz, 12); pool = fd.Pool(W, 'pardiso', T)
        fsel = BINS[::18]; ords = [0, 8, 16, 24, 32, 40]; t0 = time.perf_counter()
        sh = run_shape(30, 1.5, orders=list(ords), pool=pool, freqs=fsel, extra=(F_RULE,), label='_pilot4_decay')
        i5 = len(sh.freqs)-1; out['max_T_top_bin'] = {n: float(np.nanmax(abs(np.load(sh.fdir/f'n{n}.npz')['T1'][i5, :3, :3]))) for n in ords}
        out['decay_run_s'] = time.perf_counter()-t0
        t1 = time.perf_counter(); run_shape(30, 1.5, orders=list(ords), pool=pool, freqs=fsel, extra=(F_RULE,), label='_pilot4_decay'); out['rerun_s'] = time.perf_counter()-t1
        pool.close()
        nnz_r = _shape_nnz(30, 1.5, True); W, T = fd.layout_for(nnz_r, 12); pool = fd.Pool(W, 'pardiso', T); t0 = time.perf_counter()
        sh = run_shape(30, 1.5, refine=True, orders=[8], pool=pool, label='_pilot4_ref'); pool.close(); o = sh.fstate['orders']['8']
        out['refined_order'] = dict(workers=W, threads=T, nnz=nnz_r, order_wall_s=o['wall_s'], split_s=o['split_s'], peak_worker_commit=o['peak_worker_commit'],
                                    max_residual=o['max_residual'])
        print('refined', out['refined_order'], flush=True); jdump(path, out)
        from examples.dataset_step2b_accuracy import ACC, axi_mesh_variant, VARIANTS
        from examples.dataset_step2b_rf import ModelRF, accepted_period
        Pb = accepted_period(); out['checkb_period_s'] = Pb
        for v, ns_ in (('A3', [3]), ('A0', [0, 10, 20, 30, 40, 50])):
            nnz_v = axi_mesh_variant(*VARIANTS[v]).system(0, defect=False).K.nnz; W, T = fd.layout_for(nnz_v, 12); pool = fd.Pool(W, 'pardiso', T)
            m = ModelRF(v, pool, Pb); m.dir = ACC/f'{v}_rf{round(Pb*1e6)}_pilot'; m.dir.mkdir(exist_ok=True); rr = {}
            for n in ns_:
                t0 = time.perf_counter(); m.order(n, 'healthy'); rr[n] = time.perf_counter()-t0
            pool.close(); out[f'checkb_{v}_order_s'] = dict(workers=W, threads=T, nnz=nnz_v, n_freq=len(m.syn.omegas), per_order_s=rr)
            if v == 'A0':        # incident-rule contribution estimate (total ~ sum of the computed orders)
                from examples.dataset_step2_crosscheck import FREQS, WIN_END
                t = np.arange(m.nt)*m.dt+m.dt; keep = t <= WIN_END; G = {n: m.order(n, 'healthy') for n in ns_}; tot = sum(G.values()); contr = {}
                for n in ns_[1:]:
                    rmax = 0.
                    for fc in FREQS:
                        bt, bs = m.processed(tot, fc)[keep], m.processed(G[n], fc)[keep]
                        a, b = np.linalg.norm(bt, axis=0).reshape(-1, 3), np.linalg.norm(bs, axis=0).reshape(-1, 3); j = (a >= .01*a.max(axis=1, keepdims=True)) & (a > 0)
                        rmax = max(rmax, float((b[j]/a[j]).max()))
                    contr[n] = rmax
                out['checkb_A0_contribution_estimate'] = contr
            print(v, out[f'checkb_{v}_order_s'], out.get('checkb_A0_contribution_estimate'), flush=True); jdump(path, out)
    out['swap_peak'] = fd.Pool.peak_swap; out['commit_headroom'] = fd.available_commit(); jdump(path, out); return out


def c3(workers):
    """C3': exponentially weighted DFT of a 500 us CD run vs the direct solve at omega - i sigma (40 x 2, orders 0,1,5,15)."""
    sh = FDShape(40, 2.); nnz = sh.mesh.system(15, defect=False, clamp_r=ax.clamp_radius(sh.mesh, 15, sh.dt, safety=CLAMP_SAFETY)).K.nnz
    W = fd.workers_for(nnz, workers); print(f"C3': W = {W} (commit-limited, nnz {nnz/1e6:.2f} M)", flush=True); pool = sh.pool = fd.Pool(W); dt = sh.dt; steps = math.ceil(500e-6/dt); sigma = math.log(1e8)/500e-6
    om = 2*np.pi*BINS-1j*sigma; rows = []; t = np.arange(steps+1)*dt
    for n in (0, 1, 5, 15):
        rc = ax.clamp_radius(sh.mesh, n, dt, safety=CLAMP_SAFETY) if n >= 2 else 0.
        for which in ('healthy', 'defect'):
            s = sh.mesh.system(n, defect=(which == 'defect'), clamp_r=rc); f = s.reduce_load(sh.F)
            dofs = np.array([s.red[g] for g in sh.gather]); coef = s.coef[sh.gather]
            imp = np.zeros(steps); imp[0] = 1.; rec, meta = ax.run(s, f, imp, dt, np.maximum(dofs, 0))
            rec = rec*((dofs >= 0)*coef)[None, :, None]                                  # (steps+1, gather, 6), slot k = u^k
            w = np.exp(-sigma*t)
            E = np.exp(-1j*np.outer(om.real, t))*w[None, :]; Xtd = (E@rec.reshape(len(t), -1)).reshape(len(om), *rec.shape[1:]); del E
            Xfd, _ = pool.map_omegas(sh.spec, n, which == 'defect', rc, dt, om, sh.F, sh.gather)
            err = float(abs(Xtd-Xfd).max()/abs(Xfd).max()); rows.append(dict(order=n, which=which, max_rel=err, td_wall_s=meta['wall_s']))
            print(f"  C3' n={n} {which}: {err:.2e}", flush=True)
    pool.close(); out = dict(limit=1e-6, sigma_per_s=sigma, record_s=500e-6, rows=rows, worst=max(r['max_rel'] for r in rows))
    out['passed'] = out['worst'] <= 1e-6; jdump(DOCS/'c3_fd_vs_cd.json', out); print(f"C3' {'PASS' if out['passed'] else 'FAIL'}: worst {out['worst']:.2e}")
    return out


# -------------------------------------------------------------------------------------------------- C9 (amendment 4)
C9_SHAPES = [(20, 1.5), (40, 2.)]; C9_ORDERS = [0, 1, 2, 5]; C9_LIMIT = 1e-4; C9_WIN = 850e-6; C9_P = (900e-6, 1800e-6)   # amendment 5
ODD1800 = np.arange(37, 846, 2)/1800e-6         # the odd bins of the 1800 us grid inside W4 > 0 (even ones = BINS)


def _c9_record(f, S, P, ts=.25e-6):
    """Band-limited (W4) impulse response over period P from samples S (nf, ...) at f = k/P: y(t) = (1/P) sum W S e^{i 2 pi f t}."""
    from scipy.fft import irfft
    from examples.dataset_step2_axisym import band_weight_v4
    n = int(round(P/ts)); k = np.rint(f*P).astype(int)
    if not np.allclose(k/P, f, rtol=0, atol=1e-3): raise ValueError('frequencies are not on the k/P grid')
    full = np.zeros((n//2+1,)+S.shape[1:], complex); full[k] = band_weight_v4(f).reshape((-1,)+(1,)*(S.ndim-1))*S
    return irfft(full, n=n, axis=0)*n/P, np.arange(n)*ts


def c9(pool):
    """C9 (amendment 5): scattered fit-node fields (6 ring sources) assembled over 900 us vs 1800 us; max over [0, 850 us] and
    channels of |y900 - y1800| / max |y1800|, per order and source type; limit 1e-4."""
    from examples.dataset_step2_tables import tag
    rows = []
    for D, d in C9_SHAPES:
        base = FDIR/tag(D, d); st = json.loads((base/'state.json').read_text())
        missing = [n for n in C9_ORDERS if str(n) not in st['orders']]
        if missing: raise RuntimeError(f'{tag(D, d)}: orders {missing} not cached')
        sh = run_shape(D, d, orders=list(C9_ORDERS), pool=pool, freqs=ODD1800, extra=(), label='_c9odd1800', fields_orders=C9_ORDERS)
        for n in C9_ORDERS:
            ze, zo = np.load(base/f'n{n}.npz'), np.load(sh.fdir/f'n{n}.npz')
            if 'Xs' not in ze.files: raise RuntimeError(f'{tag(D, d)} n={n}: cache has no fit-node fields (C9 orders must be run with fields_orders)')
            if float(ze['dt']) != float(zo['dt']) or float(ze['clamp_r']) != float(zo['clamp_r']): raise RuntimeError('dt / clamp differ between the bin sets')
            fe, fo = ze['freqs'], zo['freqs']; Se, So = ze['Xs'].astype(complex), zo['Xs'].astype(complex)
            ya, ta = _c9_record(fe, Se, C9_P[0]); f9 = np.r_[fe, fo]; o = np.argsort(f9)
            yb, tb = _c9_record(f9[o], np.concatenate([Se, So])[o], C9_P[1])
            w = ta <= C9_WIN; a, b = ya[w], yb[:len(ta)][w]
            for s_ in range(a.shape[-1]):
                r = float(abs(a[..., s_]-b[..., s_]).max()/abs(b[..., s_]).max())
                rows.append(dict(shape=f'{D} x {d}', order=n, source=s_, ratio=r))
            print(f"  C9 {D} x {d} n={n}: worst over sources {max(r['ratio'] for r in rows if r['order'] == n and r['shape'] == f'{D} x {d}'):.2e}", flush=True)
    out = dict(limit=C9_LIMIT, window_s=C9_WIN, periods_s=list(C9_P), rows=rows, worst=max(r['ratio'] for r in rows)); out['passed'] = out['worst'] <= C9_LIMIT
    jdump(DOCS/'C9_wrap.json', out); print(f"C9 {'PASS' if out['passed'] else 'FAIL'}: worst {out['worst']:.2e} (limit {C9_LIMIT:.0e})"); return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('D', nargs='?', type=float); p.add_argument('d', nargs='?', type=float)
    p.add_argument('--refine', action='store_true'); p.add_argument('--orders'); p.add_argument('--clamp-half', action='store_true')
    p.add_argument('--workers', type=int, default=10); a = p.parse_args()
    if a.cmd in ('pilot-layouts', 'pilot-orders'): pilot(a.cmd.split('-')[1])
    elif a.cmd == 'c3': c3(a.workers)
    elif a.cmd == 'shape':
        pool = fd.Pool(a.workers)
        run_shape(a.D, a.d, refine=a.refine, orders=None if a.orders is None else [int(v) for v in a.orders.split(',')], clamp_half=a.clamp_half, pool=pool)
        pool.close()
