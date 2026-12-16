"""Dataset step 2c by direct CD-consistent frequency-domain solves (protocol amendment 1, section 1).

python -m examples.dataset_step2_fdtables pilot [workers]                  # throughput + RAM per worker
python -m examples.dataset_step2_fdtables c3 [workers]                     # C3': FD == CD time stepping
python -m examples.dataset_step2_fdtables shape D d [--refine] [--orders 0,1] [--clamp-half] [--workers W]
python -m examples.dataset_step2_fdtables checks                           # C1/C2/C4/C5/C7/C8 summary
Bins f_k = k / 450 us, k = 10..224 (W > 0); C1 additionally at exactly 500 kHz. Geometry, sources, fit annuli, the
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

BINS = np.arange(10, 225)/450e-6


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
    def __init__(self, D, d, refine=False, clamp_half=False, material=None, T=T_PLATE, freqs=BINS, extra=(F500,), pool=None, label=''):
        super().__init__(D, d, refine, 500, clamp_half, material, T)
        self.tag = self.tag+label; self.fdir = FDIR/self.tag; self.fdir.mkdir(parents=True, exist_ok=True); self.pool = pool
        self.freqs = np.r_[np.asarray(freqs, float), np.asarray(extra, float)]; self.nb = len(freqs)
        st = self.fdir/'state.json'
        self.fstate = json.loads(st.read_text()) if st.exists() else dict(tag=self.tag, dt_s=self.dt, dofs_full=self.mesh.info['dofs_full'],
                                                                          freqs_hz=self.freqs.tolist(), orders={})
        self.dt = self.fstate['dt_s']        # a resumed shape keeps the dt its cached orders were solved with
        if not np.allclose(self.fstate['freqs_hz'], self.freqs, rtol=0, atol=1e-6): raise RuntimeError(f'{self.tag}: cached frequency set differs')
        self.spec = ('examples.dataset_step2_fdtables:table_mesh', (D, d, refine, tuple(self.mat), T))
        self.gather = np.array([3*j+c for j in self.nodes for c in range(3)]); self._mf = {}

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
        for which in ('healthy', 'defect'):
            X[which], meta[which] = self.pool.map_omegas(self.spec, n, which == 'defect', rc, dt, om, self.F, self.gather)
        res = self.split_fd(n, X, dt)
        fd.atomic_savez(path, **res, clamp_r=rc, dt=dt)
        allm = meta['healthy']+meta['defect']
        self.fstate['orders'][str(n)] = dict(clamp_r_m=rc, dt_s=dt, wall_s=time.perf_counter()-tick, cpu_s=sum(m['wall_s'] for m in allm),
                                             peak_worker_commit=max(m.get('peak_commit', 0) for m in allm), n_freq=len(self.freqs),
                                             max_residual=max(m['residual'] for m in allm), peak_worker_rss=max(m['rss'] for m in allm),
                                             retries=sum(m.get('retries', 0) for m in allm))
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


def run_shape(D, d, *, refine=False, orders=None, clamp_half=False, material=None, T=T_PLATE, pool=None, rule_f=F500, rule='block',
              freqs=BINS, extra=(F500,), label=''):
    sh = FDShape(D, d, refine, clamp_half, material, T, freqs, extra, pool, label); tick = time.perf_counter()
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
def pilot(workers):
    """Pilot (<= 15 min): 30 x 1.5 at 13 frequencies (12 bins + 500 kHz), orders 0, 8, 16, 24, 32, written under the label
    '_pilot' (never mixed with the real cache); one refined (C2) order; a re-run to confirm resumability (no solves)."""
    from examples.dataset_step2_queue import _shape_nnz
    out = dict(cores=dict(physical=12, performance=8, efficiency=4, threads=20), shapes={})
    fsel = BINS[::18]; orders = [0, 8, 16, 24, 32]
    for D, d, ref, ords in ((30, 1.5, False, orders), (30, 1.5, True, [8])):
        nnz = _shape_nnz(D, d, ref); W = fd.workers_for(nnz, workers); pool = fd.Pool(W); t0 = time.perf_counter()
        sh = run_shape(D, d, refine=ref, orders=list(ords), pool=pool, freqs=fsel, extra=(F500,), label='_pilot'); wall = time.perf_counter()-t0
        o = sh.fstate['orders']; nsol = 2*len(sh.freqs)*len(ords)
        t1 = time.perf_counter(); run_shape(D, d, refine=ref, orders=list(ords), pool=pool, freqs=fsel, extra=(F500,), label='_pilot'); rerun = time.perf_counter()-t1
        pool.close()
        files = sorted(p_.name for p_ in sh.fdir.iterdir()); z = np.load(sh.fdir/f'n{ords[0]}.npz')
        prop = z['T1'][:, :3, :3]; ok = bool(np.isfinite(prop[:-1]).any() and all(k in z.files for k in ('T1', 'T2', 'res_h', 'res_s', 'nprop', 'freqs', 'clamp_r', 'dt')))
        i5 = int(np.argmin(abs(sh.freqs-F500))); m500 = {n: float(np.nanmax(abs(np.load(sh.fdir/f'n{n}.npz')['T1'][i5, :3, :3]))) for n in ords}
        out['shapes'][sh.tag] = dict(dofs_full=sh.mesh.info['dofs_full'], nnz=nnz, workers=W, solves=nsol, wall_s=wall, wall_per_solve_s=wall/nsol,
                                     cpu_per_order_s={k: v['cpu_s'] for k, v in o.items()}, wall_per_order_s={k: v['wall_s'] for k, v in o.items()},
                                     peak_worker_rss=max(v['peak_worker_rss'] for v in o.values()), max_residual=max(v['max_residual'] for v in o.values()),
                                     retries=sum(v['retries'] for v in o.values()), clamp_r={k: v['clamp_r_m'] for k, v in o.items()},
                                     rerun_s=rerun, files=files, outputs_ok=ok, max_T_500kHz=m500)
        print(sh.tag, {k: v for k, v in out['shapes'][sh.tag].items() if k != 'files'}, flush=True)
    out['swap_peak'] = fd.Pool.peak_swap; out['commit_headroom'] = fd.available_commit()
    jdump(DOCS/'fd_pilot.json', out); return out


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


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('D', nargs='?', type=float); p.add_argument('d', nargs='?', type=float)
    p.add_argument('--refine', action='store_true'); p.add_argument('--orders'); p.add_argument('--clamp-half', action='store_true')
    p.add_argument('--workers', type=int, default=10); a = p.parse_args()
    if a.cmd == 'pilot': pilot(a.workers)
    elif a.cmd == 'c3': c3(a.workers)
    elif a.cmd == 'shape':
        pool = fd.Pool(a.workers)
        run_shape(a.D, a.d, refine=a.refine, orders=None if a.orders is None else [int(v) for v in a.orders.split(',')], clamp_half=a.clamp_half, pool=pool)
        pool.close()
