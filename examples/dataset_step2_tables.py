"""Dataset method step 2c: round-recess scattering tables per circumferential order (protocol docs/dataset-step2-protocol.md).

python -m examples.dataset_step2_tables shape D_mm depth_mm [--refine] [--orders 0,1,5] [--record-us 1000] [--clamp-half]
python -m examples.dataset_step2_tables summary
For each order n (healthy and defect runs on the same mesh, dataset CD stepping, 6 ring-source types in one batched
run, third-derivative-of-Gaussian excitation, 500 us record), the record DFTs at 20-500 kHz (1 kHz) are split at the
fit annulus into regular (incident) and outgoing (scattered) cylindrical Bloch waves; T_n(f) = B A^+.
Without --orders, orders run n = 0, 1, ... until three consecutive orders have every S0/A0/SH0 entry at 500 kHz below
1e-4 of the largest entry over all computed orders at 500 kHz (rule C1); N = the last order before those three.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from examples.dataset_step2_axisym import DOCS, GUARD_S, OUT, T_PLATE, band, jdump, ram_guard
from traxis import axisym_harmonic as ax, axisym_waves as aw

LAB = ['S0', 'A0', 'SH0', 'A1', 'SH1']
FREQS = np.arange(20e3, 500e3+1, 1e3)
TAU = .6e-6; REC = 500e-6; H = 1.5e-3; LAYER = .54
SHAPES = [(D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)]
C1_TOL, C1_EXTRA = 1e-4, 3
TDIR = OUT/'tables'


def tag(D, d, refine=False, rec_us=500, clamp_half=False, material='al6061', T=T_PLATE):
    return ('' if T == T_PLATE else f'T{T*1e3:g}_')+f'D{D:g}_d{d:g}'+('_ref' if refine else '')+('' if rec_us == 500 else f'_rec{rec_us:g}')+('_ch' if clamp_half else '')+('' if material == 'al6061' else f'_{material}')


def geometry(D, d, refine=False, T=T_PLATE):
    R = D/2e3; dd = d/1e3; hp = H/2 if refine else H
    fit1 = [R+.015+H*j for j in (0, 1, 3, 4, 6, 7, 9, 10)]; fit2 = [R+.0255+H*j for j in (0, 1, 3, 4, 6, 7, 9, 10)]
    re = np.r_[ax.segment_edges([0., R]+fit1+fit2+[R+.06, R+.08], hp), ax.segment_edges([R+.08, R+.08+LAYER], H)[1:]]
    ze = [0., dd/2, dd, (dd+T)/2, T] if refine else [0., dd, T]
    return R, dd, re, ze, fit1, fit2, R+.06, R+.08, hp


def gaussian3(steps, dt):
    t = np.arange(steps)*dt; s = (t-6*TAU)/TAU; return (-s**3+3*s)*np.exp(-s*s/2)


def sources(mesh, rs, T=T_PLATE, *, weights=None):
    """6 ring-source types on the top/bottom surface nodes (Gaussian ring, width 2 mm): F_r, F_theta, F_z, each
    top + bottom and top - bottom (column 2c + (0: +, 1: -))."""
    P = mesh.points; top = abs(P[:, 1]-T) < 1e-12; surf = top | (abs(P[:, 1]) < 1e-12)
    if weights is None: weights = ax.nodal_weights(mesh)
    g = np.exp(-((P[:, 0]-rs)/.002)**2)*surf*weights; F = np.zeros((3*mesh.nodes, 6))
    for c in range(3): F[c::3, 2*c] = g; F[c::3, 2*c+1] = g*np.where(top, 1., -1.)
    return F


def fit_nodes(mesh, radii):
    out = []
    for r in radii:
        nd = np.flatnonzero(abs(mesh.points[:, 0]-r) < 1e-12); out.append(nd[np.argsort(mesh.points[nd, 1])])
    return out


class Shape:
    def __init__(self, D, d, refine=False, rec_us=500, clamp_half=False, material=None, T=T_PLATE):
        self.D, self.d, self.refine, self.clamp_half, self.T = D, d, refine, clamp_half, T
        self.mat = material or (ax.E_PA, ax.NU, ax.RHO); mname = 'al6061' if material is None else 'diligent'
        self.tag = tag(D, d, refine, rec_us, clamp_half, mname, T)
        self.R, self.dd, re, ze, self.fit1, self.fit2, self.rs, self.ls, self.hp = geometry(D, d, refine, T)
        self.mesh = ax.build(re, ze, recess=(self.R, self.dd), layer_start=self.ls, layer_m=LAYER, material=self.mat)
        self.ze = ze; self.dir = TDIR/self.tag; self.dir.mkdir(parents=True, exist_ok=True); self.rec = rec_us*1e-6
        st = self.dir/'state.json'; self.state = json.loads(st.read_text()) if st.exists() else dict(tag=self.tag, D_mm=D, depth_mm=d, refine=refine,
                                                                                                     record_s=self.rec, mesh=self.mesh.info, orders={})
        if 'dt_s' not in self.state:
            sd = [ax.stable_dt(self.mesh.system(n, defect=df))[0] for n in (0, 1) for df in (False, True)]
            self.state['dt_s'] = .9*min(sd); self.state['stable_dt_n01_hd_s'] = sd
        self.dt = self.state['dt_s']; self.steps = math.ceil(self.rec/self.dt)
        nodes1, nodes2 = fit_nodes(self.mesh, self.fit1), fit_nodes(self.mesh, self.fit2); self.nz = len(nodes1[0])
        self.nodes = np.concatenate(nodes1+nodes2); self.n1 = len(self.fit1)*self.nz
        self.F = sources(self.mesh, self.rs, T); self._ms = {}
        self.cells = {k: aw.cell(5, self.hp, ze, self.mesh.lam, self.mesh.mu, self.mesh.rho, k) for k in ('lamb', 'sh')}

    def save(self):
        jdump(self.dir/'state.json', self.state)

    def modes(self, i, dt):
        key = (i, dt)
        if key not in self._ms: self._ms[key] = aw.ModeSet(self.cells, self.hp, float(FREQS[i]), dt)
        return self._ms[key]

    def run_order(self, n):
        path = self.dir/f'n{n}.npz'
        if path.exists(): return np.load(path)
        tick = time.perf_counter(); rc = ax.clamp_radius(self.mesh, n, self.dt)
        dt = self.dt
        if self.clamp_half and rc > 0:
            rc = rc/2; dt = .9*min(ax.stable_dt(self.mesh.system(n, defect=df, clamp_r=rc))[0] for df in (False, True))
        steps = math.ceil(self.rec/dt); sig = gaussian3(steps, dt); X = {}; kept = {}; metas = {}
        for which in ('healthy', 'defect'):
            s = self.mesh.system(n, defect=(which == 'defect'), clamp_r=rc); f = s.reduce_load(self.F)
            dofs = np.array([s.red[3*j+c] for j in self.nodes for c in range(3)])
            if (dofs < 0).any(): raise RuntimeError('fit DOF fixed')
            ram_guard(s.K.nnz*30+s.dofs*400+len(FREQS)*len(dofs)*6*16*4)
            X[which], kept[which], metas[which] = ax.run_dft(s, f, sig, dt, dofs, FREQS, keep=[2, 3*(self.nz-1)+2, 3*(self.nz//2)])
        res = self.split(n, X, dt)
        decay = {}
        for which in kept:
            y = band(kept[which], dt); nt = len(y); t = np.arange(nt)*dt; tail = (t >= t[-1]-2*GUARD_S) & (t <= t[-1]-GUARD_S)
            pk = np.abs(y).max(axis=0); decay[which] = float((np.abs(y[tail]).max(axis=0)/np.maximum(pk, 1e-300)).max())
            decay[which+'_raw_last'] = float((np.abs(kept[which][-1])/np.maximum(np.abs(kept[which]).max(axis=0), 1e-300)).max())
        np.savez(path, **res, clamp_r=rc, dt=dt, steps=steps, decay_band=max(decay['healthy'], decay['defect']))
        np.savez(self.dir/f'X_n{n}.npz', healthy=X['healthy'].astype(np.complex64), defect=X['defect'].astype(np.complex64), dt=dt)
        self.state['orders'][str(n)] = dict(clamp_r_m=rc, dt_s=dt, steps=steps, decay=decay, wall_s={k: v['wall_s'] for k, v in metas.items()},
                                            s_per_step=metas['healthy']['s_per_step'], dofs=metas['healthy']['dofs'], total_s=time.perf_counter()-tick)
        self.save(); return np.load(path)

    def split(self, n, X, dt):
        nf = len(FREQS); out = {k: np.full((nf, 5, 5), np.nan+0j) for k in ('T1', 'T2')}
        diag = {k: np.zeros((nf, 2)) for k in ('res_h', 'res_s', 'cond', 'ret', 'svmin', 'svmax')}; nprop = np.zeros(nf, int)
        for i in range(nf):
            ms = self.modes(i, dt)
            for a, radii in enumerate((self.fit1, self.fit2)):
                Yh = X['healthy'][i].reshape(-1, 3, 6)[(slice(0, self.n1) if a == 0 else slice(self.n1, None))].reshape(-1, 6)
                Yd = X['defect'][i].reshape(-1, 3, 6)[(slice(0, self.n1) if a == 0 else slice(self.n1, None))].reshape(-1, 6)
                r = aw.split(ms, n, radii, np.arange(self.nz), Yh, Yd-Yh)
                idx = [LAB.index(l) for l in r['labels']]; Tm = out['T1' if a == 0 else 'T2']
                Tm[i][np.ix_(idx, idx)] = r['T']; sv = np.linalg.svd(r['A'], compute_uv=False)
                for k, v in (('res_h', r['residual_healthy']), ('res_s', r['residual_scattered']), ('cond', r['cond_A']), ('ret', r['incoming_return_rel']),
                             ('svmin', sv[-1]), ('svmax', sv[0])): diag[k][i, a] = v
                nprop[i] = len(idx)
        return dict(**out, **diag, nprop=nprop)


def run_shape(D, d, *, refine=False, orders=None, rec_us=500, clamp_half=False, material=None, T=T_PLATE, fmax_rule=500e3, rule='block'):
    """rule 'block': every S0/A0/SH0 entry (C1); 's0s0': the S0 -> S0 entry only (Diligent check)."""
    sh = Shape(D, d, refine, rec_us, clamp_half, material, T); tick = time.perf_counter()
    print(f'{sh.tag}: {sh.mesh.info["dofs_full"]:,} DOFs, dt {sh.dt*1e9:.3f} ns, {sh.steps} steps', flush=True)
    i5 = int(np.argmin(abs(FREQS-fmax_rule))); m500 = {}; small = 0; n = 0
    seq = list(orders) if orders is not None else None
    while True:
        if seq is not None:
            if not seq: break
            n = seq.pop(0)
        r = sh.run_order(n); T3 = r['T1'][i5, :3, :3] if rule == 'block' else r['T1'][i5, :1, :1]; m500[n] = float(np.nanmax(abs(T3)))
        o = sh.state['orders'][str(n)]
        print(f'  n={n}: max|T|({fmax_rule/1e3:.0f} kHz) {m500[n]:.3e}, decay {o["decay"]["healthy"]:.1e}/{o["decay"]["defect"]:.1e}, clamp {o["clamp_r_m"]*1e3:.2f} mm, '
              f'{o["total_s"]:.0f} s, res {np.nanmax(r["res_h"][:, 0]):.1e}/{np.nanmax(r["res_s"][:, 0]):.1e}', flush=True)
        if seq is None:
            small = small+1 if m500[n] < C1_TOL*max(m500.values()) else 0
            if small >= C1_EXTRA: sh.state['N'] = n-C1_EXTRA; break
            n += 1
    sh.state['max_entry_at_rule_frequency'] = m500; sh.state['rule_frequency_hz'] = fmax_rule; sh.state['rule'] = rule
    sh.state['shape_wall_s'] = sh.state.get('shape_wall_s', 0)+time.perf_counter()-tick; sh.save()
    if 'N' in sh.state: print(f'{sh.tag}: N = {sh.state["N"]}', flush=True)
    return sh


def fdcheck(D, d, n, freqs):
    """Diagnostic (not a protocol check): T_n from the time-domain pipeline vs a direct solve of the CD-exact
    frequency-domain system (K - w2 M + i sin(omega dt)/dt C) U = F on the same mesh, same split."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    sh = Shape(D, d); r = np.load(sh.dir/f'n{n}.npz'); dt = float(r['dt']); rc = float(r['clamp_r']); out = []
    for f in freqs:
        i = int(np.argmin(abs(FREQS-f))); om = 2*math.pi*FREQS[i]; z = np.exp(1j*om*dt); w2 = ((2-z-1/z)/dt**2).real; U = {}
        for which in ('healthy', 'defect'):
            s = sh.mesh.system(n, defect=(which == 'defect'), clamp_r=rc)
            A = (s.K-w2*sparse.diags(s.mass)+1j*math.sin(om*dt)/dt*sparse.diags(s.eta*s.mass)).tocsc()
            X = splu(A).solve(s.reduce_load(sh.F).astype(complex)); Uf = s.expand(X)
            U[which] = np.array([[Uf[3*j+c] for c in range(3)] for j in sh.nodes]).reshape(-1, 3, 6)
        Yh, Yd = U['healthy'][:sh.n1].reshape(-1, 6), U['defect'][:sh.n1].reshape(-1, 6)
        q = aw.split(sh.modes(i, dt), n, sh.fit1, np.arange(sh.nz), Yh, Yd-Yh); idx = [LAB.index(l) for l in q['labels']]
        Ttd = r['T1'][i][np.ix_(idx, idx)]; err = float(abs(Ttd-q['T']).max()/abs(q['T']).max())
        out.append(dict(f_hz=float(FREQS[i]), max_rel_diff=err, max_entry=float(abs(q['T']).max()))); print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('D', nargs='?', type=float); p.add_argument('d', nargs='?', type=float)
    p.add_argument('--refine', action='store_true'); p.add_argument('--orders'); p.add_argument('--record-us', type=float, default=500)
    p.add_argument('--clamp-half', action='store_true'); a = p.parse_args()
    if a.cmd == 'shape':
        run_shape(a.D, a.d, refine=a.refine, orders=None if a.orders is None else [int(v) for v in a.orders.split(',')],
                  rec_us=a.record_us, clamp_half=a.clamp_half)
    elif a.cmd == 'fdcheck':
        res = fdcheck(a.D, a.d, int(a.orders.split(',')[0]), [float(v)*1e3 for v in a.orders.split(',')[1:]])
        jdump(DOCS/f'fdcheck_{tag(a.D, a.d)}_n{a.orders.split(",")[0]}.json', res)
