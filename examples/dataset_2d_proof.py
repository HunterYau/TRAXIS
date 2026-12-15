"""Dataset method, step 1: the 2D proof (protocol: docs/dataset-2d-proof-protocol.md, fixed in 2b7f185).

python -m examples.dataset_2d_proof fdcheck        frequency-domain exactness check (direct sparse solves, no time stepping)
python -m examples.dataset_2d_proof run-all        all time-domain runs (2D plane-strain SEM, central difference)
python -m examples.dataset_2d_proof analyze        tables, assembly, comparisons, results.json
python -m examples.dataset_2d_proof plots
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from traxis.scattering_tables_2d import Waves, assemble, cell_matrices, to_ref, wall_operator, wall_round_trips

OUT = Path('outputs/dataset-2d-proof'); DOCS = Path('docs/research-results/dataset-2d-proof')
ORDER, H, T = 5, .0015, .003175; ZE = [0., .0015, T]; LAYER = .36
L_MAIN, REC_MAIN, REC_LONG = .45, 500e-6, 1500e-6; SIGMA = 5/REC_MAIN; F_MAX = 800e3
REC_HALF, DEPTH, DC = .015, .0015, .045                     # recess half-width, depth; section distance from x_d
DT = 1.7102102715278844e-08                                  # 0.9 x min stable dt (healthy, recess strips), fixed in setup
ORDERS = {'between': dict(xs=.090, xd=.225, xr=.360), 'beside': dict(xs=.090, xr=.180, xd=.330)}
L_TAB, XD_TAB, L_WALL = .30, .15, .30
SRC = {'S': ((0, 1.), (0, 1.)), 'A': ((1, 1.), (1, 1.)), 'X': ((0, 1.), (0, -1.))}   # (top (comp, value), bottom (comp, value))
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3)
ENV_LIMIT, PHASE_LIMIT = .005, .005


def n_of(x): return int(round(x/H))


# ------------------------------------------------------------------------------------------------------------ models
def strip(kind, *, xd=None, length=L_MAIN):
    """kind: 'A' absorbing both ends, 'B' free both ends, 'wallL' free left / absorbing right, 'wallR' absorbing left / free right."""
    from traxis.strip_ends import build_strip_ends
    ll, rl = dict(A=(LAYER, LAYER), B=(0., 0.), wallL=(0., LAYER), wallR=(LAYER, 0.))[kind]
    notch = None if xd is None else (xd-REC_HALF, xd+REC_HALF, DEPTH)
    s = build_strip_ends(ORDER, H, ZE, breakpoints_x=[], plate_length=length, notch=notch, left_layer_m=ll, right_layer_m=rl)
    dx = np.diff(s.x_edges)
    if abs(dx-H).max() > 1e-12: raise ValueError('mesh not uniform')
    return s


def section(s, x):
    i = np.flatnonzero(abs(s.points[:, 0]-x) < 1e-9); i = i[np.argsort(s.points[i, 1])]
    if len(i) != 11: raise ValueError(f'section at {x}: {len(i)} nodes')
    return np.ravel(np.c_[2*i, 2*i+1])


def surface(s, x, z):
    return s.node(x, z)


def run_specs():
    """name -> dict(kind, xd (recess or None), length, loads [(x, z, comp, value)], sections [x], receivers, record_s)."""
    out = {}
    for case in 'AB':
        for o, p in ORDERS.items():
            secs = [p['xd']-DC, p['xd']-DC+H, p['xd']+DC, p['xd']+DC+H]
            base = dict(kind=case, length=L_MAIN, sections=secs, receiver=p['xr'], record_s=REC_MAIN)
            out[f'{case}-{o}-src-H'] = dict(base, xd=None, loads=[(p['xs'], T, 1, 1.)])
            out[f'{case}-{o}-src-D'] = dict(base, xd=p['xd'], loads=[(p['xs'], T, 1, 1.)])
            out[f'{case}-{o}-rcv-z'] = dict(base, xd=None, loads=[(p['xr'], T, 1, 1.)])
            out[f'{case}-{o}-rcv-x'] = dict(base, xd=None, loads=[(p['xr'], T, 0, 1.)])
            # maps recorded 3x longer than the 500 us evaluation window (amendment, see the protocol): a record that ends
            # while the field is still large (S0 step / rigid translation) leaves an artifact ~ u(T) exp(-sigma (T - t))
            for nm, ld in (('src-HL', (p['xs'], T, 1, 1.)), ('rcv-zL', (p['xr'], T, 1, 1.)), ('rcv-xL', (p['xr'], T, 0, 1.))):
                out[f'{case}-{o}-{nm}'] = dict(base, xd=None, loads=[ld], record_s=REC_LONG)
            # diagnostic only (not used by the verdict): the defect run recorded long, so the direct reference has no
            # truncation step and its error can be attributed to frequency bands
            out[f'{case}-{o}-src-DL'] = dict(base, xd=p['xd'], loads=[(p['xs'], T, 1, 1.)], record_s=REC_LONG)
    secs = [XD_TAB-DC, XD_TAB-DC+H, XD_TAB+DC, XD_TAB+DC+H]
    for side, xsrc in (('L', XD_TAB-DC-.06), ('R', XD_TAB+DC+.06)):
        for ty, ((ct, vt), (cb, vb)) in SRC.items():
            for st in 'HD':
                out[f'TAB-{side}{ty}-{st}'] = dict(kind='A', length=L_TAB, xd=None if st == 'H' else XD_TAB, sections=secs, receiver=None,
                                                   loads=[(xsrc, T, ct, vt), (xsrc, 0., cb, vb)], record_s=REC_LONG)
    for kind, xsrc, xw in (('wallL', .135, .06), ('wallR', .165, .24)):
        for ty, ((ct, vt), (cb, vb)) in SRC.items():
            out[f'{kind}-{ty}'] = dict(kind=kind, length=L_WALL, xd=None, sections=[xw, xw+H], receiver=None,
                                       loads=[(xsrc, T, ct, vt), (xsrc, 0., cb, vb)], record_s=REC_LONG)
    return out


def load_vector(s, loads):
    f = np.zeros(s.dofs)
    for x, z, c, v in loads: f[2*s.node(x, z)+c] += v
    return f


def record_dofs(s, spec):
    d = [section(s, x) for x in spec['sections']]
    if spec['receiver'] is not None: k = s.node(spec['receiver'], T); d.append(np.array([2*k, 2*k+1]))
    return np.concatenate(d)


# ------------------------------------------------------------------------------------------------------------ runs
def run_all():
    import psutil
    from traxis.plane_strain_sem import memory_estimate_bytes, run, stable_dt
    OUT.mkdir(parents=True, exist_ok=True); specs = run_specs(); cache = {}
    # dt check (fixed value must still be <= 0.9 x the stable dt of the strips used)
    sh, sd = strip('B', length=.06), strip('B', xd=.03, length=.06)
    dt_chk = .9*min(stable_dt(sh)[0], stable_dt(sd)[0])
    if DT > dt_chk*(1+1e-9): raise RuntimeError(f'dt {DT} above 0.9 x stable {dt_chk}')
    log = []
    for name, sp in specs.items():
        if (OUT/f'{name}.npz').exists(): print('SKIP', name); continue
        key = (sp['kind'], sp['xd'], sp['length'])
        if key not in cache: cache = {key: strip(sp['kind'], xd=sp['xd'], length=sp['length'])}
        s = cache[key]; steps = math.ceil(sp['record_s']/DT); dofs = record_dofs(s, sp)
        need = memory_estimate_bytes(s, steps, len(dofs))*3+.3e9; free = psutil.virtual_memory().available
        if need > free-1.5e9: raise RuntimeError(f'RAM guard: {name} needs {need/1e9:.2f} GB')
        sig = np.zeros(steps); sig[0] = 1.
        rec, meta = run(s, load_vector(s, sp['loads']), sig, DT, dofs, damping=True, method='cd', use_gpu=True)
        np.savez(OUT/f'{name}.npz', rec=rec.astype(np.float64), dofs=dofs)
        meta.update(name=name, spec={k: v for k, v in sp.items()}, record_dofs=len(dofs), ram_need_est_bytes=need, strip=s.info)
        (OUT/f'{name}.json').write_text(json.dumps(meta, indent=1, default=str)); log.append((name, meta['wall_s'], s.dofs, steps))
        print(f'DONE {name}: {s.dofs:,} DOFs, {steps} steps, {meta["wall_s"]:.1f} s', flush=True)
    return log


# ------------------------------------------------------------------------------------------------------------ frequency domain
def npad():
    n = 8*(math.ceil(REC_MAIN/DT)+1)
    from scipy.fft import next_fast_len
    return next_fast_len(n)


def bins():
    N = npad(); f = np.arange(N//2+1)/(N*DT); return f, np.flatnonzero(f <= F_MAX)


def spectra(name):
    """Windowed, zero-padded DFT of every recorded channel, bins up to F_MAX: (n_bins, channels)."""
    from scipy.fft import rfft
    d = np.load(OUT/f'{name}.npz'); r = d['rec']; t = np.arange(len(r))*DT
    _, k = bins(); return rfft(r*np.exp(-SIGMA*t)[:, None], n=npad(), axis=0)[k]


class SpecRun:
    def __init__(self, name):
        sp = run_specs()[name]; self.spec = sp; self.X = spectra(name); self.ns = len(sp['sections'])

    def sec(self, j):
        return self.X[:, 22*j:22*(j+1)]

    def rcv(self):
        return self.X[:, 22*self.ns:22*self.ns+2]


def split_at(wv, X0, X1, n_from_ref):
    """Table-wave amplitudes (right-going R, left-going L) referenced at x_d, and the largest dropped-wave amplitude."""
    a = wv.split(X0, X1); keep = np.r_[wv.R, wv.L]; drop = np.setdiff1d(np.arange(len(wv.lam)), keep)
    ar = to_ref(a[keep], wv.lam[keep], n_from_ref); n = len(wv.R)
    return ar[:n], ar[n:], (abs(a[drop]).max(axis=0) if len(drop) else 0*abs(a[0]))


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze():
    from scipy.fft import irfft
    from traxis.mesh_pass_metrics import compare
    from traxis.record_time import burst_response
    f, kb = bins(); cell = cell_matrices(ORDER, H, ZE); names = run_specs()
    t0 = time.perf_counter()
    S = {k: SpecRun(k) for k in names if k.startswith(('TAB', 'wall')) or k.endswith(('-HL', '-zL', '-xL'))}
    # ------------------------------------------------ per-bin Bloch waves, table, wall reflections
    tab_runs = [f'TAB-{s}{ty}' for s in 'LR' for ty in SRC]
    n_ta, n_tb = n_of(XD_TAB-DC)-n_of(XD_TAB), n_of(XD_TAB+DC)-n_of(XD_TAB)
    WV, TABLE, RL, RR, diag = [], [], [], [], dict(table_cond=[], table_resid=[], n_modes=[], evanescent_ratio_tab=[])
    for i in range(len(kb)):
        wv = Waves(cell, 2*np.pi*f[kb[i]]-1j*SIGMA, DT); WV.append(wv); n = len(wv.R)
        A, B = [], []
        for r in tab_runs:
            h, d = S[r+'-H'], S[r+'-D']
            aR, _, _ = split_at(wv, h.sec(0)[i], h.sec(1)[i], n_ta); _, aL, _ = split_at(wv, h.sec(2)[i], h.sec(3)[i], n_tb)
            _, bL, ea = split_at(wv, d.sec(0)[i]-h.sec(0)[i], d.sec(1)[i]-h.sec(1)[i], n_ta)
            bR, _, eb = split_at(wv, d.sec(2)[i]-h.sec(2)[i], d.sec(3)[i]-h.sec(3)[i], n_tb)
            A.append(np.r_[aR[:, 0], aL[:, 0]]); B.append(np.r_[bL[:, 0], bR[:, 0]])
        A, B = np.array(A).T, np.array(B).T
        St, *_ = np.linalg.lstsq(A.T, B.T, rcond=None); Sm = St.T; TABLE.append(Sm)
        diag['table_cond'].append(float(np.linalg.cond(A))); diag['table_resid'].append(float(np.linalg.norm(Sm@A-B)/np.linalg.norm(B)))
        diag['n_modes'].append(n)
        for kind, store, nw in (('wallL', RL, 0), ('wallR', RR, n_of(L_WALL))):
            inc, ref = [], []
            for ty in SRC:
                s_ = S[f'{kind}-{ty}']; xw = s_.spec['sections'][0]
                aR, aL, _ = split_at(wv, s_.sec(0)[i], s_.sec(1)[i], n_of(xw)-nw)
                inc.append((aL if kind == 'wallL' else aR)[:, 0]); ref.append((aR if kind == 'wallL' else aL)[:, 0])
            Rt, *_ = np.linalg.lstsq(np.array(inc), np.array(ref), rcond=None); store.append(Rt.T)
    print(f'tables built: {len(kb)} bins, {time.perf_counter()-t0:.0f} s', flush=True)
    res = dict(bins=len(kb), f_max_hz=F_MAX, sigma=SIGMA, dt_s=DT, npad=npad(), diag={k: dict(max=float(np.max(v)), median=float(np.median(v)))
                                                                                    for k, v in diag.items() if v})
    res['modes_per_direction'] = {str(m): int(sum(1 for x in diag['n_modes'] if x == m)) for m in set(diag['n_modes'])}
    # table summary (real-frequency labels; complex frequency sigma = 1e4 /s) at the burst centres
    summ = {}
    for fc in FREQS:
        i = int(np.argmin(abs(f[kb]-fc))); wv = WV[i]; lab = wv.labels(); n = len(lab); Sm = TABLE[i]
        names_in = [f'{l} from left' for l in lab]+[f'{l} from right' for l in lab]; names_out = [f'{l} reflected/left' for l in lab]+[f'{l} to right' for l in lab]
        summ[f'{fc/1e3:.0f}'] = {o: {ii: float(abs(Sm[a, b])) for b, ii in enumerate(names_in)} for a, o in enumerate(names_out)}
    res['table_at_burst_centres_abs'] = summ
    # ------------------------------------------------ assembly per case / order / receiver component
    N = npad(); Nt = math.ceil(REC_MAIN/DT)+1; tt = np.arange(Nt)*DT
    res['cases'] = {}; curves = {}; spec_store = {}
    for case in 'AB':
        for o, p in ORDERS.items():
            src = S[f'{case}-{o}-src-HL']                     # source map: long record; direct: 500 us defect - healthy
            na, nb = n_of(p['xd']-DC)-n_of(p['xd']), n_of(p['xd']+DC)-n_of(p['xd'])
            direct_full = np.load(OUT/f'{case}-{o}-src-D.npz')['rec'][:, -2:]-np.load(OUT/f'{case}-{o}-src-H.npz')['rec'][:, -2:]
            for comp, ci in (('uz', 1), ('ux', 0)):
                rc = S[f'{case}-{o}-rcv-{comp[1]}L']; U1, U2 = np.zeros(len(f), complex), np.zeros(len(f), complex); bdiff = []
                for i in range(len(kb)):
                    wv = WV[i]; n = len(wv.R)
                    aR, _, _ = split_at(wv, src.sec(0)[i], src.sec(1)[i], na); _, aL, _ = split_at(wv, src.sec(2)[i], src.sec(3)[i], nb)
                    a = np.r_[aR[:, 0], aL[:, 0]]
                    r1R, r1L, _ = split_at(wv, rc.sec(0)[i], rc.sec(1)[i], na); r2R, r2L, _ = split_at(wv, rc.sec(2)[i], rc.sec(3)[i], nb)
                    # each receiver-map wave is taken at the section where it is paired (right-going at x_a with b_L,
                    # left-going at x_b with b_R): using it at the other section would propagate measured data backward
                    # in time, which is exact per bin only for untruncated records (see the report)
                    beta = dict(R=r1R[:, 0], L=r2L[:, 0])
                    sc = max(abs(np.r_[r1R[:, 0], r1L[:, 0]]).max(), 1e-300); bdiff.append(float(abs(np.r_[r1R-r2R, r1L-r2L]).max()/sc))
                    b1 = TABLE[i]@a; U1[kb[i]] = assemble(wv, beta, b1[:, None])[0]
                    if case == 'B':
                        GL, GR = wall_round_trips(wv, RL[i], RR[i], n_of(p['xd']), n_of(L_MAIN)); M = wall_operator(GL, GR)
                        b2 = np.linalg.solve(np.eye(2*n)-TABLE[i]@M, TABLE[i]@a); U2[kb[i]] = assemble(wv, beta, b2[:, None])[0]
                back = lambda U: irfft(U, n=N)[:Nt]*np.exp(SIGMA*tt)
                asm1 = back(U1); asm2 = back(U2) if case == 'B' else None; direct = direct_full[:, ci]
                rows = []
                for fc in FREQS:
                    tb, yd = burst_response(direct[1:], DT, fc); _, y1 = burst_response(asm1[1:], DT, fc)
                    r1 = compare(tb, y1, yd, fc, float(tb[-1]), arrival=False)
                    row = dict(f_khz=fc/1e3, envelope=r1['envelope_relative'], phase_periods=r1['phase_periods'])
                    if case == 'B':
                        _, y2 = burst_response(asm2[1:], DT, fc); r2 = compare(tb, y2, yd, fc, float(tb[-1]), arrival=False)
                        row.update(envelope_wall=r2['envelope_relative'], phase_periods_wall=r2['phase_periods'])
                    rows.append(row)
                    if fc in (100e3, 250e3): curves[f'{case}-{o}-{comp}-{fc/1e3:.0f}'] = dict(t=tb, direct=yd, first=y1, wall=(None if case == 'A' else _burst(asm2, fc)))
                key = f'{case}-{o}-{comp}'; spec_store[key+'|U1'] = U1[kb]
                if case == 'B': spec_store[key+'|U2'] = U2[kb]
                res['cases'][key] = dict(rows=rows, receiver_map_xa_vs_xb_max_rel=float(max(bdiff)),
                                         raw_rel_l2_first=float(np.linalg.norm(asm1-direct)/np.linalg.norm(direct)))
                if case == 'A':
                    res['cases'][key].update(worst_envelope=max(r['envelope'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows))
                print(key, json.dumps(rows), flush=True)
    A_rows = [r for k, v in res['cases'].items() if k.startswith('A-') for r in v['rows']]
    res['case_A_verdict'] = dict(worst_envelope=max(r['envelope'] for r in A_rows), worst_phase_periods=max(r['phase_periods'] for r in A_rows),
                                 limits=dict(envelope=ENV_LIMIT, phase_periods=PHASE_LIMIT),
                                 passed=bool(max(r['envelope'] for r in A_rows) <= ENV_LIMIT and max(r['phase_periods'] for r in A_rows) <= PHASE_LIMIT))
    res['analysis_s'] = time.perf_counter()-t0
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'results.json').write_text(json.dumps(res, indent=1, default=float))
    np.savez(OUT/'spectra.npz', kb=kb, **spec_store)
    np.savez(OUT/'curves.npz', **{f'{k}|{q}': v[q] for k, v in curves.items() for q in v if v[q] is not None})
    tab_dump = dict(f=f[kb], S=np.array([np.pad(Sm, ((0, 6-len(Sm)), (0, 6-len(Sm)))) for Sm in TABLE]), n=np.array([len(Sm)//2 for Sm in TABLE]),
                    labels=np.array([(wv.labels()+['', '', ''])[:3] for wv in WV]))
    np.savez(OUT/'table.npz', **tab_dump)
    print(json.dumps(res['case_A_verdict'], indent=1))
    return res


def fd_low_frequency(freqs=(2e3, 5e3, 10e3, 20e3, 30e3, 50e3, 100e3, 200e3, 300e3)):
    """Frequency-domain diagnostics (direct sparse solves): (1) S0/A0 reflection of the absorbing layer, measured in the
    free-left / absorbing-right wall model; (2) the table checked on runs it was not built from; (3) for case A, the
    receiver-map Wronskian at the section on the far side of the recess from the receiver, split into the table pair
    the assembly uses and the remaining pairs, which the exact identity says must cancel it."""
    from scipy.sparse.linalg import splu
    import gc
    cell = cell_matrices(ORDER, H, ZE); specs = run_specs(); sec = lambda x, j: x[22*j:22*(j+1)]; out = {}
    n_ta, n_tb = n_of(XD_TAB-DC)-n_of(XD_TAB), n_of(XD_TAB+DC)-n_of(XD_TAB); tsecs = [XD_TAB-DC, XD_TAB-DC+H, XD_TAB+DC, XD_TAB+DC+H]
    extra = {'V1': [(XD_TAB-DC-.03, T, 1, 1.)], 'V2': [(XD_TAB+DC+.09, T, 0, 1.)], 'V3': [(XD_TAB-DC-.12, 0., 0, 1.), (XD_TAB+DC+.021, T, 1, .3)]}

    def ab(wv, h, d):
        aR, _, _ = split_at(wv, sec(h, 0), sec(h, 1), n_ta); _, aL, _ = split_at(wv, sec(h, 2), sec(h, 3), n_tb)
        _, bL, _ = split_at(wv, sec(d, 0)-sec(h, 0), sec(d, 1)-sec(h, 1), n_ta); bR, _, _ = split_at(wv, sec(d, 2)-sec(h, 2), sec(d, 3)-sec(h, 3), n_tb)
        return np.r_[aR[:, 0], aL[:, 0]], np.r_[bL[:, 0], bR[:, 0]]
    for fc in freqs:
        oc = 2*np.pi*fc-1j*SIGMA; wv = Waves(cell, oc, DT); row = dict(table_waves=wv.labels())
        # (1) absorbing-layer reflection
        s = strip('wallL', length=L_WALL); lu = splu(fd_operator(s, oc)); dofs = np.r_[section(s, .24), section(s, .24+H)]; inc, ref = [], []
        for ty, ((ct, vt), (cb, vb)) in SRC.items():
            x = lu.solve(load_vector(s, [(.135, T, ct, vt), (.135, 0., cb, vb)]).astype(complex))[dofs]
            a = wv.split(x[:22], x[22:])[:, 0]; inc.append(a[wv.R]); ref.append(a[wv.L])
        Rt, *_ = np.linalg.lstsq(np.array(inc), np.array(ref), rcond=None); lab = wv.labels()
        row['absorber_reflection_abs'] = {f'{lab[i]}<-{lab[j]}': float(abs(Rt.T[i, j])) for i in range(len(lab)) for j in range(len(lab))}
        del lu, s; gc.collect()
        # (2) table on independent runs
        sol = {}
        for st, xd in (('H', None), ('D', XD_TAB)):
            s = strip('A', xd=xd, length=L_TAB); lu = splu(fd_operator(s, oc)); dofs = np.concatenate([section(s, x) for x in tsecs])
            for r in [f'TAB-{q}{ty}' for q in 'LR' for ty in SRC]: sol[r+'-'+st] = lu.solve(load_vector(s, specs[r+'-'+st]['loads']).astype(complex))[dofs]
            for k, ld in extra.items(): sol[k+'-'+st] = lu.solve(load_vector(s, ld).astype(complex))[dofs]
            del lu, s; gc.collect()
        Ab, Bb = zip(*[ab(wv, sol[r+'-H'], sol[r+'-D']) for r in [f'TAB-{q}{ty}' for q in 'LR' for ty in SRC]])
        St, *_ = np.linalg.lstsq(np.array(Ab), np.array(Bb), rcond=None)
        row['table_on_independent_runs_rel'] = {}
        for k in extra:
            a, b = ab(wv, sol[k+'-H'], sol[k+'-D']); row['table_on_independent_runs_rel'][k] = float(abs(St.T@a-b).max()/abs(b).max())
        # (3) far-side Wronskian, case A
        row['far_section_wronskian'] = {}
        for o, p in ORDERS.items():
            names = [f'A-{o}-src-H', f'A-{o}-src-D', f'A-{o}-rcv-z', f'A-{o}-rcv-x']; sm = {}
            for xd in (None, p['xd']):
                nm = [n for n in names if specs[n]['xd'] == xd]; s = strip('A', xd=xd); lu = splu(fd_operator(s, oc))
                for n_ in nm: sm[n_] = lu.solve(load_vector(s, specs[n_]['loads']).astype(complex))[record_dofs(s, specs[n_])]
                del lu, s; gc.collect()
            us = sm[names[1]]-sm[names[0]]; far = 0 if p['xr'] > p['xd'] else 2
            for comp, ci in (('uz', 1), ('ux', 0)):
                v = sm[f'A-{o}-rcv-{comp[1]}']; ex = us[-2+ci]
                u = wv.split(sec(us, far), sec(us, far+1))[:, 0]; w = wv.split(sec(v, far), sec(v, far+1))[:, 0]
                Wm = np.array([[wv.wronskian(j, k) for k in range(len(u))] for j in range(len(u))]); C = u[:, None]*w[None, :]*Wm/ex
                used = np.zeros_like(C, bool)
                if far == 2: used[np.ix_(wv.R, wv.L)] = True                       # b_R x beta_L at x_b
                else: used[np.ix_(wv.L, wv.R)] = True                              # b_L x beta_R at x_a
                row['far_section_wronskian'][f'{o}-{comp}'] = dict(used_pair_rel=float(abs(C[used].sum())), other_pairs_rel=float(abs(C[~used].sum())),
                                                                   total_rel=float(abs(C.sum())))
        out[f'{fc/1e3:g}'] = row; print(f'{fc/1e3:g} kHz', json.dumps(row, default=float), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'fd_low_frequency.json').write_text(json.dumps(out, indent=1, default=float))
    return out


def diagnose(cuts=(10e3, 20e3, 30e3, 50e3)):
    """Diagnostic only (not the verdict): where in frequency the time-domain error lives. The assembled spectrum's bins
    below a cut are replaced by the exact direct spectrum (from the 1500 us defect - healthy runs, no truncation step),
    and the 500 us burst comparison is repeated. Also: the absorbing layer's S0/A0 reflection (frequency domain)."""
    from scipy.fft import irfft, rfft
    from traxis.mesh_pass_metrics import compare
    from traxis.record_time import burst_response
    f, kb = bins(); N = npad(); Nt = math.ceil(REC_MAIN/DT)+1; tt = np.arange(Nt)*DT; sp = np.load(OUT/'spectra.npz'); out = {}
    for case in 'AB':
        for o in ORDERS:
            dl = np.load(OUT/f'{case}-{o}-src-DL.npz')['rec'][:, -2:]-np.load(OUT/f'{case}-{o}-src-HL.npz')['rec'][:, -2:]
            tl = np.arange(len(dl))*DT; DL = rfft(dl*np.exp(-SIGMA*tl)[:, None], n=N, axis=0)
            dshort = np.load(OUT/f'{case}-{o}-src-D.npz')['rec'][:, -2:]-np.load(OUT/f'{case}-{o}-src-H.npz')['rec'][:, -2:]
            for comp, ci in (('uz', 1), ('ux', 0)):
                key = f'{case}-{o}-{comp}'; direct = dshort[:, ci]; row = {}
                for tag in (['U1'] if case == 'A' else ['U1', 'U2']):
                    U = np.zeros(len(f), complex); U[kb] = sp[f'{key}|{tag}']
                    variants = {'as analysed': U, **{f'bins below {c/1e3:g} kHz exact': np.where(f < c, DL[:, ci], U) for c in cuts}}
                    variants['all bins exact (pipeline check)'] = np.where(f <= F_MAX, DL[:, ci], 0)
                    for vn, V in variants.items():
                        y = irfft(V, n=N)[:Nt]*np.exp(SIGMA*tt); env, ph = [], []
                        for fc in FREQS:
                            tb, yd = burst_response(direct[1:], DT, fc); _, ya = burst_response(y[1:], DT, fc)
                            r = compare(tb, ya, yd, fc, float(tb[-1]), arrival=False); env.append(r['envelope_relative']); ph.append(r['phase_periods'])
                        row[f'{tag}: {vn}'] = dict(worst_envelope=max(env), worst_phase=max(ph), envelope=env)
                out[key] = row; print(key, {k: f"{v['worst_envelope']:.1e}/{v['worst_phase']:.1e}" for k, v in row.items()}, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'diagnostics.json').write_text(json.dumps(out, indent=1, default=float))
    return out


def _burst(y, fc):
    from traxis.record_time import burst_response
    return burst_response(y[1:], DT, fc)[1]


# ------------------------------------------------------------------------------------------------------------ frequency-domain exactness check
def fd_operator(s, omega_c):
    from scipy import sparse
    z = np.exp(1j*omega_c*DT); c = ((z-2+1/z)+s.eta*DT/2*(z-1/z))/DT**2
    return (s.K+sparse.diags(s.mass*c)).tocsc()


def fdcheck(freqs=(2e3, 10e3, 30e3, 100e3, 250e3, 480e3)):
    """Direct sparse solves at complex frequency (no time stepping): the assembly formula vs exact defect - healthy."""
    from scipy.sparse.linalg import splu
    import gc
    cell = cell_matrices(ORDER, H, ZE); specs = run_specs(); out = {}
    groups = {}
    for name, sp in specs.items(): groups.setdefault((sp['kind'], sp['xd'], sp['length']), []).append(name)
    for fc in freqs:
        oc = 2*np.pi*fc-1j*SIGMA; wv = Waves(cell, oc, DT); n = len(wv.R); sol = {}; t0 = time.perf_counter()
        for (kind, xd, length), names in groups.items():          # one factorization in memory at a time
            s = strip(kind, xd=xd, length=length); lu = splu(fd_operator(s, oc))
            for nm in names: sol[nm] = lu.solve(load_vector(s, specs[nm]['loads']).astype(complex))[record_dofs(s, specs[nm])]
            del lu, s; gc.collect()
        print(f'{fc/1e3:.0f} kHz: {len(groups)} factorizations, {time.perf_counter()-t0:.0f} s', flush=True)
        solve = lambda name, oc_: sol[name]
        sec = lambda x, j: x[22*j:22*(j+1)]
        n_ta, n_tb = n_of(XD_TAB-DC)-n_of(XD_TAB), n_of(XD_TAB+DC)-n_of(XD_TAB); A, B = [], []
        for r in [f'TAB-{s}{ty}' for s in 'LR' for ty in SRC]:
            h, d = solve(r+'-H', oc), solve(r+'-D', oc)
            aR, _, _ = split_at(wv, sec(h, 0), sec(h, 1), n_ta); _, aL, _ = split_at(wv, sec(h, 2), sec(h, 3), n_tb)
            _, bL, _ = split_at(wv, sec(d, 0)-sec(h, 0), sec(d, 1)-sec(h, 1), n_ta); bR, _, _ = split_at(wv, sec(d, 2)-sec(h, 2), sec(d, 3)-sec(h, 3), n_tb)
            A.append(np.r_[aR[:, 0], aL[:, 0]]); B.append(np.r_[bL[:, 0], bR[:, 0]])
        St, *_ = np.linalg.lstsq(np.array(A), np.array(B), rcond=None); Sm = St.T
        Rw = {}
        for kind, nw in (('wallL', 0), ('wallR', n_of(L_WALL))):
            inc, ref = [], []
            for ty in SRC:
                x = solve(f'{kind}-{ty}', oc); xw = specs[f'{kind}-{ty}']['sections'][0]
                aR, aL, _ = split_at(wv, sec(x, 0), sec(x, 1), n_of(xw)-nw)
                inc.append((aL if kind == 'wallL' else aR)[:, 0]); ref.append((aR if kind == 'wallL' else aL)[:, 0])
            Rt, *_ = np.linalg.lstsq(np.array(inc), np.array(ref), rcond=None); Rw[kind] = Rt.T
        for case in 'AB':
            for o, p in ORDERS.items():
                na, nb = n_of(p['xd']-DC)-n_of(p['xd']), n_of(p['xd']+DC)-n_of(p['xd'])
                hs, ds = solve(f'{case}-{o}-src-H', oc), solve(f'{case}-{o}-src-D', oc)
                aR, _, _ = split_at(wv, sec(hs, 0), sec(hs, 1), na); _, aL, _ = split_at(wv, sec(hs, 2), sec(hs, 3), nb); a = np.r_[aR[:, 0], aL[:, 0]]
                for comp, ci in (('uz', 1), ('ux', 0)):
                    rc = solve(f'{case}-{o}-rcv-{comp[1]}', oc)
                    r1R, r1L, _ = split_at(wv, sec(rc, 0), sec(rc, 1), na); r2R, r2L, _ = split_at(wv, sec(rc, 2), sec(rc, 3), nb)
                    beta = dict(R=r1R[:, 0], L=r2L[:, 0])                  # same convention as analyze()
                    exact = (ds-hs)[-2+ci]; u1 = assemble(wv, beta, (Sm@a)[:, None])[0]
                    row = dict(first_hit_rel_err=float(abs(u1-exact)/abs(exact)), map_xa_xb_rel=float(abs(np.r_[r1R-r2R, r1L-r2L]).max()/abs(np.r_[r1R, r1L]).max()))
                    if case == 'B':
                        GL, GR = wall_round_trips(wv, Rw['wallL'], Rw['wallR'], n_of(p['xd']), n_of(L_MAIN))
                        b2 = np.linalg.solve(np.eye(2*n)-Sm@wall_operator(GL, GR), Sm@a); u2 = assemble(wv, beta, b2[:, None])[0]
                        row['wall_corrected_rel_err'] = float(abs(u2-exact)/abs(exact))
                    out[f'{fc/1e3:.0f}kHz {case}-{o}-{comp}'] = row; print(f'{fc/1e3:.0f}kHz {case}-{o}-{comp}', row, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'fdcheck.json').write_text(json.dumps(out, indent=1))
    return out


SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']     # dataviz reference order
TXT, GRID = '#1f2328', '#e6e6e6'


def _axes(ax):
    ax.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TXT, labelsize=8)


def plots():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    res = json.loads((DOCS/'results.json').read_text()); c = np.load(OUT/'curves.npz'); tb = np.load(OUT/'table.npz')
    # 1. bursts: direct vs assembled
    for case in 'AB':
        fig, axs = plt.subplots(2, 2, figsize=(11, 6.4), dpi=150, sharex='col')
        for col, o in enumerate(ORDERS):
            for row, fk in enumerate(('100', '250')):
                ax = axs[row, col]; _axes(ax); k = f'{case}-{o}-uz-{fk}'; t = c[f'{k}|t']*1e6
                ax.plot(t, c[f'{k}|direct'], color=SLOTS[0], lw=2, label='direct: recess run - healthy run')
                ax.plot(t, c[f'{k}|first'], color=SLOTS[1], lw=1.2, ls='--', label='assembled, first hit')
                if f'{k}|wall' in c.files: ax.plot(t, c[f'{k}|wall'], color=SLOTS[2], lw=1.2, ls=':', label='assembled + wall correction')
                ax.set_title(f'{o}: {fk} kHz burst, u_z at receiver', fontsize=9, color=TXT, loc='left')
                if row == 1: ax.set_xlabel('time (us)', fontsize=8, color=TXT)
        axs[0, 0].legend(fontsize=7, frameon=False, loc='upper right')
        fig.suptitle(f'Case {case} ({"absorbing ends" if case == "A" else "free ends"}): defect signal, direct vs table assembly', fontsize=10, color=TXT, x=.01, ha='left')
        fig.tight_layout(); fig.savefig(DOCS/f'bursts_case{case}.png'); plt.close(fig)
    # 2. errors per frequency
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    keys = [k for k in res['cases']]
    for ax, case in zip(axs, 'AB'):
        _axes(ax); i = 0
        for k in keys:
            if not k.startswith(case): continue
            rows = res['cases'][k]['rows']; fk = [r['f_khz'] for r in rows]
            ax.semilogy(fk, [r['envelope'] for r in rows], color=SLOTS[i], marker='o', ms=4, lw=1.4, label=k[2:]+(' first hit' if case == 'B' else ''))
            if case == 'B': ax.semilogy(fk, [r['envelope_wall'] for r in rows], color=SLOTS[i], marker='s', ms=4, lw=1.4, ls='--', label=k[2:]+' + wall corr.')
            i += 1
        if case == 'A': ax.axhline(ENV_LIMIT, color=TXT, lw=1, ls=':'); ax.text(52, ENV_LIMIT*1.15, 'limit 0.5 %', fontsize=7, color=TXT)
        ax.set_xlabel('burst centre frequency (kHz)', fontsize=8, color=TXT); ax.set_ylabel('envelope error (relative)', fontsize=8, color=TXT)
        ax.set_title(f'Case {case}: assembled vs direct, envelope error', fontsize=9, color=TXT, loc='left')
        ax.legend(fontsize=6.5, frameon=False, ncol=2 if case == 'B' else 1)
    fig.tight_layout(); fig.savefig(DOCS/'errors.png'); plt.close(fig)
    # 3. table magnitudes (scattered amplitudes per unit incident, complex frequency sigma)
    f = tb['f']/1e3; S = tb['S']; n = tb['n']; lab = tb['labels']
    def entry(out_side, out_m, in_side, in_m):
        v = np.full(len(f), np.nan)
        for i in range(len(f)):
            L = list(lab[i][:n[i]])
            if out_m in L and in_m in L:
                oi = L.index(out_m)+(0 if out_side == 'refl' else n[i]); ii = L.index(in_m)
                v[i] = abs(S[i, oi, ii])
        return v
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150); _axes(ax)
    for j, (lbl, args) in enumerate((('S0 -> S0 reflected', ('refl', 'S0', 'L', 'S0')), ('S0 -> S0 forward-scattered', ('trans', 'S0', 'L', 'S0')),
                                     ('A0 -> A0 reflected', ('refl', 'A0', 'L', 'A0')), ('A0 -> A0 forward-scattered', ('trans', 'A0', 'L', 'A0')),
                                     ('S0 -> A0 reflected', ('refl', 'A0', 'L', 'S0')), ('A0 -> S0 reflected', ('refl', 'S0', 'L', 'A0')))):
        ax.plot(f, entry(*args), color=SLOTS[j], lw=1.6, label=lbl)
    ax.set_xlim(20, 520); ax.set_ylim(0, None); ax.set_xlabel('frequency (kHz)', fontsize=8, color=TXT)
    ax.set_ylabel('|scattered amplitude| per unit incident', fontsize=8, color=TXT)
    ax.set_title('Recess scattering table (incident from the left), 30 mm x 1.5 mm bottom recess, 3.175 mm plate', fontsize=9, color=TXT, loc='left')
    ax.legend(fontsize=7, frameon=False, ncol=2); fig.tight_layout(); fig.savefig(DOCS/'table.png'); plt.close(fig)
    print('plots written')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'fdcheck': fdcheck()
    elif cmd == 'diagnose': diagnose()
    elif cmd == 'fd-low': fd_low_frequency()
    elif cmd == 'run-all': run_all()
    elif cmd == 'analyze': analyze()
    elif cmd == 'plots': plots()
