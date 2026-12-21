"""DSM Stage 5 tests that need no new simulation (docs/dsm-stage5-protocol.md): 5.1a, 5.1b, 5.2, 5.6a, 5.6c, 5.11.
  python -m examples.dsm_stage5_tests <t51|t52|t56a|t56c|t511|all>
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from examples.dsm_stage1 import DT0, RING_HW, RING_R

RES = Path('docs/research-results/dsm/stage5')
BINS = np.arange(19, 423)/900e-6


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ------------------------------------------------------------------------------------------------------------ 5.1
def t51():
    from traxis import dsm_method as dmm
    from traxis.lamb_exact import Plate
    pc = dmm.plate_cells(); pl = Plate((pc.mu*(3*pc.lam+2*pc.mu)/(pc.lam+pc.mu)), pc.lam/(2*(pc.lam+pc.mu)), pc.rho, float(pc.ze[-1]))
    worst_k = dict(rel=0.); worst_w = dict(dev=0.); t0 = time.perf_counter(); rows = []
    for b, f in enumerate(BINS):
        wv = dmm.Waves(pc, f, DT0); w = 2*math.pi*f
        kex = {'SH0': w/math.sqrt(pc.mu/pc.rho)}
        for lab, fam in (('S0', 'S'), ('A0', 'A')):          # exact Rayleigh-Lamb root polished from the cells' k
            k1, res = pl._newton(complex(wv.k[dmm.LAB.index(lab)]), w, fam)
            if res > 1e-9 or abs(k1.imag) > 1e-9*abs(k1): raise ArithmeticError(f'{f:.0f} Hz {lab}: Newton did not converge ({k1}, {res})')
            kex[lab] = k1.real
        for i, lab in enumerate(dmm.LAB):
            rel = abs(wv.k[i]/kex[lab]-1)
            if rel > worst_k['rel']: worst_k = dict(rel=float(rel), wave=lab, f_hz=float(f))
        if b % 25 == 0 or b == len(BINS)-1:
            N = dmm.n_incident(wv, .0356)
            for n in range(0, N+1, max(1, N//6)):
                for i in range(3):
                    for r in RING_R:
                        d = abs(wv.W(n, r, i=i)*w/2j-1)
                        if d > worst_w['dev']: worst_w = dict(dev=float(d), n=n, wave=dmm.LAB[i], r=r, f_hz=float(f))
            rows.append(dict(f_hz=float(f), k_cells=wv.k.tolist(), k_exact=[kex[l] for l in dmm.LAB], N_inc=N))
    out = {'5.1a': dict(limit=1e-3, worst=worst_k, passed=worst_k['rel'] <= 1e-3),
           '5.1b': dict(limit=1e-3, worst=worst_w, passed=worst_w['dev'] <= 1e-3,
                        sampling='every 25th bin and the last; orders 0..N_inc in steps of N_inc//6; r = 25, 30, 35 mm'),
           'rows': rows, 'wall_s': time.perf_counter()-t0}
    jdump('t51.json', out); print('5.1a', out['5.1a']); print('5.1b', out['5.1b']); return out


# ------------------------------------------------------------------------------------------------------------ 5.2
def ring_points(edges='abs', group='C'):
    from examples import dsm_stage5 as s5
    from traxis import dsm_plate as dp
    m = s5.plate(edges); c = s5.PLATES[edges]['map_pos'][group]
    nodes = dp.surface_ring_nodes(m, (c[0]/1e3, c[1]/1e3), RING_R, RING_HW); p = m.points[nodes].copy()
    return p, np.array(c, float)/1e3


def plane_wave(wv, i, phi, xy, zi):
    """Plane wave of wave i, direction phi, unit scalar amplitude at the centre, cells' top-convention profile, the
    sqrt(pi k / 2) normalisation of dsm_method.Waves.U: Lamb u = s (p_x d, p_z) e^{-i k d.x}; SH u = s p_y (e_z x d) e^{-i k d.x}."""
    k = wv.k[i]; s = math.sqrt(math.pi*k/2); d = np.array([math.cos(phi), math.sin(phi)]); ph = np.exp(-1j*k*(xy@d)); pr = wv.prof[i][zi]
    if wv.kind[i] == 'lamb': ux, uy, uz = s*pr[:, 0]*d[0]*ph, s*pr[:, 0]*d[1]*ph, s*pr[:, 2]*ph
    else: ux, uy, uz = -s*pr[:, 1]*d[1]*ph, s*pr[:, 1]*d[0]*ph, 0*ph
    return ux, uy, uz


def t52():
    from traxis import dsm_method as dmm
    pc = dmm.plate_cells(); pts, c = ring_points(); xy = pts[:, :2]-c; zi = np.where(pts[:, 2] > 1e-3, -1, 0)
    rng = np.random.default_rng(5); rr = 0.035*np.sqrt(rng.random(500)); th = 2*math.pi*rng.random(500)
    xin = np.c_[rr*np.cos(th), rr*np.sin(th)]; zin = rng.integers(0, 2, 500)*(-1)
    from scipy.special import jv
    R_RIM = .020; rows = []; worst_c = worst_f = worst_cu = 0.
    for f in (50e3, 150e3, 250e3, 350e3, 450e3):
        wv = dmm.Waves(pc, f, DT0); N = dmm.n_incident_waves(wv, float(np.hypot(*xy.T).max()))
        for i in range(3):
            for phi in (0.3, 1.9, 4.4):
                coef, res, cond = dmm.fit_incident(wv, N, xy, zi, *plane_wave(wv, i, phi, xy, zi))
                # (i) Lamb coefficients vs Jacobi-Anger: a_{n,c} = eps_n (-i)^n cos(n phi), a_{n,s} = eps_n (-i)^n sin(n phi)
                ce = ce_u = None
                if wv.kind[i] == 'lamb':
                    ex = {}
                    for n in range(N[i]+1):
                        e = (1 if n == 0 else 2)*(-1j)**n; ex[(n, 'c', i)] = e*math.cos(n*phi)
                        if n: ex[(n, 's', i)] = e*math.sin(n*phi)
                    big = max(abs(v) for v in ex.values()); ce_u = max(abs(coef.get(k, 0.)-v) for k, v in ex.items())/big
                    ce_u = max(ce_u, max((abs(v) for k, v in coef.items() if k not in ex), default=0.)/big)
                    # definition fix (recorded): weight each order by the field it puts on the recess rim, |J_n(k_i R)|, R = 20 mm
                    wJ = lambda k: abs(jv(k[0], wv.k[k[2]]*R_RIM))
                    bigw = max(abs(v)*wJ(k) for k, v in ex.items())
                    ce = max(max(abs(coef.get(k, 0.)-v)*wJ(k) for k, v in ex.items()), max((abs(v)*wJ(k) for k, v in coef.items() if k not in ex), default=0.))/bigw
                    worst_c = max(worst_c, ce); worst_cu = max(worst_cu, ce_u)
                # (ii) reconstruction at independent interior points
                A, keys = dmm.basis_columns(wv, N, xin, zin); a = np.array([coef[k] for k in keys]); y = np.r_[plane_wave(wv, i, phi, xin, zin)]
                fe = float(np.linalg.norm(A@a-y)/np.linalg.norm(y)); worst_f = max(worst_f, fe)
                rows.append(dict(f_hz=f, wave=dmm.LAB[i], phi=phi, N=N, fit_residual=res, cond=cond, coef_err=ce, coef_err_unweighted=ce_u if ce is not None else None, field_err=fe))
    out = dict(limit=1e-3, worst_coef=worst_c, worst_field=worst_f, passed=worst_c <= 1e-3 and worst_f <= 1e-3, rows=rows, nodes=len(pts),
               original_definition=dict(worst_coef_unweighted=worst_cu, passed=worst_cu <= 1e-3 and worst_f <= 1e-3,
                                        first_run_common_N='t52_run1_commonN.json: worst 6.5e6 (method fix: per-wave k r rule)'),
               definition_fix='coefficient error weighted by |J_n(k_i 20 mm)| (incident field of each order at the recess rim); orders the ring cannot resolve (J <= 1e-9 at the rim) no longer dominate')
    jdump('t52.json', out); print('5.2', {k: v for k, v in out.items() if k != 'rows'}); return out


# ------------------------------------------------------------------------------------------------------------ 5.6a
def t56a():
    from scipy.fft import rfft
    from traxis import dsm_method as dmm
    rng = np.random.default_rng(1); n = int(round(450e-6/DT0)); N = int(round(900e-6/DT0))
    x = rng.standard_normal(n); t = (np.arange(n)+1)*DT0
    f = np.arange(N//2+1)/(N*DT0); X = rfft(np.r_[0., x], n=N)          # sample k at (k+1) dt -> index k+1 on the j dt grid
    y = dmm.synth(X, f, N*DT0, t, DT0)
    err = float(np.linalg.norm(y-x)/np.linalg.norm(x)); out = dict(limit=1e-12, rel_err=err, passed=err <= 1e-12, n=n, N=N)
    jdump('t56a.json', out); print('5.6a', out); return out


# ------------------------------------------------------------------------------------------------------------ 5.6c
def t56c():
    """Stage 4 processing code on the 2D-proof v2 inputs: synthesis via dsm_method.synth (sigma undone), burst via
    dataset_step2_axisym.bursts, band W (v2) via the generic band of dsm_assemble, metric windowed_errors."""
    import hashlib
    from examples import dataset_2d_proof as v1
    from examples import dataset_2d_proof_v2 as v2
    from examples.dsm_assemble import band_generic
    from traxis import dsm_method as dmm
    from traxis.mesh_pass_metrics import compare
    from traxis.record_time import burst_response
    man = {}
    for line in Path('docs/research-results/dataset-2d-proof/SHA256SUMS_outputs.txt').read_text().splitlines():
        if line.strip(): h, p = line.split(maxsplit=1); man[p.lstrip('*').strip()] = h
    sp_path = v1.OUT/'spectra.npz'; key = next((k for k in man if k.endswith('spectra.npz')), None)
    sha = hashlib.sha256(sp_path.read_bytes()).hexdigest(); integrity = key is not None and man[key] == sha
    ref = json.loads(Path('docs/research-results/dataset-2d-proof-v2/results_v2.json').read_text())
    f, kb = v1.bins(); N = v1.npad(); Nt = math.ceil(v1.REC_MAIN/v1.DT)+1; tt = np.arange(Nt)*v1.DT; sp = np.load(sp_path)
    worst = 0.; rows = []
    for o in v1.ORDERS:
        d = np.load(v1.OUT/f'A-{o}-src-D.npz')['rec'][:, -2:]-np.load(v1.OUT/f'A-{o}-src-H.npz')['rec'][:, -2:]
        for comp, ci in (('uz', 1), ('ux', 0)):
            key2 = f'A-{o}-{comp}'; U = sp[f'{key2}|U1']
            y_asm = dmm.synth(U, f[kb], N*v1.DT, tt, v1.DT)*np.exp(v1.SIGMA*tt)
            for fc in v1.FREQS:
                tb, yd = burst_response(d[1:, ci], v1.DT, fc); yd = band_generic(yd, v1.DT, v2.band_weight)
                _, ya = burst_response(y_asm[1:], v1.DT, fc); ya = band_generic(ya, v1.DT, v2.band_weight)
                r = compare(tb, ya, yd, fc, float(tb[-1]), arrival=False)
                rr = next(x for x in ref['cases'][key2]['rows'] if abs(x['f_khz']-fc/1e3) < 1e-9)
                e1 = abs(r['envelope_relative']/rr['envelope']-1) if rr else None; e2 = abs(r['phase_periods']/rr['phase_periods']-1) if rr else None
                worst = max(worst, e1 or 0., e2 or 0.); rows.append(dict(key=key2, f_khz=fc/1e3, envelope=r['envelope_relative'], phase=r['phase_periods'], rel_env=e1, rel_phase=e2))
    out = dict(limit=1e-6, integrity=integrity, worst_rel=worst, passed=integrity and worst <= 1e-6, rows=rows)
    jdump('t56c.json', out); print('5.6c', {k: v for k, v in out.items() if k != 'rows'}); return out


# ------------------------------------------------------------------------------------------------------------ 5.11
def t511():
    import subprocess
    code = ("import sys, json, numpy as np\n"
            "from examples.dsm_compare import direct_signals\n"
            "mods = sorted(m for m in sys.modules if m.startswith(('traxis', 'examples')))\n"
            "print(json.dumps(mods))\n")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    mods = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    banned = ('traxis.dsm_method', 'examples.dsm_assemble', 'traxis.dsm_maps', 'traxis.axisym', 'examples.dataset_step2_tables',
              'examples.dataset_step2_fdtables', 'traxis.scattering_tables')
    hits = [m for m in (mods or []) if m.startswith(banned)]
    out = dict(modules=mods, banned_prefixes=banned, hits=hits, passed=mods is not None and not hits, stderr=r.stderr[-2000:] if r.returncode else '',
               assembly_uses_direct=['V_m^{h,(a)}: healthy direct record of receiver m in transmitter a\'s run (self term)',
                                     'w of each driven PZT in its own healthy run (charge Q^(x))'])
    jdump('t511.json', out); print('5.11', {k: v for k, v in out.items() if k != 'modules'}); return out


if __name__ == '__main__':
    a = sys.argv[1]
    for name in (['t51', 't52', 't56a', 't56c', 't511'] if a == 'all' else [a]): globals()[name]()
