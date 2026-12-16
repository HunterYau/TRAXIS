"""Dataset step 2d (Diligent 2003) with direct-solve tables (protocol amendment 1, section 1, 'Diligent').

python -m examples.dataset_step2_fd_diligent tables exp|fe [--workers W]   # build (resumable, per order)
python -m examples.dataset_step2_fd_diligent analyse                         # verdicts -> docs/research-results/dataset-step2/diligent_fd.json

Unchanged from the protocol (examples.dataset_step2_diligent): shapes, material, plates, geometry, S0 -> S0 reflection
formula, tolerances, digitised points, verdict rules. Changed (amendment 1): tables are direct solves at the 450 us bins
over 20-340 kHz (experiment) / 20-200 kHz (FE), PLUS a direct solve at the exact frequency of every judged point, so a
judged value is never interpolated. N from the C1 rule at 340 / 200 kHz, S0 -> S0 entry.
"""
import argparse
import json
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import h2vp, hankel2

from examples.dataset_step2_axisym import DOCS, jdump
from examples.dataset_step2_diligent import (DIG, DIG_ERR, DIG_EXP, EXP_BAND, EXP_T, FE_PATH, FE_REC, FE_T, GEOM_EXP, MAT, TOL_EXP,
                                             exp_shapes, fe_shapes, k_s0)
from examples.dataset_step2_fdtables import FDIR, run_shape
from traxis import axisym_fd as fd

BIN = 1/900e-6          # amendment 5 (amendment 1: 1/450 us)


def bins(fmax):
    return np.arange(math.ceil(20e3/BIN-1e-9), math.floor(fmax/BIN+1e-9)+1)/900e-6


def lam(f, T):
    return 2*math.pi/k_s0(f, T)


def f_of_x(D, x, T, band):
    """Frequency at which D / lambda_S0 = x inside band (None if outside)."""
    g = lambda f: D/1e3/lam(f, T)-x
    lo, hi = band
    if g(lo) > 0 or g(hi) < 0: return None
    return float(brentq(g, lo, hi, xtol=1e-6))


def judged_freqs(which):
    pts = json.loads(DIG.read_text())['markers']; out = {}
    if which == 'exp':
        for D, d in exp_shapes():
            fs = [f_of_x(D, x, EXP_T, EXP_BAND) for x, y in pts['exp_open_circle']]; out[(D, d)] = sorted({round(f, 3) for f in fs if f})
    else:
        for D, d in fe_shapes():
            fs = []
            for key, v in pts.items():
                if key.startswith('FE') and int(key.split('_')[1][:-2]) == D: fs += [f_of_x(D, x, FE_T, (20e3, 200e3)) for x, y in v]
            out[(D, d)] = sorted({round(f, 3) for f in fs if f})
    return out


def shape_args(which):
    """[(D, d, T, bins, exact freqs, rule frequency)] for the build."""
    jf = judged_freqs(which)
    if which == 'exp': return [(D, d, EXP_T, bins(340e3), jf[(D, d)], 340e3) for D, d in exp_shapes()]
    return [(D, d, FE_T, bins(200e3), jf[(D, d)], 200e3) for D, d in fe_shapes()]


def build(which, workers, pool=None):
    own = pool is None
    for D, d, T, fb, fx, frule in shape_args(which):
        if pool is None: pool = fd.Pool(workers)
        run_shape(D, d, material=MAT, T=T, pool=pool, rule_f=frule, rule='s0s0', freqs=fb, extra=fx)
    if own and pool is not None: pool.close()


def load(D, d, T):
    from examples.dataset_step2_tables import tag
    tg = tag(D, d, material='diligent', T=T); st = json.loads((FDIR/tg/'state.json').read_text())
    orders = sorted(int(n) for n in st['orders']); fr = np.array(st['freqs_hz'])
    Ts = np.array([np.load(FDIR/tg/f'n{n}.npz')['T1'][:, 0, 0] for n in orders]); return orders, Ts, fr, st


def r_raw_at(orders, Ts, fr, f, T, r_s, r_r):
    i = int(np.argmin(abs(fr-f)))
    if abs(fr[i]-f) > 1e-3: raise KeyError(f'{f} Hz not solved')
    k = k_s0(f, T); m = np.array(orders); eps = np.where(m == 0, 1., 2.)
    return abs(np.sum(eps*Ts[:, i]*hankel2(m, k*r_s)*h2vp(m, k*r_r)))/abs(hankel2(1, k*abs(r_r-r_s)))


def analyse(depths=(.5, .45, .55), fe_holes=None, out='diligent_fd.json'):
    """Verdicts (protocol 2d). Amendment 6 (trimmed run): depths=(.5,), fe_holes=(72,), out='diligent_fd_trimmed_v6.json'."""
    pts = json.loads(DIG.read_text())['markers']; res = dict(protocol='amendment 1 (direct solves, exact judged frequencies)', exp=[], fe=[], N={},
                                                         depths=list(depths), fe_holes=None if fe_holes is None else list(fe_holes))
    tabs = {}
    for D, d in [s for s in exp_shapes() if any(abs(s[1]-round(fr*EXP_T*1e3, 4)) < 1e-9 for fr in depths)]:
        tabs[(D, d)] = load(D, d, EXP_T); res['N'][f'EXP-D{D}-d{d:g}'] = tabs[(D, d)][3].get('N')
    for frac in depths:
        dsel = round(frac*EXP_T*1e3, 4); rows = []
        for x, y in pts['exp_open_circle']:
            per = {}
            for D in (30, 40, 50):
                f = f_of_x(D, x, EXP_T, EXP_BAND)
                if f is None: continue
                d_e, d_r = GEOM_EXP[D]; R = D/2e3; fac = math.sqrt((FE_PATH-FE_REC)/FE_PATH)/math.sqrt(d_r/d_e)
                o, Ts, fr, _ = tabs[(D, dsel)]; Rs = fac*r_raw_at(o, Ts, fr, round(f, 3), EXP_T, R+d_e, R+d_e+d_r)
                per[D] = dict(R_sim=Rs, dev=Rs/y-1, f_hz=f)
            if y < DIG_EXP: v = 'inconclusive (digitising)'
            elif not per: v = 'not covered'
            else: v = 'PASS' if any(abs(p['dev']) <= TOL_EXP for p in per.values()) else 'FAIL'
            strict = None if y < DIG_EXP or not per else all(abs(p['dev']) <= TOL_EXP for p in per.values())
            rows.append(dict(D_over_lam=x, R_exp=y, per_hole=per, verdict=v, strict_all_covering_pass=strict))
        cnt = {k: sum(r['verdict'] == k for r in rows) for k in ('PASS', 'FAIL', 'inconclusive (digitising)', 'not covered')}
        res['exp'].append(dict(depth_fraction=frac, rows=rows, counts=cnt)); print(f'experiment, depth {frac:.0%}: {cnt}')
    scat = {(r['D_mm'], round(r['D_over_lambda'], 6)): r for r in json.loads((DOCS/'diligent_fe_scatter.json').read_text())['rows']}
    for D, d in [s for s in fe_shapes() if fe_holes is None or s[0] in fe_holes]:
        o, Ts, fr, st = load(D, d, FE_T); res['N'][f'FE-D{D}'] = st.get('N'); R = D/2e3
        for key, v in pts.items():
            if not key.startswith('FE') or int(key.split('_')[1][:-2]) != D: continue
            for x, y in v:
                s = scat[(D, round(x, 6))]; tol = s['tolerance']; floor = 2*DIG_ERR/tol; f = f_of_x(D, x, FE_T, (20e3, 200e3))
                if f is None: verdict, Rs, dev = 'not judged (band)', None, None
                else:
                    Rs = r_raw_at(o, Ts, fr, round(f, 3), FE_T, R+FE_PATH, R+FE_REC); dev = Rs/y-1
                    verdict = 'inconclusive (digitising)' if y < floor else 'PASS' if abs(dev) <= tol else 'FAIL'
                res['fe'].append(dict(D_mm=D, D_over_lam=x, R_FE=y, R_sim=Rs, dev=dev, f_hz=f, tolerance=tol, verdict=verdict))
    res['fe_counts'] = {k: sum(r['verdict'] == k for r in res['fe']) for k in ('PASS', 'FAIL', 'inconclusive (digitising)', 'not judged (band)')}
    print(f"FE: {res['fe_counts']}"); jdump(DOCS/out, res); return res


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('which', nargs='?'); p.add_argument('--workers', type=int, default=4); a = p.parse_args()
    if a.cmd == 'tables': build(a.which, a.workers)
    elif a.cmd == 'analyse': analyse()
    elif a.cmd == 'plan':
        for w in ('exp', 'fe'):
            for D, d, T, fb, fx, fr in shape_args(w): print(w, D, d, T, f'{len(fb)} bins + {len(fx)} exact', f'rule {fr/1e3:.0f} kHz')
