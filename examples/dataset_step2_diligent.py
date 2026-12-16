"""Dataset method step 2d: Diligent (2003) plane-S0 reflection from round flat-bottom holes, computed with the
round-recess scattering tables (protocol docs/dataset-step2-protocol.md; limits fixed there before any table run).

python -m examples.dataset_step2_diligent tables exp|fe        # build the tables (Diligent material, his plates)
python -m examples.dataset_step2_diligent analyse              # curves, verdicts, plots

Incident: a point S0 source, Phi = H_0^(2)(k |x - x_s|) (e^{+i omega t}); about the hole centre (Graf)
Phi = sum_m eps_m J_m(k r) H_m^(2)(k r_s) cos m theta (source and receiver on theta = 0). Outgoing S0 per order:
b_m = T_m^{S0<-S0} a_m, so the scattered radial S0 displacement at the receiver (r_r, 0) is proportional to
sum_m eps_m T_m H_m^(2)(k r_s) H_m^(2)'(k r_r), the incident one (radial from the source, distance rho) to H_1^(2)(k rho);
R_raw = |ratio| (the sqrt(pi k / 2) basis factors and the mode profile cancel).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import h2vp, hankel2

from examples.dataset_step2_axisym import DOCS, OUT, jdump
from examples.dataset_step2_tables import FREQS, TDIR, run_shape, tag

MAT = (70.75e9, .33, 2700.)
EXP_T, FE_T = .003, .005
GEOM_EXP = {50: (.125, .300), 40: (.130, .300), 30: (.140, .250)}          # (d_e, d_r), Diligent p. 94 (as Stage 1)
FE_PATH, FE_REC = 1.020, .425
FE_D = (30, 36, 50, 57, 60, 66, 72)
TOL_EXP, DIG_EXP = .15, .023
DIG_ERR = .0017
EXP_BAND = (120e3, 340e3)
DIG = Path('docs/research-results/validation-literature/digitised/diligent2003_fig5_11.json')


def exp_shapes():
    return [(D, round(frac*EXP_T*1e3, 4)) for D in (30, 40, 50) for frac in (.5, .45, .55)]


def fe_shapes():
    return [(D, 2.5) for D in FE_D]


def material():
    from traxis.config import Material
    return Material(young_pa=MAT[0], poisson=MAT[1], density_kg_m3=MAT[2])


def k_s0(f, T):
    from traxis.dispersion import wavenumber_rad_m
    return wavenumber_rad_m(float(f), T, 'S0', material())


def build(which):
    if which == 'exp':
        for D, d in exp_shapes(): run_shape(D, d, material=MAT, T=EXP_T, fmax_rule=340e3, rule='s0s0')
    else:
        for D, d in fe_shapes(): run_shape(D, d, material=MAT, T=FE_T, fmax_rule=200e3, rule='s0s0')


def load_s0s0(D, d, T):
    tg = tag(D, d, material='diligent', T=T); st = json.loads((TDIR/tg/'state.json').read_text())
    orders = sorted(int(n) for n in st['orders']); Ts = np.array([np.load(TDIR/tg/f'n{n}.npz')['T1'][:, 0, 0] for n in orders])
    return orders, Ts, st


def r_raw(D, d, T, r_s, r_r, fsel):
    """R_raw(f) on the table frequencies fsel (indices into FREQS)."""
    orders, Ts, st = load_s0s0(D, d, T); out = []
    for i in fsel:
        k = k_s0(FREQS[i], T); m = np.array(orders); eps = np.where(m == 0, 1., 2.)
        sc = np.sum(eps*Ts[:, i]*hankel2(m, k*r_s)*h2vp(m, k*r_r)); inc = hankel2(1, k*abs(r_r-r_s))
        out.append(abs(sc)/abs(inc))
    return np.array(out), st.get('N')


def lam(f, T):
    return 2*math.pi/k_s0(f, T)


def analyse():
    pts = json.loads(DIG.read_text())['markers']; res = dict(protocol='docs/dataset-step2-protocol.md', curves={}, exp=[], fe=[])
    # ------------------------------------------------ experiment: 3 mm plate, holes D30/D40/D50, depths 45/50/55 %
    fsel = np.flatnonzero((FREQS >= EXP_BAND[0]) & (FREQS <= EXP_BAND[1])); curves = {}
    for D, d in exp_shapes():
        d_e, d_r = GEOM_EXP[D]; R = D/2e3; fac = math.sqrt((FE_PATH-FE_REC)/FE_PATH)/math.sqrt(d_r/d_e)
        Rr, N = r_raw(D, d, EXP_T, R+d_e, R+d_e+d_r, fsel); x = np.array([D/1e3/lam(FREQS[i], EXP_T) for i in fsel])
        curves[(D, d)] = dict(f=FREQS[fsel], x=x, R=Rr*fac, factor=fac, N=N)
        res['curves'][f'EXP-D{D}-d{d:g}'] = dict(f_hz=FREQS[fsel], D_over_lambda=x, R_norm=Rr*fac, factor=fac, N=N)
    for frac in (.5, .45, .55):
        dsel = round(frac*EXP_T*1e3, 4); rows = []
        for x, y in pts['exp_open_circle']:
            per = {}
            for D in (30, 40, 50):
                c = curves[(D, dsel)]
                if c['x'][0] <= x <= c['x'][-1]:
                    Rs = float(np.interp(x, c['x'], c['R'])); per[D] = dict(R_sim=Rs, dev=Rs/y-1, f_hz=float(np.interp(x, c['x'], c['f'])))
            if y < DIG_EXP: v = 'inconclusive (digitising)'
            elif not per: v = 'not covered'
            else: v = 'PASS' if any(abs(p['dev']) <= TOL_EXP for p in per.values()) else 'FAIL'
            strict = None if y < DIG_EXP or not per else all(abs(p['dev']) <= TOL_EXP for p in per.values())
            rows.append(dict(D_over_lam=x, R_exp=y, per_hole=per, verdict=v, strict_all_covering_pass=strict))
        cnt = {k: sum(r['verdict'] == k for r in rows) for k in ('PASS', 'FAIL', 'inconclusive (digitising)', 'not covered')}
        res['exp'].append(dict(depth_fraction=frac, rows=rows, counts=cnt, strict_pass=sum(r['strict_all_covering_pass'] is True for r in rows),
                               strict_judged=sum(r['strict_all_covering_pass'] is not None for r in rows)))
        print(f'experiment, depth {frac:.0%}: {cnt}, strict {res["exp"][-1]["strict_pass"]}/{res["exp"][-1]["strict_judged"]}')
    # ------------------------------------------------ his FE: 5 mm plate, 50 % deep, 7 holes; tolerance max(5 %, his scatter)
    scat = {(r['D_mm'], round(r['D_over_lambda'], 6)): r for r in json.loads((DOCS/'diligent_fe_scatter.json').read_text())['rows']}
    fecurves = {}
    for D, d in fe_shapes():
        R = D/2e3; fsel_fe = np.arange(len(FREQS)); Rr, N = r_raw(D, d, FE_T, R+FE_PATH, R+FE_REC, fsel_fe)
        x = np.array([D/1e3/lam(f, FE_T) for f in FREQS]); fecurves[D] = dict(f=FREQS, x=x, R=Rr, N=N)
        res['curves'][f'FE-D{D}'] = dict(f_hz=FREQS, D_over_lambda=x, R=Rr, N=N)
    for key, v in pts.items():
        if not key.startswith('FE'): continue
        D = int(key.split('_')[1][:-2]); c = fecurves[D]
        for x, y in v:
            s = scat[(D, round(x, 6))]; tol = s['tolerance']; floor = 2*DIG_ERR/tol
            if not c['x'][0] <= x <= c['x'][-1]: verdict, Rs, dev, f = 'not judged (band)', None, None, None
            else:
                Rs = float(np.interp(x, c['x'], c['R'])); dev = Rs/y-1; f = float(np.interp(x, c['x'], c['f']))
                verdict = 'inconclusive (digitising)' if y < floor else 'PASS' if abs(dev) <= tol else 'FAIL'
            res['fe'].append(dict(D_mm=D, D_over_lam=x, R_FE=y, R_sim=Rs, dev=dev, f_hz=f, tolerance=tol, scatter=s['scatter_half_range'],
                                  digitising_floor=floor, verdict=verdict, pass_strict_5pct=None if dev is None or y < floor else abs(dev) <= .05))
    cnt = {k: sum(r['verdict'] == k for r in res['fe']) for k in ('PASS', 'FAIL', 'inconclusive (digitising)', 'not judged (band)')}
    res['fe_counts'] = cnt; res['fe_strict5_pass'] = sum(r['pass_strict_5pct'] is True for r in res['fe'])
    res['fe_strict5_judged'] = sum(r['pass_strict_5pct'] is not None for r in res['fe'])
    print(f'FE: {cnt}; against a strict 5 %: {res["fe_strict5_pass"]}/{res["fe_strict5_judged"]}')
    jdump(DOCS/'diligent.json', res); plots(curves, fecurves, pts, res); return res


def plots(curves, fecurves, pts, res):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    INK, MUTED = '#1f2328', '#6b7280'; COL = {30: '#2a6fdb', 40: '#d9822b', 50: '#3a9e5f', 36: '#8e5cc4', 57: '#c2417a', 60: '#7a6f2b', 66: '#3aa3b5', 72: '#555555'}
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    a = axs[0]
    for D in (30, 40, 50):
        c = curves[(D, 1.5)]; a.plot(c['x'], c['R'], color=COL[D], lw=2, label=f'tables, D{D} (50 %)')
        for dd, ls in ((1.35, ':'), (1.65, '--')):
            c2 = curves[(D, dd)]; a.plot(c2['x'], c2['R'], color=COL[D], lw=1, ls=ls)
    rows = res['exp'][0]['rows']
    for r in rows:
        mk = dict(PASS=('o', INK), FAIL=('x', '#c0392b')).get(r['verdict'], ('o', MUTED))
        a.plot(r['D_over_lam'], r['R_exp'], mk[0], mfc='none' if mk[0] == 'o' else None, mec=mk[1], color=mk[1], ms=7)
    a.plot([], [], 'o', mfc='none', mec=INK, label='Diligent experiment (PASS)'); a.plot([], [], 'x', color='#c0392b', label='experiment (FAIL)')
    a.plot([], [], 'o', mfc='none', mec=MUTED, label='inconclusive / not covered'); a.plot([], [], ':', color=MUTED, label='depth 45 %')
    a.plot([], [], '--', color=MUTED, label='depth 55 %')
    a.set_xlabel('D / λ (S0)'); a.set_ylabel('normalised S0 reflection'); a.set_title('Experiment geometry (3 mm plate), 15 % limit', loc='left', fontsize=10)
    a.legend(fontsize=7, frameon=False); a.grid(alpha=.25)
    a = axs[1]
    for D, c in fecurves.items():
        ok = (c['f'] >= 20e3) & (c['f'] <= 200e3); a.plot(c['x'][ok], c['R'][ok], color=COL[D], lw=1.6, label=f'tables, D{D}')
    for r in res['fe']:
        mk = dict(PASS=('o', INK), FAIL=('x', '#c0392b')).get(r['verdict'], ('o', MUTED))
        a.plot(r['D_over_lam'], r['R_FE'], mk[0], ms=4, mfc='none' if mk[0] == 'o' else None, mec=COL[r['D_mm']] if r['verdict'] == 'PASS' else mk[1], color=mk[1])
    a.set_xlabel('D / λ (S0)'); a.set_ylabel('S0 reflection'); a.set_title("His FE geometry (5 mm plate): limit max(5 %, his scatter)", loc='left', fontsize=10)
    a.legend(fontsize=7, frameon=False, ncol=2); a.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(DOCS/'diligent_tables.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    if sys.argv[1] == 'tables': build(sys.argv[2])
    elif sys.argv[1] == 'analyse': analyse()
