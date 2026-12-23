"""Part E, before (d) is read: near field of each recess at the S1-S3 gap, from the table solutions (D40_d2 and D20_d2).

The table split fits the scattered field at the fit radii with every plate wave of the order (propagating and
non-propagating, outgoing H2), so the non-propagating outgoing amplitudes are available where the scattered fields were
kept (orders 0, 1, 2, 5). For each recess, order and frequency the non-propagating and propagating outgoing fields are
evaluated through the thickness at r = R + gap (gap 21.5 mm, the S1-S3 rim gap: the other recess's nearest rim) and at
r = R + gap + 2 R_other (its far rim), and their norm ratio is reported (all source columns together).
D40: the stored fields of the 900 us table. D20: a small table run with fields kept (label '_nf', the same orders, 11 of
the 900 us bins). NEW module.

  python -m examples.dsm_holdout4_nearfield build20 [workers]
  python -m examples.dsm_holdout4_nearfield estimate
"""
import json
import sys

import numpy as np

ORDERS = [0, 1, 2, 5]; GAP = .0215; KHZ = [25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450]


def bins_sel():
    from examples.dataset_step2_fdtables import BINS
    B = np.asarray(BINS, float); return np.array(sorted({float(B[np.argmin(np.abs(B-k*1e3))]) for k in KHZ}))


def build20(workers=2):
    from examples.dataset_step2_tables_queue import shape_task
    return shape_task(20, 2., workers, orders=ORDERS, label='_nf', freqs=bins_sel(), fields_orders=ORDERS)


def _ratios(D, d, label, freqs, R_other):
    from examples.dataset_step2_fdtables import FDShape
    from traxis import axisym_waves as aw
    sh = FDShape(D, d, label=label, freqs=freqs); R = sh.R; out = []
    for n in ORDERS:
        z = np.load(sh.fdir/f'n{n}.npz'); fz = np.asarray(z['freqs'] if 'freqs' in z.files else sh.freqs, float); dt = float(z['dt'])
        for f in bins_sel():
            i = int(np.argmin(np.abs(fz-f)))
            if abs(fz[i]-f) > 1e-3: raise RuntimeError(f'{sh.tag}: bin {f} missing')
            ms = sh.modes_f(fz[i], dt); use = list(range(len(ms.k))); prop = [j for j in use if ms.prop[j]]; ev = [j for j in use if not ms.prop[j]]
            row = dict(order=n, f_kHz=fz[i]/1e3, n_evanescent=len(ev))
            for a, radii in enumerate((sh.fit1, sh.fit2)):
                sl = slice(0, sh.n1) if a == 0 else slice(sh.n1, None)
                Yh = z['Xh'][i].reshape(-1, 3, 6)[sl].reshape(-1, 6).astype(complex); Ys = z['Xs'][i].reshape(-1, 3, 6)[sl].reshape(-1, 6).astype(complex)
                zs = np.arange(sh.nz); H2 = aw.cyl_basis(ms, n, radii, zs, 'H2'); H1 = aw.cyl_basis(ms, n, radii, zs, 'H1')
                bc, res = aw._lsq(np.c_[H2, H1[:, prop]], Ys); b = bc[:len(use)]
                for lab, r in (('near_rim', R+GAP), ('far_rim', R+GAP+2*R_other)):
                    E = aw.cyl_basis(ms, n, [r], zs, 'H2'); fp = E[:, prop]@b[prop]; fe = E[:, ev]@b[ev] if ev else 0*fp
                    row[f'fit{a+1}_{lab}'] = float(np.linalg.norm(fe)/max(np.linalg.norm(fp), 1e-300))
                row[f'fit{a+1}_residual'] = res; row[f'fit{a+1}_r_mm'] = [float(radii[0]*1e3), float(radii[-1]*1e3)]
            out.append(row)
    return dict(tag=sh.tag, R_m=float(R), rows=out)


def estimate():
    from examples.dataset_step2_fdtables import BINS
    res = dict(note=__doc__, gap_m=GAP, D40=_ratios(40, 2., '', np.asarray(BINS, float), .010), D20=_ratios(20, 2., '_nf', bins_sel(), .020))
    for k in ('D40', 'D20'):
        rr = res[k]['rows']; agg = {}
        for r in rr: agg.setdefault(r['f_kHz'], []).append(max(r['fit1_near_rim'], r['fit2_near_rim']))
        res[k]['max_over_orders_near_rim'] = {f'{f:.1f}': max(v) for f, v in sorted(agg.items())}
        print(k, res[k]['tag'], 'R', res[k]['R_m'], {f: f'{v:.1e}' for f, v in res[k]['max_over_orders_near_rim'].items()}, flush=True)
    from examples.dsm_holdout4 import RES
    RES.mkdir(parents=True, exist_ok=True); (RES/'nearfield_gap.json').write_text(json.dumps(res, indent=1)); return res


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'build20': print(build20(int(a[1]) if len(a) > 1 else 2), flush=True)
    else: estimate()
