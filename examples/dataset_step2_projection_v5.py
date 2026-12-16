"""Amendment 5: queue projection and C: cache estimate (writes docs/research-results/dataset-step2/fd_pilot_v5.json).

python -m examples.dataset_step2_projection_v5

Times: the amendment 4 projection (fd_pilot_v4.json, PARDISO pilot measurements) scaled by the bin count per task:
tables / C2 / C4 C5 C7 C8 / Diligent x 404/202 (Diligent 289/145 at the 340 kHz rule; 2.0 used for both, conservative),
C9 x 405/202, tolerance grid x 404/51 (amendment 4 ran every 4th 450 us bin), check (b) unchanged (already 900 us).
Wandowski: this session's 3000-step GPU pilots (build + steps x measured s/step). Cache: measured order-file sizes.
"""
import json
import math
import shutil

from examples.dataset_step2_axisym import DOCS, jdump

NOFIELD_202 = .19e6           # measured: order file without fit-node fields, 202 bins (T1, T2, residuals, diagnostics)
FIELD_ORDER_404 = 2*10.24e6   # measured 10.24 MB of Xh + Xs at 202 bins (complex64)
CHECKB_ORDER = .07e6          # measured ACC/A0_rf900 order files


def main():
    from examples.dataset_step2_fd_diligent import shape_args
    from examples.dataset_step2_queue import C2_SHAPES, NOMINAL, tasks, tol_shapes
    from examples.dataset_step2_wandowski import RUNS, WDIR
    v4 = json.loads((DOCS/'fd_pilot_v4.json').read_text()); p4 = v4['projection']; proj = {}; factors = {}
    for n, _ in tasks(1):
        if n.startswith('checkb'): f = 1.
        elif n.startswith('tol_'): f = 404/51
        elif n == 'C9_wrap': f = 405/202
        elif n in ('diligent_analyse', 'tolerance_report'): f = 1.
        elif n.startswith('wandowski'): continue
        else: f = 2.
        proj[n] = p4[n]*f; factors[n] = f
    wand = {}
    for w, c in RUNS.items():
        m = json.loads((WDIR/f'pilot_{w}.json').read_text()); steps = math.ceil(c['rec']/m['dt_s'])
        build = m['total_s']-m['wall_s']; s = build+steps*m['s_per_step']
        proj[f'wandowski_{w}'] = s
        wand[w] = dict(dofs=m['solver']['dofs'], dt_s=m['dt_s'], steps=steps, s_per_step=m['s_per_step'], build_s=build, projected_s=s,
                       peak_device_GB=m.get('peak_device_used_bytes', 0)/1e9, peak_rss_GB=m.get('peak_rss_bytes', 0)/1e9)
    proj['wandowski_analyse'] = 60.
    order = [n for n, _ in tasks(1)]; proj = {n: proj[n] for n in order}
    # cache: orders per task
    N = lambda D, d: math.ceil(v4['projection_basis']['N30']*D/30); per = 2*NOFIELD_202     # pilot basis (tables not yet run)
    tab = sum(N(D, d)+4 for D, d in NOMINAL); c2 = sum(N(D, d)+1 for D, d in C2_SHAPES); tol = sum(N(D0, d0)+1 for D0, d0, _, _ in tol_shapes())
    dil = 0           # Diligent: N = N30 x D/30 x f_rule/468.9 kHz (amendment 4 basis), orders N + 4, size scaled by its bin count
    for which in ('exp', 'fe'):
        for D, d, T, bins, jf, rule in shape_args(which):
            dil += (math.ceil(v4['projection_basis']['N30']*D/30*rule/468.89e3)+4)*(len(bins)+len(jf))/404
    c9_fields = 2*4*2*FIELD_ORDER_404
    cache = dict(nominal_table_orders=tab, C2_orders=c2, tolerance_orders=tol, diligent_orders_equiv404=round(dil), C4_C5_C7_C8_orders_upper=40,
                 order_file_MB_404=per/1e6, C9_field_files=16, C9_fields_GB=c9_fields/1e9, checkb_GB=4*40*CHECKB_ORDER/1e9,
                 wandowski_GB=.01)
    cache['total_GB'] = ((tab+c2+tol+dil+40)*per+c9_fields+4*40*CHECKB_ORDER)/1e9+.01
    free = shutil.disk_usage('C:/').free; cache.update(C_free_now_GB=free/1e9, C_free_after_GB=free/1e9-cache['total_GB'],
                                                         C_free_after_if_pagefile_grows_4GB=free/1e9-cache['total_GB']-4)
    cache['fits_with_10GB_free'] = cache['C_free_after_if_pagefile_grows_4GB'] >= 10
    out = dict(v4, projection=proj, projection_factors=factors, wandowski=wand, cache=cache,
               projection_basis=dict(v4['projection_basis'], amendment5=__doc__.strip()))
    jdump(DOCS/'fd_pilot_v5.json', out)
    groups = dict(checkb=[n for n in proj if n.startswith('checkb')], tables=[n for n in proj if n.startswith('table_')],
                  C2=[n for n in proj if n.startswith('C2_')], C5_C4_C7_C8_C9=['C5_40x2', 'tables_C4_C7_C8', 'C9_wrap'],
                  diligent=[n for n in proj if n.startswith('diligent')], tolerance=[n for n in proj if n.startswith('tol')],
                  wandowski=[n for n in proj if n.startswith('wandowski')])
    for g, ns in groups.items(): print(f'{g:16s} {sum(proj[n] for n in ns)/3600:6.2f} h')
    print(f'TOTAL            {sum(proj.values())/3600:6.2f} h'); print(json.dumps(cache, indent=1)); print(json.dumps(wand, indent=1))


if __name__ == '__main__':
    main()
