import math, sys, numpy as np
from examples import dsm_wall_tables as wt, dsm_assemble as da
from examples.dsm_stage1 import DT0
from traxis import dsm_edge as de, dsm_method as dmm, dsm_walls as dw
bi = int(sys.argv[1]); T, _ = da.load_table(); c = wt.CFG['free']
pc = dmm.plate_cells(); cell = de.EdgeCell(pc); f = da.BINS[bi]; wv = dmm.Waves(pc, f, DT0); nT = wt.n_table(T[bi])
rb = de.RBin(dict(np.load(f'outputs/dsm/edge/R_{bi:03d}.npz')), de.tabulate_imag(pc, f, DT0, cell), cell, wv, DT0)
rb.set_poles(de.edge_poles(cell, wv, DT0))
wp = dw.WallPaths(c['pos']['B'], c['pos']['B'], c['L'][0], c['L'][1], 1.52, nT); wp.kall = [float(x) for x in wv.k]
k = wv.k
for D, xw, yw, gap in [p for p in wp.paths if p[1] and p[2]][:0]+sorted([p for p in wp.paths if p[1] and p[2]], key=lambda p: -len(p[1])-len(p[2]))[:3]+[p for p in wp.paths if p[1] and p[2]][:2]:
    for i in (0, 2):
        alpha, wq = wp.contour(xw, yw, k[i], 2., D, 128, gap=gap); nseg = int((alpha.imag == 0).sum())
        nop = np.zeros(len(alpha), bool); nop[abs(alpha.imag) > 0] = True
        res = wp._propagate(xw, yw, k, rb, alpha, i, nop)
        amp = sum(np.abs(a*np.exp(1j*ph)) for a, tj, beta, ph in res)          # |integrand| (order 0, all final types)
        seg, leg = amp[:nseg], amp[nseg:]
        Iseg = abs(sum((a*np.exp(1j*ph)*wq)[:nseg].sum() for a, tj, beta, ph in res)); Ileg = abs(sum((a*np.exp(1j*ph)*wq)[nseg:].sum() for a, tj, beta, ph in res))
        print(f'D {D:.2f} {"".join(xw)}|{"".join(yw)} wave {i}: max|integrand| real {seg.max():.3g} legs {leg.max():.3g}; |int| real {Iseg:.3g} legs {Ileg:.3g}; max|amp| {max(np.abs(a).max() for a, *_ in res):.3g} max Im(ph) {max(ph.imag.max() for *_, ph in res):.3g}')
