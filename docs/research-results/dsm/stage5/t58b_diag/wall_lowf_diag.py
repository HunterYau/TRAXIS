import math, sys, numpy as np
from examples import dsm_wall_tables as wt, dsm_assemble as da
from examples.dsm_stage1 import DT0
from traxis import dsm_edge as de, dsm_method as dmm, dsm_walls as dw
bi = int(sys.argv[1]); nap = float(sys.argv[2]) if len(sys.argv) > 2 else 2.
T, _ = da.load_table(); c = wt.CFG['free']; q = wt.part_specs('free')[0]
pc = dmm.plate_cells(); cell = de.EdgeCell(pc); f = da.BINS[bi]; wv = dmm.Waves(pc, f, DT0); nT = wt.n_table(T[bi])
rb = de.RBin(dict(np.load(f'outputs/dsm/edge/R_{bi:03d}.npz')), de.tabulate_imag(pc, f, DT0, cell), cell, wv, DT0)
rb.set_poles(de.edge_poles(cell, wv, DT0)); cg = wt.cg_A0(pc, f, DT0)
def w1(D, i):
    if i != 1: return 1. if D <= q['D_s'] else 0.
    tau = D/cg
    return 1. if tau <= q['tau1'] else 0. if tau >= q['tau2'] else math.cos(.5*math.pi*(tau-q['tau1'])/(q['tau2']-q['tau1']))**2
Dmax = max(q['D_s'], cg*q['tau2'])
wp = dw.WallPaths(c['pos']['B'], c['pos']['B'], c['L'][0], c['L'][1], Dmax, nT)
def build(paths):
    M = np.zeros((nT+1, 2, 3, nT+1, 2, 3), complex)
    for i in range(3):
        cols = [(n, fm) for n in range(nT+1) for fm in (0, 1) if not (n == 0 and fm == 1)]
        b = np.zeros((len(cols), nT+1, 2, 3), complex)
        for j, (n, fm) in enumerate(cols): b[j, n, fm, i] = 1.
        a = wp.apply(b, wv.k, rb, [nT]*3, chunk=20000, path_weight=w1, nalpha_per=nap, paths=paths)
        for j, (n, fm) in enumerate(cols): M[:, :, :, n, fm, i] = a[j]
    return M
def rho(M, waves=(0, 2)):
    n = nT+1; TM = np.einsum('mij,mfjngk->mfingk', T[bi, :n], M); K = np.zeros((n, 2, 3), bool)
    for i in waves: K[:, :, i] = True
    K[0, 1, :] = False; idx = np.flatnonzero(K.ravel()); A = TM.reshape(n*6, n*6)[np.ix_(idx, idx)]
    return np.abs(np.linalg.eigvals(A)).max(), np.abs(A).max()
one = [p for p in wp.paths if not (p[1] and p[2])]; cor = [p for p in wp.paths if p[1] and p[2]]
print(f'bin {bi} f {f/1e3:.1f} kHz nT {nT} k {np.round(np.abs(wv.k), 1)} paths one-axis {len(one)} corner {len(cor)} nalpha_per {nap}')
Ma = build(one); Mc = build(cor); Ms = np.load(f'outputs/dsm/walls/free_B_B/M_{bi:03d}.npy')
for name, M in (('one-axis', Ma), ('corner', Mc), ('all (rebuilt)', Ma+Mc), ('stored', Ms)):
    print(f'{name:14s} rho S0SH0 {rho(M)[0]:.3g} max|TM| {rho(M)[1]:.3g}  rho A0 {rho(M, (1,))[0]:.3g}  rho all {rho(M, (0, 1, 2))[0]:.3g}')
# per-path contribution magnitude of low-order S0/SH0 entries (n,m <= 2)
sl = (slice(0, 3), slice(None), slice(None), slice(0, 3), slice(None), [0, 2])
big = []
for p in cor:
    Mp = build([p]); big.append((float(np.abs(Mp[sl]).max()), p[0], ''.join(p[1]), ''.join(p[2])))
big.sort(reverse=True); print('largest corner paths, low-order S0/SH0 |M|:', big[:6])
print('one-axis low-order |M| max', float(np.abs(Ma[sl]).max()))
