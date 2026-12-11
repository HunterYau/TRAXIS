"""Step 4 (g): free (unbonded) PZT disk with the current material values (NCE51, 7 mm x 0.2 mm) vs the STEMINC
SMD07T02S412 datasheet: 3 nF +/- 15 % at 1 kHz, radial resonance 300 +/- 10 kHz. No tuning.

Body: the conforming Q5 x Qz disk used in the slab (full disk, C2 actuator patch), all faces free.
  capacitance (1 kHz ~ quasi-static, f/f_r ~ 3e-3):  C_T = C_S + g' K_s^-1 g  (rigid modes removed by a 3-2-1 support)
  radial resonance f_r: short-circuit eigenproblem K_s phi = w^2 M phi; the fundamental radial mode is the lowest
  mode with electrode coupling |g.phi| (only axisymmetric modes couple). Antiresonance f_a from the open-circuit
  operator K_s + g g'/C_S (exact, Sherman-Morrison on the shift-invert solve); k_eff^2 = 1 - (f_r/f_a)^2.
K_s = K + B D^-1 B' (short-circuit, interior potential condensed) is applied through the augmented system
[[K - s M, B], [B', -D]], never formed. Also: in-rim rings 2 -> 3 and through-thickness order 3 -> 5.
python -m examples.q5_step4_datasheet
"""
import json
import sys
import math
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu

DOCS = Path('docs/research-results/q5-step4')


def disk(n_in, z_order, pm):
    from traxis.pzt_aniso import assemble
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import ORDER, build_mesh, conforming_disk
    patch = dict(c=(.01, .01), R=.0035, P=.005, n_in=n_in, n_out=2, grade=1.5); mesh = build_mesh(.02, .0025, .003175, [patch])
    g = DiskGeometry((.01, .01), .0035, .0002, 'top', 1); bm = conforming_disk(mesh, patch, g, 'full', z_order)
    a = assemble(bm, pm, ORDER, z_order); n = len(bm.points_m); z = bm.points_m[:, 2]; T = .0002
    lower = np.flatnonzero(abs(z) < 1e-9*T); upper = np.flatnonzero(abs(z-T) < 1e-9*T); inside = np.setdiff1d(np.arange(n), np.r_[lower, upper])
    K, M = a.stiffness.tocsc(), a.mass.tocsc(); B = a.coupling.tocsc(); D = a.dielectric.tocsc()
    Dii = D[inside][:, inside].tocsc(); Bi = B[:, inside].tocsc()
    psi = np.zeros(n); psi[upper] = 1.; psi[inside] = -splu(Dii).solve(D[inside][:, upper]@np.ones(len(upper)))
    cap = float(psi@(D@psi)); gv = np.asarray(B@psi).ravel()*g.poling_sign
    return dict(K=K, M=M, B=Bi, D=Dii, g=gv, cap=cap, pts=bm.points_m, n=n, lower=lower)


def free_capacitance(b):
    p = b['pts']; n = b['n']; lo = b['lower']; R = .0035
    c0 = lo[np.argmin(np.hypot(p[lo, 0], p[lo, 1]))]; cx = lo[np.argmin(np.hypot(p[lo, 0]-R, p[lo, 1]))]; cy = lo[np.argmin(np.hypot(p[lo, 0], p[lo, 1]-R))]
    fix = [c0, n+c0, 2*n+c0, n+cx, 2*n+cx, 2*n+cy]; keep = np.setdiff1d(np.arange(3*n), fix)
    K = b['K'][keep][:, keep]; Bk = b['B'][keep]; nd = b['D'].shape[0]
    A = sparse.bmat([[K, Bk], [Bk.T, -b['D']]]).tocsc(); x = splu(A).solve(np.r_[b['g'][keep], np.zeros(nd)])[:len(keep)]
    return b['cap']+float(b['g'][keep]@x)


def modes(b, f_shift=150e3, k=60, open_circuit=False):
    nu = b['K'].shape[0]; nd = b['D'].shape[0]; s = (2*math.pi*f_shift)**2
    A = sparse.bmat([[b['K']-s*b['M'], b['B']], [b['B'].T, -b['D']]]).tocsc(); lu = splu(A); z = np.zeros(nd)
    g = b['g']; y = lu.solve(np.r_[g, z])[:nu]; denom = b['cap']+g@y            # Sherman-Morrison for + g g'/C
    def solve(r):
        x = lu.solve(np.r_[r, z])[:nu]
        return x-y*(g@x)/denom if open_circuit else x
    dlu = splu(b['D'])
    def Ks(v):
        f = b['K']@v+b['B']@dlu.solve(b['B'].T@v)
        return f+g*(g@v)/b['cap'] if open_circuit else f
    w, V = eigsh(LinearOperator((nu, nu), matvec=Ks, dtype=float), k=k, M=b['M'], sigma=s,
                 OPinv=LinearOperator((nu, nu), matvec=solve, dtype=float), which='LM')
    o = np.argsort(w); w, V = w[o], V[:, o]; f = np.sqrt(np.maximum(w, 0))/(2*math.pi)
    cpl = np.array([abs(g@V[:, i])/math.sqrt(V[:, i]@(b['M']@V[:, i])) for i in range(len(w))])
    return f, cpl, V


def main():
    from traxis.material_config import pzt_material
    from traxis.peak_monitor import PeakMonitor
    name = sys.argv[1] if len(sys.argv) > 1 else None
    pm, log = pzt_material(name); spec = json.loads(Path('configs/pzt/steminc-smd07t02s412.json').read_text()); res = dict(material=log, cases={})
    meshes = [tuple(int(x) for x in m.split('x')) for m in sys.argv[2].split(',')] if len(sys.argv) > 2 else ((2, 3), (3, 3), (2, 5))
    for n_in, zo in meshes:
        mon = PeakMonitor().__enter__()
        t0 = time.perf_counter(); b = disk(n_in, zo, pm); CT = free_capacitance(b)
        fr, cr, Vr = modes(b); fa, ca, Va = modes(b, open_circuit=True)
        mon.__exit__(None, None, None)
        strong = cr > .05*cr.max(); i = int(np.flatnonzero(strong)[0])               # lowest electrically coupled mode
        mac = [abs(Va[:, j]@(b['M']@Vr[:, i]))**2/((Va[:, j]@(b['M']@Va[:, j]))*(Vr[:, i]@(b['M']@Vr[:, i]))) for j in range(Va.shape[1])]
        j = int(np.argmax(mac))                                                         # same mode shape, open circuit
        case = dict(dofs=3*b['n'], clamped_capacitance_nf=b['cap']*1e9, free_capacitance_nf=CT*1e9,
                    radial_resonance_khz=float(fr[i]/1e3), radial_antiresonance_khz=float(fa[j]/1e3), antiresonance_mode_mac=float(mac[j]), modes_window_khz=[float(fr[0]/1e3), float(fr[-1]/1e3)],
                    k_eff=float(math.sqrt(max(0., 1-(fr[i]/fa[j])**2))),
                    modes_khz_coupling=[[float(x/1e3), float(c/cr.max())] for x, c in zip(fr, cr)], wall_s=time.perf_counter()-t0, **mon.peaks())
        res['cases'][f'n_in={n_in}, z_order={zo}'] = case
        print(n_in, zo, {k: v for k, v in case.items() if k != 'modes_khz_coupling'}, flush=True)
    c = res['cases']['n_in=2, z_order=3']; C0, ct = spec['device_capacitance_f']*1e9, spec['device_capacitance_relative_tolerance']
    f0, ft = spec['nominal_radial_resonance_hz']/1e3, spec['radial_resonance_tolerance_hz']/1e3
    res['verdict'] = dict(capacitance=dict(model_nf=c['free_capacitance_nf'], datasheet_nf=C0, band_nf=[C0*(1-ct), C0*(1+ct)],
                                           deviation=c['free_capacitance_nf']/C0-1, pass_=bool(abs(c['free_capacitance_nf']/C0-1) <= ct)),
                          radial_resonance=dict(model_khz=c['radial_resonance_khz'], datasheet_khz=f0, band_khz=[f0-ft, f0+ft],
                                                deviation_khz=c['radial_resonance_khz']-f0, pass_=bool(abs(c['radial_resonance_khz']-f0) <= ft)))
    print(json.dumps(res['verdict'], indent=1)); DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS/(f'datasheet_check_{name}.json' if name else 'datasheet_check.json')).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
