"""Phase 4 measurements (small tests only; plan inputs, no plate propagation).

1. 3-D Q5 GLL matrix-free action on small structured slabs (existing gpu_tensor
   kernel, device-only timing) + the central-difference vector update.
2. True CD stable step of those slabs by power iteration (vs the kernel's
   Gershgorin bound).
3. Stable step of the existing attach_disk PZT body (P1 tetrahedra, consistent
   mass, real NCE51 profile, open circuit) on a small host.
4. Q5 GLL step estimate for a 0.2 mm PZT element using a Christoffel-speed proxy.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from traxis.config import Material, Plate
from traxis.gpu_tensor import build_gpu_tensor, make_layout

ROOT = Path(__file__).resolve().parents[1]


def slab(h, cells_xy=50, order=5):
    import cupy as cp
    plate = Plate(cells_xy*h, cells_xy*h, .003175)
    layout = make_layout(plate, (cells_xy, cells_xy, 2), order, max_device_mib=4096, max_host_mib=2048)
    print(f'ESTIMATE slab h={h*1e3} mm: vector dofs {layout.screen["vector_dofs"]:,}, device screen {layout.screen["device_storage_screen_mib"]:.0f} MiB', flush=True)
    system = build_gpu_tensor(layout, Material()); st = system.stiffness.storage
    n = layout.screen['vector_dofs']; rng = np.random.default_rng(0); x = cp.asarray(rng.random(n)); y = cp.empty(n)
    st._kernel(x, y, 1., st.ne); cp.cuda.Device().synchronize()
    reps = 30; t0 = time.perf_counter()
    for _ in range(reps): y.fill(0.); st._kernel(x, y, 1., st.ne)
    cp.cuda.Device().synchronize(); action = (time.perf_counter()-t0)/reps
    minv = cp.asarray(1/system.mass_diagonal); old = cp.zeros(n); u = cp.asarray(rng.random(n)); f = cp.zeros(n); c = 1e-16*minv
    t0 = time.perf_counter()
    for _ in range(reps): new = 2*u-old+c*(f-y)
    cp.cuda.Device().synchronize(); update = (time.perf_counter()-t0)/reps
    s = cp.asarray(1/np.sqrt(system.mass_diagonal)); v = cp.asarray(rng.random(n)-.5); lam = 0.
    for _ in range(200):
        w = cp.empty(n); w.fill(0.); st._kernel(s*v, w, 1., st.ne); w *= s; lam = float(cp.linalg.norm(w)/cp.linalg.norm(v)); v = w/cp.linalg.norm(w)
    dt_true = 2/np.sqrt(lam*1.02); mem = cp.get_default_memory_pool().used_bytes()
    out = dict(h_m=h, order=order, cells=[cells_xy, cells_xy, 2], vector_dofs=n, action_s=action, cd_update_s=update,
               ns_per_dof_step=(action+update)/n*1e9, stable_dt_power_s=dt_true, stable_dt_gershgorin_s=system.stable_dt_s,
               device_pool_bytes=int(mem), device='RTX 3060 Ti')
    del system, st; cp.get_default_memory_pool().free_all_blocks(); return out


def pzt_body_dt():
    from traxis.piezoelectric import PiezoMaterial, read_profile
    from traxis.pzt_body import attach_disk
    from traxis.pzt_receiver import DiskGeometry
    from scipy.linalg import eigh
    cfg = json.loads((ROOT/'configs/research/defect-h100-two-mesh.json').read_text())
    pm = PiezoMaterial.from_profile(read_profile(ROOT/cfg['material_profile']))
    plate = Plate(.02, .02, .003175); layout = make_layout(plate, (8, 8, 2), 5)
    out = {}
    for layers in (2, 3):
        att = attach_disk(layout, pm, DiskGeometry((.01, .01), .0035, .0002, 'top', 1), layers=layers)
        # Body-internal modes with the bonded face held (free body DOFs only): this lambda_max is a
        # LOWER bound on the coupled system's, so the step below is an UPPER bound on the true limit.
        free = np.flatnonzero(np.asarray(att.indices) >= layout.screen['vector_dofs'])
        K, M = np.asarray(att.stiffness)[np.ix_(free, free)], np.asarray(att.mass)[np.ix_(free, free)]
        lam = eigh(K, M, eigvals_only=True, subset_by_index=[len(K)-1, len(K)-1])[0]
        out[f'P1_tet_layers_{layers}'] = dict(free_body_dofs=len(free), stable_dt_cd_upper_bound_s=2/np.sqrt(lam), element_thickness_m=.0002/layers)
    c, e, eps = pm.stress_charge; cD = c+e.T@np.linalg.solve(eps, e)   # stiffened (open-circuit) moduli
    rho = pm.density_kg_m3; speeds = []
    for n_ in np.eye(3):
        G = np.zeros((3, 3)); idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
        for i in range(3):
            for k in range(3):
                G[i, k] = sum(cD[idx[i, j], idx[k, l]]*n_[j]*n_[l] for j in range(3) for l in range(3))
        speeds.append(np.sqrt(np.linalg.eigvalsh(G).max()/rho))
    out['pzt_max_speed_stiffened_m_s'] = float(max(speeds)); out['density_kg_m3'] = float(rho)
    return out


if __name__ == '__main__':
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True); res = dict(slabs=[])
    for h in (.0025, .002):
        r = slab(h); res['slabs'].append(r); print(json.dumps(r), flush=True)
    res['pzt'] = pzt_body_dt(); print(json.dumps(res['pzt']), flush=True)
    # Q5 GLL PZT proxy: CD dt scales with (min GLL spacing / max wave speed); calibrated on the
    # measured 3-D aluminium slab (h=2.0 mm in-plane, 1.5875 mm layers through thickness).
    al = res['slabs'][-1]; gap_al = .1175*min(al['h_m'], .003175/2); cL_al = Material().bulk_speeds_m_s[0]
    k = al['stable_dt_power_s']*cL_al/gap_al
    res['q5_gll_pzt_estimate'] = {f'{n}_elements_through_0.2mm': k*.1175*(.0002/n)/res['pzt']['pzt_max_speed_stiffened_m_s'] for n in (1, 2)}
    res['calibration_factor_dt_c_over_gap'] = k
    (out_dir/'measurements.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res['q5_gll_pzt_estimate']))
