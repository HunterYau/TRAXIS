"""DSM Stage 1 (docs/dsm-stage1-protocol.md): safe two-defect gap from evanescent Lamb/SH waves, and short timing/memory
runs of candidate test plates.
python -m examples.dsm_stage1 gap | probe <L_mm> <variant> [--steps 300] | layout"""
import json, math, sys, time
from pathlib import Path
import numpy as np

RES = Path('docs/research-results/dsm/stage1'); OUT = Path('outputs/dsm/stage1')
EPS = 1e-3


def jdump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def gap():
    """Smallest decay rate kappa(f) = min |Im k| of the non-propagating Bloch waves (Lamb and SH) of a fine healthy cell:
    h = 0.5 mm, order 5, z edges [0, 1, 2, 2.5875, 3.175] mm (refined through the thickness; the recess floor 2 mm is a node
    plane as in the 40x2 table cell), plate material of the 3D model."""
    from traxis import axisym_waves as aw
    from traxis.material_config import plate_material
    m, _ = plate_material(); E, nu, rho = m.young_pa, m.poisson, m.density_kg_m3
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu)); T = 3.175e-3
    rows = {}
    for tag, h, ze in (('fine', .5e-3, [0, 1e-3, 2e-3, 2.5875e-3, T]), ('coarse', 1e-3, [0, 2e-3, T])):
        cells = {k: aw.cell(5, h, ze, lam, mu, rho, k) for k in ('lamb', 'sh')}
        f = np.r_[np.arange(20e3, 470e3+1, 5e3)]; out = []
        for fi in f:
            ms = aw.ModeSet(cells, h, float(fi), 1e-12)
            ev = [(abs(k.imag), k, ms.kind[i]) for i, k in enumerate(ms.k) if not ms.prop[i]]
            ev.sort(key=lambda x: x[0]); kap, k, kind = ev[0]
            props = {ms.labels[i]: float(ms.k[i].real) for i in range(len(ms.k)) if ms.prop[i]}
            out.append(dict(f_hz=float(fi), kappa=float(kap), k=[k.real, k.imag], kind=kind, r_nf_m=math.log(1/EPS)/kap,
                            next=[[float(x[0]), x[2]] for x in ev[1:4]], propagating=props))
        rows[tag] = out
    fine = rows['fine']; f = np.array([r['f_hz'] for r in fine]); rnf = np.array([r['r_nf_m'] for r in fine])
    # check: A0 near-field companion k = i k_A0 at low f (thin-plate theory) and SH1 cut-off decay
    cT = math.sqrt(mu/rho); D = E*T**3/(12*(1-nu**2))
    kb = lambda fi: (rho*T*(2*math.pi*fi)**2/D)**.25
    chk = dict(kirchhoff_flexural_k_20k=kb(20e3), cell_kappa_20k=fine[0]['kappa'],
               sh1_cutoff_hz=cT/(2*T), sh1_kappa_470k_theory=math.sqrt((math.pi/T)**2-(2*math.pi*470e3/cT)**2))
    design = float(rnf[f >= 40e3].max()); fdes = float(f[f >= 40e3][np.argmax(rnf[f >= 40e3])])
    g = 2*design; g_safe = 5e-3*math.ceil(g/5e-3-1e-9)+10e-3
    dev = max(abs(a['kappa']-b['kappa'])/a['kappa'] for a, b in zip(rows['fine'], rows['coarse']))
    res = dict(eps=EPS, rule='r_nf = ln(1/eps)/kappa; g = 2 r_nf (both near-field zones disjoint); g_safe = ceil5mm(g) + 10 mm',
               design_r_nf_m=design, design_f_hz=fdes, r_nf_20k_m=float(rnf[0]), g_m=g, g_safe_m=g_safe,
               fine_vs_coarse_kappa_max_rel=dev, theory_checks=chk, rows=rows)
    jdump(RES/'gap.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1))
    for r in fine[::6]: print(f"{r['f_hz']/1e3:6.0f} kHz kappa {r['kappa']:8.1f} 1/m ({r['kind']}) r_nf {r['r_nf_m']*1e3:6.1f} mm  k={r['k'][0]:.1f}{r['k'][1]:+.1f}i")


# ------------------------------------------------------------------------------------------------ layout and probes
R40 = dict(R=.020, depth=.002, P=.025, n_in=4, n_out=6)        # 40 x 2 mm recess patch (smoke-tested: CD stable 6.92 ns)
PZT8 = {'P1': (40, 40), 'P2': (250, 40), 'P3': (460, 40), 'P4': (460, 250), 'P5': (460, 460), 'P6': (250, 460), 'P7': (40, 460), 'P8': (40, 250)}
REC500 = {'A': (180, 300), 'B': (300, 150)}                     # mm; single-defect position = B
RING_R = (.025, .030, .035); RING_HW = .0006; DECIM = 54; DT0 = 4.6118600513066685e-09
RECORD_STEPS = 97575                                            # 450 us at dt0 (Stage B)


def snap(v, g=2.5):
    return round(v/g)*g


def layout(L_mm):
    """500 mm: the real 8-PZT layout and recesses A, B. Other sizes (scaling probes only): the same pattern scaled to L, snapped
    to the 2.5 mm grid."""
    s = L_mm/500.
    pz = {k: (snap(x*s), snap(y*s)) for k, (x, y) in PZT8.items()}; rc = {k: (snap(x*s), snap(y*s)) for k, (x, y) in REC500.items()}
    return pz, rc


def images(c, L):
    x, y = c
    return [(x, y), (y, x), (L-x, y), (x, L-y), (L-x, L-y), (L-y, x), (y, L-x), (L-y, L-x)]


def map_positions(L_mm, rc):
    """Centres where the healthy maps are recorded: the 8 square-symmetry images of each recess centre (symmetry rotation,
    stage 4f), duplicates removed."""
    out = []
    for k, c in rc.items():
        for j, q in enumerate(images(c, L_mm)):
            if all(abs(q[0]-o[1][0]) > 1e-9 or abs(q[1]-o[1][1]) > 1e-9 for o in out): out.append((f'{k}{j}', q))
    return out


def plate(L_mm):
    from traxis import dsm_plate as dp
    pz, rc = layout(L_mm)
    recs = [dict(id=k, c=(x/1e3, y/1e3), **R40) for k, (x, y) in rc.items()]
    return dp.build_mesh(L_mm/1e3, {k: (x/1e3, y/1e3) for k, (x, y) in pz.items()}, recs, interface_z=R40['depth'])


def resources():
    import psutil, shutil, subprocess
    v = psutil.virtual_memory(); sw = psutil.swap_memory(); du = shutil.disk_usage('C:/')
    g = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split(',')
    return dict(ram_available_gb=v.available/1e9, swap_used_gb=sw.used/1e9, disk_c_free_gb=du.free/1e9, gpu_used_mib=float(g[0]), gpu_free_mib=float(g[1]))


def probe(L_mm, variant, steps, tx='P1'):
    """One short run in this process: phase RAM peaks, device peak (whole card, display included), s/step after capture."""
    import gc, psutil
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config
    from traxis import dsm_plate as dp, dsm_maps as dm
    from traxis.peak_monitor import PeakMonitor
    L_mm = float(L_mm); steps = int(steps); tag = f'L{L_mm:g}_{variant}_{tx}_{steps}'
    removed = {'healthy': (), 'healthymap': (), 'single': ('B',), 'two': ('A', 'B')}[variant]
    res = dict(L_mm=L_mm, variant=variant, transmitter=tx, removed=removed, steps=steps, before=resources()); ph = {}
    t0 = time.perf_counter(); import threading; avail = [psutil.virtual_memory().available, psutil.virtual_memory().available]; stop = threading.Event()

    def watch():                                    # system-wide available RAM (the guard's quantity) and process private commit
        while not stop.wait(.2):
            avail[1] = min(avail[1], psutil.virtual_memory().available)
    threading.Thread(target=watch, daemon=True).start()
    with PeakMonitor(interval_s=.2) as mon:
        mesh = plate(L_mm); ph['mesh'] = dict(rss_gb=psutil.Process().memory_info().rss/1e9, s=time.perf_counter()-t0)
        b = dp.build_cpu(mesh, tx, removed); ph['cpu'] = dict(rss_gb=psutil.Process().memory_info().rss/1e9, s=time.perf_counter()-t0)
        solver, info = dp.host_and_solver(b, dataset_config()); act = b.ids.index(tx); ids = list(b.ids); b = None; gc.collect()
        ph['solver'] = dict(rss_gb=psutil.Process().memory_info().rss/1e9, s=time.perf_counter()-t0, peak_rss_gb=mon.rss/1e9)
        spec = None
        if variant == 'healthymap':
            pos = map_positions(L_mm, layout(L_mm)[1]); nodes = np.unique(np.concatenate([dp.surface_ring_nodes(mesh, (q[0]/1e3, q[1]/1e3), RING_R, RING_HW) for _, q in pos]))
            spec = dict(nodes=nodes, ns=len(mesh.points), decimation=DECIM, path=OUT/'probe'/f'{tag}_map.npy')
            res['map'] = dict(positions=len(pos), nodes=int(len(nodes)), channels=int(3*len(nodes)),
                              bytes_full_record=int(4*3*len(nodes)*(RECORD_STEPS//DECIM+dm.tail_samples(dm.design(DT0, DECIM)[0], DT0, DECIM))))
        mesh = None; gc.collect()
        r = dm.run_coupled(solver, DT0, steps, actuator=act, map_spec=spec, residual_check_every=0)
        n = solver.n; mem = r.metadata['solver'].get('engine_memory'); del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    pk = mon.peaks(); stop.set(); mi = psutil.Process().memory_info()
    res['available_drop_gb'] = (avail[0]-avail[1])/1e9; res['peak_private_commit_gb'] = getattr(mi, 'peak_pagefile', 0)/1e9
    res.update(phases=ph, dofs=n, info={k: v for k, v in info.items()}, wall_s=r.wall_s, capture_s=r.metadata['solver'].get('capture_s'), eager_steps=r.metadata['solver'].get('eager_steps'),
               s_per_step=r.wall_s/steps, peak_rss_gb=pk['peak_rss_bytes']/1e9, lifetime_peak_gb=pk['process_lifetime_peak_bytes']/1e9,
               peak_device_used_gb=pk['peak_device_used_bytes']/1e9, peak_pool_gb=mon.pool/1e9, engine_memory=mem, total_s=time.perf_counter()-t0,
               projected_record_s=(time.perf_counter()-t0-r.wall_s)+r.wall_s/steps*RECORD_STEPS, max_residual=r.max_residual, ids=ids,
               volt_finite=bool(np.isfinite(r.volt).all()), after=resources())
    if spec is not None: (OUT/'probe'/f'{tag}_map.npy').unlink(missing_ok=True)
    jdump(RES/'probes'/f'{tag}.json', res); print(json.dumps({k: v for k, v in res.items() if k not in ('info',)}, default=str), flush=True)


def guarded(L_mm, variant, steps, est_peak_gb, tx='P1'):
    """Resource guards, then the probe in a fresh process."""
    import subprocess
    r = resources(); need = est_peak_gb+1.5
    why = []
    if r['ram_available_gb'] < need: why.append(f"RAM available {r['ram_available_gb']:.2f} GB < estimated peak {est_peak_gb:.2f} + 1.5 GB")
    if r['swap_used_gb'] >= 4: why.append(f"swap used {r['swap_used_gb']:.2f} GB >= 4 GB")
    if r['disk_c_free_gb'] < 11: why.append(f"C: free {r['disk_c_free_gb']:.1f} GB")
    print('resources', json.dumps(r), flush=True)
    if why: print('REFUSED', L_mm, variant, why, flush=True); return False
    rc = subprocess.run([sys.executable, '-m', 'examples.dsm_stage1', 'probe', str(L_mm), variant, str(steps), tx]).returncode
    return rc == 0



def layout_report():
    """Stage 1 layout checks and figure (500 mm)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    gapd = json.loads((RES/'gap.json').read_text()); g_safe = gapd['g_safe_m']*1e3; R = R40['R']*1e3
    pz, rc = layout(500); P = {k: np.array(v, float) for k, v in pz.items()}; C = {k: np.array(v, float) for k, v in rc.items()}
    dist = {f'{t}-{k}': float(np.linalg.norm(P[t]-C[k])) for t in P for k in C}
    out = dict(L_mm=500, pzts=pz, recesses=rc, single_defect='B', transmitters=dict(near='P2', far='P1'),
               recess=dict(diameter_mm=40, depth_mm=2, patch=R40), gap_safe_mm=g_safe,
               centre_distance_AB_mm=float(np.linalg.norm(C['A']-C['B'])), edge_gap_AB_mm=float(np.linalg.norm(C['A']-C['B'])-2*R),
               rim_to_plate_edge_mm={k: float(min(c.min(), 500-c.max())-R) for k, c in C.items()},
               rim_to_pzt_patch_mm={k: float(min(np.max(np.abs(c-p))-5 for p in P.values())-R) for k, c in C.items()},
               pzt_recess_centre_mm=dist, min_pzt_recess_centre_mm=min(dist.values()),
               map_positions=map_positions(500, rc), ring_radii_mm=[r*1e3 for r in RING_R], ring_half_width_mm=RING_HW*1e3, decimation=DECIM)
    out['checks'] = dict(edge_gap_ge_safe=out['edge_gap_AB_mm'] >= g_safe, rim_edge_ge_25=min(out['rim_to_plate_edge_mm'].values()) >= 25,
                         rim_pzt_ge_25=min(out['rim_to_pzt_patch_mm'].values()) >= 25, pzt_recess_ge_100=out['min_pzt_recess_centre_mm'] >= 100)
    jdump(RES/'layout.json', out); print(json.dumps({k: v for k, v in out.items() if k not in ('map_positions', 'pzt_recess_centre_mm')}, indent=1))
    fig, ax = plt.subplots(figsize=(6.4, 6.4), layout='constrained')
    ax.add_patch(plt.Rectangle((0, 0), 500, 500, fill=False, lw=1.2, ec='#333'))
    for k, p in P.items():
        ax.add_patch(plt.Circle(p, 3.5, color='#1f5fa8')); ax.annotate(k, p, xytext=(6, 6), textcoords='offset points', fontsize=8,
                                                                      fontweight='bold' if k in ('P1', 'P2') else None)
    for _, q in out['map_positions']: ax.add_patch(plt.Circle(q, 35, fill=False, lw=.6, ls=':', ec='#888'))
    for k, c in C.items():
        ax.add_patch(plt.Circle(c, R, color='#c0392b', alpha=.85)); ax.add_patch(plt.Circle(c, R+g_safe/2, fill=False, lw=.8, ls='--', ec='#c0392b'))
        ax.annotate(f'{k}' + (' (single)' if k == 'B' else ''), c, xytext=(0, -34), textcoords='offset points', ha='center', fontsize=8)
    ax.set(xlim=(-10, 510), ylim=(-10, 510), aspect='equal', xlabel='x (mm)', ylabel='y (mm)',
           title='DSM test plate 500 x 500 x 3.175 mm: PZTs, recesses 40 x 2 mm,\nhalf safe gap (dashed), map rings at symmetry images (dotted)')
    fig.savefig(RES/'layout.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'gap': gap()
    elif a[1] == 'probe': probe(a[2], a[3], a[4], *(a[5:6]))
    elif a[1] == 'layout': layout_report()
    elif a[1] == 'guarded': guarded(float(a[2]), a[3], int(a[4]), float(a[5]), *(a[6:7]))
