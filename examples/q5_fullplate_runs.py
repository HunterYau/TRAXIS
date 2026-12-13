"""Full-plate convergence runs (half model), current qualified FP64 code, no speed changes.

Plate: aluminium 500 x 500 x 3.175 mm, all edges free; half model about the PZT line (model y = plate y - 250 mm,
domain 500 x 250 mm, u_y = 0 on y = 0, no absorbing frame). PZT A (drive, 1 V impulse at t = 0) at x = 150 mm,
PZT B (open circuit, receiver) at x = 350 mm, both R 3.5 mm x 0.2 mm on the top face, NCE51, nominal 30 um salol bond
(json moduli, eta 0.02 centred dashpot at 175 kHz: ASSUMED), PZT damper off. Recess R 15 mm, depth 1.5 mm, bottom face,
centre x = 250 mm, flat layer interface at z = 1.5 mm. Meshes exactly as Step 5 (traxis.layout_slab):
  coarse h 2.5 mm, PZT patch P 5 / 2 / 2 / grade 1.5, recess patch P 17.5 / 3 / 4
  fine   h 2.0 mm, PZT patch P 6 / 2 / 3 / grade 1.5, recess patch P 18 / 4 / 5
Deterministic host kernel (plan: defect - healthy without atomic-order roundoff in the plate; GPU body CG still
atomic). Defect and healthy share each mesh (recess elements dropped / kept). Common dt for all four runs = min of
the four 0.9 x coupled limits; every run re-checks its own limit (policy 'raise'). Record 350 us, every step.
Record slot k = state u^(k+1) at t = (k+1) dt (traxis.record_time). Stored histories are impulse responses: an
intermediate only; every analysis uses band-limited bursts (exact convolution, traxis.record_time.burst_response).

Criteria (fixed before any full-plate result):
  G  coarse vs fine, defect / healthy / defect - healthy, all probe channels (S0 = mean top/bottom u_x, A0 = mean u_z)
     and the receiver voltage, 5-cycle Hann bursts 50-300 kHz: Phase 2 (windowed envelope < 2 %, phase < 0.02 periods,
     E1 arrival |d| < 0.05 periods), judged 100-300 kHz outside the 270/285 kHz receiver dip, in BOTH windows:
     (a) early: up to the first free-edge reflection at that channel (image sources, bulk-P speed, from the PZT A rim),
     (b) whole 350 us record. 50 kHz and the dip reported only.
  D4 pre-recess probe (x = 200 mm, top and bottom, every non-zero component), each mesh: band-limited
     |defect - healthy| < 1e-6 of the healthy burst peak for t < earliest bulk-P recess echo
     ((XR - R - (XA + R_pzt)) + (XR - R - x_pre)) / c_L, every burst frequency.
python -m examples.q5_fullplate_runs <plan|verify|test NAME|run NAMES|analyze>
"""
import gc
import hashlib
import json
import math
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings('ignore')
OUT = Path('outputs/q5-fullplate'); DOCS = Path('docs/research-results/q5-fullplate')
LX, LY, TH = .500, .250, .003175
XA, XR, XB, RR, DEPTH, RPZT, TPZT = .150, .250, .350, .015, .0015, .0035, .0002
T_REC = 350e-6
MESHES = {'coarse': dict(h=.0025, pzt=dict(P=.005, n_in=2, n_out=2, grade=1.5), recess=dict(P=.0175, n_in=3, n_out=4)),
          'fine': dict(h=.002, pzt=dict(P=.006, n_in=2, n_out=3, grade=1.5), recess=dict(P=.018, n_in=4, n_out=5))}
RUNS = {'C-D': ('coarse', True), 'C-H': ('coarse', False), 'F-D': ('fine', True), 'F-H': ('fine', False)}
# Speedup variants (off by default; the four RUNS above are the reference and are unchanged). name: (reference run, body mass)
VARIANTS = {'C-D-lumped': ('C-D', 'lumped'), 'C-H-lumped': ('C-H', 'lumped')}


def _spec(name):
    return RUNS[VARIANTS[name][0]] if name in VARIANTS else RUNS[name]


def _body_mass(name):
    return VARIANTS[name][1] if name in VARIANTS else 'consistent'
PROBES = {'pre x=200': (.200, 0.), 'post x=300': (.300, 0.), 'side x=250 y=20': (.250, .020), 'far x=250 y=120': (.250, .120),
          'beyond x=420': (.420, 0.)}
ACTUATOR, RECEIVERS, ELECTRICAL = 0, (1, 0), ('voltage', 'open')
BOND = dict(thickness_m=30e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3)
PZT, CG_ITERATIONS, RESIDUAL_EVERY = 'nce51', (50, 64), 1000
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3); DIP = (270e3, 285e3)
S5_FINE_STABLE = 5.1249e-9            # Step 5 fine layout coupled stable step (identical patches, bodies, bond)


def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if isinstance(a, (dict, list, tuple, str, int, float, bool)) or a is None: h.update(json.dumps(a, sort_keys=True, default=str).encode())
        else: a = np.ascontiguousarray(a); h.update(str((a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def config(name, plan=None):
    """The complete run configuration (everything the run depends on, besides code)."""
    mname, defect = _spec(name); m = MESHES[mname]
    c = dict(run=name, mesh=mname, defect=defect, plate=dict(Lx_m=LX, Ly_half_m=LY, thickness_m=TH, edges='free', symmetry='u_y = 0 on y = 0'),
             recess=dict(center_m=[XR, 0.], radius_m=RR, depth_m=DEPTH, face='bottom'), interface_z_m=DEPTH,
             pzts=[dict(name='A', center_m=[XA, 0.], radius_m=RPZT, thickness_m=TPZT, face='top', electrical=ELECTRICAL[0]),
                   dict(name='B', center_m=[XB, 0.], radius_m=RPZT, thickness_m=TPZT, face='top', electrical=ELECTRICAL[1])],
             pzt_material=PZT, bond=BOND, pzt_damper=None, frame=None,
             source=dict(actuator=ACTUATOR, waveform='unit impulse (1 V) at step 0, t = 0', amplitude_v=1.),
             receivers=list(RECEIVERS), probes={k: list(v) for k, v in PROBES.items()}, probe_faces=['top', 'bottom'],
             mesh_parameters=dict(h_m=m['h'], pzt_patch=m['pzt'], recess_patch=m['recess'], order=5, pzt_z_order=3),
             solver=dict(host_kernel='deterministic', cg_iterations=list(CG_ITERATIONS), residual_check_every=RESIDUAL_EVERY,
                         body_backend='gpu', precision='float64'),
             record=dict(duration_s=T_REC, sampling='every step', slot_time='(k+1) dt', outputs='probe displacements + electrode voltages'))
    if name in VARIANTS: c.update(reference_run=VARIANTS[name][0], pzt_body_mass=_body_mass(name))
    if plan is not None:
        dt = plan['common']['dt_s']; c['time'] = dict(dt_s=dt, steps=math.ceil(T_REC/dt), record_s=math.ceil(T_REC/dt)*dt)
    return c


def build_cpu(name, plan=None, body_mass=None):
    """Mesh, element subset, constraints, PZT bodies, probes (no GPU). The runs use exactly this function."""
    from traxis.conforming_bond import load_bond
    from traxis.layout_slab import build_mesh
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import build_body
    cfg = config(name, plan); mname, defect = _spec(name); m = MESHES[mname]
    pz = [dict(c=(x, 0.), R=RPZT, **m['pzt']) for x in (XA, XB)]
    mesh = build_mesh(LX, LY, m['h'], TH, pzt_patches=pz, recess=dict(c=(XR, 0.), R=RR, depth=DEPTH, **m['recess']))
    keep = ~mesh.recess_elements if defect else np.ones(len(mesh.elements), bool); ns = len(mesh.points)
    used = np.zeros(ns, bool); used[mesh.elements[keep].ravel()] = True; inert = ~used
    fixed = np.zeros(3*ns, bool); fixed[np.tile(inert, 3)] = True; fixed[ns+np.flatnonzero(abs(mesh.points[:, 1]) < 1e-12)] = True
    hm, hlog = plate_material(); pm, plog = pzt_material(PZT); bond = load_bond(log=None, **BOND)
    first = 3*ns; bodies = []
    for p, e in zip(mesh.patches, ELECTRICAL):
        b = build_body(mesh, p, DiskGeometry(p['c'], RPZT, TPZT, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=bond, body_mass=body_mass or _body_mass(name)); bodies.append(b); first = b.next_dof
    probes, coords = [], []
    for z in (TH, 0.):
        for x, y in PROBES.values():
            q = np.array([x, y, z]); k = int(np.argmin(((mesh.points-q)**2).sum(axis=1)))
            if np.linalg.norm(mesh.points[k]-q) > 1e-9: raise ValueError(f'{name}: probe {q} is not a mesh node')
            probes.append(k); coords.append(mesh.points[k].tolist())
    eta = np.zeros(3*ns)
    return SimpleNamespace(name=name, cfg=cfg, mesh=mesh, keep=keep, fixed=fixed, inert=inert, hm=hm, hlog=hlog, pm=pm, plog=plog,
                           bond=bond, bodies=bodies, probes=np.array(probes), probe_coords=coords, eta=eta)


def hashes(b, plan=None):
    pm = b.pm; steps = None if plan is None else math.ceil(T_REC/plan['common']['dt_s'])
    sig = None if steps is None else np.r_[1., np.zeros(steps-1)]
    body = []
    for x in b.bodies:
        for A in (x.K, x.M, x.B, x.D, x.C):
            body += ['none'] if A is None else [A.data, A.indices, A.indptr, list(A.shape)]
        body += [np.asarray(x.g), np.array([x.cap]), np.asarray(x.gmap), np.asarray(x.tied), x.electrical]
    return dict(
        mesh_nodes=_sha(b.mesh.points), all_elements=_sha(b.mesh.elements), elements_kept=_sha(b.mesh.elements[b.keep], b.keep),
        recess_elements=_sha(b.mesh.recess_elements), constraints=_sha(b.fixed),
        pzt_bodies=_sha(*body),
        bond=_sha(vars(b.bond)), material=_sha(b.hlog['young_pa'], b.hlog['poisson'], b.hlog['density_kg_m3'], pm.compliance_E_m2_n,
                                                 pm.d_c_n, pm.permittivity_T_f_m, pm.density_kg_m3),
        # physical source (compared across all 4 runs): actuator, electrical conditions, signal, PZT A geometry
        source_physical=_sha(ACTUATOR, list(ELECTRICAL), sig, [XA, 0.], RPZT, TPZT, 'top', b.cfg['source']),
        # discrete source (compared defect vs healthy only, like the mesh hashes): PZT A electrode vector g
        source_discrete=_sha(b.bodies[ACTUATOR].g), probes=_sha(b.probes, b.probe_coords, list(RECEIVERS)),
        damping=_sha(b.eta), time=_sha(None if plan is None else b.cfg['time']), config=_sha(b.cfg))


def build_gpu(b):
    import cupy as cp
    from traxis.layout_slab import host_system
    from traxis.sparse_pzt import SparseCoupledSlab
    base, fixed, info = host_system(b.mesh, b.hm, defect=b.cfg['defect'], deterministic=True)
    if not np.array_equal(fixed, b.fixed): raise RuntimeError(f'{b.name}: host_system constraints differ from the verified ones')
    slab = SparseCoupledSlab(base, fixed, b.bodies, b.eta, iterations=CG_ITERATIONS)
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    return slab, info


# ---------------------------------------------------------------------------------------------------------- plan
def stage_plan():
    import cupy as cp
    import psutil
    from traxis.time_step import coupled_step
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/'plan.json'; plan = json.loads(path.read_text()) if path.exists() else {}
    for nm in RUNS:
        if nm in plan.get('limits', {}): continue
        print(f'{nm}: building (free RAM {psutil.virtual_memory().available/1e9:.1f} GB)', flush=True); t0 = time.perf_counter()
        try:
            b = build_cpu(nm); slab, info = build_gpu(b); _, rep = coupled_step(slab, None, log=None)
            plan.setdefault('limits', {})[nm] = dict(rep, dofs=int(slab.n), host_dofs=info['vector_dofs'], source='computed', build_s=time.perf_counter()-t0,
                                                     elements=info['elements'], min_edge_m=info['min_edge_m'], host_dt_s=info['host_dt_s'])
            print(nm, f"{slab.n:,} DOFs, coupled stable {rep['stable_dt_s']*1e9:.4f} ns, limit {rep['limit_dt_s']*1e9:.4f} ns", flush=True)
            del slab
        except Exception as e:                                    # e.g. the fine model does not fit this GPU
            plan.setdefault('not_computed', {})[nm] = repr(e); print(nm, 'NOT computed:', repr(e)[:300], flush=True)
        b = None; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); path.write_text(json.dumps(plan, indent=1, default=str))
    lims = {k: v['limit_dt_s'] for k, v in plan.get('limits', {}).items()}
    missing = [k for k in RUNS if k not in lims]
    if missing: lims.update({k: .9*S5_FINE_STABLE for k in missing})        # identical patches/bodies: Step 5 fine value
    dt = min(lims.values()); plan['common'] = dict(dt_s=dt, steps=math.ceil(T_REC/dt), record_s=T_REC, limits_used=lims,
                                                    limits_from_step5_for=missing)
    path.write_text(json.dumps(plan, indent=1, default=str)); print('common', plan['common'], flush=True)


# ---------------------------------------------------------------------------------------------------------- verify (D1-D3)
def _diff_arrays(tag, a, b, out):
    if a.shape != b.shape: out.append(f'{tag}: shape {a.shape} vs {b.shape}'); return
    if not np.array_equal(a, b): out.append(f'{tag}: {int((a != b).sum())} entries differ')


def _cmp_bodies(A, B, out, tag):
    for i, (x, y) in enumerate(zip(A, B)):
        for f in ('K', 'M', 'B', 'D', 'C'):
            p, q = getattr(x, f), getattr(y, f)
            if (p is None) != (q is None): out.append(f'{tag} body {i} {f}: present in one only'); continue
            if p is None: continue
            for part in ('data', 'indices', 'indptr'): _diff_arrays(f'{tag} body {i} {f}.{part}', getattr(p, part), getattr(q, part), out)
        for f in ('g', 'gmap', 'tied'): _diff_arrays(f'{tag} body {i} {f}', np.asarray(getattr(x, f)), np.asarray(getattr(y, f)), out)
        if x.cap != y.cap: out.append(f'{tag} body {i} capacitance {x.cap} vs {y.cap}')
        if x.electrical != y.electrical: out.append(f'{tag} body {i} electrical {x.electrical} vs {y.electrical}')


def _recess_check(b):
    """Dropped elements = exactly the elements inside the recess volume (independent geometric test on all GLL nodes)."""
    from traxis.recess_slab import geometry
    X = b.mesh.X; cen = X.mean(axis=1); r = np.hypot(cen[:, 0]-XR, cen[:, 1]); geo = (r < RR) & (cen[:, 2] < DEPTH)
    rec = b.mesh.recess_elements; Xr = X[rec]; rn = np.hypot(Xr[:, :, 0]-XR, Xr[:, :, 1])
    _, vol, *_ = geometry(b.mesh, rec)
    return dict(count=int(rec.sum()), equals_geometric_centroid_test=bool(np.array_equal(geo, rec)),
                all_nodes_inside=bool(rn.max() <= RR*(1+1e-9) and Xr[:, :, 2].max() <= DEPTH*(1+1e-12)),
                removed_volume_m3=float(vol.sum()), half_cylinder_volume_m3=math.pi*RR**2/2*DEPTH,
                volume_rel_error=float(vol.sum()/(math.pi*RR**2/2*DEPTH)-1))


def stage_verify():
    import psutil
    plan = json.loads((OUT/'plan.json').read_text()); rep = dict(defect_vs_healthy={}, coarse_vs_fine={}, hashes={}, allowed_differences={})
    fails = []; phys = {}
    for mname in ('coarse', 'fine'):
        d, h = (f"{mname[0].upper()}-{x}" for x in ('D', 'H'))
        print(f'{mname}: building {d} and {h} independently (free RAM {psutil.virtual_memory().available/1e9:.1f} GB)', flush=True)
        D = build_cpu(d, plan); H = build_cpu(h, plan); diffs = []
        _diff_arrays('node coordinates/numbering', D.mesh.points, H.mesh.points, diffs)
        _diff_arrays('element list (all elements, connectivity)', D.mesh.elements, H.mesh.elements, diffs)
        _diff_arrays('recess-element flags', D.mesh.recess_elements, H.mesh.recess_elements, diffs)
        dropped_H = np.flatnonzero(~H.keep); dropped_D = np.flatnonzero(~D.keep)
        if len(dropped_H): diffs.append(f'healthy drops {len(dropped_H)} elements')
        if not np.array_equal(dropped_D, np.flatnonzero(D.mesh.recess_elements)): diffs.append('defect drops elements other than the recess elements')
        rc = _recess_check(D)
        if not (rc['equals_geometric_centroid_test'] and rc['all_nodes_inside'] and abs(rc['volume_rel_error']) < 1e-6): diffs.append(f'recess element set check: {rc}')
        cdiff = np.flatnonzero(D.fixed != H.fixed); ns = len(D.mesh.points)
        only_inert = bool(np.all(D.inert[cdiff % ns])) and not H.inert.any()
        if not only_inert: diffs.append('constraints differ outside the inert nodes of the dropped elements')
        _cmp_bodies(D.bodies, H.bodies, diffs, 'PZT')
        if vars(D.bond) != vars(H.bond): diffs.append(f'bond {vars(D.bond)} vs {vars(H.bond)}')
        hd, hh = hashes(D, plan), hashes(H, plan)
        for k in ('material', 'source_physical', 'source_discrete', 'probes', 'damping', 'time', 'pzt_bodies', 'mesh_nodes', 'all_elements', 'recess_elements', 'bond'):
            if hd[k] != hh[k]: diffs.append(f'{k} hash differs')
        if D.probe_coords != H.probe_coords: diffs.append('probe coordinates differ')
        cd = {k: v for k, v in D.cfg.items() if k not in ('run', 'defect')}; ch = {k: v for k, v in H.cfg.items() if k not in ('run', 'defect')}
        for k in sorted(set(cd) | set(ch)):
            if cd.get(k) != ch.get(k): diffs.append(f'config {k}: {cd.get(k)} vs {ch.get(k)}')
        rep['defect_vs_healthy'][mname] = dict(differences=diffs, pass_=not diffs, recess_elements=rc, dropped_elements=len(dropped_D),
                                               elements=len(D.mesh.elements), nodes=ns, inert_nodes_defect=int(D.inert.sum()),
                                               constraint_dofs_differing=int(len(cdiff)), constraint_differences_only_on_inert_nodes=only_inert,
                                               body_dofs=[int(x.nfree) for x in D.bodies])
        print(f'{mname} defect vs healthy:', 'PASS' if not diffs else 'FAIL', diffs or '', f'| dropped (recess) elements {len(dropped_D)}', flush=True)
        fails += [f'{mname}: {x}' for x in diffs]
        rep['hashes'][d], rep['hashes'][h] = hd, hh
        P = D.mesh.points
        phys[mname] = dict(plate_x_m=[float(P[:, 0].min()), float(P[:, 0].max())], plate_y_half_m=[float(P[:, 1].min()), float(P[:, 1].max())],
                           thickness_m=[float(P[:, 2].min()), float(P[:, 2].max())], interface_z_m=D.mesh.interface_z,
                           recess_center_m=[XR, 0.], recess_radius_m=RR, recess_depth_m=DEPTH, recess_removed_volume_m3=rc['removed_volume_m3'],
                           recess_max_node_radius_m=float(np.hypot(D.mesh.X[D.mesh.recess_elements][:, :, 0]-XR, D.mesh.X[D.mesh.recess_elements][:, :, 1]).max()),
                           recess_max_node_z_m=float(D.mesh.X[D.mesh.recess_elements][:, :, 2].max()),
                           pzt_centers_m=[list(p['c']) for p in D.mesh.patches], pzt_radius_m=RPZT, pzt_thickness_m=TPZT,
                           pzt_capacitance_f=[float(x.cap) for x in D.bodies], bond=vars(D.bond), plate_material=dict(D.hlog, source=None),
                           pzt_material=D.plog['id'], material_hash=hd['material'], source=D.cfg['source'], source_physical_hash=hd['source_physical'],
                           pzt_electrode_area_m2=[float(x.report['bond']['bonded_face_area_m2']) for x in D.bodies],
                           receivers=list(RECEIVERS), dt_s=D.cfg['time']['dt_s'], steps=D.cfg['time']['steps'], record_s=D.cfg['time']['record_s'],
                           sampling=D.cfg['record']['sampling'], probe_coordinates_m=D.probe_coords,
                           h_m=MESHES[mname]['h'], pzt_patch=MESHES[mname]['pzt'], recess_patch=MESHES[mname]['recess'])
        D = H = None; gc.collect()
    allowed = {'h_m', 'pzt_patch', 'recess_patch'}; rows = []; cvf = []
    for k in phys['coarse']:
        a, b = phys['coarse'][k], phys['fine'][k]; same = json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
        if k in ('plate_x_m', 'plate_y_half_m', 'thickness_m', 'probe_coordinates_m', 'recess_removed_volume_m3', 'recess_max_node_radius_m',
                 'recess_max_node_z_m', 'pzt_capacitance_f', 'pzt_electrode_area_m2'):
            same = bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-12)) if k != 'recess_removed_volume_m3' else abs(a/b-1) < 1e-6
            if k in ('pzt_capacitance_f', 'pzt_electrode_area_m2'): same = bool(np.allclose(a, b, rtol=1e-3, atol=0))          # discretization of the body
        status = 'same' if same else ('allowed (mesh parameter)' if k in allowed else 'DIFFERENT')
        rows.append(dict(item=k, coarse=a, fine=b, status=status))
        if status == 'DIFFERENT': cvf.append(k)
    rep['coarse_vs_fine'] = dict(rows=rows, differences=cvf, pass_=not cvf)
    rep['allowed_differences'] = dict(items=sorted(allowed), note='h (mesh size) and patch parameters: ring counts n_in/n_out, and the '
                                      'patch half-size P (5 vs 6 mm, 17.5 vs 18 mm), which must be an even number of grid cells of each mesh; '
                                      'the PZT capacitance and electrode (bonded face) area of the discretized body may differ at the '
                                      'rel. 1e-3 level. Source hash split (approved): source_physical compared across all 4 runs; '
                                      'source_discrete (PZT A electrode vector g, mesh-dependent) compared defect vs healthy only')
    fails += [f'coarse vs fine: {x}' for x in cvf]
    print('\nCOARSE vs FINE (physical setup)'); w = 30
    for r in rows:
        f = lambda v: (json.dumps(v, default=str) if not isinstance(v, float) else f'{v:.9g}')[:60]
        print(f"{r['item']:<{w}} {f(r['coarse']):<62} {f(r['fine']):<62} {r['status']}")
    rep['pass_'] = not fails; rep['failures'] = fails
    DOCS.mkdir(parents=True, exist_ok=True); (OUT/'D_report.json').write_text(json.dumps(rep, indent=1, default=str))
    (DOCS/'D_report.json').write_text(json.dumps(rep, indent=1, default=str))
    print('\nD CHECKS', 'PASS' if not fails else 'FAIL', fails, flush=True)


def stage_verify_variant(names):
    """Speedup variant vs its reference run: every component hash identical to the reference's recorded (D report) hash
    except the PZT bodies and the config; in the bodies only M may differ (K, B, D, C, g, gmap, tied, capacitance and
    electrical condition bitwise identical) and the variant M must be diagonal; the config may differ only in the keys
    run, reference_run and pzt_body_mass."""
    from scipy import sparse
    plan = json.loads((OUT/'plan.json').read_text()); Drep = json.loads((OUT/'D_report.json').read_text())
    path = OUT/'D_variant_report.json'; rep = json.loads(path.read_text()) if path.exists() else dict(reports={})
    for nm in names:
        refname = VARIANTS[nm][0]; diffs = []
        R = build_cpu(refname, plan); hr = hashes(R, plan)
        if hr != Drep['hashes'][refname]: diffs.append('reference rebuild does not match its recorded D-report hashes')
        V = build_cpu(nm, plan); hv = hashes(V, plan)
        for k in hv:
            if k not in ('pzt_bodies', 'config') and hv[k] != hr[k]: diffs.append(f'{k} hash differs from the reference')
        for i, (x, y) in enumerate(zip(R.bodies, V.bodies)):
            for f in ('K', 'B', 'D', 'C'):
                p, q = getattr(x, f), getattr(y, f)
                if (p is None) != (q is None) or (p is not None and (p.shape != q.shape or (p != q).nnz)): diffs.append(f'body {i} {f} differs')
            for f in ('g', 'gmap', 'tied'):
                if not np.array_equal(getattr(x, f), getattr(y, f)): diffs.append(f'body {i} {f} differs')
            if x.cap != y.cap or x.electrical != y.electrical: diffs.append(f'body {i} capacitance/electrical differs')
            off = y.M-sparse.diags(y.M.diagonal())
            if off.nnz and abs(off).max() != 0: diffs.append(f'body {i} variant M is not diagonal')
            if not (x.M != y.M).nnz: diffs.append(f'body {i} M identical to the reference (variant not applied)')
        ck = {k for k in set(R.cfg) | set(V.cfg) if R.cfg.get(k) != V.cfg.get(k)}
        if ck - {'run', 'reference_run', 'pzt_body_mass'}: diffs.append(f'config differs in {sorted(ck)}')
        mass = [dict(reference_total_kg=float(x.M.sum()), variant_total_kg=float(y.M.sum()), reference_nnz=int(x.M.nnz), variant_nnz=int(y.M.nnz))
                for x, y in zip(R.bodies, V.bodies)]
        rep['reports'][nm] = dict(reference=refname, pass_=not diffs, differences=diffs, hashes=hv, config_keys_differing=sorted(ck), body_mass=mass)
        print(nm, 'vs', refname, 'PASS' if not diffs else 'FAIL', diffs, mass, flush=True)
        R = V = None; gc.collect()
    DOCS.mkdir(parents=True, exist_ok=True); txt = json.dumps(rep, indent=1, default=str); path.write_text(txt); (DOCS/'D_variant_report.json').write_text(txt)


# ---------------------------------------------------------------------------------------------------------- runs
class Progress:
    """JSON-lines progress log (examples/pzt_terminal.py --log format + extra fields), every RESIDUAL_EVERY steps."""
    def __init__(self, path, name, steps, dt):
        import psutil
        self.path, self.name, self.steps, self.dt = path, name, steps, dt; self.t0 = time.perf_counter(); self.peak_dev = 0; self.proc = psutil.Process()
        path.parent.mkdir(parents=True, exist_ok=True); self.fh = open(path, 'a', encoding='utf-8')

    def event(self, phase, done=0, extra=None):
        import cupy as cp
        free, total = cp.cuda.runtime.memGetInfo(); self.peak_dev = max(self.peak_dev, total-free)
        mi = self.proc.memory_info(); peak_rss = getattr(mi, 'peak_wset', mi.rss); el = time.perf_counter()-self.t0
        e = dict(run=self.name, phase=phase, steps_completed=done, requested_steps=self.steps, elapsed_seconds=el,
                 simulated_time_s=done*self.dt, peak_rss_bytes=peak_rss, peak_device_used_bytes=self.peak_dev, **(extra or {}))
        det = f"{self.name} | t {done*self.dt*1e6:.1f} us"
        if phase == 'propagating' and not done: self.t_prop = time.perf_counter()
        if phase == 'propagating' and done:
            # rate over propagation only (build excluded)
            rate = (time.perf_counter()-getattr(self, 't_prop', self.t0))/done; e['eta_seconds'] = rate*(self.steps-done); det += f" | ETA {e['eta_seconds']/60:.1f} min"
        if extra and 'cg_residuals' in extra: det += f" | CG pot {extra['cg_residuals']['potential']:.1e} mass {extra['cg_residuals']['mass']:.1e}"
        e['detail'] = det+f" | peak RAM {peak_rss/1e9:.2f} GB | peak GPU (incl. display) {self.peak_dev/1e9:.2f} GB"
        self.fh.write(json.dumps(e, default=float)+'\n'); self.fh.flush(); return e


def _execute(name, steps_override=None, config=None):
    """Default: the adopted solver stack (traxis.q5_solver.SolverConfig()); records in OUT/<name>-adopted/ (the reference
    records are never overwritten). config = SolverConfig.legacy() (CLI --legacy-reference): the original reference path."""
    from traxis.q5_solver import SolverConfig
    config = config or SolverConfig()
    if not config.legacy_reference: return _execute_adopted(name, config, steps_override)
    return _execute_legacy(name, steps_override)


def _execute_adopted(name, config, steps_override=None):
    """Adopted stack on a verified run: every component hash except the PZT bodies (built with config.body_mass) and the
    config must equal the recorded D-report hash of the reference run."""
    import cupy as cp
    import psutil
    from traxis.layout_slab import host_system
    from traxis.q5_solver import CoupledSolver, json_meta
    from traxis.record_time import record_times
    plan = json.loads((OUT/'plan.json').read_text()); Drep = json.loads((OUT/'D_report.json').read_text())
    if not Drep['pass_']: raise RuntimeError('D checks did not pass: not running')
    ref = _spec_name(name); dt0 = plan['common']['dt_s']; steps0 = steps_override or plan['common']['steps']
    tag = f'{name}-adopted' if steps_override is None else f'{name}-adopted-test{steps0}'
    rdir = OUT/tag; rdir.mkdir(parents=True, exist_ok=True); prog = Progress(rdir/'progress.log', tag, steps0, dt0)
    (rdir/'result.json').unlink(missing_ok=True); t_all = time.perf_counter()
    try:
        prog.event('building', extra=dict(free_ram_gb=psutil.virtual_memory().available/1e9))
        b = build_cpu(name, plan, body_mass=config.body_mass); hs = hashes(b, plan); want = Drep['hashes'][ref]
        bad = [k for k in hs if k not in ('pzt_bodies', 'config') and hs[k] != want[k]]
        if bad: raise RuntimeError(f'{name}: components differ from the verified D report: {bad}')
        base, fixed, info = host_system(b.mesh, b.hm, defect=b.cfg['defect'], deterministic=True)
        if not np.array_equal(fixed, b.fixed): raise RuntimeError(f'{name}: host_system constraints differ from the verified ones')
        solver = CoupledSolver(config, base, fixed, b.bodies, b.eta, mesh=b.mesh, material=b.hm, defect=b.cfg['defect'])
        probes, pc, cfg = b.probes, b.probe_coords, b.cfg; b = None; gc.collect()
        imp = np.zeros(steps0); imp[0] = 1.; prog.event('propagating', 0)

        def progress(done, total, el):
            r = solver.engine.residual_log[-1] if solver.engine.residual_log else None
            prog.steps = total; prog.dt = dt0*steps0/total
            prog.event('propagating', done, dict(cg_residuals=dict(potential=r['potential'], mass=r['mass'])) if r else None)
        r = solver.run(dt0, imp, steps0, actuator=ACTUATOR, receivers=RECEIVERS, probes=probes, residual_check_every=RESIDUAL_EVERY,
                       progress=progress, energy_every=960)
        n = solver.n; cap = [float(c) for c in solver.slab.group.cap]; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        last = prog.event('propagating', r.steps)
        meta = dict(run=name, tag=tag, config=cfg, hashes=hs, dofs=n, host=info, capacitance_f=cap, **r.metadata,
                    probe_labels=[f'{k} {f}' for f in ('top', 'bottom') for k in PROBES], probe_coordinates_m=pc, receivers=list(RECEIVERS),
                    record_convention='slot k = u^(k+1) at t = (k+1) dt; impulse response (intermediate): analyse bursts only',
                    peak_rss_bytes=last['peak_rss_bytes'], peak_device_used_bytes_sampled=last['peak_device_used_bytes'])
        np.savez(rdir/'records.npz', disp=r.disp, volt=r.volt, dt=r.dt, t=record_times(r.steps, r.dt), energy=r.energy,
                 energy_steps=np.array(r.energy_steps), meta=json_meta(meta))
        res = dict(completed=True, wall_seconds=time.perf_counter()-t_all, error=None, s_per_step=r.metadata['s_per_step'],
                   s_per_dt0=r.metadata['s_per_dt0'], dofs=n, max_residual=r.max_residual, plate_precision=r.metadata['solver']['plate_precision_used'],
                   peak_rss_bytes=last['peak_rss_bytes'], peak_device_used_bytes=last['peak_device_used_bytes'])
        (rdir/'result.json').write_text(json.dumps(res, indent=1)); print('DONE', tag, json.dumps(res), flush=True); return res
    except Exception as e:
        prog.event('failed', extra=dict(error=repr(e)))
        (rdir/'result.json').write_text(json.dumps(dict(completed=False, wall_seconds=time.perf_counter()-t_all, error=traceback.format_exc()), indent=1))
        raise


def _spec_name(name):
    return VARIANTS[name][0] if name in VARIANTS else name


def _execute_legacy(name, steps_override=None):
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.time_step import coupled_step
    from traxis.record_time import record_times
    plan = json.loads((OUT/'plan.json').read_text()); Drep = json.loads((OUT/'D_report.json').read_text())
    if not Drep['pass_']: raise RuntimeError('D checks did not pass: not running')
    dt = plan['common']['dt_s']; steps = steps_override or plan['common']['steps']; tag = name if steps_override is None else f'{name}-test{steps}'
    rdir = OUT/tag; rdir.mkdir(parents=True, exist_ok=True); prog = Progress(rdir/'progress.log', tag, steps, dt)
    (rdir/'result.json').unlink(missing_ok=True); t_all = time.perf_counter()
    try:
        with PeakMonitor(interval_s=.05) if steps_override else _Null() as mon:
            prog.event('building', extra=dict(free_ram_gb=psutil.virtual_memory().available/1e9))
            b = build_cpu(name, plan); hs = hashes(b, plan)
            ref = Drep['hashes'].get(name)
            if ref is None and name in VARIANTS:
                V = json.loads((OUT/'D_variant_report.json').read_text())
                if not V['reports'][name]['pass_']: raise RuntimeError(f'{name}: variant check did not pass: not running')
                ref = V['reports'][name]['hashes']
            bad = [k for k in hs if hs[k] != ref[k]]
            if bad: raise RuntimeError(f'{name}: components differ from the verified D report: {bad}')
            slab, info = build_gpu(b); prog.event('time-step check')
            _, tsrep = coupled_step(slab, dt, policy='raise', log=None); gc.collect(); cp.get_default_memory_pool().free_all_blocks()
            imp = np.zeros(steps); imp[0] = 1.; probes = b.probes; pc = b.probe_coords; b = None; gc.collect()

            def log(msg):
                r = slab.residual_log[-1]; prog.event('propagating', r['step'], dict(cg_residuals=dict(potential=r['potential'], mass=r['mass'])))
            prog.event('propagating', 0); t0 = time.perf_counter()
            r = slab.run(dt, imp, steps, actuator=ACTUATOR, receivers=RECEIVERS, probes=probes, residual_check_every=RESIDUAL_EVERY, log=log)
            wall = time.perf_counter()-t0; final_res = slab.group.residuals()            # last step's potential / mass solves
            resid = max([max(x['potential'], x['mass']) for x in slab.residual_log]+[max(final_res.values())])
            cap = [float(c) for c in slab.group.cap]; n = int(slab.n); del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        peaks = mon.peaks() if steps_override else {}
        last = prog.event('propagating', steps)
        meta = dict(run=name, tag=tag, config=config(name, plan), hashes=hs, dofs=n, host=info, dt_s=dt, steps=steps, time_step=tsrep,
                    wall_s=wall, s_per_step=wall/steps, final_cg_residuals=final_res, total_s=time.perf_counter()-t_all, max_cg_residual=resid, capacitance_f=cap,
                    probe_labels=[f'{k} {f}' for f in ('top', 'bottom') for k in PROBES], probe_coordinates_m=pc, receivers=list(RECEIVERS),
                    record_convention='slot k = u^(k+1) at t = (k+1) dt; impulse response (intermediate): analyse bursts only',
                    peak_rss_bytes=last['peak_rss_bytes'], peak_device_used_bytes_sampled=last['peak_device_used_bytes'], monitor=peaks)
        np.savez(rdir/'records.npz', disp=r.disp, volt=r.volt, dt=dt, t=record_times(steps, dt), meta=json.dumps(meta, default=str))
        (rdir/'config.json').write_text(json.dumps(dict(config=config(name, plan), hashes=hs), indent=1))
        res = dict(completed=True, wall_seconds=time.perf_counter()-t_all, error=None, s_per_step=wall/steps, dofs=n, max_cg_residual=resid,
                   peak_rss_bytes=last['peak_rss_bytes'], peak_device_used_bytes=max(last['peak_device_used_bytes'], peaks.get('peak_device_used_bytes', 0)))
        (rdir/'result.json').write_text(json.dumps(res, indent=1)); print('DONE', tag, json.dumps(res), flush=True); return res
    except Exception as e:
        prog.event('failed', extra=dict(error=repr(e)))
        (rdir/'result.json').write_text(json.dumps(dict(completed=False, wall_seconds=time.perf_counter()-t_all, error=traceback.format_exc()), indent=1))
        raise


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def stage_queue(names, config=None):
    """Sequential queue + queue file for examples/pzt_terminal.py --queue."""
    from traxis.q5_solver import SolverConfig
    config = config or SolverConfig(); plan = json.loads((OUT/'plan.json').read_text())
    legacy = config.legacy_reference; d = (lambda n: n) if legacy else (lambda n: f'{n}-adopted')
    mult = 1 if legacy or config.time_scheme == 'cd' else config.me4_multiple
    (OUT/('queue.json' if legacy else 'queue_adopted.json')).write_text(json.dumps(
        [dict(label=f'Full-plate run {d(n)}', log=str((OUT/d(n)/'progress.log').resolve()), result=str((OUT/d(n)/'result.json').resolve()),
              total=math.ceil(plan['common']['steps']/mult)) for n in names], indent=1))
    for n in names:
        for f in ('progress.log', 'result.json'): (OUT/d(n)/f).unlink(missing_ok=True)
    for n in names: _execute(n, config=config)


# ---------------------------------------------------------------------------------------------------------- analysis (G, D4)
def _channels(rec):
    d = rec['disp']; k = len(PROBES); out = {}
    for i, name in enumerate(PROBES):
        out[f'S0 {name}'] = (d[:, 0, i]+d[:, 0, k+i])/2; out[f'A0 {name}'] = (d[:, 2, i]+d[:, 2, k+i])/2
    out['receiver voltage'] = rec['volt'][:, 0]; return out


def _first_edge_reflection(point, cL):
    """Earliest arrival via one free-edge reflection (image of the observer in each plate edge), bulk-P, from the PZT A rim.
    Plate coordinates: x in [0, LX], y in [-LY, LY] (model y = plate y - 250 mm)."""
    x, y = point; imgs = [(-x, y), (2*LX-x, y), (x, 2*LY-y), (x, -2*LY-y)]
    return min(math.hypot(ix-XA, iy) for ix, iy in imgs)/cL - RPZT/cL


def stage_analyze():
    from examples.q5_step5_layout import verdict
    from traxis.material_config import plate_material
    from traxis.mesh_pass_metrics import compare
    from traxis.record_time import burst_response
    hm, _ = plate_material(); E, nu, rho = hm.young_pa, hm.poisson, hm.density_kg_m3; cL = math.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))
    R = {}
    for n in RUNS:
        p = OUT/n/'records.npz'
        if p.exists(): z = dict(np.load(p)); z['meta'] = json.loads(str(z['meta'])); R[n] = z
    res = dict(runs={n: {k: r['meta'][k] for k in ('wall_s', 's_per_step', 'dofs', 'max_cg_residual', 'peak_rss_bytes', 'peak_device_used_bytes_sampled')}
                     for n, r in R.items()}, c_longitudinal=cL)
    points = dict({k: v for k, v in PROBES.items()}, **{'receiver': (XB-RPZT, 0.)})
    # D4: pre-recess physical check on bursts, per mesh
    t_echo = ((XR-RR-(XA+RPZT))+(XR-RR-PROBES['pre x=200'][0]))/cL; res['D4'] = dict(t_echo_s=t_echo, limit=1e-6)
    for m, (d, h) in (('coarse', ('C-D', 'C-H')), ('fine', ('F-D', 'F-H'))):
        if d not in R or h not in R: continue
        dt = float(R[d]['dt']); i = list(PROBES).index('pre x=200'); k = len(PROBES); worst = []
        for face, j in (('top', i), ('bottom', k+i)):
            for c, comp in enumerate('xyz'):
                H = R[h]['disp'][:, c, j]; Dd = R[d]['disp'][:, c, j]
                if not np.any(H): continue
                for fc in FREQS:
                    t, yh = burst_response(H, dt, fc); _, yd = burst_response(Dd, dt, fc)
                    pre = t < t_echo; dmax = float(abs((yd-yh)[pre]).max()); rel = dmax/float(abs(yh).max())
                    # informational: relative to the healthy burst peak before t_echo (not the pass criterion)
                    rel_pre = dmax/float(abs(yh[pre]).max()) if np.any(yh[pre]) else None
                    worst.append(dict(face=face, component=comp, f_khz=fc/1e3, rel=rel, rel_to_pre_echo_peak=rel_pre))
        mx = max(worst, key=lambda r: r['rel'])
        res['D4'][m] = dict(max_rel=mx['rel'], worst=mx, rows=worst, pass_=bool(mx['rel'] < 1e-6)); print('D4', m, mx, flush=True)
    # G: coarse vs fine
    if all(n in R for n in RUNS):
        dt = float(R['F-D']['dt']); n = min(len(R['C-D']['volt']), len(R['F-D']['volt']))
        if float(R['C-D']['dt']) != dt: raise ValueError('coarse and fine must share dt')
        C = {x: _channels(R[x]) for x in RUNS}
        for tag, (a, b, ah, bh) in (('defect', ('C-D', 'F-D', None, None)), ('healthy', ('C-H', 'F-H', None, None)),
                                    ('defect_minus_healthy', ('C-D', 'F-D', 'C-H', 'F-H'))):
            for wname in ('early', 'whole'):
                rows = []
                for q in C[a]:
                    pt = points['receiver'] if q == 'receiver voltage' else points[q.split(' ', 1)[1]]
                    for fc in FREQS:
                        ya = C[a][q][:n]-(C[ah][q][:n] if ah else 0.); yb = C[b][q][:n]-(C[bh][q][:n] if bh else 0.)
                        t, yc = burst_response(ya, dt, fc); _, yf = burst_response(yb, dt, fc)
                        wend = _first_edge_reflection(pt, cL) if wname == 'early' else float(t[-1])
                        row = compare(t, yc, yf, fc, wend); row.update(quantity=q, judged=bool(fc >= 100e3 and fc not in DIP), window=wname)
                        if row['direct_packet_inside_window'] and row.get('envelope_relative') is None:   # fine burst exactly 0 in window
                            row.update(direct_packet_inside_window=False, no_signal_in_window=True)
                        rows.append(row)
                v = verdict(rows); res[f'G_{tag}_{wname}'] = dict(verdict=v, rows=rows)
                print(tag, wname, {k: v[k] for k in ('rows_judged', 'rows_inside', 'worst_envelope', 'worst_phase_periods', 'worst_arrival_periods', 'pass_')},
                      'failures', len(v['failures']), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'analysis.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    import argparse
    from traxis.q5_solver import add_solver_arguments, config_from_args
    ap = add_solver_arguments(argparse.ArgumentParser()); ap.add_argument('stage'); ap.add_argument('names', nargs='?'); ap.add_argument('steps', nargs='?', type=int)
    args = ap.parse_args(); cfg = config_from_args(args)
    OUT.mkdir(parents=True, exist_ok=True); a = args.stage
    if a == 'plan': stage_plan()
    elif a == 'verify': stage_verify()
    elif a == 'test': _execute(args.names, steps_override=args.steps or 1000, config=cfg)
    elif a == 'run': stage_queue(args.names.split(','), config=cfg)
    elif a == 'verify-variant': stage_verify_variant(sys.argv[2].split(','))
    else: stage_analyze()
