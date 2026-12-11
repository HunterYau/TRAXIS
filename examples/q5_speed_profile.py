"""Speed investigation on the coarse Step 5 layout (C-D: defect, 2.63 M DOFs). Report only: no production module is
changed; prototype kernels live in this script and are benchmarked against the production kernels.

  setup   : setup-time breakdown (mesh, geometry, host operator incl. power iterations, bodies, slab/graphs, coupled step)
  steps   : 1000-step time loop, instrumented copy of SparseCoupledSlab.run (damped, probes, receivers (1, 0), residual
            check every 1000): per-section GPU time (CUDA events) and CPU enqueue time; plus the production run() for
            the uninstrumented total. Drive: 300 kHz 5-cycle Hann burst (timing only; no response analysis).
  micro   : isolated throughput: device copy bandwidth, FP64/FP32 FMA peak, plate kernel (atomic / deterministic),
            body graphs, launch latency, CD update.
  proto   : prototypes, timed against production on the same operator: constant-geometry (affine) path for uniform
            cells, FP32-geometry/FP64-arithmetic, full FP32 kernel arithmetic, batched multi-field kernels
            (bitwise check against the production deterministic kernel), body CG with several right-hand sides.
  spmm    : body CG with several right-hand sides (matrix read once): CSR SpMM prototype vs production csr_dot, bitwise
            check per right-hand side; stable step of uniform-grid-only slabs (bounds the local-time-stepping gain).
  dtrun C-D|C-H / dtana : time-step sensitivity (bounds local time stepping): the Step 5 coarse case rerun at
            dt = 0.9 x its own coupled stable step (6.134 ns instead of the common 4.6124 ns), same 110 us record;
            bursts (exact convolution, band-limited) resampled onto the reference grid (cubic spline) and compared with
            the Step 5 Phase 2 metrics; the resampling error alone is measured on the reference.
python -m examples.q5_speed_profile <setup|steps|micro|proto|spmm|dtrun NAME|dtana>
"""
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
DOCS = Path('docs/research-results/q5-speed'); STEPS = 1000
PEAK_BW_3060 = 448e9                      # GDDR6 14 Gb/s x 256 bit
FLOPS_MAPPED, FLOPS_AFFINE = 401, 272     # per local GLL node per application (counted from the kernel source)


def _save(name, obj):
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))


def _rand(cp, n, seed=[0]):
    seed[0] += 1; return cp.asarray(np.random.default_rng(seed[0]).random(n))


def _gpu_time(fn, reps=50, warm=3):
    import cupy as cp
    for _ in range(warm): fn()
    s, e = cp.cuda.Event(), cp.cuda.Event(); s.record()
    for _ in range(reps): fn()
    e.record(); e.synchronize(); return cp.cuda.get_elapsed_time(s, e)/1e3/reps


def _plan_dt():
    from examples import q5_step5_layout as L
    return json.loads((L.OUT/'layout_plan.json').read_text())['_common']['dt_main_s']


def _estimate(what, ram, dev, sec):
    import psutil
    print(f'ESTIMATE {what}: coarse C-D 2,631,824 DOFs, RAM <= {ram} GB, device <= {dev} GB, ~{sec} s; '
          f'free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)


# ----------------------------------------------------------------------------------------------------------- setup
def setup():
    import cupy as cp
    from examples import q5_step5_layout as L
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.peak_monitor import PeakMonitor
    from traxis.pzt_receiver import DiskGeometry
    from traxis.recess_slab import geometry
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    from traxis.time_step import coupled_step
    _estimate('setup', 1.6, 1.9, 120)
    m = L.MESHES['coarse']; dt = _plan_dt(); T = {}; tick = time.perf_counter
    with PeakMonitor() as mon:
        t0 = tick(); pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (L.XA, L.XB)]
        mesh = build_mesh(L.LX, L.LY, m['h'], L.TH, pzt_patches=pz, recess=dict(c=(L.XR, 0.), R=L.RR, depth=L.DEPTH, **m['recess']))
        T['mesh_build'] = tick()-t0; hm, _ = plate_material(); pm, _ = pzt_material()
        t0 = tick(); inv, *_ = geometry(mesh, ~mesh.recess_elements); T['geometry_alone (inside host_system)'] = tick()-t0; del inv; gc.collect()
        t0 = tick(); base, fixed, info = host_system(mesh, hm, defect=True); cp.cuda.Device().synchronize(); T['host_system_total'] = tick()-t0
        st = base.stiffness.storage; x = _rand(cp, 3*st.ns); y = cp.empty_like(x)
        T['host_power_iterations_150 (estimated: 150 applications + vector ops)'] = 150*_gpu_time(lambda: st._launch(x, y, 1.), 20)*1.15
        t0 = tick(); first = 3*len(mesh.points); bodies = []
        for p, bd in zip(mesh.patches, (L.bond(), L.bond())):
            b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3,
                           electrical='voltage' if not bodies else 'open', fixed=fixed, first_dof=first, bond=bd); bodies.append(b); first = b.next_dof
        T['pzt_bodies_build (2 half bodies, assembly + potential factor)'] = tick()-t0
        t0 = tick(); eta = frame_eta(mesh.points, L.LX, L.LY, L.W); T['frame_eta'] = tick()-t0
        t0 = tick(); slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64)); cp.cuda.Device().synchronize()
        T['SparseCoupledSlab (CSR upload, CUDA-graph capture)'] = tick()-t0
        t0 = tick(); _, rep = coupled_step(slab, dt, policy='raise', log=None); T['coupled_step (200 + 400 power iterations)'] = tick()-t0
        t0 = tick(); slab.group.set_damping_dt(dt); T['set_damping_dt (A_c, CG count, graph; first part of run())'] = tick()-t0
        x = _rand(cp, slab.n); y = cp.empty_like(x)
        T['one coupled operator application (stiffness + mass solve), s'] = _gpu_time(lambda: (slab.stiffness(x, y), slab.mass_solve(y)), 20)
    tot = sum(v for k, v in T.items() if not k.startswith(('geometry_alone', 'host_power', 'one coupled')))
    out = dict(seconds=T, total_s=tot, dofs=int(slab.n), **mon.peaks())
    for k, v in T.items(): print(f'{v:9.3f}  {k}')
    print(f'total {tot:.1f} s', mon.peaks()); _save('setup', out)


# ----------------------------------------------------------------------------------------------------------- steps
SECTIONS = ('plate_kernel', 'body_stiffness', 'negate_r', 'bond_damper', 'force', 'mass_diag', 'body_mass_solve',
            'cd_update_keep', 'record_disp', 'record_volt', 'residual_check')


def _instrumented(slab, dt, sig, steps, probes, receivers=(1, 0), actuator=0, residual_check_every=1000, ev=True, idle_every=0):
    """Copy of SparseCoupledSlab.run (circuit=None, damping=True, damped bond, energy off), with section timing."""
    cp = slab.cp; n = slab.n; c = cp.asarray(slab.eta*dt/2); g = slab.group; slab.group.set_damping_dt(dt)
    u = cp.zeros(n); uo = cp.zeros(n); r = cp.empty(n); pr = cp.asarray(probes); ns = slab.nh//3; rec = list(receivers)
    disp = cp.zeros((steps, 3, len(probes))); volt = cp.zeros((steps, len(rec)))
    cpu = dict.fromkeys(SECTIONS, 0.); idle = dict.fromkeys(SECTIONS, 0.); n_idle = 0; tick = time.perf_counter
    E = [[cp.cuda.Event() for _ in range(len(SECTIONS)+1)] for _ in range(steps)] if ev else None
    for k in range(steps):
        probe = bool(idle_every and k % idle_every == idle_every//2)
        if probe: cp.cuda.Device().synchronize(); n_idle += 1
        t = tick(); i = 0

        def mark(name):
            nonlocal t, i
            if ev: E[k][i+1].record()
            now = tick(); cpu[name] += now-t; (idle.__setitem__(name, idle[name]+now-t) if probe else None); t = now; i += 1
        if ev: E[k][0].record()
        slab.st._launch(u[:slab.nh], r[:slab.nh], 1.); mark('plate_kernel')
        r[slab.nh:] = 0.; r[slab.map] += slab._put(g.stiffness(slab._get(u))); mark('body_stiffness')
        r *= -1.; mark('negate_r')
        r[slab.map] -= slab._put(g.damper(slab._get((u-uo)/dt))); mark('bond_damper')
        if sig[k] != 0.: slab.force(actuator, r, -sig[k])
        mark('force')
        a = r*slab.Dinv; mark('mass_diag')
        a[slab.map] = slab._put(g.mass_solve(slab._get(r), True)); mark('body_mass_solve')
        un = slab.update(u, uo, a, c, dt*dt); un *= slab.keep; uo, u = u, un; mark('cd_update_keep')
        for cc in range(3): disp[k, cc] = u[pr+cc*ns]
        mark('record_disp')
        volt[k] = slab.voltages(u)[rec]; mark('record_volt')
        if residual_check_every and k and k % residual_check_every == 0: g.residuals()
        mark('residual_check')
    cp.cuda.Device().synchronize()
    gpu = dict.fromkeys(SECTIONS, 0.)
    if ev:
        for k in range(steps):
            for j, nm in enumerate(SECTIONS): gpu[nm] += cp.cuda.get_elapsed_time(E[k][j], E[k][j+1])/1e3
    if idle_every: return cpu, gpu, {k: v/max(n_idle, 1) for k, v in idle.items()}
    return cpu, gpu


def steps():
    import cupy as cp
    from examples import q5_step5_layout as L
    from examples.q5_phase3_strip import burst
    from traxis.peak_monitor import PeakMonitor
    _estimate('steps', 1.3, 1.9, 150)
    dt = _plan_dt(); sig = burst(np.arange(STEPS)*dt, 300e3); res = {}
    with PeakMonitor() as mon:
        slab, probes, info = L.build('C-D'); slab.group.set_damping_dt(dt)
        kw = dict(probes=probes, receivers=(1, 0), residual_check_every=1000, log=lambda s: None)
        slab.run(dt, sig, 20, **kw)
        for rep in range(2):
            cp.cuda.Device().synchronize(); t0 = time.perf_counter(); slab.run(dt, sig, STEPS, **kw); res[f'production_run_s_per_step_{rep}'] = (time.perf_counter()-t0)/STEPS
        _instrumented(slab, dt, sig, 20, probes)
        t0 = time.perf_counter(); cpu, gpu = _instrumented(slab, dt, sig, STEPS, probes); wall = time.perf_counter()-t0
        res['instrumented_s_per_step'] = wall/STEPS
        res['gpu_s_per_step'] = {k: v/STEPS for k, v in gpu.items()}; res['cpu_enqueue_s_per_step_in_loop'] = {k: v/STEPS for k, v in cpu.items()}
        # CPU cost of enqueuing one step on an idle GPU (device synchronised before every 50th step, nothing queued)
        _, _, idle = _instrumented(slab, dt, sig, STEPS, probes, ev=False, idle_every=50)
        res['cpu_enqueue_s_per_step_idle_gpu'] = idle; res['cpu_enqueue_one_step_idle_gpu_s'] = sum(idle.values())
        res['dofs'] = int(slab.n); res['body_dofs'] = int(slab.group.N); res['body_cg'] = dict(potential=slab.group.it_d, mass=slab.group.it_m, mass_damped=slab.group.it_c)
    res.update(mon.peaks())
    tot = sum(res['gpu_s_per_step'].values())
    for k in SECTIONS:
        print(f"{k:16s} GPU {res['gpu_s_per_step'][k]*1e3:8.3f} ms ({100*res['gpu_s_per_step'][k]/tot:5.1f} %)  CPU {res['cpu_enqueue_s_per_step_in_loop'][k]*1e3:8.3f} ms"
              f"  CPU idle-GPU {res['cpu_enqueue_s_per_step_idle_gpu'][k]*1e3:8.3f} ms")
    print('body CG', res['body_cg'])
    print({k: v for k, v in res.items() if not isinstance(v, dict)}); _save('steps', res)


# ----------------------------------------------------------------------------------------------------------- micro
_PEAK = r'''
extern "C" __global__ void fma64(double* out, int iters) {
    double b = 1.0000001, c = 1e-9, x[8]; for (int m = 0; m < 8; ++m) x[m] = threadIdx.x*1e-3 + m;
    for (int it = 0; it < iters; ++it) for (int m = 0; m < 8; ++m) x[m] = fma(x[m], b, c);
    double s = 0; for (int m = 0; m < 8; ++m) s += x[m]; if (s == 12345.) out[0] = s;
}
extern "C" __global__ void fma32(float* out, int iters) {
    float b = 1.0000001f, c = 1e-9f, x[8]; for (int m = 0; m < 8; ++m) x[m] = threadIdx.x*1e-3f + m;
    for (int it = 0; it < iters; ++it) for (int m = 0; m < 8; ++m) x[m] = fmaf(x[m], b, c);
    float s = 0; for (int m = 0; m < 8; ++m) s += x[m]; if (s == 12345.f) out[0] = s;
}
extern "C" __global__ void nothing(double* x) { if (threadIdx.x == 1000) x[0] = 1.; }
'''


def _peaks():
    import cupy as cp
    mod = cp.RawModule(code=_PEAK); out = {}
    a = cp.empty(2**25); b = cp.empty_like(a)
    out['copy_bandwidth_Bps'] = 2*a.nbytes/_gpu_time(lambda: cp.copyto(b, a), 20); del a, b
    blocks, it = 38*64, 4096
    for nm, dt in (('fma64', np.float64), ('fma32', np.float32)):
        o = cp.zeros(1, dt); k = mod.get_function(nm)
        out[f'{nm}_flops'] = 2*8*it*blocks*256/_gpu_time(lambda: k((blocks,), (256,), (o, np.int32(it))), 5)
    z = cp.zeros(1); k = mod.get_function('nothing')
    out['launch_gpu_s'] = _gpu_time(lambda: k((1,), (32,), (z,)), 2000)
    cp.cuda.Device().synchronize(); t0 = time.perf_counter()
    for _ in range(2000): k((1,), (32,), (z,))
    out['launch_cpu_s'] = (time.perf_counter()-t0)/2000; cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    for _ in range(2000): z *= 1.
    out['cupy_elementwise_op_cpu_s'] = (time.perf_counter()-t0)/2000; cp.cuda.Device().synchronize()
    return out


def micro():
    import cupy as cp
    from examples import q5_step5_layout as L
    from traxis.deterministic_mapped import DeterministicMappedStorage
    from traxis.recess_slab import geometry
    from types import SimpleNamespace
    from traxis.material_config import plate_material
    _estimate('micro', 1.5, 2.6, 120)
    res = _peaks(); print(res, flush=True)
    dt = _plan_dt(); slab, probes, info = L.build('C-D'); slab.group.set_damping_dt(dt); st = slab.st; g = slab.group
    ns, ne, L_ = st.ns, st.ne, st.ne*216
    x = cp.asarray(np.random.default_rng(0).random(3*ns)); y = cp.empty_like(x)
    tk = _gpu_time(lambda: st._launch(x, y, 1.), 100)
    byt = dict(geometry_and_ids=84*L_, x_gather_min=24*ns, y_fill=24*ns, y_atomic_rw_min=48*ns, x_gather_max=24*L_)
    bmin = byt['geometry_and_ids']+byt['x_gather_min']+byt['y_fill']+byt['y_atomic_rw_min']
    res['plate_kernel_atomic'] = dict(s=tk, s_per_dof=tk/(3*ns), elements=ne, local_nodes=L_, scalar_nodes=ns, bytes_model=byt, bytes_min=bmin,
                                      achieved_min_traffic_Bps=bmin/tk, frac_peak_bw=bmin/tk/PEAK_BW_3060,
                                      flops=FLOPS_MAPPED*L_, achieved_flops=FLOPS_MAPPED*L_/tk, frac_fp64_peak=FLOPS_MAPPED*L_/tk/res['fma64_flops'])
    mesh = L.build.__defaults__[0]['coarse']; hm, _ = plate_material()
    inv, vol, *_ = geometry(mesh, ~mesh.recess_elements)
    det = DeterministicMappedStorage(cp, SimpleNamespace(mesh=SimpleNamespace(order=5, element_nodes=mesh.elements[~mesh.recess_elements]),
                                                         inverse_jacobians=inv, volume_weights_m3=vol, material=hm), ns); del inv, vol
    td = _gpu_time(lambda: det._launch(x, y, 1.), 100)
    res['plate_kernel_deterministic'] = dict(s=td, ratio_to_atomic=td/tk, extra_bytes=2*8*3*L_+ (8+8)*L_)
    del det; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    res['body_stiffness_graph_s'] = _gpu_time(lambda: g.graphs['stiffness'].launch(), 200)
    res['body_mass_damped_graph_s'] = _gpu_time(lambda: g.graphs['mass_c'].launch(), 200)
    res['body'] = dict(N=int(g.N), nd=int(g.nd), it_d=g.it_d, it_m=g.it_m, it_c=g.it_c, nnz={k: int(v.nnz) for k, v in g.g.items()},
                       kernels_per_step=4+3*g.it_d+3+2+1+1+3*g.it_c+1)
    c = cp.asarray(slab.eta*dt/2); u, uo, a = (_rand(cp, slab.n) for _ in range(3))
    res['cd_update_s'] = _gpu_time(lambda: slab.update(u, uo, a, c, dt*dt), 100); res['cd_update_bytes'] = 5*8*slab.n
    res['vector_pass_s (r *= -1)'] = _gpu_time(lambda: a.__imul__(-1.), 100)
    print(json.dumps(res, indent=1, default=float)); _save('micro', res)


# ----------------------------------------------------------------------------------------------------------- proto
_PROTO = r'''
#ifndef GEOM
#define GEOM double
#endif
#ifndef REAL
#define REAL double
#endif
#define N3 216
// production kernel with geometry type GEOM and arithmetic type REAL (x, y stay double)
extern "C" __global__ void mapped(const REAL* D, const int* ids, const GEOM* inverse, const GEOM* volume, const double* x, double* y,
                                  long long ns, REAL lam, REAL mu, double scale, int ne, const int* list) {
    int e = list ? list[blockIdx.x] : blockIdx.x, t = threadIdx.x; if (blockIdx.x >= ne) return;
    const int q = 6, n = N3; __shared__ REAL u[3*N3], flux[9*N3];
    int i = t/(q*q), j = (t/q)%q, k = t%q; long long node = 0;
    if (t < n) { node = ids[(long long)e*n+t]; for (int c = 0; c < 3; ++c) u[c*n+t] = (REAL)x[node+c*ns]; }
    __syncthreads();
    if (t < n) {
        const GEOM* J = inverse+((long long)e*n+t)*9; REAL g[9];
        for (int c = 0; c < 3; ++c) {
            REAL dx = 0, dy = 0, dz = 0;
            for (int l = 0; l < q; ++l) { dx += D[i*q+l]*u[c*n+(l*q+j)*q+k]; dy += D[j*q+l]*u[c*n+(i*q+l)*q+k]; dz += D[k*q+l]*u[c*n+(i*q+j)*q+l]; }
            for (int b = 0; b < 3; ++b) g[c*3+b] = dx*(REAL)J[b]+dy*(REAL)J[3+b]+dz*(REAL)J[6+b];
        }
        REAL trace = g[0]+g[4]+g[8], weight = (REAL)volume[(long long)e*n+t];
        for (int c = 0; c < 3; ++c) for (int a = 0; a < 3; ++a) {
            REAL value = 0;
            for (int b = 0; b < 3; ++b) { REAL s = mu*(g[c*3+b]+g[b*3+c]); if (c == b) s += lam*trace; value += s*(REAL)J[a*3+b]; }
            flux[(c*3+a)*n+t] = weight*value;
        }
    }
    __syncthreads();
    if (t < n) for (int c = 0; c < 3; ++c) {
        REAL v = 0;
        for (int l = 0; l < q; ++l) { v += D[l*q+i]*flux[(c*3)*n+(l*q+j)*q+k]; v += D[l*q+j]*flux[(c*3+1)*n+(i*q+l)*q+k]; v += D[l*q+k]*flux[(c*3+2)*n+(i*q+j)*q+l]; }
        atomicAdd(y+node+c*ns, scale*(double)v);
    }
}
// constant-geometry path: axis-aligned uniform cell, inverse Jacobian diag(jx, jy, jz) and det per class; no per-node geometry
extern "C" __global__ void affine(const REAL* D, const REAL* w1, const int* ids, const int* cls, const double* tab, const double* x,
                                  double* y, long long ns, REAL lam, REAL mu, double scale, int ne, const int* list) {
    if (blockIdx.x >= ne) return; int e = list[blockIdx.x], t = threadIdx.x;
    const int q = 6, n = N3; __shared__ REAL u[3*N3], flux[9*N3];
    int i = t/(q*q), j = (t/q)%q, k = t%q; long long node = 0;
    if (t < n) { node = ids[(long long)e*n+t]; for (int c = 0; c < 3; ++c) u[c*n+t] = (REAL)x[node+c*ns]; }
    __syncthreads();
    if (t < n) {
        const double* T = tab+4*cls[e]; REAL jj[3] = {(REAL)T[0], (REAL)T[1], (REAL)T[2]}; REAL g[9];
        for (int c = 0; c < 3; ++c) {
            REAL dx = 0, dy = 0, dz = 0;
            for (int l = 0; l < q; ++l) { dx += D[i*q+l]*u[c*n+(l*q+j)*q+k]; dy += D[j*q+l]*u[c*n+(i*q+l)*q+k]; dz += D[k*q+l]*u[c*n+(i*q+j)*q+l]; }
            g[c*3] = dx*jj[0]; g[c*3+1] = dy*jj[1]; g[c*3+2] = dz*jj[2];
        }
        REAL trace = g[0]+g[4]+g[8], weight = w1[i]*w1[j]*w1[k]*(REAL)T[3];
        for (int c = 0; c < 3; ++c) for (int a = 0; a < 3; ++a) {
            REAL s = mu*(g[c*3+a]+g[a*3+c]); if (c == a) s += lam*trace; flux[(c*3+a)*n+t] = weight*(s*jj[a]);
        }
    }
    __syncthreads();
    if (t < n) for (int c = 0; c < 3; ++c) {
        REAL v = 0;
        for (int l = 0; l < q; ++l) { v += D[l*q+i]*flux[(c*3)*n+(l*q+j)*q+k]; v += D[l*q+j]*flux[(c*3+1)*n+(i*q+l)*q+k]; v += D[l*q+k]*flux[(c*3+2)*n+(i*q+j)*q+l]; }
        atomicAdd(y+node+c*ns, scale*(double)v);
    }
}
'''


def _batched_src():
    """Batched deterministic-local kernel derived textually from the production kernel: the per-field arithmetic is the
    production code (geometry read through the same pointer); only a loop over fields is added around it."""
    from traxis.deterministic_mapped import _ELEM
    s = _ELEM.replace('mapped_tensor_local', 'batched_local').replace(
        'double lam, double mu, double scale, int ne) {', 'double lam, double mu, double scale, int ne, int nb, long long xs, long long cs) {')
    head, body = s.split('    long long node=0;\n', 1)
    body = body.replace('x[node+c*ns]', 'x[b*xs+node+c*ns]').replace('contrib[((long long)e*3+c)*n+t]', 'contrib[b*cs+((long long)e*3+c)*n+t]')
    body = body.rstrip().rstrip('}').rstrip()
    assert body.count('x[b*xs') == 1 and body.count('contrib[b*cs') == 1
    return head+'    long long node=0;\n    for(int b=0;b<nb;++b){\n'+body+'\n    __syncthreads();\n    }\n}\n'


def proto():
    import cupy as cp
    from examples import q5_step5_layout as L
    from traxis.deterministic_mapped import DeterministicMappedStorage
    from traxis.material_config import plate_material
    from traxis.recess_slab import geometry
    from traxis.tensor_hex import line_rule
    from types import SimpleNamespace
    from traxis.peak_monitor import PeakMonitor
    _estimate('proto', 2.0, 3.2, 200)
    res = {}; dt = _plan_dt()
    with PeakMonitor() as mon:
        slab, probes, info = L.build('C-D'); st = slab.st; ns = st.ns; g = slab.group
        mesh = L.build.__defaults__[0]['coarse']; hm, _ = plate_material(); keep = ~mesh.recess_elements; els = mesh.elements[keep]; ne = len(els)
        inv, vol, *_ = geometry(mesh, keep); lam, mu = hm.lame
        _, w, Dm, *_ = line_rule(5)
        # --- classify uniform (axis-aligned, constant) cells
        diag = inv[:, :, [0, 1, 2], [0, 1, 2]]; off = np.abs(inv).sum(axis=(2, 3))-np.abs(diag).sum(axis=2)
        const = (np.abs(diag-diag[:, :1]).max(axis=(1, 2)) <= 1e-12*np.abs(diag).max()) & (off.max(axis=1) <= 1e-12*np.abs(diag).max())
        dets = vol/np.einsum('i,j,k->ijk', w, w, w).ravel()[None]; const &= np.abs(dets-dets[:, :1]).max(axis=1) <= 1e-12*dets[:, :1].ravel()
        keys = np.c_[diag[:, 0], dets[:, :1]]; kn = keys[const]/np.abs(keys[const]).max(axis=0)
        _, cls = np.unique(np.round(kn, 10), axis=0, return_inverse=True); cls = cls.ravel()
        cls_all = np.full(ne, -1, np.int32); cls_all[const] = cls
        tabx = keys[const][np.unique(cls, return_index=True)[1]]
        res['uniform_cells'] = dict(elements=ne, uniform=int(const.sum()), fraction=float(const.mean()), classes=len(tabx))
        print(res['uniform_cells'], flush=True)
        mod = {}
        for tag, opts in (('f64', ()), ('geom32', ('-DGEOM=float',)), ('f32', ('-DGEOM=float', '-DREAL=float'))):
            mod[tag] = cp.RawModule(code=_PROTO, options=('--std=c++11',)+opts)
        ids = cp.asarray(els, dtype=cp.int32); D64 = cp.asarray(Dm); D32 = D64.astype(cp.float32); w64 = cp.asarray(w); w32 = w64.astype(cp.float32)
        G = {'f64': (cp.asarray(inv), cp.asarray(vol)), 'geom32': (cp.asarray(inv, dtype=cp.float32), cp.asarray(vol, dtype=cp.float32))}
        G['f32'] = G['geom32']
        all_list = cp.arange(ne, dtype=cp.int32); uni = cp.asarray(np.flatnonzero(const).astype(np.int32)); gen = cp.asarray(np.flatnonzero(~const).astype(np.int32))
        tab_d = cp.asarray(np.ascontiguousarray(tabx.ravel())); cls_d = cp.asarray(cls_all)
        # smooth test field: 8 mm wavelength (A0 at ~300 kHz) in all components, plus a random field
        p = mesh.points; xs = [cp.asarray(np.tile(np.sin(2*np.pi*p[:, 0]/.008)*np.cos(2*np.pi*p[:, 1]/.011), 3)),
                               cp.asarray(np.random.default_rng(0).random(3*ns))]
        y_ref = cp.empty(3*ns); y = cp.empty(3*ns)

        def ref(x): st._launch(x, y_ref, 1.); return y_ref.copy()

        def run(tag, x, out, split):
            dd, ww = (D32, w32) if tag == 'f32' else (D64, w64); inv_, vol_ = G[tag]; out.fill(0.)
            L_, M_ = (np.float32, np.float32) if tag == 'f32' else (np.float64, np.float64)
            km, ka = mod[tag].get_function('mapped'), mod[tag].get_function('affine')
            lst = gen if split else all_list
            km((len(lst),), (256,), (dd, ids, inv_, vol_, x, out, np.int64(ns), L_(lam), M_(mu), np.float64(1.), np.int32(len(lst)), lst))
            if split: ka((len(uni),), (256,), (dd, ww, ids, cls_d, tab_d, x, out, np.int64(ns), L_(lam), M_(mu), np.float64(1.), np.int32(len(uni)), uni))
        rounds = []
        for _ in range(5):
            rounds.append([_gpu_time(lambda: st._launch(xs[1], y, 1.), 50), _gpu_time(lambda: st._launch(xs[0], y, 1.), 50)])
        res['production_atomic_rounds_s (random, smooth)'] = rounds; t_prod = float(np.median(np.array(rounds)[:, 0])); res['production_atomic_s'] = t_prod
        print('production atomic rounds', rounds, flush=True)
        for tag in ('f64', 'geom32', 'f32'):
            for split in (False, True):
                nm = f"{tag}{'+affine' if split else ''}"
                t = _gpu_time(lambda: run(tag, xs[1], y, split), 100); errs = []
                for x in xs:
                    yr = ref(x); run(tag, x, y, split); errs.append(float(cp.linalg.norm(y-yr)/cp.linalg.norm(yr)))
                res[nm] = dict(s=t, speedup_vs_production=t_prod/t, rel_err_smooth_field=errs[0], rel_err_random_field=errs[1])
                print(nm, res[nm], flush=True)
        # uniform cells only: timing of the two paths on the same elements
        kmf, kaf = mod['f64'].get_function('mapped'), mod['f64'].get_function('affine'); inv_, vol_ = G['f64']
        res['uniform_cells_only'] = dict(
            mapped_s=_gpu_time(lambda: kmf((len(uni),), (256,), (D64, ids, inv_, vol_, xs[1], y, np.int64(ns), np.float64(lam), np.float64(mu), np.float64(1.), np.int32(len(uni)), uni)), 100),
            affine_s=_gpu_time(lambda: kaf((len(uni),), (256,), (D64, w64, ids, cls_d, tab_d, xs[1], y, np.int64(ns), np.float64(lam), np.float64(mu), np.float64(1.), np.int32(len(uni)), uni)), 100))
        print(res['uniform_cells_only'], flush=True)
        del G, inv_, vol_; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        # --- batched deterministic kernel: bitwise check per field against the production deterministic kernel
        det = DeterministicMappedStorage(cp, SimpleNamespace(mesh=SimpleNamespace(order=5, element_nodes=els), inverse_jacobians=inv,
                                                              volume_weights_m3=vol, material=hm), ns); del inv, vol; gc.collect()
        kb = cp.RawKernel(_batched_src(), 'batched_local', options=('--std=c++11', '-DLOCAL_NODES=216'))
        t1 = _gpu_time(lambda: det._launch(xs[1], y, 1.), 100); res['batched'] = {'deterministic_single_s': t1}
        for nb in (1, 2, 4, 8):
            free0 = cp.cuda.runtime.memGetInfo()[0]
            X = cp.asarray(np.random.default_rng(nb).random((nb, 3*ns))); Y = cp.empty_like(X); C = cp.zeros(nb*ne*3*216)

            def bat():
                kb((ne,), (256,), (det.derivative, det.indices, det.inverse, det.volume, X, C, np.int32(5), np.int64(ns), np.float64(det.lam),
                                   np.float64(det.mu), np.float64(1.), np.int32(ne), np.int32(nb), np.int64(3*ns), np.int64(ne*3*216)))
                for b in range(nb): det.k_gather(((3*ns+255)//256,), (256,), (det.ptr, det.base, C[b*ne*3*216:], Y[b], np.int64(ns), np.int32(216)))
            tb = _gpu_time(bat, 30); bat(); same = []
            for b in range(nb): det._launch(X[b], y, 1.); same.append(bool(cp.array_equal(Y[b], y)))
            res['batched'][nb] = dict(s=tb, s_per_field=tb/nb, speedup_per_field=t1/(tb/nb), bitwise_equal_all_fields=all(same),
                                      device_bytes_fields=int(X.nbytes+Y.nbytes+C.nbytes), device_free_drop=int(free0-cp.cuda.runtime.memGetInfo()[0]))
            print('batched', nb, res['batched'][nb], flush=True); del X, Y, C; cp.get_default_memory_pool().free_all_blocks()
        del det; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        # --- body CG latency vs width: time of one CG kernel triple at the actual size and at 8x the size (proxy for 8 RHS)
        res['body_graphs'] = dict(stiffness_s=_gpu_time(lambda: g.graphs['stiffness'].launch(), 200))
        g.set_damping_dt(dt); res['body_graphs']['mass_damped_s'] = _gpu_time(lambda: g.graphs['mass_c'].launch(), 200)
        from scipy import sparse
        for mult in (1, 2, 4, 8):
            A = sparse.block_diag([g.A_c]*mult, format='csr'); from traxis.sparse_pzt import _Csr
            Ad = _Csr(A, cp); n = A.shape[0]; xx = _rand(cp, n); yy = cp.empty(n); s_ = cp.zeros(4); dinv = cp.asarray(np.tile(g.dinv_c, mult))
            wv = [cp.zeros(n) for _ in range(5)]

            def it():
                g.k['csr_dot'](((n+7)//8,), (256,), (Ad.p, Ad.j, Ad.v, xx, yy, xx, s_[1:], np.int32(n), np.int32(1)))
                g.k['cg_a'](((n+255)//256,), (256,), (wv[0], wv[1], wv[2], xx, yy, dinv, s_, s_[2:], np.int32(n)))
                g.k['cg_b'](((n+255)//256,), (256,), (wv[3], wv[2], s_, np.int32(n)))
            res['body_graphs'][f'cg_iteration_s_x{mult}'] = _gpu_time(it, 500)
            print('cg iteration', mult, res['body_graphs'][f'cg_iteration_s_x{mult}'], flush=True)
    res.update(mon.peaks()); _save('proto', res)


_SPMM = r'''
// one warp per row, NB right-hand sides stored as NB separate vectors (x + b*n); per right-hand side the arithmetic is
// the production csr_dot's (same lane-strided accumulation, same shuffle reduction)
extern "C" __global__ void csr_spmm(const int* p, const int* j, const double* v, const double* x, double* y, int n, int nb) {
    int lane = threadIdx.x & 31, wrp = threadIdx.x >> 5, r = blockIdx.x*8 + wrp;
    double a[NBMAX];
    for (int b = 0; b < nb; ++b) a[b] = 0.;
    if (r < n) for (int k = p[r]+lane; k < p[r+1]; k += 32) { double vk = v[k]; int jk = j[k]; for (int b = 0; b < nb; ++b) a[b] += vk*x[b*(long long)n+jk]; }
    for (int b = 0; b < nb; ++b) {
        double t = a[b];
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
        if (lane == 0 && r < n) y[b*(long long)n+r] = t;
    }
}
// same, right-hand sides interleaved: x[col*nb + b] (one gather fetches all right-hand sides of a column)
extern "C" __global__ void csr_spmm_il(const int* p, const int* j, const double* v, const double* x, double* y, int n, int nb) {
    int lane = threadIdx.x & 31, wrp = threadIdx.x >> 5, r = blockIdx.x*8 + wrp;
    double a[NBMAX];
    for (int b = 0; b < nb; ++b) a[b] = 0.;
    if (r < n) for (int k = p[r]+lane; k < p[r+1]; k += 32) { double vk = v[k]; long long jk = (long long)j[k]*nb; for (int b = 0; b < nb; ++b) a[b] += vk*x[jk+b]; }
    for (int b = 0; b < nb; ++b) {
        double t = a[b];
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
        if (lane == 0 && r < n) y[b*(long long)n+r] = t;
    }
}
'''


def spmm():
    import cupy as cp
    from examples import q5_step5_layout as L
    from traxis.sparse_pzt import _Csr
    _estimate('spmm', 1.6, 2.0, 120)
    dt = _plan_dt(); slab, probes, info = L.build('C-D'); g = slab.group; g.set_damping_dt(dt); res = {}
    k = cp.RawKernel(_SPMM, 'csr_spmm', options=('-DNBMAX=8',)); kil = cp.RawKernel(_SPMM, 'csr_spmm_il', options=('-DNBMAX=8',))
    for name in ('A_c', 'D', 'K'):
        A = g.g[name]; n = A.n; r1 = {}
        x1 = _rand(cp, n); y1 = cp.empty(n); dummy = cp.zeros(4)
        r1['csr_dot_s'] = t1 = _gpu_time(lambda: g.k['csr_dot'](((n+7)//8,), (256,), (A.p, A.j, A.v, x1, y1, dummy, dummy, np.int32(n), np.int32(0))), 300)
        for nb in (1, 2, 4, 8):
            X = cp.asarray(np.random.default_rng(nb).random((nb, n))); Y = cp.empty_like(X)
            t = _gpu_time(lambda: k(((n+7)//8,), (256,), (A.p, A.j, A.v, X, Y, np.int32(n), np.int32(nb))), 300)
            same = []
            for b in range(nb):
                g.k['csr_dot'](((n+7)//8,), (256,), (A.p, A.j, A.v, X[b], y1, dummy, dummy, np.int32(n), np.int32(0))); same.append(bool(cp.array_equal(Y[b], y1)))
            Xi = cp.ascontiguousarray(X.T); Yi = cp.empty_like(X)
            ti = _gpu_time(lambda: kil(((n+7)//8,), (256,), (A.p, A.j, A.v, Xi, Yi, np.int32(n), np.int32(nb))), 300)
            same_i = [bool(cp.array_equal(Yi[b], Y[b])) for b in range(nb)]
            r1[f"nb{nb}"] = dict(s=t, s_per_rhs=t/nb, speedup_per_rhs=t1/(t/nb), bitwise_equal_all=all(same),
                                 interleaved_s=ti, interleaved_speedup_per_rhs=t1/(ti/nb), interleaved_bitwise_equal_all=all(same_i))
        res[name] = dict(n=n, nnz=A.nnz, **r1); print(name, res[name], flush=True)
    # stable step of uniform-grid-only slabs (no patches, no recess elements removed, flat interface at 1.5 mm)
    from traxis.layout_slab import build_mesh, host_system
    from traxis.material_config import plate_material
    hm, _ = plate_material(); res['host_dt_uniform_grid_s'] = {}
    for nm, h in (('coarse 2.5 mm', .0025), ('fine 2.0 mm', .002)):
        mesh = build_mesh(.04, .02, h, L.TH, interface_z=L.DEPTH); _, _, inf = host_system(mesh, hm, power_iterations=400)
        res['host_dt_uniform_grid_s'][nm] = inf['host_dt_s']; print(nm, 'uniform host dt', inf['host_dt_s'], flush=True)
    _save('spmm', res)


OUTS = Path('outputs/q5-speed')


def dtrun(nm):
    import cupy as cp
    from examples import q5_step5_layout as L
    from traxis.peak_monitor import PeakMonitor
    from traxis.time_step import coupled_step
    plan = json.loads((L.OUT/'layout_plan.json').read_text()); dt = plan[nm]['time_step']['limit_dt_s']; steps = math.ceil(L.T_REC/dt)
    est = steps*11.6e-3; _estimate(f'dtrun {nm} at {dt*1e9:.4f} ns, {steps} steps', 1.2, 1.9, round(est))
    if est > 600: raise RuntimeError('over the 10 min limit')
    with PeakMonitor() as mon:
        slab, probes, info = L.build(nm); _, rep = coupled_step(slab, dt, policy='raise', log=None)
        imp = np.zeros(steps); imp[0] = 1.
        t0 = time.perf_counter(); r = slab.run(dt, imp, steps, actuator=0, receivers=(1, 0), probes=probes, residual_check_every=1000, log=lambda s: None)
        wall = time.perf_counter()-t0; resid = max(max(x['potential'], x['mass']) for x in slab.residual_log); del slab; gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    meta = dict(case=nm, dt_s=dt, steps=steps, wall_s=wall, max_cg_residual=resid, time_step=rep, **mon.peaks())
    OUTS.mkdir(parents=True, exist_ok=True); np.savez(OUTS/f'{nm}-dt-own.npz', disp=r.disp, volt=r.volt, dt=dt, meta=json.dumps(meta, default=str))
    print('DONE', nm, f'{wall:.0f} s', meta, flush=True)


def dtana():
    from scipy.interpolate import CubicSpline
    from examples import q5_step5_layout as L
    from traxis.mesh_pass_metrics import compare
    ref = {n: dict(np.load(L.OUT/f'{n}.npz')) for n in ('C-D', 'C-H')}; new = {n: dict(np.load(OUTS/f'{n}-dt-own.npz')) for n in ('C-D', 'C-H')}
    dt0 = float(ref['C-D']['dt']); dt1 = float(new['C-D']['dt']); n0 = len(ref['C-D']['volt']); n1 = len(new['C-D']['volt'])
    T = min(n0*dt0, n1*dt1); n0 = int(T/dt0); n1 = int(T/dt1); res = dict(dt_ref_s=dt0, dt_new_s=dt1, record_s=T)
    A = {k: L.channels(v) for k, v in ref.items()}; B = {k: L.channels(v) for k, v in new.items()}
    for tag, aligned in [(t, False) for t in ('defect', 'healthy', 'defect_minus_healthy', 'resampling_only')]+[
            (t, True) for t in ('defect', 'healthy', 'defect_minus_healthy')]:
        rows = []
        for q in A['C-D']:
            if tag == 'defect': ya, yb = A['C-D'][q], B['C-D'][q]
            elif tag == 'healthy': ya, yb = A['C-H'][q], B['C-H'][q]
            elif tag == 'defect_minus_healthy': ya, yb = A['C-D'][q]-A['C-H'][q], B['C-D'][q]-B['C-H'][q]
            else: ya = yb = A['C-D'][q]
            for fc in L.FREQS:
                t0, ba = L.bursts(ya, dt0, n0, fc)
                if tag == 'resampling_only':        # reference burst -> new grid -> back to the reference grid
                    t1 = np.arange(int(t0[-1]/dt1)+1)*dt1; bb = CubicSpline(t1, CubicSpline(t0, ba)(t1))(t0[t0 <= t1[-1]])
                elif aligned:                        # run() stores u^(k+1) in slot k: true time of slot k is (k+1) dt
                    t1, b1 = L.bursts(yb, dt1, n1, fc); tq = t0+dt0; bb = CubicSpline(t1+dt1, b1)(tq[tq <= t1[-1]+dt1])
                else:
                    t1, b1 = L.bursts(yb, dt1, n1, fc); bb = CubicSpline(t1, b1)(t0[t0 <= t1[-1]])
                m = len(bb); row = compare(t0[:m], ba[:m], bb, fc, float(t0[m-1]))
                row.update(quantity=q, judged=bool(fc >= 100e3 and fc not in L.DIP)); rows.append(row)
        tag = tag+(' (slot k at (k+1) dt)' if aligned else ' (slot k at k dt, as Step 5)')
        v = L.verdict(rows); res[tag] = dict(verdict=v, rows=rows)
        per_f = {}
        for r in rows:
            if r.get('envelope_relative') is not None:
                f = int(r['frequency_hz']/1e3); per_f[f] = max(per_f.get(f, 0.), r['envelope_relative'])
        res[tag]['max_envelope_by_khz'] = per_f
        print(tag, {k: v[k] for k in ('worst_envelope', 'worst_phase_periods', 'worst_arrival_periods', 'pass_')}, per_f, flush=True)
    _save('dt_sensitivity', res)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'dtrun': dtrun(sys.argv[2])
    else: {'setup': setup, 'steps': steps, 'micro': micro, 'proto': proto, 'spmm': spmm, 'dtana': dtana}[a]()
