"""Prescribed nodal-force source on the bare Q5 plate (NEW; OFF by default; for validation/test runs only).

Nothing in the default solver path imports this module. It exists for literature checks whose transducer is not a PZT,
e.g. the EMATs of Diligent (2003, ch. 5): a pancake-coil EMAT applies a radial in-plane Lorentz force, which this module
represents as a radial BODY force applied uniformly through the plate thickness over a small disc. Uniform through the
thickness = symmetric about the mid-plane, so (on a mesh symmetric about the mid-plane) it excites the symmetric modes only
(S0 below the S1 cut-off) and no A0; axisymmetric, so no SH0. This is the "near-pure S0" source: the real EMAT force sits in
the electromagnetic skin depth near one surface and also excites some A0 (Diligent p. 100).

Outside the source disc, an axisymmetric radial source of any radius radiates the same outgoing cylindrical S0 field
(proportional to the first-kind Hankel function of k r about the centre); only a frequency-dependent factor depends on the
source radius. A ratio of two signals from the same source (reflected / incident) is therefore independent of the source
radius, which is why a small disc stands in both for the EMAT and for the paper's own FE ring source (radial
displacement on a 120 mm diameter hole edge, p. 90), placed at the ring centre.

Solver stack: the plate part of SolverConfig(time_scheme='cd') unchanged: the q5_fast_ops.FastPlateStorage plate kernel
with constant geometry (c) and the plate-precision rule (d), the q5_engine fused central-difference update (same kernel
text) with the mass-proportional frame term, the deterministic fixed-order host operator for the stable step, and K-step
CUDA graph replay (g). The PZT-body items (a, b, i) do not apply: there are no bodies. ME4 is not implemented here.
Records: slot k = u^(k+1) at the probe nodes (as q5_engine.Engine.run); the source signal value k is applied at step k.
"""
import math
import time
from types import SimpleNamespace

import numpy as np

_FORCE = r'''
extern "C" __global__ void force_add(const long long* idx, const double* w, int m, double* r, const double* sig, const long long* ctr) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= m) return;
    double s = sig[*ctr]; if (s == 0.) return;
    long long k = idx[i]; r[k] = __dadd_rn(r[k], __dmul_rn(w[i], s));
}
'''


def radial_disc_force(mesh, mass_diagonal, fixed, centre, radius):
    """Radial body force b(r) = sin(pi r / a) e_r (r < a, zero at the centre and at the edge), uniform through the thickness,
    lumped with the host GLL mass (nodal force = mass_i * b(r_i) / density, i.e. volume-weighted). Returns (dof indices,
    nodal forces) for the half model (y >= 0); nodes on y = 0 carry half volume and a purely x-directed force, as the full
    plate's symmetric load. Unit: N per unit body-force density amplitude (scale-free; only ratios are used)."""
    p = mesh.points; ns = len(p); d = p[:, :2]-np.asarray(centre, float)[None, :]; r = np.linalg.norm(d, axis=1)
    sel = np.flatnonzero((r > 0) & (r < radius))
    if len(sel) == 0: raise ValueError('no node inside the source disc')
    vol = np.asarray(mass_diagonal[:ns], float)[sel]          # rho * volume weight (density cancels in a ratio)
    g = np.sin(np.pi*r[sel]/radius)*vol; ex, ey = d[sel, 0]/r[sel], d[sel, 1]/r[sel]
    idx = np.r_[sel, ns+sel]; w = np.r_[g*ex, g*ey]
    keep = ~np.asarray(fixed, bool)[idx] & (np.abs(w) > 0)
    return idx[keep].astype(np.int64), w[keep]


class PlateForceSolver:
    """Bare plate (no PZT bodies) driven by a prescribed nodal force f(x) s(t). Build with layout_slab.build_mesh /
    host_system outputs (deterministic=True host) and the frame eta; run with the CD step dt (<= the host stable step)."""

    def __init__(self, config, mesh, material, base, fixed, eta, *, defect=False, gpu=None):
        import cupy as cp
        from traxis.q5_engine import _Plate, _BODY, _FUSED_CD
        from traxis.q5_fast_ops import plate_storage
        from traxis.q5_solver import gpu_info, resolve_plate_precision
        if config.time_scheme != 'cd': raise ValueError("the force-source path implements time_scheme='cd' only")
        if config.legacy_reference: raise ValueError('no legacy path for the force source')
        self.cfg = config; self.cp = cp; self.gpu = gpu or gpu_info(cp)
        self.precision, self.precision_reason = resolve_plate_precision(config.plate_precision, self.gpu)
        self.st = plate_storage(mesh, material, defect=defect, affine=config.constant_geometry, fp32=self.precision == 'fp32')
        self.plate = _Plate(cp, self.st, 1); self.n = n = 3*self.st.ns
        D = np.asarray(base.mass_diagonal, float)
        if len(D) != n or len(eta) != n or len(fixed) != n: raise ValueError('mass / eta / fixed sizes do not match the plate')
        self.Dinv = cp.asarray(1/D); keep = np.ones(n); keep[np.asarray(fixed, bool)] = 0.; self.keep = cp.asarray(keep)
        self.eta = np.asarray(eta, float); self.host_dt_s = float(base.stable_dt_s)
        mod = cp.RawModule(code=_BODY, options=('-DMAXB=1',)); self.k_rec, self.k_tick = mod.get_function('rec_b'), mod.get_function('tick')
        self.k_force = cp.RawModule(code=_FORCE).get_function('force_add')
        self.cd = cp.ElementwiseKernel('float64 r, float64 dinv, float64 u, float64 uo, float64 c, float64 keep, float64 dt2', 'float64 un',
                                       _FUSED_CD, 'fused_cd_force')
        self.ctr = cp.zeros(1, dtype=cp.int64)

    def _step(self, u, uo, un, r):
        R = self.R; n = self.n
        self.plate.apply(u, r, -1., n)                                              # r = -K u
        m = R['m']; self.k_force(((m+255)//256,), (256,), (R['idx'], R['w'], np.int32(m), r, R['sig'], self.ctr))
        self.cd(r, self.Dinv, u, uo, R['c'], self.keep, R['dt2'], un)
        P = R['P']
        if P: self.k_rec(((3*P+255)//256, 1), (256,), (un, np.int64(n), R['probes'], np.int64(n//3), R['disp'], self.ctr,
                                                      np.int64(R['steps']), np.int32(P)))
        self.k_tick((1,), (32,), (self.ctr,))

    def run(self, dt, force_idx, force_w, signal, steps, *, probes, graph=None, progress=None, damping=True):
        """Returns SimpleNamespace(disp (steps, 3, P) with slot k = u^(k+1), wall_s, metadata)."""
        cp = self.cp; n = self.n; graph = self.cfg.cuda_graph_steps if graph is None else graph
        if dt > self.host_dt_s: raise ValueError(f'dt {dt*1e9:.4f} ns is above the host stable step {self.host_dt_s*1e9:.4f} ns')
        if graph and graph % 3: raise ValueError('graph block must be a multiple of 3 (buffer rotation)')
        idx = np.asarray(force_idx, np.int64); w = np.asarray(force_w, float)
        if idx.ndim != 1 or idx.shape != w.shape or len(np.unique(idx)) != len(idx) or idx.min() < 0 or idx.max() >= n:
            raise ValueError('force DOFs must be unique plate DOF indices')
        sig = np.zeros(steps+1); s = np.asarray(signal, float); sig[:min(steps, len(s))] = s[:steps]
        P = len(probes)
        self.R = R = dict(dt2=dt*dt, c=cp.asarray(self.eta*dt/2 if damping else 0*self.eta), sig=cp.asarray(sig), steps=steps, P=P,
                          probes=cp.asarray(np.asarray(probes, np.int64)), disp=cp.zeros(steps*3*max(P, 1)),
                          idx=cp.asarray(idx), w=cp.asarray(w), m=len(idx))
        self.ctr.fill(0); bufs = [cp.zeros((1, n)) for _ in range(3)]; r = cp.zeros((1, n)); roles = [0, 1, 2]

        def one():
            u, uo, un = (bufs[i] for i in roles); self._step(u, uo, un, r); roles[:] = [roles[2], roles[0], roles[1]]
        eager = steps if not graph else min(steps, 3+(steps-3) % graph)
        cp.cuda.Device().synchronize(); t0 = time.perf_counter(); done = 0
        for _ in range(eager):
            one(); done += 1
            if progress and done % 500 == 0: progress(done, steps, time.perf_counter()-t0)
        cap_s = 0.
        if graph and done < steps:
            c0 = time.perf_counter(); stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                stream.begin_capture()
                for _ in range(graph): one()
                g = stream.end_capture()
            cap_s = time.perf_counter()-c0
            while done < steps:
                g.launch(); done += graph
                if progress and done % 4800 < graph: progress(done, steps, time.perf_counter()-t0)
        cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0; self.final = bufs[roles[0]]
        disp = cp.asnumpy(R['disp']).reshape(steps, 3, max(P, 1))[..., :P]
        meta = dict(solver=dict(path='traxis.q5_force_source.PlateForceSolver (new, off by default)', config=self.cfg.as_dict(),
                                time_scheme='cd', plate_precision_used=self.precision, plate_precision_reason=self.precision_reason,
                                plate=getattr(self.st, 'report', None), dt_s=dt, steps=steps, record_s=steps*dt, host_stable_dt_s=self.host_dt_s,
                                dofs=n, gpu=self.gpu, graph_block=graph, eager_steps=eager, capture_s=cap_s, force_dofs=int(len(idx)),
                                not_applicable=['body_mass (a)', 'deterministic_cg (b)', 'condensed_potential (i)'],
                                device_bytes=int(self.st.device_bytes())),
                    wall_s=wall, s_per_step=wall/steps)
        return SimpleNamespace(disp=disp, wall_s=wall, metadata=meta)
