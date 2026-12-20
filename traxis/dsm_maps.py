"""Healthy wave-map output for the dataset method (DSM stage 4a; NEW research module, off by default).

The plate motion at selected surface nodes (top and bottom faces, 3 components) is recorded during a time-stepping run
WITHOUT a per-bin GPU accumulator (a running DFT of ~1e5 channels x 404 bins needs ~0.6 GB of device memory):
  1. every step, on the GPU, each channel x_m = u(node, c) at t_m = m dt (m = the engine's step counter after the step,
     i.e. slot m-1 = u^(m), the engine's record convention) passes through a fixed Butterworth low-pass in second-order
     sections (direct form II transposed, FP64 state);
  2. every D-th step the filter output y_m is written (FP32) to a small device ring buffer, flushed to a disk memmap;
  3. after the record, the filter is continued with zero input on the host (the record is the truncated sequence
     x_m, m = 1..M, x = 0 after it) until it has decayed, sampled at the same phase.
Spectrum (exact up to aliasing of the filtered signal above fs/2 = 1/(2 D dt)):
  X(f) = sum_m x_m e^{-i w m dt} = [ D sum_j y_{jD} e^{-i w j D dt} ] / H(e^{i w dt}),   H = prod_s sos_s.
The filter only shapes what is written; the solver state, the physics and every other record are untouched (the map
kernel reads the new displacement after the step and writes nothing the step uses).
"""
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from traxis.q5_engine import Engine

_MAP = r'''
extern "C" __global__ void map_iir(const double* u, const long long* idx, int nch, const double* sos, int nsec, double* zs,
                                   const long long* ctr, long long D, float* ring, long long ringlen) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nch) return;
    double x = u[idx[i]];
    for (int s = 0; s < nsec; s++) {
        const double* c = sos + 6*s; double* z1 = zs + (2*(long long)s)*nch; double* z2 = z1 + nch;
        double y = c[0]*x + z1[i];
        z1[i] = c[1]*x - c[4]*y + z2[i];
        z2[i] = c[2]*x - c[5]*y;
        x = y;
    }
    long long k = *ctr;
    if (k % D == 0) { long long j = k/D - 1; ring[(j % ringlen)*(long long)nch + i] = (float)x; }
}
'''


def design(dt, decimation, order=12, cutoff_hz=650e3):
    """Butterworth low-pass (scipy, second-order sections) at the full-rate step dt; returns (sos (nsec, 6), info)."""
    from scipy.signal import butter
    sos = butter(order, cutoff_hz, fs=1/dt, output='sos')
    fs_out = 1/(decimation*dt)
    return sos, dict(order=order, cutoff_hz=cutoff_hz, decimation=int(decimation), sample_dt_s=decimation*dt, fs_out_hz=fs_out,
                     alias_floor=float(response(sos, dt, np.array([fs_out-500e3]))[0].__abs__()))


def response(sos, dt, f):
    """H(e^{i w dt}) of the SOS cascade at frequencies f (Hz)."""
    z = np.exp(1j*2*np.pi*np.asarray(f, float)*dt); H = np.ones(len(z), complex)
    for b0, b1, b2, a0, a1, a2 in sos: H *= (b0+b1/z+b2/z**2)/(a0+a1/z+a2/z**2)
    return H


class MapEngine(Engine):
    """q5_engine.Engine + the map recorder (single transmitter, B = 1)."""

    def setup_map(self, nodes, ns, dt, decimation, path, *, ringlen=64, order=12, cutoff_hz=650e3):
        cp = self.cp
        if self.B != 1: raise ValueError('map output: one transmitter per run')
        nodes = np.asarray(nodes, np.int64); idx = np.concatenate([nodes+c*ns for c in range(3)])      # channel = (component, node)
        sos, info = design(dt, decimation, order, cutoff_hz)
        self.mp = SimpleNamespace(idx=cp.asarray(idx), nch=len(idx), sos=cp.asarray(sos.ravel()), nsec=len(sos), zs=cp.zeros(2*len(sos)*len(idx)),
                                  D=int(decimation), ring=cp.zeros(ringlen*len(idx), dtype=cp.float32), ringlen=ringlen, path=Path(path),
                                  sos_host=sos, info=info, nodes=nodes, ns=ns, dt=dt, flushed=0)
        self.k_map = cp.RawModule(code=_MAP).get_function('map_iir')
        return info

    def _step(self, u, uo, un, r):
        super()._step(u, uo, un, r)
        mp = getattr(self, 'mp', None)
        if mp is not None:
            self.k_map(((mp.nch+255)//256,), (256,), (un, mp.idx, np.int32(mp.nch), mp.sos, np.int32(mp.nsec), mp.zs, self.ctr,
                                                      np.int64(mp.D), mp.ring, np.int64(mp.ringlen)))

    def _flush(self, done, fh):
        """Append the ring samples j < done // D not yet written (rows are written in order to the open .npy file)."""
        mp = self.mp; avail = done//mp.D
        while mp.flushed < avail:
            j = mp.flushed; n = min(avail-j, mp.ringlen-(j % mp.ringlen))
            blk = self.cp.asnumpy(mp.ring[(j % mp.ringlen)*mp.nch:((j % mp.ringlen)+n)*mp.nch])
            fh.write(np.ascontiguousarray(blk, np.float32).tobytes()); mp.flushed += n

    def run(self, dt, signal_v, steps, *, probes=None, graph=0, residual_check_every=0, residual_limit=1e-12, dft=None, log=print,
            damping=True, progress=None, energy_every=0):
        """Engine.run with the map ring flushed between graph launches; the map record lands in mp.path ('.npy' memmap,
        (steps // D + tail, channels) float32, written sequentially)."""
        cp = self.cp; n, B = self.n, self.B; g = self.g; mp = self.mp
        if graph and graph % 3: raise ValueError('graph block must be a multiple of 3 (buffer rotation)')
        if graph and graph > mp.D: raise ValueError('graph block must not exceed the map decimation (one sample per launch at most)')
        damped = bool(damping and g.C is not None)
        if damped: g.set_damping_dt(dt)
        sig = np.zeros(steps+1); sig[:min(steps, len(signal_v))] = signal_v[:steps]
        P = 0 if probes is None else len(probes)
        R = dict(dt=dt, dt2=dt*dt, c12=dt*dt/12, damped=damped, c=cp.asarray(self.slab.eta*dt/2 if damping else 0*self.slab.eta),
                 sig=cp.asarray(sig), steps=steps, P=P, probes=cp.asarray(np.asarray(probes if P else [0], np.int64)),
                 disp=cp.zeros(B*steps*3*max(P, 1)), volt=cp.zeros(B*steps*self.nbody), dft=None)
        if damped: R['Sc'] = cp.zeros((B, 2*g.it_c+4))
        else: R['Sm0'] = cp.zeros((B, 2*g.it_m+4))
        self.R = R; self.ctr.fill(0); mp.zs.fill(0.); mp.flushed = 0
        tail = tail_samples(mp.sos_host, dt, mp.D)
        nsamp = steps//mp.D+tail; mp.path.parent.mkdir(parents=True, exist_ok=True)
        rec = open(mp.path, 'wb')                    # plain sequential writes (no memory map: no dirty mapped pages in RAM)
        np.lib.format.write_array_header_1_0(rec, dict(descr=np.lib.format.dtype_to_descr(np.dtype(np.float32)), fortran_order=False,
                                                       shape=(nsamp, mp.nch)))
        bufs = [cp.zeros((B, n)) for _ in range(3)]; r = cp.zeros((B, n)); self.residual_log = []; self.energies = []; self.energy_steps = []
        roles = [0, 1, 2]

        def one():
            u, uo, un = (bufs[i] for i in roles); self._step(u, uo, un, r); roles[:] = [roles[2], roles[0], roles[1]]
        eager = steps if not graph else min(steps, 3+(steps-3) % graph)
        cp.cuda.Device().synchronize(); t0 = time.perf_counter(); done = 0; next_check = residual_check_every or None
        flush_every = max(1, mp.ringlen//2)*mp.D
        for _ in range(eager):
            one(); done += 1
            if done % flush_every == 0: self._flush(done, rec)
            if next_check and done >= next_check: self._check(done, residual_limit, log); next_check += residual_check_every
            if progress and done % 500 == 0: progress(done, steps, time.perf_counter()-t0)
            if energy_every and done % energy_every == 0: self.energies.append(self.energy(bufs[roles[1]], bufs[roles[0]])); self.energy_steps.append(done)
        cap_s = 0.
        if graph and done < steps:
            c0 = time.perf_counter(); stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                stream.begin_capture()
                for _ in range(graph): one()
                graph_obj = stream.end_capture()
            cap_s = time.perf_counter()-c0; last = done
            while done < steps:
                graph_obj.launch(); done += graph
                if done//flush_every != last//flush_every: cp.cuda.Device().synchronize(); self._flush(done, rec); last = done
                if next_check and done >= next_check:
                    self._check(done, residual_limit, log); next_check += residual_check_every
                if progress and done % 480 < graph: progress(done, steps, time.perf_counter()-t0)
                if energy_every and done % energy_every < graph: self.energies.append(self.energy(bufs[roles[1]], bufs[roles[0]])); self.energy_steps.append(done)
        cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0
        self._flush(done, rec)
        # zero-input continuation of the filter (the record is x = 0 after the last step), same sampling phase
        zs = cp.asnumpy(mp.zs).reshape(mp.nsec, 2, mp.nch)
        y_tail = continue_zero_input(mp.sos_host, zs, done, mp.D, tail)
        if mp.flushed != steps//mp.D: raise RuntimeError(f'map: {mp.flushed} samples written, expected {steps//mp.D}')
        rec.write(np.ascontiguousarray(y_tail, np.float32).tobytes()); rec.close()
        if residual_check_every: self._check(done, residual_limit, log)
        self.final = bufs[roles[0]]
        out = SimpleNamespace(disp=cp.asnumpy(R['disp']).reshape(B, steps, 3, max(P, 1))[..., :P], volt=cp.asnumpy(R['volt']).reshape(B, steps, self.nbody),
                              wall_s=wall, capture_s=cap_s, eager_steps=eager, graph_block=graph,
                              receivers=[[b for b in range(self.nbody) if b != a]+[a] for a in self.actuators])
        self.map_meta = dict(path=str(mp.path), channels=int(mp.nch), nodes=int(len(mp.nodes)), samples=int(nsamp), tail_samples=int(tail),
                             first_sample_step=int(mp.D), decimation=int(mp.D), dt_s=dt, filter=mp.info, sos=mp.sos_host.tolist(),
                             channel_order='component-major: channel = c * nodes + node_index (c = x, y, z)',
                             convention='sample j = filtered u at t = (j + 1) D dt (slot (j + 1) D - 1); record x_m = 0 for m > steps')
        return out

    def device_bytes(self):
        d = super().device_bytes(); mp = getattr(self, 'mp', None)
        if mp is not None: d['map'] = int(mp.idx.nbytes+mp.zs.nbytes+mp.ring.nbytes+mp.sos.nbytes)
        return d


def tail_samples(sos, dt, D, rel=1e-9):
    """Decimated samples needed after the record for the filter's zero-input response to decay below rel (from its impulse
    response envelope), rounded up."""
    from scipy.signal import sosfilt
    n = 1
    while True:
        h = sosfilt(sos, np.r_[1., np.zeros(n*4096-1)])
        a = np.abs(h); peak = a.max(); tail = np.flatnonzero(a > rel*peak)[-1]
        if tail < len(h)-4096: return int(math.ceil((tail+1)/D))+1
        n *= 2


def continue_zero_input(sos, zs, done, D, tail):
    """Host continuation of the cascade from states zs (nsec, 2, nch) with x = 0 for the next steps; returns the outputs at
    the steps m > done with m % D == 0, the first `tail` of them (shape (tail, nch))."""
    from scipy.signal import sosfilt
    nch = zs.shape[2]; first = (done//D+1)*D; steps = first-done+(tail-1)*D
    zi = np.transpose(zs, (0, 2, 1)).copy()                     # (nsec, nch, 2)
    out = np.empty((tail, nch)); blk = 4096
    for a in range(0, nch, blk):
        y, _ = sosfilt(sos, np.zeros((min(blk, nch-a), steps)), axis=-1, zi=zi[:, a:a+blk, :])
        out[:, a:a+blk] = y[:, first-done-1::D][:, :tail].T
    return out


def spectrum(rec, info_or_meta, freqs, *, dt=None, D=None, sos=None, chunk=8192):
    """X(f) (len(freqs), channels) from a map record: [D sum_j y_j e^{-i w (j+1) D dt}] / H(e^{i w dt})."""
    if dt is None: dt, D, sos = info_or_meta['dt_s'], info_or_meta['decimation'], np.asarray(info_or_meta['sos'])
    y = np.asarray(rec); ns = len(y); t = (np.arange(ns)+1)*D*dt; f = np.asarray(freqs, float)
    E = np.exp(-2j*np.pi*f[:, None]*t[None, :])*D/response(sos, dt, f)[:, None]
    out = np.empty((len(f), y.shape[1]), complex)
    for a in range(0, y.shape[1], chunk): out[:, a:a+chunk] = E@y[:, a:a+chunk].astype(np.float64)
    return out


def run_coupled(solver, dt0, steps0, *, actuator, map_spec=None, probes=None, residual_check_every=1000, energy_every=0, log=None, progress=None):
    """traxis.q5_solver.CoupledSolver.run (engine path, one transmitter, CD = the dataset profile) with the map recorder.
    map_spec: None or dict(nodes, ns, decimation, path[, ringlen, order, cutoff_hz]). Returns the same namespace as
    CoupledSolver.run plus .map (metadata) when maps are recorded."""
    from traxis.time_step import coupled_step
    cfg = solver.cfg; t_all = time.perf_counter()
    if cfg.time_scheme != 'cd' or cfg.legacy_reference: raise ValueError('dataset runs: CD engine path only')
    acts = (actuator,); others = [b for b in range(len(solver.bodies)) if b != actuator]
    elec = {solver.bodies[b].electrical for b in others}
    if elec - {'open'}: raise ValueError('every non-transmitting PZT must be open')
    eng = MapEngine(solver.slab, solver.bodies, actuators=acts, condensed=cfg.condensed_potential, scheme='cd', receivers_open=True)
    solver.engine = eng
    _, own = coupled_step(solver.slab, None, log=None); st = dict(coupled_cd_s=own['stable_dt_s'])
    if cfg.condensed_potential: st['engine_cd_s'] = min(eng.stable_dt(200), eng.stable_dt(400))
    st['limit_s'] = min(v for k, v in st.items()); solver.stable = st
    if dt0 > st['limit_s']: raise ValueError(f'dt {dt0*1e9:.4f} ns is above the CD stability limit {st["limit_s"]*1e9:.4f} ns')
    if map_spec is not None:
        ms = dict(map_spec); eng.setup_map(ms.pop('nodes'), ms.pop('ns'), dt0, ms.pop('decimation'), ms.pop('path'), **ms)
    sig = np.zeros(steps0); sig[0] = 1.
    runner = eng.run if map_spec is not None else (lambda *a, **k: Engine.run(eng, *a, **k))
    r = runner(dt0, sig, steps0, probes=probes, graph=cfg.cuda_graph_steps, residual_check_every=residual_check_every, log=log,
                progress=progress, energy_every=energy_every)
    fin = eng.residuals(); resid = max([max(x['potential'], x['mass']) for x in eng.residual_log]+[max(fin.values())])
    m = eng.member(r, 0); out = SimpleNamespace(disp=m.disp, volt=m.volt, receivers=r.receivers[0])
    out.dt, out.steps, out.wall_s, out.max_residual = dt0, steps0, r.wall_s, resid
    out.energy = np.array(eng.energies) if energy_every else None; out.energy_steps = list(eng.energy_steps)
    out.metadata = solver.metadata(dt0, dt0, steps0, out, time.perf_counter()-t_all, engine_memory=eng.device_bytes(), capture_s=r.capture_s,
                                   eager_steps=r.eager_steps, actuators=list(acts))
    if map_spec is not None: out.map = eng.map_meta
    return out
