"""Q5 coupled plate + PZT solver: the adopted default speed stack, the plate-precision rule and the legacy reference.

Defaults (adopted after speedup rounds 1 and 2; docs/q5-solver-defaults.md):
  (a) lumped (GLL-diagonal) PZT body mass           body_mass='lumped'
  (b) deterministic CG + fused step                  deterministic_cg=True (the engine fuses the step)
  (c) constant-geometry plate kernel                 constant_geometry=True
  (d) FP32 plate kernel (FP64 state/accumulation)    plate_precision='auto' -> 'fp32' on consumer GPUs, 'fp64' on data-centre GPUs
  (i) condensed PZT potential                        condensed_potential=True
  (g) CUDA graphs                                    cuda_graph_steps=48
  (e2) ME4 at 2x the CD step                         time_scheme='me4', me4_multiple=2
Built in, OFF by default:
  (h) batched transmitters                           batched_transmitters=False
  (j) on-GPU running DFT of a surface wavefield      running_dft=False
Legacy reference (legacy_reference=True, CLI --legacy-reference): consistent mass, FP64, central difference, CG potential,
no graphs, sparse_pzt.SparseCoupledSlab.run exactly as the reference runs were made.

The physics (mesh, materials, bond, damping, sources, probes) is the caller's and is never changed here. The time step dt0
passed to run() is the model's central-difference step; with ME4 the run uses dt = me4_multiple * dt0 over the same record
length, after checking dt <= ME4_MARGIN * sqrt(3) * (the coupled operator's stable CD step).
"""
import dataclasses
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PLATE_PRECISIONS = ('auto', 'fp32', 'fp64')
ME4_MARGIN = .95
# compute capabilities of the data-centre GPUs with full-rate (1:2) FP64: P100 6.0, V100 7.0, A100/A30 8.0, H100/H200 9.0,
# B100/B200 10.0. Every other capability (consumer GeForce/RTX, workstation, L4/L40 at 8.9, ...) has 1:32-1:64 FP64.
FULL_RATE_FP64_CC = {(6, 0), (7, 0), (8, 0), (9, 0), (10, 0)}


@dataclasses.dataclass
class SolverConfig:
    body_mass: str = 'lumped'
    deterministic_cg: bool = True
    constant_geometry: bool = True
    plate_precision: str = 'auto'
    condensed_potential: bool = True
    cuda_graph_steps: int = 48
    time_scheme: str = 'me4'
    me4_multiple: int = 2
    batched_transmitters: bool = False
    running_dft: bool = False
    legacy_reference: bool = False
    cg_iterations: tuple = (50, 64)

    def __post_init__(self):
        if self.plate_precision not in PLATE_PRECISIONS: raise ValueError(f'plate_precision must be one of {PLATE_PRECISIONS}')
        if self.time_scheme not in ('cd', 'me4'): raise ValueError('time_scheme must be cd or me4')
        if self.body_mass not in ('lumped', 'consistent'): raise ValueError('body_mass must be lumped or consistent')
        if self.cuda_graph_steps % 3: raise ValueError('cuda_graph_steps must be a multiple of 3')
        self.cg_iterations = tuple(self.cg_iterations)

    @classmethod
    def legacy(cls, **kw):
        """The original reference path."""
        return cls(body_mass='consistent', deterministic_cg=False, constant_geometry=False, plate_precision='fp64',
                   condensed_potential=False, cuda_graph_steps=0, time_scheme='cd', me4_multiple=1, legacy_reference=True, **kw)

    def as_dict(self):
        return dataclasses.asdict(self)


def add_solver_arguments(parser):
    """CLI flags shared by the runners."""
    g = parser.add_argument_group('solver')
    g.add_argument('--legacy-reference', action='store_true', help='original reference path (consistent mass, FP64, CD, no graphs/condensation)')
    g.add_argument('--plate-precision', choices=PLATE_PRECISIONS, default='auto', help='plate kernel precision (default auto)')
    g.add_argument('--batched-transmitters', action='store_true', help='(h) batched transmitters (off by default)')
    g.add_argument('--running-dft', action='store_true', help='(j) on-GPU running DFT (off by default)')
    return parser


def config_from_args(args):
    if getattr(args, 'legacy_reference', False):
        if args.plate_precision not in ('auto', 'fp64') or args.batched_transmitters or args.running_dft:
            raise SystemExit('--legacy-reference cannot be combined with --plate-precision fp32, --batched-transmitters or --running-dft')
        return SolverConfig.legacy()
    return SolverConfig(plate_precision=args.plate_precision, batched_transmitters=args.batched_transmitters, running_dft=args.running_dft)


def gpu_info(cp=None):
    if cp is None: import cupy as cp
    d = cp.cuda.Device(); p = cp.cuda.runtime.getDeviceProperties(d.id)
    name = p['name'].decode() if isinstance(p['name'], bytes) else str(p['name'])
    return dict(name=name, compute_capability=[int(p['major']), int(p['minor'])], total_memory_bytes=int(p['totalGlobalMem']))


def resolve_plate_precision(setting, gpu=None):
    """'fp32' / 'fp64' as given; 'auto' -> 'fp64' on data-centre GPUs with full-rate FP64, else 'fp32'. Returns (used, reason)."""
    if setting not in PLATE_PRECISIONS: raise ValueError(setting)
    if setting != 'auto': return setting, f'set explicitly ({setting})'
    gpu = gpu or gpu_info(); cc = tuple(gpu['compute_capability'])
    if cc in FULL_RATE_FP64_CC: return 'fp64', f"auto: {gpu['name']} (compute capability {cc[0]}.{cc[1]}) has full-rate FP64"
    return 'fp32', f"auto: {gpu['name']} (compute capability {cc[0]}.{cc[1]}) has reduced-rate FP64"


def git_commit(path=None):
    root = Path(path or Path(__file__).resolve().parent)
    try:
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        return dict(commit=h or None, dirty=bool(dirty), dirty_files=dirty.splitlines()[:50] if dirty else [])
    except Exception as e:                                                          # pragma: no cover
        return dict(commit=None, dirty=None, error=repr(e))


class CoupledSolver:
    """Build with the caller's host system (layout_slab.host_system output), constraints, PZT bodies (built with
    config.body_mass) and damping; run with the model's CD step dt0."""

    def __init__(self, config, base, fixed, bodies, eta, *, mesh=None, material=None, defect=False, gpu=None):
        import cupy as cp
        self.cfg = config; self.cp = cp; self.bodies = bodies; self.gpu = gpu or gpu_info(cp)
        for b in bodies:
            mass = 'lumped' if (b.M.nnz == b.M.shape[0]) else 'consistent'
            if mass != config.body_mass: raise ValueError(f'bodies were built with {mass} mass, the config asks for {config.body_mass}')
        if config.legacy_reference:
            from traxis.sparse_pzt import SparseCoupledSlab
            self.precision, self.precision_reason = 'fp64', 'legacy reference (FP64 host kernel)'
            self.slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=config.cg_iterations); self.plate = None
        else:
            from traxis.q5_fast_ops import FastSlab, plate_storage
            if mesh is None or material is None: raise ValueError('mesh and material are needed for the plate kernel')
            self.precision, self.precision_reason = resolve_plate_precision(config.plate_precision, self.gpu)
            self.plate = plate_storage(mesh, material, defect=defect, affine=config.constant_geometry, fp32=self.precision == 'fp32')
            base.stiffness.storage = self.plate
            import gc; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
            self.slab = FastSlab(base, fixed, bodies, eta, iterations=config.cg_iterations, det_cg=config.deterministic_cg, plate=self.plate)
        self.n = int(self.slab.n); self.engine = None; self.stable = {}

    # ------------------------------------------------------------------------------------------------------ run
    def run(self, dt0, signal_v, steps0, *, actuator=0, receivers=(1, 0), probes=None, residual_check_every=1000, energy_every=0,
            actuators=None, dft=None, log=None, progress=None):
        """dt0, steps0: the model's CD step and step count (record length steps0 * dt0). Returns SimpleNamespace(disp
        (steps, 3, P), volt (steps, len(receivers)), dt, steps, energy, wall_s, metadata); with batched transmitters
        (actuators=(...)) disp/volt carry a leading member axis."""
        from traxis.time_step import coupled_step
        cfg = self.cfg; t_all = time.perf_counter()
        if actuators is not None and len(actuators) > 1 and not cfg.batched_transmitters:
            raise ValueError('several actuators need batched_transmitters=True (h, off by default)')
        if dft is not None and not cfg.running_dft: raise ValueError('a DFT request needs running_dft=True (j, off by default)')
        if cfg.legacy_reference:
            _, own = coupled_step(self.slab, None, log=None); _, ts = coupled_step(self.slab, dt0, policy='raise', log=None)   # as the reference runs
            self.stable = dict(coupled_cd_s=own['stable_dt_s'], limit_s=ts['limit_dt_s'])
            kw = dict(actuator=actuator, receivers=tuple(receivers), probes=probes, residual_check_every=residual_check_every, log=log or (lambda s: None))
            if energy_every: kw['energy_every'] = energy_every
            t0 = time.perf_counter(); r = self.slab.run(dt0, signal_v, steps0, **kw); wall = time.perf_counter()-t0
            rl = self.slab.residual_log; resid = max(max(x['potential'], x['mass']) for x in rl) if rl else None
            out = SimpleNamespace(disp=r.disp, volt=r.volt, energy=getattr(r, 'energy', None), dt=dt0, steps=steps0, wall_s=wall, max_residual=resid)
            out.metadata = self.metadata(dt0, dt0, steps0, out, time.perf_counter()-t_all); return out
        from traxis.q5_engine import Engine
        acts = tuple(actuators) if actuators is not None else (actuator,)
        others = [b for b in range(len(self.bodies)) if b not in acts]
        elec = {self.bodies[b].electrical for b in others}
        if len(elec) > 1: raise ValueError('non-actuating bodies must share one electrical condition (all open or all voltage)')
        receivers_open = (elec or {'open'}) == {'open'}
        if len(acts) == 1 and receivers is not None and list(receivers) != others+[acts[0]]:
            raise ValueError(f'receivers must be the non-actuators then the actuator: {others+[acts[0]]}')
        mult = cfg.me4_multiple if cfg.time_scheme == 'me4' else 1; dt = dt0*mult; steps = math.ceil(steps0/mult-1e-9)
        self.engine = eng = Engine(self.slab, self.bodies, actuators=acts, condensed=cfg.condensed_potential, scheme=cfg.time_scheme,
                                   receivers_open=receivers_open)
        _, own = coupled_step(self.slab, None, log=None)
        st = dict(coupled_cd_s=own['stable_dt_s'])
        if cfg.condensed_potential: st['engine_cd_s'] = min(eng.stable_dt(200), eng.stable_dt(400))
        cd = min(st.values()); st['limit_s'] = (ME4_MARGIN*math.sqrt(3) if cfg.time_scheme == 'me4' else 1.)*cd; self.stable = st
        if dt > st['limit_s']:
            raise ValueError(f'dt {dt*1e9:.4f} ns ({cfg.time_scheme}, {mult} x dt0) is above the stability limit {st["limit_s"]*1e9:.4f} ns; '
                             f'use a smaller dt0 / me4_multiple or time_scheme="cd"')
        sig = np.asarray(signal_v, float)
        if mult > 1:
            if np.count_nonzero(sig[1:]): raise ValueError('ME4 with a multiple step needs the signal on the ME4 grid; only a unit impulse at step 0 is mapped')
            sig = np.r_[sig[:1], np.zeros(steps-1)]
        r = eng.run(dt, sig, steps, probes=probes, graph=cfg.cuda_graph_steps, residual_check_every=residual_check_every, dft=dft,
                    log=log, progress=progress, energy_every=energy_every)
        fin = eng.residuals(); resid = max([max(x['potential'], x['mass']) for x in eng.residual_log]+[max(fin.values())])
        if len(acts) == 1:
            m = eng.member(r, 0); out = SimpleNamespace(disp=m.disp, volt=m.volt)
        else: out = SimpleNamespace(disp=r.disp, volt=np.stack([eng.member(r, i).volt for i in range(len(acts))]), receivers=r.receivers)
        out.dt, out.steps, out.wall_s, out.max_residual = dt, steps, r.wall_s, resid
        out.energy = np.array(eng.energies) if energy_every else None; out.energy_steps = list(eng.energy_steps)
        if dft is not None: out.dft = r.dft
        out.metadata = self.metadata(dt0, dt, steps, out, time.perf_counter()-t_all, engine_memory=eng.device_bytes(), capture_s=r.capture_s,
                                     eager_steps=r.eager_steps, actuators=list(acts)); return out

    def metadata(self, dt0, dt, steps, out, total_s, **extra):
        cfg = self.cfg
        return dict(solver=dict(config=cfg.as_dict(), plate_precision_used=self.precision, plate_precision_reason=self.precision_reason,
                                batched_transmitters=cfg.batched_transmitters, running_dft=cfg.running_dft, legacy_reference=cfg.legacy_reference,
                                path='sparse_pzt.SparseCoupledSlab.run' if cfg.legacy_reference else 'q5_engine.Engine',
                                time_scheme=cfg.time_scheme, dt0_s=dt0, dt_s=dt, steps=steps, record_s=steps*dt, stable_steps_s=self.stable,
                                plate=getattr(self.plate, 'report', None), dofs=self.n, gpu=self.gpu, **extra),
                    git=git_commit(), wall_s=out.wall_s, s_per_step=out.wall_s/steps, s_per_dt0=out.wall_s/steps*dt0/dt, total_s=total_s,
                    max_residual=out.max_residual)


def json_meta(meta):
    return json.dumps(meta, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
