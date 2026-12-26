"""How fast is this GPU?  python -m reconstruction_ai.large speed     (a few minutes)

Runs a few training steps with different model and batch sizes on training plates, measures time and GPU memory, throws the models away, and works out the GPU time of the whole plan."""
from pathlib import Path
import time

import numpy as np
import torch

from reconstruction_ai.model import build_model

from .core import now, read_json, save_json, switched
from .examples import CASES, Batches
from .fit import fit_scale, loss_of, model_settings, optimizer_for
from .prepare import Prepare
from .score import judge
from .store import Pool, Store


def changed(settings, size): s = switched(settings, 'CD'); s['model'].update({k: v for k, v in size.items() if k in s['model']}); s['training'].update({k: v for k, v in size.items() if k in s['training']}); return s


def one(P, settings, guard, warm_up=6, steps=30):
    """Time per training step, weights and GPU memory of one size."""
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(0); mc = model_settings(settings); net = build_model(mc).cuda().train(); opt, _ = optimizer_for(net, settings); B = Batches(P, Prepare(fit_scale(P, settings, 4), settings, mc.arrival_mixed), settings); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0); t = 0.; data = 0.
    for i in range(warm_up+steps):
        if i == warm_up: torch.cuda.synchronize(); t = time.perf_counter()
        obs, maps = B(rng, gen); L, _ = loss_of(net, obs, maps); opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); guard.check()
    torch.cuda.synchronize(); return dict(seconds_per_step=(time.perf_counter()-t)/steps, weights=sum(p.numel() for p in net.parameters()), peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30), net, B.prep


def hours(settings, step, check):
    """GPU hours of every part of the plan. step: seconds per training step; check: seconds to judge one plate once in all cases."""
    n, m, t = settings['training'], settings['more_plates'], settings['trial']; look = lambda plates, looks: plates*looks*check/3600; return dict(trial_of_8=8*(t['steps']*step/3600+look(60, 5)), more_plates_25_50_100=len(m['shares'])*(m['steps']*step/3600+look(60, 5)), long_training=n['steps']*step/3600+look(n['checking_plates'], n['steps']/n['check_every']))


def speed(dataset, settings, folder, guard):
    S = Store(dataset); a = S.part('reconstruction_training'); most = settings['training']['plates_on_gpu']; P = Pool(S, a, most); rows = []; print(f'{len(P)} plates on the GPU: {torch.cuda.memory_allocated()/2**30:.1f} GB', flush=True)
    for name, size in settings['speed']['sizes'].items():
        try: r, net, prep = one(P, changed(settings, size), guard)
        except torch.OutOfMemoryError: rows.append(dict(size=name, **size, note='does not fit')); print(name, 'does not fit', flush=True); continue
        rows.append(dict(size=name, **size, **r)); print(f"{name:22s} {r['weights']/1e6:5.2f} million weights  {r['seconds_per_step']:.3f} s per step  {r['peak_gpu_gb']:5.1f} GB at the peak", flush=True)
        if name == settings['speed']['chosen']: s = changed(settings, size); net.eval(); k = min(4, len(P)); judge([net], prep, P, s, CASES[:1], (10,), ('all',), plates=range(1)); torch.cuda.synchronize(); t = time.perf_counter(); judge([net], prep, P, s, CASES, plates=range(k), guard=guard); torch.cuda.synchronize(); check = (time.perf_counter()-t)/k; mine = r
        del net, prep
    plan = {k: round(v, 2) for k, v in hours(settings, mine['seconds_per_step'], check).items()}; out = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, rows=rows, chosen=settings['speed']['chosen'], seconds_per_step=mine['seconds_per_step'], seconds_per_checked_plate=check, gpu_hours=plan, plates_on_gpu=len(P), made=now()); save_json(Path(folder)/'speed.json', out); print('GPU hours with', settings['speed']['chosen']+':', plan); return out


def seconds_per_step(settings, folder):
    """Measured here, or the first computer's value as a guess."""
    f = Path(folder)/'speed.json'
    if f.exists(): z = read_json(f); return z['seconds_per_step'], f"measured on {z['gpu']}"
    return settings['speed']['guess_seconds_per_step'], 'only a guess: run the command speed first'
