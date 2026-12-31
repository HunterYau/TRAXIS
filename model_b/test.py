"""Tests of finished models: the 105 checking plates, 500 healthy scans, example maps, calculation time and memory, and once the final-test plates. Every part is saved; given again, it continues. The rules are in PLAN.md."""
from . import safe
import json
import time

import numpy as np
import torch

from reconstruction_ai.large.core import load_settings, now, read_json, save_json
from reconstruction_ai.large.examples import Effects, fixed_scan
from reconstruction_ai.large.prepare import draw_maps
from reconstruction_ai.large.repeat import own_places
from reconstruction_ai.large.retrain import NONE, condition
from reconstruction_ai.large.score import judge, judge_healthy, order_of
from reconstruction_ai.large.store import Pool, Store, sha
from reconstruction_ai.large.tune_plan import exact

from .train import COUNTS, PLATES, SMALL, load, weights

CONDITIONS = (NONE, SMALL, 'all medium'); MAIN_AI = 'main AI'; FRESH = ('A0', 'B0', 'A1', 'B1'); DRAWS = 2; WHICH = 'model B side project'
def ranges(): return load_settings(safe.COPIES/'settings.json')['differences']
def file_of(work, k): return safe.COPIES/'reconstruction_tuned.pt' if k == MAIN_AI else work/f'{k}.pt'


def part(folder, name, make):
    f = folder/f'{name}.json'.replace(' ', '_').replace(',', '')
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); t = time.time(); save_json(f, make()); print(f'{name}: {time.time()-t:.0f} s', flush=True)
    return read_json(f)


def scans(g, work, out, names, numbers, S, block=60):
    """Every model on the same scans of these plates."""
    exact(); M = {k: load(file_of(work, k)) for k in names}
    for j in range(0, len(numbers), block):
        P = None
        for k, (net, prep, s) in M.items():
            for c in CONDITIONS:
                def make(): nonlocal P; P = P or Pool(S, numbers[j:j+block], len(numbers[j:j+block])); return [dict(r, condition=c) for r in judge([net], prep, P, s, ('real life',), COUNTS, ('all',), DRAWS, g, differences=condition(c, ranges()))]
                part(out, f'{k}, {c}, {j}', make)
    for k in names:
        R = [r for c in CONDITIONS for j in range(0, len(numbers), block) for r in read_json(out/f'{k}, {c}, {j}.json'.replace(' ', '_').replace(',', ''))]
        if len(R) != len(numbers)*len(CONDITIONS)*DRAWS*len(COUNTS) or not np.isfinite([r['score'] for r in R]).all(): raise RuntimeError(f'{k}: results are missing or invalid')


def healthy(g, work, out, names, S, number, count=500):
    exact(); own = load_settings(safe.COPIES/'settings.json'); P = Pool(S, number, len(number)); P.fixed = dict(P.fixed, healthy_scans=dict(P.fixed['healthy_scans'], **{f'{WHICH} {i}': own_places(WHICH, i, own) for i in range(count)}))
    for k in names:
        net, prep, s = load(file_of(work, k)); s['healthy_scans'] = dict(s['healthy_scans'], **{WHICH: count})
        for c in CONDITIONS:
            R = part(out, f'{k}, {c}', lambda: judge_healthy([net], prep, P, s, WHICH, COUNTS, g, ('real life',), condition(c, ranges())))
            if len(R) != count*len(COUNTS): raise RuntimeError('healthy scans are missing')


def cost(g, work, out, names, S, number):
    """Time of one map (model only, and with the corrections before) and memory, one scan at a time."""
    def make():
        P = Pool(S, number, len(number)); R = {}
        for k in names:
            net, prep, s = load(file_of(work, k)); fx = Effects(s, P.unit); fx.varied = condition(SMALL, ranges()); raw, base, have, x, *_ = fixed_scan(P, 0, fx, 'real life', 0); a, b = fx.assumed(prep, P.group[:1], P.phase[:1], x, None); o_all = order_of(P.ids[0], 'all', have.cpu().numpy(), 0); R[k] = dict(weights=weights(net)); cpu, *_ = load(file_of(work, k), 'cpu')
            for n in COUNTS:
                o = torch.tensor(o_all[:n], device='cuda')[None]; ready = lambda: prep(raw[o], base[o], o, torch.ones_like(o, dtype=torch.bool), a, b)[0]
                with torch.no_grad():
                    obs = ready(); draw_maps([net], obs); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated(); T = []
                    for _ in range(30): t = time.perf_counter(); draw_maps([net], obs); torch.cuda.synchronize(); T.append(time.perf_counter()-t)
                    peak = (torch.cuda.max_memory_allocated()-before)/2**20; Q = []
                    for _ in range(10): t = time.perf_counter(); ready(); torch.cuda.synchronize(); Q.append(time.perf_counter()-t)
                    slow = {q: v.cpu() for q, v in obs.items()}; C = []
                    for _ in range(4): t = time.perf_counter(); draw_maps([cpu], slow); C.append(time.perf_counter()-t)
                R[k][str(n)] = dict(map_ms=1e3*float(np.median(T)), corrections_ms=1e3*float(np.median(Q)), extra_gpu_memory_mib=peak, map_on_processor_ms=1e3*float(np.median(C[1:]))); g.check()
        return R
    return part(out, 'cost', make)


def examples(g, work, out, names, S, number, S_real):
    """Maps with 35 recordings for the pictures: a typical checking plate (its score, average of A and B, is closest to the average of all plates; small differences, draw 0) and P06 (draw 4, as in the earlier pictures)."""
    f = out/'examples.npz'
    if f.exists(): return
    exact(); R = [r for k in names if k != MAIN_AI for p in (out/'checking').glob(f'{k}_all_small_*.json') for r in read_json(p) if r['count'] == 35 and r['draw'] == 0]; ids = sorted({r['plate'] for r in R}); m = {i: np.mean([r['score'] for r in R if r['plate'] == i]) for i in ids}; mean = np.mean(list(m.values())); typical = min(ids, key=lambda i: abs(m[i]-mean)); where = {S.plates[i]['id']: i for i in number}; Z = {}; info = dict(typical=typical, score={typical: m[typical]}, average=mean)
    for tag, St, i, draw in (('typical', S, where[typical], 0), ('P06', S_real, next(i for i in range(len(S_real)) if S_real.plates[i]['id'].endswith(':P06')), 4)):
        P = Pool(St, [i], 1); info[tag] = dict(plate=P.ids[0], holes=P.defects[0].tolist(), draw=draw, scores={}, found={})
        for k in names:
            net, prep, s = load(file_of(work, k))
            if hasattr(net, 'das'): seen = {}; net.das.register_forward_hook(lambda mod, a, b: seen.update(picture=b.detach().cpu().numpy()[0]))
            def keep(name, case, r, jobs, maps): Z.update({f'{tag}_{k}_{q}': maps[q][0].float().cpu().numpy() for q in ('probability', 'loss', 'depth')})
            r = judge([net], prep, P, s, ('real life',), (35,), ('all',), [draw], g, differences=condition(SMALL, ranges()), keep=keep)[0]; info[tag]['scores'][k] = r['score']; info[tag]['found'][k] = r['found']
            if hasattr(net, 'das'): Z[f'{tag}_das_{k}'] = seen['picture']
    np.savez_compressed(f, **Z); save_json(out/'examples.json', dict(info, made=now()))


def freeze(work, out, names):
    """Checksums of the models and programs before the final-test plates are opened."""
    from pathlib import Path
    f = out/'final_ready.json'; now_ = dict(models={k: sha(file_of(work, k)) for k in names}, programs={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py')) if p.name in ('test.py', 'model.py', 'das_picture.py', 'train.py')}, tables=sha(safe.COPIES/'das_tables.npz'))
    if not f.exists(): save_json(f, dict(now_, made=now()))
    old = read_json(f)
    if any(old[k] != v for k, v in now_.items()): raise SystemExit('a model or program changed after freezing')
