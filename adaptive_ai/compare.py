"""Fair comparison of the measurement methods: same plates, same reconstructor, same recording for the same plate, option and noise draw.

  python -B -m adaptive_ai.compare validation --name val1 --models dagger      (tuning; may be repeated)
  python -B -m adaptive_ai.compare freeze --model dagger                       (fixes code, settings, weights and the plan)
  python -B -m adaptive_ai.compare final                                       (the one planned run; continues after a stop)
Version 2: `validation2`, `freeze2` and `final2` do the same with the larger validation set and the new test plates.
"""
import argparse
import gzip
import hashlib
import json
import os
import time

import numpy as np

from .adapter import check_final_test
from .engine import FACTS, overconfident, run
from .guard import Guard, Stop
from .methods import FixedList, Oracle, Random, Rule, load_design
from .rule import Geometry
from .score import SmoothTruth, TERMS, Truth, combine
from .setup import HERE, build_options, load_config
from .train import DESIGN, RUNS, load_spec
from .world import Bank, make_split

COUNTS = list(range(1, 31))+[50]
RANDOM = ('random', 'random without reverses', 'same start, then random')


def make_methods(opt, geo, start_length, models=()):
    start = load_design(opt, DESIGN, start_length); m = {'random': Random(opt, reverses=True), 'random without reverses': Random(opt), 'same start, then random': Random(opt, start=start), 'fixed list': load_design(opt, DESIGN), 'uncertainty rule': Rule(geo, start)}
    if not isinstance(models, dict): models = {'selector' if len(models) == 1 else f'selector {s.replace("+", " ")}': s for s in models}
    for label, spec in models.items(): m[label] = load_spec(spec, opt, geo)[0]
    return m


def jobs_for(plates, methods, repeats, draws, oracle=True, over=()):
    """One job = (method, noise draw, repeats, view change, plates). Random repeats are spread evenly over the noise draws."""
    out = []
    for name in methods:
        if name in RANDOM: out += [(name, r % draws, r, None) for r in range(repeats)]
        else: out += [(name, d, 0, None) for d in range(draws)]
    if oracle: out += [('oracle', d, 0, None) for d in range(draws)]
    return out+[(name, d, 0, 'overconfident') for name in over for d in range(draws)]


def execute(cfg, opt, plates, jobs, methods, folder, g, bank, geo, batch=15, draw_name='test', missing=()):
    folder.mkdir(parents=True, exist_ok=True); truths = {p.id: Truth(cfg, p.defects) for p in plates}; smooth = {}
    for name, draw, rep, change in jobs:
        for j in range(0, len(plates), batch):
            path = folder/f'{name.replace(" ", "_").replace(",", "")}-{change or "normal"}-{draw}-{rep:02d}-{plates[j].id}.npz'
            if path.exists(): continue
            group = plates[j:j+batch]; t = time.perf_counter(); av = np.tile(opt.available(missing), (len(group), 1)) if len(missing) else None; ms = np.tile(np.isin(np.arange(len(opt.sensors)), missing), (len(group), 1)) if len(missing) else None; steps = 30 if name == 'oracle' else 50; counts = [c for c in COUNTS if c <= steps]; pol = methods.get(name); off = None
            if name == 'oracle': off = Oracle(bank, geo, [SmoothTruth(cfg, p.defects, 'cuda') for p in group]); off.cache = Uncached()
            if name in RANDOM: pol.repeats = [rep]*len(group)
            r = run(cfg, bank, group, [truths[p.id] for p in group], [f'{draw_name}-{draw}']*len(group), pol, steps, counts, available=av, missing=ms, change=overconfident if change else None, guard=g, offline=off)
            back = getattr(pol, 'log', None) or [[] for _ in group]; tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, **r, plates=[p.id for p in group], seconds=time.perf_counter()-t, fallbacks=[len(b) for b in back]); os.replace(tmp, path)


class Uncached(dict):
    """The oracle's per-plate tables are too large to keep for a whole batch."""

    def __contains__(self, k): return dict.__contains__(self, k)

    def __setitem__(self, k, v): self.clear(); dict.__setitem__(self, k, v)

NAMES = {'same_start_then_random': 'same start, then random'}


def read(folder):
    """All saved runs as a flat list of dicts."""
    out = []
    for f in sorted(folder.glob('*.npz')):
        m, change, draw, rep, *_ = f.stem.split('-'); z = np.load(f); n = z['errors'].shape[1]
        for i, p in enumerate(z['plates']): out.append(dict(method=NAMES.get(m, m.replace('_', ' ')), view=change, draw=int(draw), repeat=int(rep), plate=str(p), errors=z['errors'][i], facts=z['facts'][i], met=z['met'][i], options=z['options'][i], counts=COUNTS[:n], seconds=float(z['seconds'])/len(z['plates']), fallbacks=int(z['fallbacks'][i])))
    return out


def write_runs(cfg, opt, runs, path, extra):
    with gzip.open(path, 'wt', compresslevel=9) as f:
        f.write(json.dumps(dict(extra, counts=COUNTS, option_names=[opt.name(i) for i in range(opt.n)]))+'\n')
        for r in runs: f.write(json.dumps(dict(method=r['method'], view=r['view'], plate=r['plate'], draw=r['draw'], repeat=r['repeat'], status='completed', seconds=round(r['seconds'], 2), fallbacks=r['fallbacks'], options=[int(o) for o in r['options'] if o >= 0], score=np.round(combine(cfg, r['errors']), 3).tolist(), targets_met=''.join('1' if v else '0' for v in r['met'])))+'\n')


# ---------------------------------------------------------------- statistics
def interval(d, seed=0, n=10000):
    """Mean paired difference with a 95% interval from resampling plates, and the t interval."""
    d = np.asarray(d, float); rng = np.random.default_rng(seed); b = d[rng.integers(0, len(d), (n, len(d)))].mean(1); from scipy.stats import t
    h = t.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)) if len(d) > 1 else np.nan
    return dict(difference=round(float(d.mean()), 4), low=round(float(np.quantile(b, .025)), 4), high=round(float(np.quantile(b, .975)), 4), t_low=round(float(d.mean()-h), 4), t_high=round(float(d.mean()+h), 4), plates=len(d), plates_better=int((d > 0).sum()))


def table(cfg, runs, defects, weights=None, view='normal'):
    """{method: {plate: score per count}} averaged over repeats and draws inside each plate first."""
    out = {}
    for r in runs:
        if r['view'] == view: out.setdefault(r['method'], {}).setdefault(r['plate'], []).append(combine(cfg, r['errors'], weights))
    return {m: {p: np.mean(v, 0) for p, v in t.items()} for m, t in out.items()}


def main_number(curve): return float(np.mean(curve[:30]))


WEIGHTS = {'chosen': None, 'all equal': dict.fromkeys(TERMS, 1), 'depth first': dict(depth=.4, outline=.1, size=.05, location=.1, miss=.2, false_alarm=.05, loss=.1), 'location first': dict(depth=.1, outline=.15, size=.1, location=.35, miss=.15, false_alarm=.05, loss=.1),
           'misses first': dict(depth=.12, outline=.1, size=.08, location=.1, miss=.4, false_alarm=.1, loss=.1), 'false alarms count more': dict(depth=.18, outline=.12, size=.08, location=.12, miss=.18, false_alarm=.22, loss=.1)}


def summarize(cfg, opt, runs, plates, base='random without reverses'):
    n = {p.id: len(p.defects) for p in plates}; out = {}; views = sorted({r['view'] for r in runs}); damaged = [i for i in n if n[i]]
    for label, ids in dict(damaged=damaged, healthy=[i for i in n if not n[i]], one=[i for i in n if n[i] == 1], two=[i for i in n if n[i] == 2], three=[i for i in n if n[i] == 3]).items():
        if not ids: continue
        T = table(cfg, runs, n); rows = {}
        for m, t in T.items():
            c = np.array([t[i] for i in ids]); rr = [r for r in runs if r['view'] == 'normal' and r['method'] == m and r['plate'] in ids]; met = np.array([r['met'][:30] for r in rr]); first = np.array([v.argmax()+1 if v.any() else 0 for v in met]); stay = [bool(v[f-1:].all()) for v, f in zip(met, first) if f]
            by = lambda f: {i: np.mean([f(r) for r in rr if r['plate'] == i], 0) for i in ids}; ter = np.mean(list(by(lambda r: np.nan_to_num(r['errors'][:30]).mean(0)).values()), 0)
            fac = {k: np.nanmean([r['facts'][:30, j] for r in rr], 0) for j, k in enumerate(FACTS)} if len(rr) else {}
            rows[m] = dict(main=round(float(c[:, :30].mean()), 4), plates=len(ids), runs=len(rr), at={str(COUNTS[k]): round(float(c[:, k].mean()), 3) for k in range(c.shape[1]) if COUNTS[k] in (1, 2, 3, 5, 8, 12, 20, 30, 50)}, curve=np.round(c.mean(0), 4).tolist(),
                           errors_average={k: round(float(v), 3) for k, v in zip(TERMS, ter)}, at_30={k: round(float(v[29]), 3) for k, v in fac.items()}, success_rate_by_count=np.round(np.mean(list(by(lambda r: r['met'][:30].astype(float)).values()), 0), 3).tolist(),
                           targets=dict(ever_met=round(float((first > 0).mean()), 3), median_first_count_if_met=float(np.median(first[first > 0])) if (first > 0).any() else None, stays_met_if_met=round(float(np.mean(stay)), 3) if stay else None))
        for m in rows:
            for b in (base, 'uncertainty rule', 'fixed list', 'same start, then random', 'original selector'):
                if b in T and m != b: rows[m].setdefault('versus', {})[b] = interval([main_number(T[m][i])-main_number(T[b][i]) for i in ids])
        out[label] = rows
    out['other_weights'] = {w: {m: round(float(np.mean([main_number(t[i]) for i in damaged])), 4) for m, t in table(cfg, runs, n, v).items()} for w, v in WEIGHTS.items()}
    pick = {}
    for m in {r['method'] for r in runs}:
        rr = [r for r in runs if r['method'] == m and r['view'] == 'normal' and n[r['plate']]]; o = [r['options'][r['options'] >= 0][:30] for r in rr]; a = np.concatenate(o); names = [f'P{min(opt.tx[x], opt.rx[x])+1}-P{max(opt.tx[x], opt.rx[x])+1}' for x in a]; u, c = np.unique(names, return_counts=True)
        rev = np.mean([np.mean([opt.reverse[x] in set(v[:i].tolist()) for i, x in enumerate(v)]) for v in o]); pick[m] = dict(frequency_share={f'{k:g} kHz': round(float((opt.freq[a] == i).mean()), 3) for i, k in enumerate(opt.khz)}, top_pairs={u[i]: round(float(c[i]/len(a)), 3) for i in np.argsort(-c)[:8]}, reverse_share=round(float(rev), 3), fallback_share=round(float(np.mean([r['fallbacks']/max(1, (r['options'] >= 0).sum()) for r in rr])), 4))
    out['choices'] = pick
    if 'overconfident' in views:
        O = table(cfg, runs, n, view='overconfident'); T = table(cfg, runs, n); out['overconfident_maps'] = {m: dict(main=round(float(np.mean([main_number(t[i]) for i in damaged if i in t])), 4), **{f'versus {b}': interval([main_number(t[i])-main_number(B[b][i]) for i in damaged if i in t]) for b, B in ((base, T), ('uncertainty rule', O)) if b in B and not (B is O and m == b)}) for m, t in O.items()}
    return out


# ---------------------------------------------------------------- runs
VALIDATION2 = ('validation', 'validation_b')


def validation2(models, methods=(), repeats=6, draws=2):
    """All damaged and healthy validation plates (120 + 12). Results of separate calls add up in one folder; finished runs are not repeated."""
    cfg = load_config(); opt = build_options(cfg); plates = [p for s in VALIDATION2 for p in make_split(cfg, opt, s)]
    with Guard(cfg, f'validation2 {" ".join([*models, *methods])}'[:150]) as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); M = make_methods(opt, geo, 2, {f'selector {s.replace("+", " ")}': s for s in models}); M = {k: v for k, v in M.items() if k.startswith('selector ') or k in methods}
        execute(cfg, opt, plates, jobs_for(plates, M, repeats, draws, 'oracle' in methods), M, RUNS/'validation/v2', g, bank, geo, draw_name='val')


def validation(name, models, repeats, draws, start_length, oracle, methods=None, missing=()):
    cfg = load_config(); opt = build_options(cfg)
    with Guard(cfg, f'validation {name}', reserve=1800) as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); plates = make_split(cfg, opt, 'validation'); M = make_methods(opt, geo, start_length, models); M = {k: v for k, v in M.items() if not methods or any(k.startswith(x) for x in methods)}
        execute(cfg, opt, plates, jobs_for(plates, M, repeats, draws, oracle), M, RUNS/f'validation/{name}', g, bank, geo, draw_name='val', missing=missing)
    runs = read(RUNS/f'validation/{name}'); s = summarize(cfg, opt, runs, plates); (HERE/f'results/validation_{name}.json').write_text(json.dumps(s, indent=1)); show(s); return s


def show(s, group='damaged'):
    for m, r in sorted(s[group].items(), key=lambda x: -x[1]['main']): print(f"{m:28s} {r['main']:.4f}  {r['at']}  vs random-no-rev {r.get('versus', {}).get('random without reverses', {}).get('difference', '')}")
    print(json.dumps(s['other_weights']))


def code_hash():
    h = hashlib.sha256()
    for f in sorted([*HERE.glob('*.py'), HERE/'configs/default.json', DESIGN]):
        if f.name not in ('report.py',): h.update(f.name.encode()); h.update(f.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


PLAN = dict(repeats=20, draws=2, methods=['random', 'random without reverses', 'same start, then random', 'fixed list', 'uncertainty rule', 'selector', 'oracle'], overconfident=['uncertainty rule', 'selector'],
            main='average map score over counts 1-30, equally weighted, on damaged test plates, selector minus random without reverses', second='measurements needed to reach the targets; scans that never do are failures', splits=['test', 'mismatch_test'])


PLAN2 = dict(PLAN, methods=[*PLAN['methods'][:-1], 'original selector', 'oracle'], overconfident=[], splits=['test_b'], main=PLAN['main']+'; and minus the original selector')
FROZEN2 = HERE/'results/freeze_v2.json'


def freeze2(spec, original='d2_s0'):
    """Fixes version 2 (code, settings, both selectors, plan) and proves that no earlier step used a new test plate."""
    if FROZEN2.exists(): raise SystemExit('already frozen')
    cfg = load_config(); opt = build_options(cfg); ids = [p.id for s in PLAN2['splits'] for p in make_split(cfg, opt, s)]; known = [p.id for s in cfg['splits'] if s != 'seed' and s not in PLAN2['splits'] for p in make_split(cfg, opt, s)]+json.loads(DESIGN.read_text())['plate_ids']; models = {'selector': spec, 'original selector': original}; sha = {}
    for s in models.values(): n = s.partition('+')[0]; check_final_test(ids, json.loads((HERE/f'results/fit_{n}.json').read_text()), known); sha[n] = hashlib.sha256((RUNS/f'models/{n}.pt').read_bytes()).hexdigest()
    FROZEN2.write_text(json.dumps(dict(models=models, model_sha256=sha, code_and_settings_sha256=code_hash(), plan=PLAN2, test_plates=ids, frozen=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1)); print('frozen')


def final2():
    z = json.loads(FROZEN2.read_text()); cfg = load_config(); opt = build_options(cfg)
    if code_hash() != z['code_and_settings_sha256'] or any(hashlib.sha256((RUNS/f'models/{n}.pt').read_bytes()).hexdigest() != h for n, h in z['model_sha256'].items()): raise SystemExit('code, settings or a model changed after freezing')
    split, = z['plan']['splits']; plates = make_split(cfg, opt, split)
    with Guard(cfg, 'final test v2') as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); M = make_methods(opt, geo, 2, z['models']); execute(cfg, opt, plates, jobs_for(plates, M, z['plan']['repeats'], z['plan']['draws'], True), M, RUNS/f'final_v2/{split}', g, bank, geo, draw_name='test')
    runs = read(RUNS/f'final_v2/{split}'); s = summarize(cfg, opt, runs, plates); (HERE/'results/final_v2_test.json').write_text(json.dumps(s, indent=1)); write_runs(cfg, opt, runs, HERE/'results/final_v2_test_runs.jsonl.gz', dict(split=split, models=z['models'], seed_of_plates=cfg['splits']['seed'])); show(s)


def freeze(model, start_length):
    path = HERE/'results/freeze.json'
    if path.exists(): raise SystemExit('already frozen')
    cfg = load_config(); opt = build_options(cfg); meta = json.loads((HERE/f'results/fit_{model}.json').read_text()); ids = [p.id for s in PLAN['splits'] for p in make_split(cfg, opt, s)]; known = [p.id for p in make_split(cfg, opt, 'calibration')]
    check_final_test(ids, meta, known+json.loads(DESIGN.read_text())['plate_ids'])
    path.write_text(json.dumps(dict(model=model, model_sha256=hashlib.sha256((RUNS/f'models/{model}.pt').read_bytes()).hexdigest(), code_and_settings_sha256=code_hash(), start_length=start_length, plan=PLAN, test_plates=ids, reconstructor_calibration_plates=known, frozen=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1)); print('frozen')


def final(seconds=None):
    z = json.loads((HERE/'results/freeze.json').read_text()); cfg = load_config(); opt = build_options(cfg)
    if code_hash() != z['code_and_settings_sha256'] or hashlib.sha256((RUNS/f"models/{z['model']}.pt").read_bytes()).hexdigest() != z['model_sha256']: raise SystemExit('code, settings or model changed after freezing')
    with Guard(cfg, 'final test') as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); M = make_methods(opt, geo, z['start_length'], [z['model']])
        for split in z['plan']['splits']:
            plates = make_split(cfg, opt, split); execute(cfg, opt, plates, jobs_for(plates, M, z['plan']['repeats'], z['plan']['draws'], True, z['plan']['overconfident'] if split == 'test' else ()), M, RUNS/f'final/{split}', g, bank, geo, draw_name='test')
    for split in z['plan']['splits']:
        plates = make_split(cfg, opt, split); runs = read(RUNS/f'final/{split}'); s = summarize(cfg, opt, runs, plates); (HERE/f'results/final_{split}.json').write_text(json.dumps(s, indent=1)); write_runs(cfg, opt, runs, HERE/f'results/final_{split}_runs.jsonl.gz', dict(split=split, model=z['model'], seed_of_plates=cfg['splits']['seed'])); show(s)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True); q = s.add_parser('validation'); q.add_argument('--name', required=True); q.add_argument('--models', nargs='*', default=[]); q.add_argument('--repeats', type=int, default=4); q.add_argument('--draws', type=int, default=1); q.add_argument('--start', type=int, default=2); q.add_argument('--no-oracle', action='store_true'); q.add_argument('--methods', nargs='*'); q.add_argument('--missing-sensors', type=int, nargs='*', default=[], help='sensor numbers 1-8')
    q = s.add_parser('freeze'); q.add_argument('--model', required=True); q.add_argument('--start', type=int, default=2); s.add_parser('final'); s.add_parser('final2'); q = s.add_parser('freeze2'); q.add_argument('--model', required=True); q = s.add_parser('validation2'); q.add_argument('--models', nargs='*', default=[]); q.add_argument('--methods', nargs='*', default=[]); v = a.parse_args()
    try:
        if v.cmd == 'validation': validation(v.name, v.models, v.repeats, v.draws, v.start, not v.no_oracle, methods=v.methods, missing=[i-1 for i in v.missing_sensors])
        elif v.cmd == 'freeze': freeze(v.model, v.start)
        elif v.cmd == 'validation2': validation2(v.models, v.methods)
        elif v.cmd == 'freeze2': freeze2(v.model)
        elif v.cmd == 'final2': final2()
        else: final()
    except Stop as e: print('STOPPED:', e, '- finished parts are saved; run the same command again'); raise SystemExit(75)
