"""Which healthy scan does the AI need? Three short trainings on the same plates, judged on exactly the same new scans:

  other plate   healthy scan of another plate, with the per-sensor correction (the real experiment)
  none          never a healthy scan: a model of its own, every example is without one
  same plate    healthy scan of the same plate and sensors: only the best case, not possible in the experiment

The stress test (two plates with very wide differences) is shown as an extra check; no training sees it.

Without approval this only prints the proposal with the GPU time. Like the trial it uses the reconstruction plates only."""
import json
from pathlib import Path

import numpy as np

from adaptive_ai.compare import interval

from .core import MODES, RESULTS, digest, now, read_json, save_json, switched
from .examples import CASES, STRESS, position_checks
from .fit import load_model, train
from .score import healthy_table, holes, judge, judge_healthy, show_holes
from .store import Pool, Store
from .trial import divide


def proposal(S, settings):
    """What would be trained, and how long the GPU needs, from measured times per step."""
    c = settings['healthy_comparison']; n = len(S.part('reconstruction_training'))+len(S.part('reconstruction_checking')); t = {m: c['steps']*c['seconds_per_step'][m]/3600+c['checking_minutes']/60 for m in MODES}
    return dict(dataset=str(S.folder), kind=S.info['label'], plates_in_dataset=len(S), plates_used=n, enough=len(S) >= c['fewest_plates'], steps_each=c['steps'], groups_on=c['on'], gpu_hours={k: round(v, 2) for k, v in t.items()}, gpu_hours_together=round(sum(t.values()), 2))


def compare(dataset, settings, folder, guard, results=None, name='healthy'):
    """Trains what is missing and writes the comparison. Can be stopped and continued."""
    S = Store(dataset); out = Path(results or RESULTS); c = settings['healthy_comparison']; folder = Path(folder); record = folder/f'{name}_comparison.json'; stamp = digest(settings, S.info)
    if record.exists():
        old = read_json(record)
        if old['stamp'] != stamp: raise SystemExit(f'{record} was started with other settings: use another folder')
        a, b = ([S.at[p] for p in old[k]] for k in ('training_plates', 'checking_plates')); done = old['models']
    else: (a, b), done = divide(S, settings), {}
    keep = lambda **more: [save_json(f, dict(stamp=stamp, plates_kind=S.info['label'], training_plates=[S.plates[i]['id'] for i in a], checking_plates=[S.plates[i]['id'] for i in b], models=done, made=now(), **more)) for f in (record, out/record.name)]; keep()
    for mode in MODES:
        if mode in done: continue
        q = switched(settings, c['on']); q['healthy_scan']['mode'] = mode; q['training'].update(steps=c['steps'], check_every=max(1, c['steps']//4)); f = train(dataset, q, f"{name}_{mode.replace(' ', '_')}", folder, guard, (a, b), results=out); net, prep, _ = load_model(f); V = Pool(S, b, len(b)); limits = q['trial']; sets = [(mode, True)]+([('other plate, but the healthy scan is missing', False)] if mode == 'other plate' else [])
        for label, there in sets: rows = judge([net], prep, V, q, (*CASES, STRESS, *position_checks(q)), guard=guard, healthy=there); done[label] = dict(model=str(f), holes=holes(rows, limits), scores={k: {p: float(np.mean([r['score'] for r in rows if r['plate'] == p and r['case'] == k])) for p in {r['plate'] for r in rows if r['defects'] and r['case'] == k}} for k in (*CASES, STRESS)}, **({'healthy_scans': healthy_table(judge_healthy([net], prep, V, q, 'checking', guard=guard))} if there else {}))
        keep(); del net, V
    base = done['same plate']['scores']; diff = {m: {k: interval(np.array([v['scores'][k][p]-base[k][p] for p in sorted(base[k]) if p in v['scores'][k]])) for k in base if base[k]} for m, v in done.items() if m != 'same plate'}; keep(against_best_case=diff)
    for m, v in done.items(): show_holes([r for r in v['holes'] if r['senders'] == 'all' and r['count'] in (10, 35)], f'\n{m.upper()} ({S.info["label"]})')
    return record
