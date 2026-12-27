"""Should the PZT positions be estimated from the signals (other_plate.position "signals") or not ("off")? Four short trainings before the trial: both settings, each with the same two seeds.

Everything else is identical: the trial's own training and checking plates, group C (real-life effects), exact position errors and glue, steps, first weights, examples and checking scans.
The adaptive and final test plates stay closed.

The rule was fixed before any training (settings: position_comparison):
  score       average map score with real-life effects: first over all scans of a plate (3, 10, 35 and 70 recordings, all sender choices), then over the checking plates
  chance      the difference between the two seeds; there is one for each setting, and the larger one counts
  choice      if the settings differ by more than chance, the better one; if not, "signals", because it left less in the independent check with really moved PZTs (3.1% instead of 10.0%)
  exception   ASK if "signals", with BOTH seeds and by at least the limit on average, finds fewer holes (3 of 100 holes) or draws more false holes on healthy scans (5 per 100 scans).
              Counted over the same scans as the score, and over the healthy scans with real-life effects

This command never changes a setting. It reports the choice, and the user confirms it. Without --approved it only prints the plan and the time."""
import copy
from pathlib import Path

import numpy as np

from adaptive_ai.compare import interval
from adaptive_ai.guard import used_seconds

from .core import RESULTS, digest, frozen_file, need_always_on, now, read_json, save_json, switched
from .examples import HEALTHY_CASES
from .fit import load_model, train
from .glue import on as glue_on
from .positions import method
from .score import average, healthy_table, holes, judge, judge_healthy, show_holes
from .speed import hours, seconds_per_check, seconds_per_step
from .store import Pool, Store
from .trial import divide

WAYS = ('off', 'signals'); CASE = 'real life'; GROUPS = ('all', '20x0.75', '0.75 deep', 'deeper', 'two-hole plates')


def with_position(settings, how, seed=0):
    """The settings of one of the four trainings. They differ in the position setting and the seed, in nothing else."""
    c = settings['position_comparison']; s = switched(copy.deepcopy(settings), c['on']); s['other_plate']['position'] = how; s['training'].update(steps=c['steps'], check_every=max(1, c['steps']//4), seed=seed); return s


def possible(settings, folder):
    need_always_on(settings)
    if settings['healthy_scan']['mode'] != 'other plate' or method(settings) != 'exact' or not glue_on(settings): raise SystemExit('compare-position needs a healthy scan from another plate, exact position errors and glue')
    if frozen_file(folder).exists(): raise SystemExit('the settings are frozen already: this comparison belongs before the trial')


def proposal(S, settings, folder, ledger=None):
    """What would be trained, how long it takes, and whether all trainings together still fit into the GPU limit."""
    c = settings['position_comparison']; a, b = divide(S, settings); t = {w: seconds_per_step(settings, folder, w) for w in WAYS}; check = seconds_per_check(settings, folder); more = len(S.part('reconstruction_checking'))
    one = {w: hours(with_position(settings, w), t[w][0], check, len(b), more)['one_short_training'] for w in WAYS}; mine = len(c['seeds'])*sum(one.values())
    later = {w: {k: v for k, v in hours(settings, t[w][0], check, len(b), more).items() if k != 'one_short_training'} for w in WAYS}; used = used_seconds(Path(ledger) if ledger else RESULTS/'gpu_ledger.jsonl')/3600; limit = settings['limits']['gpu_hours']; whole = {w: used+mine+sum(later[w].values()) for w in WAYS}; H = [d for i in b for d in S.plates[i]['defects']]; r = lambda d: {k: round(v, 2) for k, v in d.items()}
    return dict(dataset=str(S.folder), trainings=[f'position {w}, seed {k}' for k in c['seeds'] for w in WAYS], steps_each=c['steps'], groups_on=c['on'], training_plates=len(a), checking_plates=len(b), holes_in_checking_plates={'all': len(H), '20x0.75': sum(d[3] <= .8 and abs(d[2]-20) < .5 for d in H), '0.75 deep': sum(d[3] <= .8 for d in H)}, two_hole_checking_plates=sum(len(S.plates[i]['defects']) == 2 for i in b),
                seconds_per_step={w: round(v[0], 3) for w, v in t.items()}, measured=t['off'][1], gpu_hours_each=r(one), gpu_hours_together=round(mine, 2), later_trainings_gpu_hours={f'if position is {w}': r(v) for w, v in later.items()}, gpu_hours_used_so_far=round(used, 2), whole_plan_gpu_hours={f'if position is {w}': round(v, 1) for w, v in whole.items()}, gpu_hours_limit=limit,
                left_for_the_adaptive_ai_and_the_final_test=round(limit-max(whole.values()), 1), fits=bool(max(whole.values()) <= limit), rule=__doc__.split('\n\n')[2].splitlines()[1:])


def measured(rows, healthy, limits):
    """The numbers of one training. rows, healthy: single scans of judge and judge_healthy."""
    R = [r for r in rows if r['case'] == CASE and r['defects']]; two = [r for r in rows if len(r['defects']) == 2]; both = lambda q: float(np.mean([all(r['found']) for r in two if all(r[k] == q[k] for k in ('case', 'senders', 'count'))]))
    return dict(score=average(R, lambda r: r['score']), holes_found=float(np.mean([f for r in R for f in r['found']])), false_holes_per_healthy_scan=float(np.mean([r['false_defects'] for r in healthy if r['case'] == CASE])), score_by_plate={p: float(np.mean([r['score'] for r in R if r['plate'] == p])) for p in sorted({r['plate'] for r in R})},
                holes=holes(rows, limits)+[dict(q, holes='two-hole plates', both_found=both(q)) for q in holes(two, limits) if q['holes'] == 'all'], healthy_scans=healthy_table(healthy))


def decide(got, c):
    """The fixed rule. got[position][seed]: numbers of `measured`."""
    k = [str(s) for s in c['seeds']]; v = lambda w, name: np.array([got[w][s][name] for s in k]); score = {w: v(w, 'score') for w in WAYS}; difference = float(score['signals'].mean()-score['off'].mean()); chance = max(float(np.ptp(x)) for x in score.values()); clear = abs(difference) > chance; choice = 'signals' if not clear or difference > 0 else 'off'
    fewer, more = v('off', 'holes_found')-v('signals', 'holes_found'), v('signals', 'false_holes_per_healthy_scan')-v('off', 'false_holes_per_healthy_scan'); clearly = lambda x, limit: bool((x > 0).all() and x.mean() >= limit-1e-12); why = [t for t, bad in (('"signals" finds clearly fewer holes', clearly(fewer, c['fewer_holes'])), ('"signals" draws clearly more false holes on healthy scans', clearly(more, c['more_false_holes']))) if bad]
    return dict(choice='ASK' if why else choice, choice_without_the_exception=choice, reason='; '.join(why) or ('better by more than chance' if clear else 'no difference beyond chance; "signals" left less in the check with really moved PZTs (3.1% instead of 10.0%)'), score={w: x.tolist() for w, x in score.items()}, signals_minus_off=difference, chance=chance, fewer_holes_found_with_signals=fewer.tolist(), more_false_holes_per_healthy_scan_with_signals=more.tolist())


def together(got, name):
    """Average of the seeds, line by line. An error that one seed can't tell (no hole found) comes from the other."""
    key = [k for k in ('case', 'senders', 'count', 'holes') if k in next(iter(got.values()))[name][0]]; by = {}; [by.setdefault(tuple(r[k] for k in key), []).append(r) for g in got.values() for r in g[name]]; mean = lambda R, k: (lambda x: float(np.mean(x)) if x else None)([r[k] for r in R if r.get(k) is not None]); return [dict(zip(key, q), **{k: mean(R, k) for k in R[0] if k not in key and isinstance(R[0][k], (int, float, type(None)))}) for q, R in by.items()]


def compare(dataset, settings, folder, guard, results=None, name='position_comparison'):
    """Trains what is missing, applies the rule and writes the comparison. Can be stopped and continued."""
    S = Store(dataset); out = Path(results or RESULTS); folder = Path(folder); possible(settings, folder); c = settings['position_comparison']; record = folder/f'{name}.json'; stamp = digest(with_position(settings, 'off'), S.info); done = {w: {} for w in WAYS}
    if record.exists():
        old = read_json(record)
        if old['stamp'] != stamp: raise SystemExit(f'{record} was started with other settings: use another folder')
        a, b = ([S.at[p] for p in old[k]] for k in ('training_plates', 'checking_plates')); done = old['trainings']
    else:
        p = proposal(S, settings, folder, getattr(guard, 'ledger', None)); a, b = divide(S, settings)
        if not p['fits']: raise SystemExit(f"not started: the whole plan needs {max(p['whole_plan_gpu_hours'].values())} GPU hours, and the limit is {p['gpu_hours_limit']}")
    keep = lambda **more: [save_json(f, dict(stamp=stamp, plates_kind=S.info['label'], rule=c, training_plates=[S.plates[i]['id'] for i in a], checking_plates=[S.plates[i]['id'] for i in b], trainings=done, made=now(), **more)) for f in (record, out/record.name)]; keep()
    for seed in c['seeds']:
        for w in WAYS:
            if str(seed) in done[w]: continue
            q = with_position(settings, w, seed); f = train(dataset, q, f'position_{w}_seed_{seed}', folder, guard, (a, b), results=out); net, prep, _ = load_model(f); V = Pool(S, b, len(b)); rows = judge([net], prep, V, q, ('normal', CASE), guard=guard); H = judge_healthy([net], prep, V, q, 'checking', guard=guard, cases=HEALTHY_CASES); done[w][str(seed)] = dict(measured(rows, H, q['trial']), model=str(f)); keep(); del net, prep, V
            print(f"position {w}, seed {seed}: score {done[w][str(seed)]['score']:.3f}, holes found {done[w][str(seed)]['holes_found']:.3f}, false holes per healthy scan {done[w][str(seed)]['false_holes_per_healthy_scan']:.3f}", flush=True)
    d = decide(done, c); plate = {w: {p: float(np.mean([g['score_by_plate'][p] for g in done[w].values()])) for p in done[w][str(c['seeds'][0])]['score_by_plate']} for w in WAYS}; d['signals_minus_off_over_plates'] = interval(np.array([plate['signals'][p]-plate['off'][p] for p in plate['off']])); report = {w: dict(holes=together(done[w], 'holes'), healthy_scans=together(done[w], 'healthy_scans')) for w in WAYS}; keep(result=d, report=report); show(d, report); return record


def show(d, report):
    for w in WAYS:
        R = {(r['case'], r['senders'], r['count'], r['holes']): r for r in report[w]['holes']}; at = [R[k] for n in (10, 35) for g in GROUPS if (k := (CASE, 'all', n, g)) in R]; show_holes(at, f'\nPOSITION {w.upper()}, average of the seeds, real-life effects, all senders'); [print(f"  two-hole plates, {r['count']} recordings: both holes found {r['both_found']:.2f}") for r in at if r['holes'] == 'two-hole plates']
        for r in report[w]['healthy_scans']:
            if r['count'] in (10, 35): print(f"  healthy scans, {r['case']:10s} {r['count']} recordings: a false hole in {r['share']:.2f} of the scans, {r['false_defects_per_scan']:.2f} false holes per scan")
    print(f"\nscore off {np.round(d['score']['off'], 4).tolist()}, signals {np.round(d['score']['signals'], 4).tolist()}; signals minus off {d['signals_minus_off']:+.4f}, chance {d['chance']:.4f}"); print(f"RESULT: {d['choice']} ({d['reason']})")
    if d['choice'] == 'ASK': print(f"The rule alone says: {d['choice_without_the_exception']}")
    print('No setting was changed. The user confirms the choice; then set other_plate.position in settings.json before the trial.', flush=True)
