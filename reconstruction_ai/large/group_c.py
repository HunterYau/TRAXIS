"""Is group C (the full real-life effects) kept? Four short trainings after the trial: X and X+C, each with the same two seeds. X is what the trial chose, without C.

THIS TEST WAS DECIDED BY THE USER AFTER SEEING THE TRIAL. The trial's own rule and its verdict on C stay as they are and stay recorded.
The user wanted it because real plates have these effects, and because C's loss on normal plates in the trial was smaller than the difference between two trainings with other random numbers.

Everything but C and the seed is identical: the trial's own training and checking plates, steps and settings. A training that the trial already did with exactly the same settings and plates is used again.
The adaptive and final test plates stay closed.

The rule, fixed before any result of this test. C is kept, unless one of these is true:
  1  the average score with real-life effects is lower with C by more than the larger of the two seed differences (X's and X+C's)
  2  the average score on normal plates is at least 0.02 lower with C, and it is lower with both seeds
  score    average map score over the checking plates, first over all scans of a plate, as in the trial (checks "real life" and "normal plates")

Then the chosen settings are frozen with the reason; the file that the trial froze is kept as frozen_settings_by_the_trial.json. Without --approved it only prints the plan."""
import json
from pathlib import Path

import numpy as np
import torch

from .core import GROUPS, RESULTS, digest, frozen_file, now, read_json, save_json, switched
from .fit import train
from .store import Store, used_plates
from .trial import CHECKS, results

SEEDS = (0, 1); NORMAL_LOSS = .02; REAL, NORMAL = 'real life', 'normal plates'
WHY_TESTED = "extra test outside the trial, decided by the user after seeing the trial's result; the trial's own verdict on C stays recorded"


def decide(without, with_c):
    """The fixed rule. without, with_c: {seed: {check: average score}}"""
    v = lambda got, check: np.array([got[str(k)][check] for k in SEEDS], dtype=float); x, c, a, b = v(without, REAL), v(with_c, REAL), v(without, NORMAL), v(with_c, NORMAL)
    if not all(np.isfinite(q).all() for q in (x, c, a, b)): raise ArithmeticError('invalid numbers in the test of group C')
    chance = float(max(np.ptp(x), np.ptp(c))); real = float(c.mean()-x.mean()); normal = float(b.mean()-a.mean()); first = -real > chance+1e-12; second = -normal >= NORMAL_LOSS-1e-12 and bool((b < a).all())
    why = [t for t, bad in ((f'real-life effects: {-real:.4f} lower with C, more than the larger seed difference {chance:.4f}', first), (f'normal plates: {-normal:.4f} lower with C (limit {NORMAL_LOSS}), with both seeds', second)) if bad]
    return dict(keep_C=not why, reason='; '.join(why) or 'real plates have these effects, and neither exception of the rule is true', real_life_change_with_C=real, larger_seed_difference=chance, normal_plates_change_with_C=normal, normal_plates_lower_with_both_seeds=bool((b < a).all()))


def ways(frozen):
    x = ''.join(g for g in GROUPS if frozen['settings']['switches'][g] and g != 'C'); return x, ''.join(g for g in GROUPS if g in x+'C')


def one(frozen, on, seed):
    """The settings of one training, made exactly as the trial makes them."""
    s = switched(frozen['settings'], on); n = s['trial']['steps']; s['training'].update(steps=n, check_every=max(1, n//4), seed=seed); return s


def same_training(done, stamp):
    """A finished training of the trial with exactly these settings and plates."""
    for d in done.values():
        if Path(d['model']).exists() and json.loads(torch.load(d['model'], map_location='cpu', weights_only=True)['provenance'])['settings_stamp'] == stamp: return d


def compare(dataset, folder, guard=None, results_folder=None, approved=True):
    """Trains what is missing, applies the rule and freezes the choice. Can be stopped and continued."""
    folder = Path(folder); out = Path(results_folder or RESULTS); f = frozen_file(folder); record = folder/'group_c_test.json'
    if not f.exists() or not (folder/'trial.json').exists(): raise SystemExit('the test of group C comes after the trial')
    frozen = read_json(f)
    if 'group_c_test' in frozen: print('group C is decided already:', frozen['group_c_test']['keep_C'], '- frozen:', frozen['chosen']); return f
    S = Store(dataset); t = read_json(folder/'trial.json'); a, b = ([S.at[p] for p in t[k]] for k in ('training_plates', 'checking_plates')); x, c = ways(frozen); name = {x: x or 'nothing', c: c}; stamps = {(on, k): digest(one(frozen, on, k), used_plates(S, a), used_plates(S, b), S.info) for on in (x, c) for k in SEEDS}; stamp = digest(sorted(stamps.values()), NORMAL_LOSS); done = {name[x]: {}, name[c]: {}}
    if record.exists():
        old = read_json(record); done = old['trainings']
        if old['stamp'] != stamp: raise SystemExit(f'{record} was started with other settings or plates')
    again = {q: d for q, s in stamps.items() if (d := same_training(t['trainings'], s))}; print('X =', name[x], '| X+C =', c, '| used again from the trial:', [f'{name[on]}, seed {k}' for on, k in again] or 'nothing', flush=True)
    if not approved: return print(f'PLAN ONLY: nothing was trained. It would need {len(stamps)-len(again)} trainings of {frozen["settings"]["trial"]["steps"]} steps and approval; then add --approved.')
    keep = lambda **more: [save_json(q, dict(stamp=stamp, note=WHY_TESTED, rule=__doc__.split('\n\n')[3].splitlines(), training_plates=t['training_plates'], checking_plates=t['checking_plates'], trainings=done, made=now(), **more)) for q in (record, out/record.name)]; keep()
    for k in SEEDS:
        for on in (x, c):
            if str(k) not in done[name[on]]:
                d = again.get((on, k)); q = one(frozen, on, k)
                if d: d = dict(d, from_the_trial=True)
                else: m = train(dataset, q, f'group_c_{name[on]}_seed_{k}', folder, guard, (a, b), results=out); score, tables, H = results(m, S, b, q, guard); d = dict(on=on, seed=k, model=str(m), scores=score, table=tables, healthy_scans=H, from_the_trial=False)
                done[name[on]][str(k)] = dict(d, average={i: float(np.mean(list(d['scores'][i].values()))) for i in CHECKS if d['scores'].get(i)}); keep()
            print(f'{name[on]:8s} seed {k}', {i: round(v, 4) for i, v in done[name[on]][str(k)]['average'].items()}, flush=True)
    r = decide(*({k: v['average'] for k, v in done[name[on]].items()} for on in (x, c))); final = c if r['keep_C'] else x; keep(result=r, chosen=name[final]); verdict = 'kept' if frozen['why'].get('C', {}).get('keep') else 'not kept'
    save_json(folder/'frozen_settings_by_the_trial.json', frozen); new = dict(frozen, settings=switched(frozen['settings'], final), chosen=name[final], chosen_by_the_trial=frozen['chosen'], verdict_of_the_trial_on_C=verdict, group_c_test=dict(r, note=WHY_TESTED, record=str(record)), reason=f"X = {name[x]} from the trial. C {'kept' if r['keep_C'] else 'not kept'}: {r['reason']}. This was an {WHY_TESTED} (\"{verdict}\").", frozen=now())
    for q in (out/'frozen_settings.json', f): save_json(q, new)
    print('RESULT:', new['reason']); print('chosen and frozen:', new['chosen'], flush=True); return f
