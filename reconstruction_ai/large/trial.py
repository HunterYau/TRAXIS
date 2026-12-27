"""Trial on the first 100-200 plates: which of the groups A to E are worth keeping? At most 8 short trainings, then the settings are frozen.

  1 nothing switched on       2 the same with other random numbers: this shows how large differences by chance are
  3-6 A, B, C, D, each alone  7 all that are kept, together      8 the best of these with E (E changes how C and D are used, so it comes last)

Temperature and trigger differences are on in all of them (always_on in settings.json), so C tests only the other real-life effects. C stays on unless it clearly hurts; the other groups must help.

It uses only the reconstruction plates, divided by defect places into its own training and checking plates. The adaptive and final test plates stay closed."""
import json
from pathlib import Path

import numpy as np

from adaptive_ai.compare import interval

from .core import RESULTS, digest, frozen_file, load_settings, need_always_on, now, read_json, save_json, seed_of, switched
from .examples import CASES, HEALTHY_CASES, position_checks
from .fit import load_model, train
from .score import average, healthy_table, holes, judge, judge_healthy, table
from .labels import labelled, nearest
from .store import Pool, Store, hand_out, same_places

CHECKS = ('normal plates', 'small or shallow defects', 'real life', 'one broken recording', 'one missing PZT'); CONTROL = 'nothing, other random numbers'


def divide(S, settings):
    """Own training and checking plates, about 75/25, by defect positions. Plates with small or shallow defects are shared out evenly.
    With the simulator's split labels, no validation plate is ever trained on: all of them check, and training plates that are at least `apart_mm` from all others fill the checking plates up to 25%."""
    train_, check_ = S.part('reconstruction_training'), S.part('reconstruction_checking'); n = train_+check_; c = settings['trial']; by = {}; own = labelled(S.plates)
    if own: n = train_
    for i, g in zip(n, same_places([S.plates[i] for i in n], settings['split']['same_place_mm'])): by.setdefault(g, []).append(i)
    share = c['checking_share']
    if own:
        apart = settings['split']['apart_mm']; P = S.plates; free = {g: v for g, v in by.items() if (r := nearest([P[i] for i in v], [P[i] for i in set(n)-set(v)])) and r[0] >= apart-1e-6}; stay = [i for g, v in by.items() if g not in free for i in v]; need = share*(len(train_)+len(check_))-len(check_); by = free; share = min(1., max(0., need/max(1, sum(map(len, free.values())))))
    special = lambda p: any(d[2] <= c['small_mm'] or d[3] <= c['shallow_mm'] for d in p['defects']); a, b = [], []
    for ps, part in hand_out([[S.plates[i] for i in v] for v in by.values()], {'training': 1-share, 'checking': share}, lambda p: (len(p['defects']), special(p)), {}, 'trial'): (a if part == 'training' else b).extend(S.at[p['id']] for p in ps)
    if own:
        a, b = a+stay, b+check_; r = nearest([P[i] for i in a], [P[i] for i in b])
        if r and r[0] < apart-1e-6: raise SystemExit(f'trial: {r[1]} and {r[2]} are only {r[0]:.2f} mm apart')
    if len(a) < 4 or len(b) < 2: raise SystemExit(f'too few plates for a trial: {len(a)} for training and {len(b)} for checking')
    return sorted(a), sorted(b)


def results(path, S, plates, settings, guard):
    """{check: {plate: score}} plus the readable table."""
    net, prep, z = load_model(path); V = Pool(S, plates, len(plates)); extra = judge([net], prep, V, settings, position_checks(settings), guard=guard); rows = judge([net], prep, V, settings, CASES, guard=guard); c = settings['trial']; out = {k: {} for k in CHECKS}
    for r in rows:
        if not r['defects']: continue
        k = 'normal plates' if r['case'] == 'normal' else r['case']; out[k].setdefault(r['plate'], []).append(r['score'])
        if k == 'normal plates' and any(d[2] <= c['small_mm'] or d[3] <= c['shallow_mm'] for d in r['defects']): out['small or shallow defects'].setdefault(r['plate'], []).append(r['score'])
    return {k: {p: float(np.mean(v)) for p, v in q.items()} for k, q in out.items()}, dict(maps=table(rows+extra, c), holes=holes(rows+extra, c)), healthy_table(judge_healthy([net], prep, V, settings, 'checking', guard=guard, cases=(*HEALTHY_CASES, *position_checks(settings))))          # the position checks are only reported; they decide nothing


def against(new, old):
    d = {}
    for k in CHECKS:
        p = sorted(set(new[k]) & set(old[k]))
        if p: d[k] = interval(np.array([new[k][i]-old[k][i] for i in p]))
    return d


def verdict(diff, chance, c, wanted=False):
    """Helps: better on average over the checks, by more than chance. Clearly hurts: normal plates lose .02, or lose half of that with a 95% interval below 0.
    wanted (group C): kept unless it clearly hurts, that is normal plates as above, or the average of all checks loses .02 and more than chance."""
    gain = float(np.mean([v['difference'] for v in diff.values()])); n = diff['normal plates']; hurts = n['difference'] <= -c['clearly_worse'] or (n['high'] < 0 and n['difference'] <= -c['clearly_worse']/2); need = max(c['useful'], chance); worse = gain <= -max(c['clearly_worse'], chance); return dict(average_gain=round(gain, 4), needed=round(need, 4), hurts_normal_plates=bool(hurts), keep=bool(not hurts and (not worse if wanted else gain >= need)))


def trial(dataset, settings, folder, guard, steps=None, results_folder=None, name='trial', seed=0):
    S = Store(dataset); folder = Path(folder); out = Path(results_folder or RESULTS); s = load_settings(**{'training.steps': steps or settings['trial']['steps']}) if settings is None else json.loads(json.dumps(settings)); need_always_on(s); s['training']['steps'] = steps or s['trial']['steps']; s['training']['check_every'] = max(1, s['training']['steps']//4); done = {}; stamp = digest(s, S.info)
    if frozen_file(folder).exists(): print('the settings are frozen already:', read_json(frozen_file(folder))['settings']['switches']); return
    record = folder/f'{name}.json'
    if record.exists():                                                     # the plates of a started trial stay the same, also when more plates were added
        old = read_json(record)
        if old['stamp'] != stamp: raise SystemExit(f'{record} was started with other settings: use another folder')
        a, b = ([S.at[p] for p in old[k]] for k in ('training_plates', 'checking_plates')); done = old['trainings']
    else: a, b = divide(S, s)
    keep = lambda **more: [save_json(f, dict(stamp=stamp, plates_kind=S.info['label'], training_plates=[S.plates[i]['id'] for i in a], checking_plates=[S.plates[i]['id'] for i in b], trainings=done, made=now(), **more)) for f in (record, out/f'{name}.json')]; keep(); most = 8

    def one(label, on, other=0):
        if label not in done:
            if len(done) >= most: raise SystemExit('the trial may use at most 8 trainings')
            q = switched(s, on); q['training']['seed'] = seed+other; f = train(dataset, q, f'{name}_{len(done)+1}', folder, guard, (a, b), results=out); score, t, h = results(f, S, b, q, guard); done[label] = dict(on=on, seed=seed+other, model=str(f), scores=score, table=t, healthy_scans=h); keep()
        d = done[label]; print(f"{label:36s}", {k: round(float(np.mean(list(v.values()))), 3) for k, v in d['scores'].items() if v}, 'healthy scans with a false defect, 35 recordings:', {r['case']: round(r['share'], 2) for r in d['healthy_scans'] if r['count'] == 35}, flush=True); return d['scores']

    base = one('nothing', ''); chance = abs(float(np.mean([v['difference'] for v in against(one(CONTROL, '', 1), base).values()]))); rule = s['trial']; said = {}
    for g in 'ABCD': d = against(one(g, g), base); said[g] = dict(verdict(d, chance, rule, g == 'C'), against_nothing=d)
    good = ''.join(g for g in 'ABCD' if said[g]['keep']); best, on = base, ''
    if good:
        single = 'C' if 'C' in good else max(good, key=lambda g: said[g]['average_gain'])          # C is never dropped for another group; best, on = one(single, single), single
        if len(good) > 1:
            d = against(one(good, good), base); said[good] = dict(verdict(d, chance, rule, 'C' in good), against_nothing=d)
            if said[good]['keep'] and said[good]['average_gain'] >= said[single]['average_gain']: best, on = one(good, good), good
    d = against(one(on+'E', on+'E'), best); said[on+'E'] = dict(verdict(d, chance, rule), compared_with=on or 'nothing', against_best=d); on += 'E' if said[on+'E']['keep'] else ''
    keep(chance=chance, verdicts=said, chosen=on); final = switched(load_settings() if settings is None else settings, on); f = dict(settings=final, chosen=on or 'nothing', why=said, chance=chance, trial=str(record), dataset=str(dataset), frozen=now()); save_json(frozen_file(folder), f); save_json(out/f'{name}_frozen_settings.json', f); print('chosen and frozen:', on or 'nothing'); return on
