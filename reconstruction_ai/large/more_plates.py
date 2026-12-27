"""Do more plates help? Short trainings with 25%, 50% and 100% of the training plates, judged on the same checking plates.

The smaller sets are part of the larger ones. Whole groups of linked hole positions are taken, because new plates would also bring new positions. Everything else is the same: steps, settings, random numbers,
checking plates (all validation plates of the reconstruction part). Without approval this only prints the proposal with the GPU time."""
import json
from pathlib import Path

import numpy as np

from adaptive_ai.compare import interval

from .core import RESULTS, digest, now, read_json, save_json
from .examples import CASES, position_checks
from .fit import load_model, train
from .labels import positions
from .score import holes, judge, show_holes
from .speed import seconds_per_step
from .store import Pool, Store, hand_out, same_places


def nested(S, settings):
    """{share: plate numbers}, every smaller set inside the larger ones, with one- and two-hole plates in the same mix."""
    n = S.part('reconstruction_training'); by = {}; [by.setdefault(g, []).append(S.plates[i]) for i, g in zip(n, same_places([S.plates[i] for i in n], settings['split']['same_place_mm']))]; shares = sorted(settings['more_plates']['shares']); steps = {f'{b:g}': b-a for a, b in zip([0, *shares], shares)}; out = {}; have = []
    if shares[-1] != 1 or shares[0] <= 0: raise SystemExit('more_plates.shares: from above 0 up to 1')
    given = hand_out(list(by.values()), steps, lambda p: len(p['defects']), {}, 'more plates')
    for s in shares: have += [S.at[p['id']] for ps, q in given if q == f'{s:g}' for p in ps]; out[f'{s:g}'] = sorted(have)
    return out


def proposal(S, settings, folder):
    c = settings['more_plates']; sets = nested(S, settings); at = positions([S.plates[i] for i in sets['1']], settings['split']['same_place_mm']); where = dict(zip(sets['1'], at)); t, source = seconds_per_step(settings, folder); hours = c['steps']*t/3600+c['checking_minutes']/60
    return dict(dataset=str(S.folder), training_plates={k: len(v) for k, v in sets.items()}, hole_positions={k: len({p for i in v for p in where[i]}) for k, v in sets.items()}, checking_plates=len(S.part('reconstruction_checking')), steps_each=c['steps'], seconds_per_step=round(t, 3), measured=source, gpu_hours_together=round(hours*len(sets), 2))


def compare(dataset, settings, folder, guard, results=None, name='more_plates'):
    """Trains what is missing and writes the comparison. Can be stopped and continued."""
    S = Store(dataset); out = Path(results or RESULTS); c = settings['more_plates']; folder = Path(folder); record = folder/f'{name}.json'; stamp = digest(settings, S.info); sets = nested(S, settings); b = S.part('reconstruction_checking'); ids = {k: [S.plates[i]['id'] for i in v] for k, v in sets.items()}; done = {}
    if record.exists():
        old = read_json(record); done = old['models']
        if old['stamp'] != stamp or old['training_plates'] != ids: raise SystemExit(f'{record} was started with other settings or plates: use another folder')
    keep = lambda **more: [save_json(f, dict(stamp=stamp, plates_kind=S.info['label'], training_plates=ids, checking_plates=[S.plates[i]['id'] for i in b], models=done, made=now(), **more)) for f in (record, out/record.name)]; keep()
    for k, a in sets.items():
        if k in done: continue
        q = json.loads(json.dumps(settings)); q['training'].update(steps=c['steps'], check_every=max(1, c['steps']//4)); f = train(dataset, q, f"{name}_{round(100*float(k))}", folder, guard, (a, b), results=out); net, prep, _ = load_model(f); V = Pool(S, b, len(b)); rows = judge([net], prep, V, q, (*CASES, *position_checks(q)), guard=guard)
        done[k] = dict(model=str(f), plates=len(a), holes=holes(rows, q['trial']), scores={case: {p: float(np.mean([r['score'] for r in rows if r['plate'] == p and r['case'] == case])) for p in {r['plate'] for r in rows if r['defects'] and r['case'] == case}} for case in CASES}); keep(); del net, V
    k = list(sets); gain = {f'{round(100*float(b))}% against {round(100*float(a))}%': {case: interval(np.array([done[b]['scores'][case][p]-done[a]['scores'][case][p] for p in sorted(done[a]['scores'][case])])) for case in CASES if done[a]['scores'][case]} for a, b in zip(k, k[1:])}; last = gain[list(gain)[-1]]['normal']
    help_ = last['low'] > 0 and last['difference'] >= c['useful']; keep(gain=gain, more_plates_would_help=bool(help_)); [show_holes([r for r in v['holes'] if r['senders'] == 'all' and r['count'] == 35], f"\n{round(100*float(s))}% = {v['plates']} plates") for s, v in done.items()]; print(json.dumps(gain, indent=1)); print('From half to all plates the maps still get better: more plates would help.' if help_ else 'From half to all plates the maps hardly get better in these short trainings: more plates would bring little.')
    return record
