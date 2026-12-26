"""The simulator's own split in the AI program, tried on plans (positions, sizes and labels only; no signals, no training).  python -B -m rehearsal.label_split PLAN.json WHERE_IT_IS_FROM

  1  the simulator's plan of 510 plates
  2  MADE-UP plans of 2,210 plates around it: 200 extra training positions in the gaps, more sizes, and two-hole plates with fixed or with random partners
  3  the 510 first, the rest later (old plates keep their part)
  4  plans with a mistake in them: every one must be stopped"""
from functools import partial
import copy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from reconstruction_ai.large import labels, store
from reconstruction_ai.large.core import OPT, RESULTS, load_settings, save_json
from reconstruction_ai.large.trial import divide

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts

ONLY_TEST = [(25., 1.), (25., 1.75), (35., 1.), (35., 1.75)]; SIZES = [(a, b) for a in (20., 30., 40.) for b in (.75, 1.5, 2.)]; MORE = SIZES+[(a, b) for a in (22.5, 37.5) for b in (.75, 1.5, 2.)]
IMAGES = [lambda p, a=a, b=b, s=s: (250+a*(p[1]-250 if s else p[0]-250), 250+b*(p[0]-250 if s else p[1]-250)) for a in (1, -1) for b in (1, -1) for s in (0, 1)]


def plate(name, split, *d): return dict(id=name, split=split, defects=[list(map(float, q)) for q in d], senders=list(range(8)))


def full(P, n=2210, partners='fixed', seed=0):
    """MADE UP, not the simulator's plan: the given plates, 200 extra training positions in the gaps, then new sizes at known positions, a third of them with two holes."""
    rng = np.random.default_rng(seed); X = {s: np.unique([labels.fold(d[:2])[0] for p in P if p['split'] == s for d in p['defects']], axis=0) for s in labels.LABELS}; held = np.vstack([X['validation'], X['test']]); g = np.arange(2.5, 201, 2.5); W = np.array([(a, b) for a in g for b in g if a < b]); far = lambda A, B: np.hypot(*(A[:, None]-B[None]).transpose(2, 0, 1)).min(1)
    W = W[(far(W, held) >= 7) & (far(250+W, OPT.sensors) >= 53.5) & (far(250-W, OPT.sensors) >= 53.5)]; A = np.vstack([X['train'], held]); d = far(W, A); out = list(P)
    for i in range(200): k = int(d.argmax()); out.append(plate(f'gap{i}', 'train', [*250+W[k], *SIZES[i % 9]])); X['train'] = np.vstack([X['train'], W[k]]); d = np.minimum(d, np.hypot(*(W-W[k]).T))
    share = dict(train=.80, validation=.08, test=.12); left = n-len(out); at = lambda x: IMAGES[rng.integers(8)](250+x)
    for s, w in share.items():
        m = round(w*left) if s != 'test' else n-len(out); sizes = MORE+ONLY_TEST if s == 'test' else MORE; size = lambda: sizes[rng.integers(len(sizes))]; Z = X[s]; pair = [(i, i+1) for i in range(0, len(Z)-1, 2)]
        for k in range(m):
            if k % 3: out.append(plate(f'{s}{k}', s, [*at(Z[rng.integers(len(Z))]), *size()])); continue
            i, j = pair[rng.integers(len(pair))] if partners == 'fixed' else rng.choice(len(Z), 2, replace=False); out.append(plate(f'{s}{k}', s, [*at(Z[i]), *size()], [*at(Z[j]), *size()]))
    return out


def tried(P, first=None, settings=None):
    """The program's own split on these plates. first: that many arrive earlier."""
    s = settings or load_settings()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for n in ([first] if first else [])+[len(P)]: (t/'plates.jsonl').write_text('\n'.join(map(json.dumps, P[:n]))+'\n'); save_json(t/'check.json', dict(problems={}, plates=n)); r = store.split(t, s)
        S = store.Store(t); a, b = divide(S, s); return dict(r, trial=dict(training=len(a), checking=len(b), smallest_distance_mm=(labels.nearest(*([S.plates[i] for i in v] for v in (a, b))) or [None])[0]))


def mistakes(P):
    """name -> plates with one mistake."""
    def but(name, f): Q = copy.deepcopy(P); f(Q); return name, Q
    tr, te, va = (next(p for p in P if p['split'] == s and len(p['defects']) == 1) for s in ('train', 'test', 'validation')); turned = lambda d, dx=0.: [500-(d[1]+dx), d[0], 20., 1.5]
    return dict([but('a training hole 5 mm from the mirrored copy of a test hole', lambda Q: Q.append(plate('wrong', 'train', turned(te['defects'][0], 5.)))), but('a training hole 6.9 mm from a validation hole', lambda Q: Q.append(plate('wrong', 'train', [va['defects'][0][0]+6.9, *va['defects'][0][1:]]))),
                 but('a test hole at the turned position of a training hole', lambda Q: Q.append(plate('wrong', 'test', turned(tr['defects'][0])))), but('the second hole of a training plate is at a test position', lambda Q: Q.append(plate('wrong', 'train', tr['defects'][0], turned(te['defects'][0])))),
                 but('a 25x1.0 hole in a training plate', lambda Q: Q[0]['defects'][0].__setitem__(slice(2, 4), [25., 1.])), but('a plate without a label', lambda Q: Q[7].pop('split')), but('an unknown label', lambda Q: Q[7].update(split='holdout'))])


def main(path, source):
    s = load_settings(); P = [plate(p['plate'], p['split'], *[(d['x'], d['y'], d['diameter'], d['depth']) for d in p['defects']]) for p in json.loads(Path(path).read_text(encoding='utf-8'))['plates']]; out = dict(plan=source, wanted_shares={k: v for k, v in s['split'].items() if isinstance(v, float)}, results={}, mistakes={})
    fixed, loose = full(P), full(P, partners='random'); out['results'] = {"the simulator's plan of 510": tried(P), 'MADE UP, 2,210 plates, fixed partners': tried(fixed), 'MADE UP, 2,210 plates, random partners': tried(loose), 'MADE UP, 2,210 plates, random partners, at most 10% left out': tried(loose, settings=load_settings(**{'split.most_left_out': .1})), 'MADE UP, fixed partners, 510 first and the rest later': tried(fixed, len(P)), 'MADE UP, random partners, 510 first and the rest later': tried(loose, len(P))}
    for name, Q in mistakes(P).items():
        try: tried(Q); out['mistakes'][name] = 'NOT FOUND'
        except SystemExit as e: out['mistakes'][name] = str(e)
    for r in out['results'].values(): r['left_out'] = len(r['left_out'])
    save_json(RESULTS/'label_split.json', out)
    for k, r in out['results'].items(): print(f'\n{k}'); [print(f"  {q:24s}{v['plates']:5d} plates {v['positions']:4d} positions  {v['by_number_of_defects']}  {v['holes_by_shape']}") for q, v in r['count'].items()]; print('  distances', r['smallest_distances_mm'], '\n  linked', r['linked'], '\n  trial', r['trial'], '\n  left out', r['left_out'], '\n  uneven', json.dumps(r['uneven'], indent=4))
    for k, v in out['mistakes'].items(): print(f'\n{k}:\n   {v}')
    if 'NOT FOUND' in out['mistakes'].values(): raise SystemExit('a mistake was not found')


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
