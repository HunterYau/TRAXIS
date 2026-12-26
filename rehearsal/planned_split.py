"""Split of a PLAN of physics-simulated plates (positions and sizes only, no signals exist yet).  python -B -m rehearsal.planned_split PLAN.json WHERE_IT_IS_FROM

Shows group sizes and parts, and counts the defect positions that would be in two parts."""
from functools import partial
import collections
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from reconstruction_ai.large import store
from reconstruction_ai.large.core import PARTS, RESULTS, load_settings, save_json

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts

LIMIT = 2.; fold = lambda d: np.sort(np.abs(np.array(d[:2])-250))


def by_same_count_only(plates, limit): return [(len(p['defects']), g) for p, g in zip(plates, OLD(plates, limit))]          # the rule before 2026-12-25: plates with another number of defects were never compared


def OLD(plates, limit):
    out = {}
    for n in {len(p['defects']) for p in plates}:                                 # all defects of both plates must match, in some order and one common turn
        ids = [i for i, p in enumerate(plates) if len(p['defects']) == n]; V = [np.array([d[:2] for d in plates[i]['defects']])-250 for i in ids]; top = list(range(len(ids))); turns = [lambda z, a=a, b=b, s=s: (z[:, ::-1] if s else z)*[a, b] for a in (1, -1) for b in (1, -1) for s in (0, 1)]
        for i in range(len(ids)):
            for j in range(i):
                if any(np.abs(z[::o]-V[j]).max() <= limit for t in turns for z in [t(V[i])] for o in (1, -1)): a, b = top[i], top[j]; top = [b if v == a else v for v in top]
        out.update({i: top[k] for k, i in enumerate(ids)})
    return [out[i] for i in range(len(plates))]


def leaks(plates, parts):
    """Plates outside the training of the reconstruction AI that have a defect position which is also in another part."""
    at = [(p['id'], parts[p['id']], fold(d)) for p in plates if p['id'] in parts for d in p['defects']]; Z = np.array([z for *_, z in at]); P = np.array([q for _, q, _ in at]); bad = (np.abs(Z[:, None]-Z[None]).max(2) <= LIMIT) & (P[:, None] != P[None]); hit = {at[i][0] for i in bad.any(1).nonzero()[0]}; test = [p['id'] for p in plates if parts.get(p['id']) == 'final_test']; return dict(plates_sharing_a_position_with_another_part=len(hit), of_them_in_the_final_test=len(hit & set(test)), final_test_plates=len(test))


def main(path, source):
    P = json.loads(Path(path).read_text())['plates']; plates = [dict(id=p['plate'], defects=[[d['x'], d['y'], d['diameter'], d['depth']] for d in p['defects']], senders=list(range(8))) for p in P]; new = store.same_places; out = dict(plan=source, plates=len(plates), limit_mm=LIMIT, results=[])
    with tempfile.TemporaryDirectory() as t:
        (Path(t)/'plates.jsonl').write_text('\n'.join(map(json.dumps, plates))+'\n'); save_json(Path(t)/'check.json', dict(problems={}, plates=len(plates)))
        for rule, f in (('before: only plates with the same number of defects', by_same_count_only), ('now: any shared position', new)):
            for count in (0, 3, 4) if f is new else (0,):
                store.same_places = f; g = f(plates, LIMIT); (Path(t)/'split.json').unlink(missing_ok=True); r = store.split(t, load_settings(**{'split.new_shapes.count': count, 'split.new_shapes.shapes': []})); store.same_places = new; parts = store.Store(t).split(); by = collections.defaultdict(list); [by[k].append(p) for k, p in zip(g, plates)]
                out['results'].append(dict(rule=rule, shapes_only_for_the_final_test=count, groups=len(by), group_sizes=r['group_sizes'], group_contents=dict(collections.Counter(f"{sum(len(p['defects']) == 1 for p in v)} with one defect + {sum(len(p['defects']) == 2 for p in v)} with two" for v in by.values())), parts={q: r['count'][q] for q in PARTS}, new_shapes=r['new_shapes'], set_aside=r['plates_with_new_shapes_set_aside'], left_out=len(r['left_out']), leak=leaks(plates, parts)))
        z = store.Store(t); own = {p['plate']: p['split'] for p in P}; out['the plan\'s own split'] = dict(collections.Counter(own.values()), leak=leaks(plates, {k: 'final_test' if v == 'test' else v for k, v in own.items()}))
    a = np.array([fold(d) for p in P if p['split'] == 'test' for d in [(q['x'], q['y']) for q in p['defects']]]); b = np.array([fold((q['x'], q['y'])) for p in P if p['split'] == 'train' for q in p['defects']]); d = np.hypot(*(a[:, None]-b[None]).transpose(2, 0, 1)).min(1); out['distance of the plan\'s test positions to the nearest training position, mm'] = dict(smallest=float(d.min()), median=float(np.median(d)), largest=float(d.max()))
    save_json(RESULTS/'planned_500_split.json', out)
    for r in out.pop('results'): print(json.dumps(r, indent=None), '\n')
    print(json.dumps(out))


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
