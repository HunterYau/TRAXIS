"""Independent check of E1700_plan.json: uses numpy and the plan files only, none of the planning code. Exit 1 if anything is wrong.

  python -m examples.dsm_extra_check
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1]/'docs/research-results/dsm/dataset_prep'; L = 500.; PZT = [(40, 40), (250, 40), (460, 40), (460, 250), (460, 460), (250, 460), (40, 460), (40, 250)]
OLD = {(D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)}; NEW = [(25, 1.4), (35, 1.4), (30, 1.1), (20, 1.1), (40, 1.1), (22.5, 1.75), (37.5, 1.75), (30, 1.75)]; RESERVED = {(25, 1.), (25, 1.75), (35, 1.), (35, 1.75)}; SP = ('train', 'validation', 'test')
WANT = dict(A=(400, 40, 60), B=(200, 0, 0), C=(160, 16, 24)); LIMIT = .6                               # 3*DELTA


def copies(x, y): return [(a, b) for u, v in ((x, y), (y, x)) for a in (u, L-u) for b in (v, L-v)]


def home(q): return min((round(a, 4), round(b, 4)) for a, b in copies(q['x'], q['y']))


def key(D):
    """Same for all 8 copies of the whole plate and both orders of the recesses."""
    c = [copies(q['x'], q['y']) for q in D]; return min(tuple(sorted((round(c[i][j][0], 4), round(c[i][j][1], 4), float(D[i]['diameter']), float(D[i]['depth'])) for i in range(len(D)))) for j in range(8))


def smallest_angle(a, b):
    """Smallest angle (rad) between a plate edge and any straight path a -> b that is reflected at this edge first and then to and fro between it and the opposite one, up to 2.2 m."""
    out = 9.
    for ax in (0, 1):
        t = abs(a[1-ax]-b[1-ax])
        for u, v in ((a[ax], b[ax]), (L-a[ax], L-b[ax])):
            for m in range(1, 60):
                n = (m-1)*L+u+(v if m % 2 else L-v)
                if np.hypot(n, t) > 2200: break
                if t > 1e-9: out = min(out, float(np.arctan2(n, t)))
    return out


def main():
    F = json.loads((RES/'F500_plan.json').read_text())['plates']; J = json.loads((RES/'E1700_plan.json').read_text()); E = J['plates']; pos = json.loads((RES/'E1700_positions.json').read_text())['positions']; bad = []; no = lambda c, t: bad.append(t) if c else None
    new = [tuple(s) for s in J['new_sizes']]; size = lambda q: (q['diameter'], q['depth']); n = collections.Counter((p['group'], p['split']) for p in E)
    for g, w in WANT.items(): no(tuple(n[g, s] for s in SP) != w, f'group {g}: {[n[g, s] for s in SP]} instead of {w}')
    of = collections.Counter()                                                                          # group D: which new size a plate belongs to = its block of 100
    D = [p for p in E if p['group'] == 'D']; no(len(D) != 100*len(new), f'group D: {len(D)} plates for {len(new)} new sizes')
    for k, s in enumerate(new):
        B = D[100*k:100*k+100]; no(not all(s in map(size, p['defects']) for p in B), f'D {s}: a plate without this size'); c = collections.Counter((p['kind'], p['split']) for p in B); no([c[k, x] for k in ('one', 'pair') for x in SP] != [64, 6, 10, 16, 2, 2], f'D {s}: {dict(c)}')
    names = [p['plate'] for p in F+E]; no(len(set(names)) != len(names), 'a plate name twice'); no(any(not p['plate'].startswith('E') for p in E), 'name without E'); K = collections.Counter(key(p['defects']) for p in F+E); no(max(K.values()) > 1, f'{sum(v > 1 for v in K.values())} duplicates (with the 510 plates and mirrored copies)')
    split = {}
    for p in F+E:
        for q in p['defects']: split.setdefault(home(q), set()).add(p['split'])
    no(any(len(v) > 1 for v in split.values()), 'a position in two splits'); held510 = {s: {home(q) for p in F if p['split'] == s for q in p['defects']} for s in SP}
    for s in SP[1:]: no(not {home(q) for p in E if p['split'] == s for q in p['defects']} <= held510[s], f'{s}: a position that is not a {s} position of the 510 plan')
    no(len(held510['validation']) != 20 or len(held510['test']) != 30, 'not 20 validation and 30 test positions'); tr = np.array([h for h, v in split.items() if v == {'train'}]); near = {}
    for s in SP[1:]: H = np.array([c for h, v in split.items() if s in v for c in copies(*h)]); near[s] = float(np.hypot(*(tr[:, None]-H[None]).transpose(2, 0, 1)).min()); no(near[s] < 7, f'training position {near[s]:.2f} mm from a {s} position')
    no(len(pos) != 460 or len({home(q) for q in pos}) != 460, 'not 460 different positions'); known = {home(q): q['split'] for q in pos}; no(any(known.get(h) not in v for h, v in split.items()), 'plan and position list disagree about a split'); no(any(q['split'] != 'train' for q in pos[260:]), 'a new position that is not training')
    old260 = {home(q) for q in pos[:260]}; new200 = {home(q) for q in pos[260:]}; no(any(home(q) not in old260 for p in E if p['group'] in 'AC' for q in p['defects']), 'A or C uses a new position'); B = [home(p['defects'][0]) for p in E if p['group'] == 'B']; no(set(B) != new200 or len(B) != 200, 'B does not use every new position once')
    used = collections.defaultdict(set); [used[home(q)].add(size(q)) for p in F for q in p['defects']]
    for p in E:
        for q in p['defects']:
            s = size(q); r = q['diameter']/2; no(s in RESERVED, f'{p["plate"]}: reserved size {s}'); no(s not in OLD and s not in new, f'{p["plate"]}: size {s} without table'); no(p['group'] in 'ABC' and s not in OLD, f'{p["plate"]}: new size in group {p["group"]}'); no(abs(q['x']/2.5-round(q['x']/2.5)) > 1e-9 or abs(q['y']/2.5-round(q['y']/2.5)) > 1e-9, f'{p["plate"]}: off the grid')
            no(min(q['x'], q['y'], L-q['x'], L-q['y'])-r < 40-1e-9, f'{p["plate"]}: too near to an edge'); no(min(np.hypot(q['x']-x, q['y']-y) for x, y in PZT)-r-3.5 < 40-1e-9, f'{p["plate"]}: too near to a PZT')
        if p['group'] == 'A': no(size(p['defects'][0]) in used[home(p['defects'][0])], f'{p["plate"]}: size already used there')
        if len(p['defects']) == 2: a, b = p['defects']; no(np.hypot(a['x']-b['x'], a['y']-b['y'])-(a['diameter']+b['diameter'])/2 < 20-1e-9, f'{p["plate"]}: recesses too close'); no(smallest_angle((a['x'], a['y']), (b['x'], b['y'])) < LIMIT, f'{p["plate"]}: edge reflection below 34.4 degrees')
    ref = next(p for p in F if p['plate'] == 'F395')['defects']; ang = np.degrees(smallest_angle(*[(q['x'], q['y']) for q in ref])); no(abs(ang-33.82) > .01, 'angle rule does not find F395'); no(sum(smallest_angle(*[(q['x'], q['y']) for q in p['defects']]) < LIMIT for p in F if len(p['defects']) == 2) != 2, 'angle rule: other than 2 plates of the 510 plan')
    up = {h: h for h in {*split, *known}}; linked = collections.defaultdict(set)                         # positions linked through two-recess plates, directly or through others

    def top(h):
        while up[h] != h: h = up[h]
        return h
    for p in F+E:
        h = [home(q) for q in p['defects']]
        if len(h) == 2: up[top(h[0])] = top(h[1]); linked[h[0]].add(h[1]); linked[h[1]].add(h[0])
    comp = collections.defaultdict(set); [comp[top(h)].add(h) for h in up]; most = max(map(len, comp.values())); no(most > 4, f'{most} linked positions (4 at most)'); no(any(len({known[h] for h in c}) > 1 for c in comp.values()), 'a group with two splits'); no(any(h in linked for h in new200), 'a new position in a two-recess plate')
    groups = {s: dict(groups=sum(known[min(c)] == s for c in comp.values()), by_number_of_positions=dict(sorted(collections.Counter(len(c) for c in comp.values() if known[min(c)] == s).items()))) for s in SP}
    pc = {key([dict(q, diameter=0, depth=0) for q in p['defects']]) for p in E if p['group'] == 'C'}; po = {key([dict(q, diameter=0, depth=0) for q in p['defects']]) for p in F if p['kind'] == 'pair'}; no(len(pc) != 100 or pc & po, 'C: not 100 new pairs'); no(any(key([dict(q, diameter=0, depth=0) for q in p['defects']]) not in po for p in D if p['kind'] == 'pair'), 'D: a pair that is not in the 510 plan')
    sizes = {s: {g: {f'{a:g}x{b:g}': c for (a, b), c in sorted(collections.Counter(size(q) for p in E if p['split'] == s and p['group'] == g for q in p['defects']).items())} for g in 'ABCD'} for s in SP}
    for s in SP:
        for g in 'AC': v = [sizes[s][g].get(f'{a:g}x{b:g}', 0) for a, b in OLD]; no(max(v)-min(v) > 2, f'{g} {s}: sizes not balanced {v}')
    w = [q['diameter'] for p in E for q in p['defects']]; gap = [float(np.hypot(p['defects'][0]['x']-p['defects'][1]['x'], p['defects'][0]['y']-p['defects'][1]['y'])) for p in E if p['group'] == 'C']; out = dict(passed=not bad, largest_number_of_linked_positions=most, separate_groups=groups, distance_C_mm=dict(min=min(gap), median=float(np.median(gap)), max=max(gap)), problems=bad[:50], plates=len(E), per_group_and_split={g: {s: n[g, s] for s in SP} for g in 'ABCD'}, recesses_per_split_group_size=sizes, positions_in_two_splits=sum(len(v) > 1 for v in split.values()), training_to_held_out_mm=near, duplicates=sum(v > 1 for v in K.values()), reserved_sizes=sum(size(q) in RESERVED for p in E for q in p['defects']),
        recesses_22p5=w.count(22.5), recesses_37p5=w.count(37.5), left_out_sizes=J['left_out_sizes'], short=J['short'], smallest_edge_angle_deg=float(np.degrees(min(smallest_angle(*[(q['x'], q['y']) for q in p['defects']]) for p in E if len(p['defects']) == 2))), most_uses_of_a_position=max(collections.Counter(home(q) for p in E for q in p['defects']).values()))
    (RES/'E1700_plan_check.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print('plan check', 'PASSED' if not bad else 'FAILED'); return not bad


if __name__ == '__main__': sys.exit(0 if main() else 1)
