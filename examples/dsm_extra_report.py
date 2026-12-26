"""Final report of the extra plates as a text file. Reads records, plans and check results only.

  python -m examples.dsm_extra_report <data folder of the 510 plates> <dataset folder> <report file>
"""
import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_extra_area as area

SP = ('train', 'validation', 'test'); PZT = dict(P1=(40, 40), P2=(250, 40), P3=(460, 40), P4=(460, 250), P5=(460, 460), P6=(250, 460), P7=(40, 460), P8=(40, 250))


def load(n): p = dj.RES/n; return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def main(old, target, out):
    L = []; say = L.append; T = load('E1700_tables.json'); say('TABLES (limits of the project: residual 1e-9, C4 1e-3, C7 1e-2)'); say(f'  proof 20 x 2.0: largest difference to the stored table {T["proof"]["largest_difference"]:.1e} (limit 1e-5)')
    for n, r in T['tables'].items():
        c = r.get('project_checks', {}); f = lambda v: v if isinstance(v, str) else 'FAILED: '+'; '.join(v)
        say(f'  {n}: {"used" if r["installed"] else "NOT USED"}; project checks '+(', '.join(f'{k} {v["value"]:.1e} {"passed" if v["passed"] else "FAILED"}' for k, v in c.items()) or r['why'])+(f'; old rule {f(r["old_rule"])}; corrected rule {f(r["corrected_rule"])}; {r["build_min"]:.0f} min' if c else ''))
    P = load('E1700_positions.json')['positions']; say(f'\nPOSITIONS: {len(P)}; fit stored {sum(q["fit_stored"] for q in P)}, own wall stored {sum(q["wall_stored"] for q in P)}'); C = load('E1700_plan_check.json'); say(f'\nPLAN: check {"passed" if C["passed"] else "FAILED"}; {C["plates"]} plates; largest number of linked positions {C["largest_number_of_linked_positions"]}; groups {json.dumps(C["separate_groups"])}; left out sizes {C["left_out_sizes"]}; short {C["short"]}')
    R = {}; hours = 0.; low = 99.; say('\nPLATES (accepted / refused)')
    for g, d in [('510', Path(old))]+[(g, dd.DATA/'extra'/g) for g in 'ABCD']:
        if not (d/'run/records.jsonl').exists(): say(f'  {g}: nothing made'); continue
        r = list({r['plate']: r for r in map(json.loads, (d/'run/records.jsonl').read_text(encoding='utf-8').splitlines())}.values()); R[g] = r; e = json.loads((d/'run/last.json').read_text()); n = collections.Counter((x['split'], x['accepted']) for x in r); np_ = json.loads((d/'run/not_possible.json').read_text()) if (d/'run/not_possible.json').exists() else {}
        low = min(low, e['lowest_free_gb']); say(f'  {g}: '+', '.join(f'{s} {n[s, True]} / {n[s, False]}' for s in SP)+f'; refused {sum(not x["accepted"] for x in r)/len(r):.1%}; not possible {sorted(np_)}; {"finished" if e["finished"] else "STOPPED: "+str(e["stopped"])}')
    A = [x for r in R.values() for x in r]; say(f'  all: {sum(x["accepted"] for x in A)} accepted, {sum(not x["accepted"] for x in A)} refused; lowest free RAM {low:.1f} GB')
    say('\nWORST EARLY SIGNAL PER PLATE, by its frequency (limit 0.0050): plates, median, 90 %, largest, refused'); g = collections.defaultdict(list); [g[x['checks']['pre_arrival_at'][2]].append(x['checks']['pre_arrival_worst']) for x in A if x.get('checks')]
    for f, v in sorted(g.items()): say(f'  {f/1e3:.0f} kHz: {len(v)}, {np.median(v):.4f}, {np.quantile(v, .9):.4f}, {max(v):.4f}, {sum(x > .005 for x in v)}')
    say('\nREFUSED BY SIZE (plates with this size, refused)'); a, b = collections.Counter(), collections.Counter()
    for x in A:
        for s in {(q['diameter'], q['depth']) for q in x['defects']}: a[s] += 1; b[s] += not x['accepted']
    [say(f'  {s[0]:g} x {s[1]:g}: {b[s]} of {a[s]} ({b[s]/a[s]:.0%})') for s in sorted(a)]
    w = area.main(old); o = w['other_squares']; say(f'\nWEAK AREA x 90-115, y 55-80 mm and mirrored copies, training plates: {w["accepted_training_plates"]} accepted, {w["refused_training_plates"]} refused ({w["refused_share"]:.0%}); other squares of this size: {o["accepted_median"]:g} accepted in the middle ({o["accepted_min"]} to {o["accepted_max"]}), {o["refused_share"]:.0%} refused'); say(f'  sizes missing there: {w["sizes_missing"] or "none"}; rare there: {w["sizes_rare"] or "none"}; holes by size: {w["recesses_by_size"]}')
    F = load('E1700_folders_check.json'); say(f'\nDATASET FOLDER: separation check {("PASSED" if F["passed"] else "FAILED "+str(F["problems"])) if F else "not made"}; {F and F["per_split"]}; nearest training position {F and F["nearest_training_mm"]}'); say(f'  copy this folder: {target}' if F and F['passed'] else '  no folder to copy')
    say(f'\nDISK: {shutil.disk_usage(dd.DATA).free/2**30:.0f} GB free'); say('\nREFUSED EXTRA PLATES')
    for k, r in R.items():
        for x in sorted(r, key=lambda x: x['plate']):
            if not x['accepted'] and k != '510': say(f'  {x["plate"]} {k} {x["split"]}: '+' + '.join(f'({q["x"]:g}, {q["y"]:g}) {q["diameter"]:g} x {q["depth"]:g}, {min(np.hypot(q["x"]-u, q["y"]-v) for u, v in PZT.values())-q["diameter"]/2-3.5:.0f} mm to the nearest PZT' for q in x['defects'])+f'; {"; ".join(x["problems"])}')
    Path(out).write_text('\n'.join(L)+'\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__': main(*sys.argv[1:4])
