"""Writes RESULTS.md from the saved numbers: every number that was asked for, without opinions.  python -m model_b.report [tiny]"""
from . import safe
import json
import sys
from pathlib import Path

read = lambda f: json.loads(Path(f).read_text()); N = lambda v, d=1: '-' if v is None else f'{v:.{d}f}'
ROWS = (('map score', 'map_score', 3), ('holes found, %', 'found', 1), ('false holes per 100 scans', 'false_per_100', 1), ('position error, mm', 'position', 1), ('width error, mm', 'width', 1), ('depth error, mm', 'depth', 3), ('strict targets met, %', 'strict', 1), ('strict, one hole, %', 'strict_one_hole', 1), ('strict, two holes, %', 'strict_two_holes', 1), ('found on one-hole plates, %', 'found_one_hole', 1), ('found on two-hole plates, %', 'found_two_holes', 1), ('both holes found, %', 'both_found', 1), ('20x0.75 holes found, %', 'found_20x075', 1))
NAMES = {'no extra difference': 'no differences', 'all small': 'small differences', 'all medium': 'medium differences'}


def numbers(z, title):
    T = z['tables']; K = [k for k in ('A', 'B', 'A0', 'A1', 'B0', 'B1', 'main AI') if k in T]; v = z['main_number']; out = [f'## {title}', '', f"Main number (map score, small differences, average over 10, 35 and 70 recordings, {v['plates']} plates): A {v['A']:.3f}, B {v['B']:.3f}, B minus A {v['B_minus_A']:+.4f}, 95% range {v['low']:+.4f} to {v['high']:+.4f}. Seed 0: {v['by_seed'][0]:+.4f}, seed 1: {v['by_seed'][1]:+.4f}. **{v['verdict']}**", '']
    for c, d in z['other_conditions'].items(): out += [f"{NAMES[c]}: B minus A {d['B_minus_A']:+.4f}, 95% range {d['low']:+.4f} to {d['high']:+.4f} (only described)", '']
    for c in NAMES:
        for n in (10, 35, 70):
            q = f'{c}, {n}'; out += [f'### {NAMES[c]}, {n} recordings', '', '| | '+' | '.join(K)+' |', '|---'*(len(K)+1)+'|']+[f"| {t} | "+' | '.join(N(T[k][q][w], d) for k in K)+' |' for t, w, d in ROWS]+['']
    out += [f"A and B: mean of two seeds. 20x0.75: {T['A0']['all small, 35']['small_holes']} holes looked at per cell and seed. Position, width and depth only for holes that were found."]
    if 'healthy' in z:
        h = z['healthy']['false_per_100']; out += ['', f"### {z['healthy']['scans']} healthy scans: false holes per 100 scans", '', '| | '+' | '.join(K)+' |', '|---'*(len(K)+1)+'|']+[f"| {NAMES[q.rsplit(', ', 1)[0]]}, {q.rsplit(', ', 1)[1]} recordings | "+' | '.join(N(h[k][q]) for k in K)+' |' for q in h['A0']]
    return out+['']


def main():
    R, O = (safe.RESULTS/'tiny', safe.TMP/'RESULTS_tiny.md') if 'tiny' in sys.argv else (safe.RESULTS, safe.OUT/'RESULTS.md'); C = {s: read(R/f'train_seed_{s}.json') for s in (0, 1)}; t = read(R/'trials.json'); out = ['# Model B side project: all numbers (simulated plates)', '', f"Weights: {C[0]['weights']}. Steps: {C[0]['steps_done']} and {C[1]['steps_done']}. Training time (A and B together): {C[0]['seconds']/60:.0f} and {C[1]['seconds']/60:.0f} minutes. Trials of B: {t['scores']}, chosen: {t['chosen']}.", '']+numbers(read(R/'verdict_checking.json'), 'Checking plates')
    if (R/'verdict_final.json').exists(): out += numbers(read(R/'verdict_final.json'), 'Final-test plates (one run, after freezing)')
    c = read(R/'cost.json'); out += ['## Calculation time and memory, one map', '', '| | weights | recordings | map, graphics card | map, processor | corrections before | extra graphics memory |', '|---|---|---|---|---|---|---|']+[f"| {k} | {v['weights']:,} | {n} | {v[str(n)]['map_ms']:.1f} ms | {v[str(n)]['map_on_processor_ms']:.0f} ms | {v[str(n)]['corrections_ms']:.0f} ms | {v[str(n)]['extra_gpu_memory_mib']:.0f} MiB |" for k, v in c.items() for n in (10, 35, 70)]
    out += ['', '## Graphics card time', '']+[f"- {r['task']}: {r['seconds']/60:.0f} min ({r['status']})" for r in map(json.loads, (safe.RESULTS/'gpu_ledger.jsonl').read_text().splitlines())]; O.write_text('\n'.join(out)+'\n'); print(O, len(out), 'lines')


if __name__ == '__main__': main()
