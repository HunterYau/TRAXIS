"""The second round of the adaptive AI, approved by the user on 2026-12-28: full real-life effects for choosing and comparing, 60% of the practice scans with them, new random differences every time a plate is
used, 5 random draws, 3 seeds. Plan: rehearsal/REPORT.md, Later work 16. One step after the other: prepare, labels, train (seeds 0, 1, 2), compare. Given again, it continues; finished steps are skipped.

  python -B -u -m reconstruction_ai.large.adaptive_again            (in tmux; progress: TRAXIS-ai/logs/adaptive_real_life/state.txt)

Never starts the final test or a training of the reconstruction AI. The files of the first round must stay the same, byte by byte. Waiting and stopping as in adaptive_night.py, whose helpers it uses, with at
most 2.5 GPU hours for this round and 14 for all work together. Before every step it adds up what the steps after it still need, so it stops early instead of in the middle."""
import json
from pathlib import Path
import subprocess
import sys

from . import adaptive_night as N
from .adaptive_night import End, fine, need, read, say

FOLDER = 'adaptive_real_life'; OWN = dict(HERE=N.W/'logs/adaptive_real_life', LIMIT=2.5, STEPS=tuple(f'real life {s}' for s in ('prepare', 'labels', 'train', 'compare')))          # what differs from the first plan; set only when this script is started
FIRST_ROUND = N.W/'logs/first_round.sha256'; SEEDS = (0, 1, 2); PASSES, DRAWS, SHARE, HIDDEN = 8, 5, .6, .15
HOURS = dict(prepare=.20, labels=.80, train=.16, compare=.40)          # guesses from the first round (0.15, 0.69, 0.13, 0.04 with a seventh of the scans), rather too high; train: one seed


def tiny(path):
    """The same script on made-up plates: other folders, sizes and waiting times, nothing else."""
    for k, v in json.loads(Path(path).read_text()).items(): g = globals() if k in globals() else vars(N); assert k in g, k; g[k] = Path(v) if isinstance(g[k], Path) and v else v


def left(step, seeds=len(SEEDS)):
    """Hours of this step and everything after it."""
    order = ('prepare', 'labels', 'train', 'compare'); return sum(HOURS[s]*(seeds if s == 'train' else 1) for s in order[order.index(step):])


def go(name, step, *more, seeds=len(SEEDS)):
    rest = left(step, seeds); need(N.used()+rest <= N.LIMIT, f'{name} and the steps after it need about {rest:.2f} hours, but only {N.LIMIT-N.used():.2f} of the {N.LIMIT:g} GPU hours are left'); N.run(name, N.adaptive(step, *more), HOURS[step], True)


def same_first_round():
    if FIRST_ROUND: r = subprocess.run(['sha256sum', '-c', '--quiet', str(FIRST_ROUND)], cwd=N.W, capture_output=True, text=True); need(r.returncode == 0, f'files of the first round changed: {(r.stdout+r.stderr)[:300]}')


def check_tables(W, training):
    t = read(W/'tables.json'); s = [r['score'] for r in t['tried']]; need(all(map(fine, s+t['sensitivity']+t['change_level'])), 'prepare: invalid numbers'); need(max(s) >= N.LEAST, f'prepare: score {max(s):.3f} is below {N.LEAST}'); need(t['conditions'] == 'real life', 'prepare: wrong conditions'); need(len(set(t['fixed_list'])) == len(t['fixed_list']) > 0, 'prepare: the fixed list is wrong'); need(len(t['plates']) == min(N.TUNED, len(training)) and set(t['plates']) <= training, 'prepare used other plates than adaptive training plates')
    say(f"prepare: {t['conditions']}; chosen on {len(t['plates'])} adaptive training plates; rule {t['rule']}, score there {max(s):.3f}; fixed list of {len(t['fixed_list'])}")


def check_labels(W, training):
    """Every plate once per pass and behaviour, always with another version of the random differences."""
    import torch
    F = sorted((W/'labels').glob('*.pt')); seen = {}; real = scans = hidden = 0
    for f in F:
        z = torch.load(f, weights_only=True, mmap=True); need(all(bool(torch.isfinite(z[k]).all()) for k in ('gain', 'facts', 'globals', 'image', 'base')), f'labels: invalid numbers in {f.name}'); b = len(set(z['plate'])); hidden += not z['healthy']; scans += b; real += int(z['real_life'][:b].sum())
        for p in z['plate'][:b]: seen.setdefault(p, []).append(z['version'])
    need(set(seen) == training, f'labels: {len(seen)} plates instead of all {len(training)} adaptive training plates'); need(all(len(v) == len(set(v)) == 3*PASSES for v in seen.values()), 'labels: a plate was not used with new random differences every time'); a, h = real/scans, hidden/len(F); wide = lambda p, n: 4*(p*(1-p)/n)**.5; need(abs(a-SHARE) <= wide(SHARE, scans) and abs(h-HIDDEN) <= wide(HIDDEN, len(F)), f'labels: wrong mix: {a:.1%} with real-life effects, {h:.1%} without a healthy scan')
    say(f'labels: {len(F)} files, {scans} practice scans of all {len(seen)} plates, {3*PASSES} different versions of each; {a:.1%} with full real-life effects; {h:.1%} of the files without a healthy scan; all numbers fine')


def check_training(R, training, seed):
    from .adaptive import name_of
    z = read(R/f'{FOLDER}_{name_of(seed)}.json'); s = [h['checking_score'] for h in z['history'] if 'checking_score' in h]+list(z['strengths_tried'].values()); need(all(map(fine, s+[h['loss'] for h in z['history'] if h['epoch']])), 'train: invalid numbers'); need(max(s) >= N.LEAST, f'train: score {max(s):.3f} is below {N.LEAST}'); need(set(z['training_plates']) == training and z['chosen_with_conditions'] == 'real life' and z['seed'] == seed, 'train used other plates, conditions or another seed')
    say(f"train, seed {seed}: {z['history'][-1]['epoch']} epochs; strength of the correction {z['strength']:g}, tried {z['strengths_tried']}")


def check_compare(R):
    z = read(R/'adaptive_checking.json'); need(z['plates'] == N.CHECKING and z['conditions'] == 'real life' and z['draws'] == DRAWS and set(z['other_conditions']) == {'normal'}, 'compare: wrong plates, conditions or number of draws')
    for case, S in (('real life', z['senders']), ('normal', z['other_conditions']['normal'])):
        need(set(S) == {'all', 'P1P2'}, 'compare: a sender choice is missing')
        for mode, r in S.items(): need(set(r['seeds']) == {str(k) for k in SEEDS[1:]}, f'compare, {case}, {mode}: a seed is missing'); [need(len(b['groups']['all plates']['methods']) == 4 and 'verdict' in b and all(fine(v['average_score']) for g in b['groups'].values() for v in g['methods'].values()), f'compare, {case}, {mode}: a method is missing or a number is invalid') for b in (r['benchmarks'], *r['seeds'].values())]
        rows = read(R/('adaptive_checking_scans.json' if case == 'real life' else 'adaptive_checking_normal_scans.json'))['senders']; need(all(len(v) == 4*DRAWS*N.CHECKING and len({(q['plate'], q['method'], q['repeat']) for q in v}) == len(v) for v in rows.values()), f'compare, {case}: not all methods have the same {DRAWS} draws')
    for d in ('adaptive_checking_graphs', 'adaptive_checking_normal_graphs'): need((R/d/'all_numbers.csv').exists() and list((R/d).rglob('*.png')), 'compare: the graphs are missing')
    b = z['senders']['all']['benchmarks']; d = b['groups']['all plates']['adaptive_AI_minus_fixed_list']; say(f"compare, real-life effects, seed 0: adaptive AI minus fixed list {d['difference']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f}), {b['verdict']}. The {N.CHECKING} plates also helped to choose the adaptive AI: not the final verdict")


def main():
    from .adaptive import name_of
    N.HERE.mkdir(parents=True, exist_ok=True); W = N.WORK/FOLDER; R = N.R/FOLDER; say(f"PLAN START, commit {subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=N.CODE, capture_output=True, text=True).stdout.strip()}; {N.ledger():.2f} of {N.ALL:g} GPU hours used, {N.used():.2f} of {N.LIMIT:g} for this round"); need(not list(N.WORK.glob('final_test*')), 'the final test was opened already'); same_first_round()
    training = {i for i, q in read(N.DATASET/'split.json')['parts'].items() if q == 'adaptive_training'}; need(training, 'no adaptive training plates')
    if not (W/'tables.json').exists(): go('prepare', 'prepare')
    check_tables(W, training)
    if not (W/f'{name_of(0)}.pt').exists(): go('labels', 'labels')                          # finished files are kept, so this only makes missing ones
    check_labels(W, training)
    for k, seed in enumerate(SEEDS):
        if not (W/f'{name_of(seed)}.pt').exists(): go(f'train_seed_{seed}', 'train', '--seed', seed, seeds=len(SEEDS)-k)
        check_training(R, training, seed)
    if not (R/'adaptive_checking.json').exists(): go('compare', 'compare')
    check_compare(R); same_first_round(); say(f'first round unchanged; {N.used():.2f} of {N.LIMIT:g} GPU hours used for this round, {N.ledger():.2f} of {N.ALL:g} in total')
    if N.BACKUP: need(subprocess.run(N.BACKUP, stdout=(N.HERE/'backup.log').open('w'), stderr=subprocess.STDOUT).returncode == 0, 'the backup failed; see backup.log'); say('backup refreshed')
    say('ALL DONE')


if __name__ == '__main__':
    vars(N).update(OWN)
    if len(sys.argv) > 1: tiny(sys.argv[1])
    try: main()
    except End as e: say(f'STOPPED: {e}'); sys.exit(1)
    except BaseException as e: say(f'STOPPED by {type(e).__name__}: {e}'); raise
