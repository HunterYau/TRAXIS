"""The plan approved by the user on 2026-12-27, one step after the other. Waits for the plates; then: add both batches, look at the real plates, prepare, time the labels, labels, train, compare.
Never starts the final test or a training of the reconstruction AI, and changes no setting, rule or limit. Given again, it continues; finished steps are skipped.

  python -B -u -m reconstruction_ai.large.adaptive_night            (in tmux; progress: TRAXIS-ai/logs/adaptive_night/state.txt)

Waiting and stopping as in the night before: somebody else on the graphics card, or PAUSED by the limits: a new try every 10 minutes, for at most 2 hours. Any other error, a failed check, invalid numbers or
a checking score below 0.30: stop. Steps prepare to compare together get at most 5.5 GPU hours, all work together at most 14."""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

H = Path('/mnt/nvme/hunter'); W = H/'TRAXIS-ai'; CODE = Path(__file__).resolve().parents[2]; HERE = W/'logs/adaptive_night'; R = W/'results'; WORK = W/'plates-work'; DATASET = W/'plates'; PY = sys.executable
NEW = H/'TRAXIS-adaptive'; REAL = H/'real_plate_predictions'; STATUS = H/'TRAXIS-adaptive-code/outputs/adaptive_status.txt'; RUNNING = [['tmux', 'has-session', '-t', '=adaptive'], ['tmux', 'has-session', '-t', '=after']]; SNAPSHOT = H/'tmp/before_adaptive.txt'; SNAP = ['bash', str(H/'tmp/snap.sh')]; BACKUP = ['bash', str(H/'TRAXIS-backup/make_backup.sh')]
LEAST = .30; WAIT, MOST, POLL, LONGEST = 600, 7200, 10, 12*3600; LIMIT, ALL = 5.5, 14.; PASSES = (3, 4, 6, 8); CHECKING, OLD_TRAINING, TUNED, REAL_PLATES, DRAWS, FILES = 52, 1716, 102, 6, 500, 8
DATA, SETS, HEALTHY = [], {}, []; SHARES = {'split.reconstruction_training': 0, 'split.adaptive_training': .13}; STEPS = ('prepare', 'speed', 'labels', 'train', 'compare')


class End(Exception): pass


def tiny(path):
    """The same script on made-up plates: other folders, sizes and waiting times, nothing else."""
    g = globals()
    for k, v in json.loads(Path(path).read_text()).items(): assert k in g, k; g[k] = Path(v) if isinstance(g[k], Path) and v else v


def say(t):
    line = f"{time.strftime('%F %T')} {t}"; print(line, flush=True)
    with (HERE/'state.txt').open('a') as f: f.write(line+'\n')
def read(f): return json.loads(Path(f).read_text())
def rows(): f = R/'gpu_ledger.jsonl'; return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
def ledger(): return sum(r['seconds'] for r in rows())/3600
def used(steps=None): return sum(r['seconds'] for r in rows() if r['task'] in [f'adaptive {s}' for s in steps or STEPS])/3600          # STEPS as it is now: the second round has its own
def fine(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def need(ok, what):
    if not ok: raise End(what)


def others(mine=None):
    """Other programs that compute on the graphics card."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name,used_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=60).stdout.splitlines(); return [l for l in out if l.strip() and l.split(',')[0].strip() != str(mine)]


def stop_mine(p):
    p.send_signal(signal.SIGINT)                                            # the program ends; finished files stay
    try: p.wait(300)
    except subprocess.TimeoutExpired: p.terminate(); p.wait()


def run(name, cmd, hours=0., counted=False):
    """Runs one command until it ends normally; waits and repeats only after PAUSED. counted: belongs to the 5.5 hours."""
    log = HERE/f'{name}.log'; waited = 0; time.sleep(min(POLL, 5))            # the part before it has left the card
    while True:
        why = None; busy = others()
        if busy: why = f'someone else uses the graphics card: {busy}'
        else:
            say(f'{name}: start ({ledger():.2f} of {ALL:g} GPU hours used'+(f', {used():.2f} of {LIMIT:g} for the adaptive AI' if counted else '')+f'; needs about {hours:.2f})')
            need(ledger()+hours <= ALL, f'{name} does not fit in the {ALL:g} GPU hours any more'); need(not counted or used()+hours <= LIMIT, f'{name} does not fit in the {LIMIT:g} GPU hours for the adaptive AI'); at = log.stat().st_size if log.exists() else 0; seen = 0; t0 = time.time(); before = used()
            with log.open('a') as f:
                p = subprocess.Popen(cmd, cwd=CODE, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, TMPDIR=str(H/'tmp'), PYTHONPATH=str(CODE), PYTHONUNBUFFERED='1'))
                try:
                    while p.poll() is None:
                        time.sleep(POLL)
                        if counted and p.poll() is None and before+(time.time()-t0)/3600 > LIMIT: stop_mine(p); raise End(f'{name}: the {LIMIT:g} GPU hours for the adaptive AI are used up')
                        seen = seen+1 if others(p.pid) and p.poll() is None else 0
                        if seen >= 3: why = f'someone else started using the graphics card: {others(p.pid)}'; stop_mine(p); break
                except BaseException:
                    if p.poll() is None: stop_mine(p)
                    raise
            if p.returncode == 0: say(f'{name}: finished normally'); return
            if why is None:
                said = [l for l in log.read_text(errors='replace')[at:].splitlines() if l.startswith('PAUSED:')]; need(p.returncode == 75 and said, f'{name} ended with error {p.returncode}; see {log}'); why = said[-1]; need('budget' not in why, f'{name}: {why}')
        need(waited < MOST, f'{name}: still not possible after 2 hours of waiting: {why}'); say(f'{name}: PAUSED, next try in {WAIT/60:g} minutes ({waited/60:g} of {MOST/60:g} minutes waited). {why}'); time.sleep(WAIT); waited += WAIT


def large(command, *more, **sets):
    s = {**SETS, **sets}; return [PY, '-B', '-u', '-m', 'reconstruction_ai.large', command, *DATA, *map(str, more), *(['--set', *(f'{k}={json.dumps(v)}' for k, v in s.items())] if s else [])]


def adaptive(step, *more, **sets): c = large('adaptive', **sets); k = 6+bool(DATA); return [*c[:k], step, *map(str, more), *c[k:]]          # the step comes right after the dataset


# ---------------------------------------------------------------- the plates
def wait_for_plates():
    t0 = time.time(); gone = 0; told = False
    while True:
        on = [c for c in RUNNING if subprocess.run(c, capture_output=True).returncode == 0]; text = STATUS.read_text() if STATUS.exists() else ''; text = text[text.rfind('pipeline started'):] if 'pipeline started' in text else text
        need('PIPELINE STOPPED' not in text, 'the plates: '+next((l for l in text.splitlines() if 'PIPELINE STOPPED' in l), '')); need('batch 2 NOT started' not in text, 'batch 2 of the plates was not made, and the plan needs both')
        if 'ALL DONE' in text and not on: break
        gone = 0 if on else gone+1; need(gone < 3, 'the plate job ended without ALL DONE'); need(time.time()-t0 < LONGEST, 'the plates were not finished after 12 hours')
        if not told: say('waiting for the plates'); told = True
        time.sleep(POLL)
    s = read(NEW/'SUMMARY.json'); real = read(REAL/'SUMMARY.json')['real']; n = {}
    for b in ('1', '2'): files = list((NEW/f'batch_{b}/plates').glob('*.npz')); n[b] = s[b]['accepted']; need(len(files) == n[b] > 0, f'batch {b}: {len(files)} plate files, {n[b]} accepted'); need(all(all(x.startswith('causality') for x in v) for v in s[b]['refused'].values()) and len(s[b]['refused']) <= .1*s[b]['made'], f'batch {b}: refused plates {s[b]["refused"]}')
    need(real['accepted'] == REAL_PLATES and len(list((REAL/'plates').glob('*.npz'))) == REAL_PLATES, f"{real['accepted']} of {REAL_PLATES} real plates are fine"); need(all(read(f/'SUMMARY.json')['passed'] for f in (NEW/'glue_parts/batch_1', NEW/'glue_parts/batch_2', REAL/'glue_parts')), 'the glue parts did not pass')
    if SNAPSHOT and SNAP:
        keep = lambda t: {l for l in t.splitlines() if not l.startswith('TRAXIS-ai/') and '/.git/' not in l and '__pycache__' not in l}; a, b = keep(Path(SNAPSHOT).read_text()), keep(subprocess.run(SNAP, capture_output=True, text=True).stdout); need(a == b, f'files in the old folders changed: {sorted(a ^ b)[:5]}')
    say(f"plates finished and checked: batch 1 {n['1']} accepted, {len(s['1']['refused'])} refused; batch 2 {n['2']} accepted, {len(s['2']['refused'])} refused; real plates {real['accepted']}; old folders unchanged"); return n


def same_fixed(old, new): return old['um'] == new['um'] and old['position_mm'] == new['position_mm'] and all(new[k].get(i) == v for k in ('plates', 'healthy_scans') for i, v in old[k].items())


def rehearse_split():
    """What the split would do, without writing: every new plate in adaptive training, every old one where it was, the fixed numbers unchanged."""
    from . import glue, labels
    from .core import PARTS, load_settings
    from .store import Store
    s = load_settings(**{**SETS, **SHARES}); c = s['split']; S = Store(DATASET); old = read(HERE/'before/split.json')['parts']; real = c['real_test_plates']; known = {json.loads(l)['id'] for l in (HERE/'before/plates.jsonl').read_text().splitlines()}; new = [p for p in S.plates if p['id'] not in known]; near = labels.near_real(S.plates, real); use = [p for p in S.plates if not (p['split'] == 'train' and p['id'] in near)]
    need(all(p['split'] == 'train' for p in new), 'a new plate is not labelled "train"'); need(not [p for p in new if p['id'] in near], 'a new plate is too close to a hole of a real plate')
    parts, left, _ = labels.divide(use, old, {q: c[q] for q in PARTS}, c['same_place_mm'], c['most_left_out']); need(not left, f'{len(left)} plates would be left out: {left[:3]}'); compare_parts(old, parts, {p['id'] for p in new}); labels.verify(S.plates, parts, [list(map(float, v)) for v in c['new_shapes']['shapes']], c['new_shapes']['within_mm'], c['same_place_mm'], c['apart_mm'], real)
    with tempfile.TemporaryDirectory(dir=HERE) as t: shutil.copy2(DATASET/glue.FILE, t); glue.choose_fixed(t, S.plates, s); need(read(Path(t)/glue.FILE) == read(HERE/'before'/glue.FILE), 'the split would change fixed glue or position errors')
    return len(new)


def compare_parts(old, parts, new):
    moved = [i for i, q in old.items() if parts.get(i) != q]; need(not moved, f'{len(moved)} old plates would change their part, for example {moved[:3]}'); wrong = [i for i in new if parts.get(i) != 'adaptive_training']; need(not wrong, f'{len(wrong)} of {len(new)} new plates would not go to adaptive training, for example {wrong[:3]}'); need(set(parts) == set(old) | new, 'the split has other plates than expected')


def add_plates(n):
    from .store import Store, sha
    b = HERE/'before'
    if not (b/'split.json').exists():
        b.mkdir(exist_ok=True); need(sum(v == 'reconstruction_training' for v in read(DATASET/'split.json')['parts'].values()) == OLD_TRAINING, 'another split than expected')
        for f in ('plates.jsonl', 'glue_fixed.json', 'check.json', 'split.json'): shutil.copy2(DATASET/f, b/f)          # split.json last: it says that the copy is complete
    old = read(b/'split.json')['parts']; total = len((b/'plates.jsonl').read_text().splitlines())+n['1']+n['2']; done = read(DATASET/'split.json')['parts']
    if len(done) != len(old)+n['1']+n['2']:
        for k in ('1', '2'):
            run(f'convert_{k}', large('convert', '--plates', NEW/f'batch_{k}/plates', '--parts', NEW/f'glue_parts/batch_{k}', '--tag', f'adaptive{k}', *HEALTHY)); S = Store(DATASET); mine = [p for p in S.plates if p['id'].startswith(f'adaptive{k}:')]; need({p['source_sha256'] for p in mine} == {sha(f) for f in (NEW/f'batch_{k}/plates').glob('*.npz')} and len(mine) == n[k], f'batch {k}: {len(mine)} plates converted instead of {n[k]}; see convert_{k}.log')
        need((DATASET/'plates.jsonl').read_text().startswith((b/'plates.jsonl').read_text()), 'the list of the old plates changed'); run('check', large('check')); c = read(DATASET/'check.json'); need(c['plates'] == total and not c['problems'], f"check: {c['plates']} plates of {total}, problems {dict(list(c['problems'].items())[:3])}")
        run('split_preview', large('split', '--preview', **SHARES)); say(f'split rehearsed: all {rehearse_split()} new plates would go to adaptive training, no old plate moves, fixed glue and position errors stay the same'); run('split', large('split', **SHARES))
    z = read(DATASET/'split.json'); S = Store(DATASET); known = {json.loads(l)['id'] for l in (b/'plates.jsonl').read_text().splitlines()}; compare_parts(old, z['parts'], {p['id'] for p in S.plates} - known); need(same_fixed(read(b/'glue_fixed.json'), read(DATASET/'glue_fixed.json')) and len(read(DATASET/'glue_fixed.json')['plates']) == len(read(b/'glue_fixed.json')['plates']), 'the fixed glue or position errors changed'); S.verify()
    count = {q: sum(v == q for v in z['parts'].values()) for q in sorted(set(z['parts'].values()))}; need(count['adaptive_checking'] == CHECKING and count['reconstruction_training'] == OLD_TRAINING, f'wrong numbers: {count}'); say(f'split finished and checked: {count}'); return {i for i, q in z['parts'].items() if q == 'adaptive_training'}


# ---------------------------------------------------------------- the adaptive AI
def seconds(speed, passes):
    """GPU seconds of labels, train and compare for this number of passes; training without an early end, so rather too much."""
    each, per = speed['labels']['each'], speed['labels']['files_per_pass']; one = sum(per[b]*each[b]['seconds']/each[b]['files'] for b in per); already = sum(v['seconds'] for v in each.values()); t = speed['training']; points = passes*sum(per.values())*speed['sample_points_per_file']; a, b = speed['seconds_per_scan']['all'], speed['seconds_per_scan']['P1P2']
    looks = 1+math.ceil(t['epochs']/t['evaluate_every'])+speed['strengths']; return dict(labels=max(0., passes*one-already)+20, train=t['epochs']*math.ceil(points/t['batch'])*speed['seconds_per_training_step']+looks*CHECKING*(a+b)+90, compare=CHECKING*(8*(a+b)+4*a)+120)          # compare: 5 random orders and 3 methods with both sender choices, and 2 methods in 2 position checks


def hours(speed, passes): return sum(seconds(speed, passes).values())/3600


def choose_passes(speed):
    fit = [k for k in PASSES if used()+hours(speed, k) <= LIMIT and ledger()+hours(speed, k) <= ALL]; table = {k: round(used()+hours(speed, k), 2) for k in PASSES}; say(f'GPU hours for prepare to compare, by number of passes: {table}; the limit is {LIMIT:g}'); need(fit, f'even {PASSES[0]} passes do not fit in {LIMIT:g} GPU hours'); return max(fit), table


def check_tables(training):
    t = read(WORK/'adaptive/tables.json'); s = [r['score'] for r in t['tried']]; need(all(map(fine, s)) and all(map(fine, t['sensitivity']+t['change_level'])), 'prepare: invalid numbers'); need(max(s) >= LEAST, f'prepare: score {max(s):.3f} is below {LEAST}'); need(len(set(t['fixed_list'])) == len(t['fixed_list']) > 0, 'prepare: the fixed list is wrong'); need(len(t['plates']) == min(TUNED, len(training)) and set(t['plates']) <= training, 'prepare used other plates than adaptive training plates')
    say(f"prepare: chosen on {len(t['plates'])} adaptive training plates; rule {t['rule']}, score there {max(s):.3f}; fixed list of {len(t['fixed_list'])}")


def check_labels(training, passes, per):
    import torch
    F = sorted((WORK/'adaptive/labels').glob('*.pt')); need(len(F) == passes*sum(per.values()), f'labels: {len(F)} files instead of {passes*sum(per.values())}'); seen = set()
    for f in F: z = torch.load(f, weights_only=True, mmap=True); seen |= set(z['plate']); need(all(bool(torch.isfinite(z[k]).all()) for k in ('gain', 'facts', 'globals', 'image', 'base')), f'labels: invalid numbers in {f.name}')
    need(seen == training, f'labels: {len(seen)} plates instead of all {len(training)} adaptive training plates'); say(f'labels: {len(F)} files, all {len(seen)} plates, all numbers fine')


def check_training(training):
    z = read(R/'adaptive_selector.json'); s = [h['checking_score'] for h in z['history'] if 'checking_score' in h]+list(z['strengths_tried'].values()); need(all(map(fine, s+[h['loss'] for h in z['history'] if h['epoch']])), 'train: invalid numbers'); need(max(s) >= LEAST, f'train: score {max(s):.3f} is below {LEAST}'); need(set(z['training_plates']) == training, 'train used other plates'); say(f"train: {z['history'][-1]['epoch']} epochs; strength of the correction {z['strength']:g}, tried {z['strengths_tried']}")


def check_compare():
    z = read(R/'adaptive_checking.json'); need(z['plates'] == CHECKING, f"compare: {z['plates']} plates instead of {CHECKING}")
    for mode, r in z['senders'].items():
        b = r['benchmarks']; need(len(b['groups']['all plates']['methods']) == 4 and 'verdict' in b, f'compare, {mode}: a method is missing'); need(all(fine(v['average_score']) for g in b['groups'].values() for v in g['methods'].values()), f'compare, {mode}: invalid numbers')
    n = len(list((R/'adaptive_checking_graphs').rglob('*.png'))); need(n >= 1 and (R/'adaptive_checking_graphs/all_numbers.csv').exists(), 'compare: the graphs are missing'); b = z['senders']['all']['benchmarks']; d = b['groups']['all plates']['adaptive_AI_minus_fixed_list']; say(f"compare: adaptive AI minus fixed list {d['difference']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f}), {b['verdict']}; {n} graphs. The {CHECKING} plates also helped to choose the adaptive AI: not the final verdict")


def main():
    HERE.mkdir(parents=True, exist_ok=True); say(f"PLAN START, commit {subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=CODE, capture_output=True, text=True).stdout.strip()}; {ledger():.2f} of {ALL:g} GPU hours used"); need(not (WORK/'final_test.json').exists(), 'the final test was done already')
    from .core import load_settings
    need(load_settings(**SETS)['adaptive']['folder'] == 'adaptive', 'this plan is finished: it made the first round, with normal conditions. The second round: adaptive_again.py')
    training = add_plates(wait_for_plates())
    if not (R/'real_plates_test.json').exists(): run('real_plates', large('real-plates', '--plates', REAL/'plates', '--parts', REAL/'glue_parts', '--draws', DRAWS, *HEALTHY), .2)
    z = read(R/'real_plates_test.json'); need(z['draws'] == DRAWS and len({q['plate'] for q in z['table']}) == REAL_PLATES+1 and all(fine(q['false_holes_per_100_scans']) for q in z['table']), 'real plates: wrong or invalid result'); say(f"real plates: rule for P03: {z['P03']}")
    if not (WORK/'adaptive/tables.json').exists(): run('prepare', adaptive('prepare'), .3, True)
    check_tables(training)
    if not (R/'adaptive_speed.json').exists(): run('speed', adaptive('speed', '--limit', FILES), .1, True)
    speed = read(R/'adaptive_speed.json'); f = R/'adaptive_passes.json'
    if not f.exists(): k, table = choose_passes(speed); f.write_text(json.dumps(dict(passes=k, hours_by_passes=table, limit=LIMIT)))
    most = read(f)['passes']; per = speed['labels']['files_per_pass']; rest = lambda k: sum(seconds(speed, k)[q] for q in ('train', 'compare'))/3600; have = lambda: len(list((WORK/'adaptive/labels').glob('*.pt'))); trained = (WORK/'adaptive/selector.pt').exists(); say(f'labels: {most} passes over all {len(training)} plates'); passes = PASSES[0]; one = sum(per[b]*v['seconds']/v['files'] for b, v in speed['labels']['each'].items())/sum(per.values())          # seconds per file
    for k in [q for q in PASSES if q <= most]:                          # upwards, and only as long as the real speed still leaves enough time for train and compare
        todo = k*sum(per.values())-have(); step = max(0, todo)*one/3600+.01
        if todo > 0:
            if trained: break
            if k > PASSES[0]: made = have()-sum(v['files'] for v in speed['labels']['each'].values()); step = todo*used(('labels',))/max(made, 1)
            if used()+step+rest(k) > LIMIT: need(k > PASSES[0], f'{k} passes do not fit in {LIMIT:g} GPU hours any more'); say(f'labels go slower than timed: stays with {passes} passes'); break
            run('labels', adaptive('labels', **{'adaptive.passes': k}), step, True)
        passes = k
    check_labels(training, passes, per); f.write_text(json.dumps(dict(read(f), passes_made=passes)))
    if not trained: need(used()+rest(passes) <= LIMIT, f'train and compare do not fit in the {LIMIT:g} GPU hours any more'); run('train', adaptive('train'), seconds(speed, passes)['train']/3600, True)
    check_training(training)
    if not (R/'adaptive_checking.json').exists(): run('compare', adaptive('compare'), seconds(speed, passes)['compare']/3600, True)
    check_compare(); say(f'{used():.2f} of {LIMIT:g} GPU hours used for the adaptive AI, {ledger():.2f} of {ALL:g} in total')
    if BACKUP: need(subprocess.run(BACKUP, stdout=(HERE/'backup.log').open('w'), stderr=subprocess.STDOUT).returncode == 0, 'the backup failed; see backup.log'); say('backup refreshed')
    say('ALL DONE')


if __name__ == '__main__':
    if len(sys.argv) > 1: tiny(sys.argv[1])
    try: main()
    except End as e: say(f'STOPPED: {e}'); sys.exit(1)
    except BaseException as e: say(f'STOPPED by {type(e).__name__}: {e}'); raise
