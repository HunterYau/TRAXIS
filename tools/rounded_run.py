"""Runs the rounded-corner work and guards the computer meanwhile. Works without Claude. Plan: docs/dsm-rounded-corner-protocol.md.

  tools/rounded_run.sh first       repeat of sharp orders, mode signs, one plate from sharp tables, one timed order per mesh, time estimate
  tools/rounded_run.sh all         tables, checks, plates, glue parts, comparison. The same command continues after a stop
  touch outputs/rounded/STOP       ends after a few seconds; finished orders stay

Limits: at most 12 threads (workers x library threads), only on the 16 slow cores 8-23, nice 19, no graphics card; 12 GB of RAM stay free (fewer workers), below 8 GB the running step is ended,
its memory given back, and it waits; swap must not grow. Only processes started here are ever paused or ended. The AI training is only looked at.
"""
import collections
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]; WORK = ROOT/'outputs/rounded'; H = Path('/mnt/nvme/hunter'); PY = H/'venv-tables/bin/python'; PLATE_PY = H/'TRAXIS-extra/dataset510/venv/bin/python'
THREADS, CORES, LEAVE = 12, range(8, 24), 6; KEEP, LOW = 12., 8.; SLOWER = 1.10; EVERY, SECOND, WINDOW = 1800, 600, 90; HOURS = 12.; TIMED = 8
SIZES = (('20', '0.75'), ('30', '1.5'), ('40', '2')); GB = 1.6; MAIN_GB = 4.; REPEAT = [(D, d, n) for D, d in SIZES for n in (2, 9)]
AI = 'reconstruction_ai.large.retrain'
lock = threading.RLock(); child = None; paused = False; state = {}


def now(): return time.strftime('%Y-%m-%d %H:%M:%S')


def say(s): print(f'{now()} {s}', flush=True)


def save(): t = WORK/'state.tmp'; t.write_text(json.dumps(state, indent=1)); os.replace(t, WORK/'state.json')


def free(): return psutil.virtual_memory().available/2**30


def swapped(): return int(next(l.split()[1] for l in open('/proc/vmstat') if l.startswith('pswpout')))*4096/2**20


# ------------------------------------------------------------------------------------------------ the AI training, only looked at
def ai():
    """Processes of the long AI training."""
    out = []
    for p in psutil.process_iter(['pid', 'cmdline']):
        c = ' '.join(p.info['cmdline'] or ())
        if AI in c and 'python' in (p.info['cmdline'] or [''])[0]: out.append(p)
    return out


def calls(p):
    """(bytes, number) of the reads of this process so far."""
    d = open(f'/proc/{p}/io').read().split(); return int(d[1]), int(d[5])


def gpu():
    try: return float(subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception: return float('nan')


def speed(seconds=WINDOW):
    """Seconds per step and graphics card load (%). The training checks its own limits every 10 steps; that is always the same 3 short reads (about 1.65 kB together), seen from outside in /proc.
    Seconds per step = median time between two checks / 10. None if fewer than 8 were seen (it is testing or changing step)."""
    at, g = [], []; q = {p.pid: calls(p.pid) for p in ai()}; end = time.time()+seconds; look = 0.
    while time.time() < end:
        time.sleep(.01); t = time.time()
        for p in list(q):
            try: n = calls(p)
            except OSError: q.pop(p); continue
            if n != q[p]:
                if n[1]-q[p][1] == 3 and 1200 < n[0]-q[p][0] < 2200: at.append(t)
                q[p] = n
        if t > look: g.append(gpu()); look = t+5
    d = [y-x for x, y in zip(at, at[1:])]; return dict(s_per_step=round(statistics.median(d)/10, 4) if len(d) >= 8 else None, checks_seen=len(d), spread=round(statistics.pstdev(d)/10, 4) if d else None, gpu=round(statistics.fmean(g), 1))


def reported():
    """Seconds per step from the training's own reports (updated only at its checks)."""
    out = {}
    for f in (H/'TRAXIS-ai/varied/results').glob('train_*.json'):
        try: d = json.loads(f.read_text()); out[f.stem] = [d['status'], d['steps_done'], round(d['seconds']/d['steps_done'], 4)]
        except Exception: pass
    return out


def pause(on):
    """Stops / continues the own running step (never anything else)."""
    global paused
    with lock:
        paused = on
        if child and child.poll() is None:
            try: os.killpg(child.pid, signal.SIGSTOP if on else signal.SIGCONT)
            except ProcessLookupError: pass


def compare_speed(first=False):
    """The AI's speed with the own work running and with it paused."""
    w = None if first else speed(); pause(True)
    try: time.sleep(5); a = speed()
    finally: pause(False)
    if first: r = dict(time=now(), kind='alone, before', alone=a, reported=reported())
    else:
        key = 's_per_step' if a['s_per_step'] and w['s_per_step'] else 'gpu'; s = w[key]/a[key] if key == 's_per_step' else a[key]/w[key] if w[key] > 0 else float('nan'); r = dict(time=now(), kind='with and without own work', own=w, alone=a, measured_by=key, time_per_step_ratio=s, threads=state['threads'], reported=reported())
    with open(WORK/'ai_speed.jsonl', 'a') as f: f.write(json.dumps(r)+'\n')
    say('AI speed: '+json.dumps(r)); return r


def monitor():
    due = 0.; known = None; tries = 0
    while True:
        try:
            time.sleep(10); p = ai(); busy = bool(p) and bool(child) and child.poll() is None
            if not p: known = None; continue
            k = min(q.pid for q in p)
            if known is None and gpu() > 20: compare_speed(first=True); known = k; due = time.time()+SECOND; continue
            if known is None or time.time() < due or not busy: continue
            r = compare_speed(); s = r['time_per_step_ratio']
            if not (.5 < s < 3) and tries < 3: tries += 1; due = time.time()+180; say('AI speed not clear (it was checking or changing step); again in 3 minutes'); continue
            tries = 0; due = time.time()+EVERY
            if s > SLOWER and state['threads'] > 1: state['threads'] = max(1, state['threads']//2); save(); say(f'the AI is {100*(s-1):.0f} % slower with my work: only {state["threads"]} threads from now on'); end('fewer threads'); due = time.time()+SECOND
        except psutil.Error: pass
        except Exception as e: say(f'watch: {type(e).__name__}: {e}'); time.sleep(60)


# ------------------------------------------------------------------------------------------------ own steps
def end(why):
    """Ends the own running step; it is done again later."""
    with lock:
        if child and child.poll() is None:
            say(f'ending my running step: {why}')
            for s in (signal.SIGCONT, signal.SIGKILL):
                try: os.killpg(child.pid, s)
                except ProcessLookupError: pass


def others():
    """Threads' worth of processor in use by all other programs (3 s)."""
    return psutil.cpu_percent(3)/100*psutil.cpu_count()


def layout(gb):
    """Workers and threads per worker for now."""
    cap = max(1, min(state['threads'], int(psutil.cpu_count()-LEAVE-others()))); w = int((free()-KEEP-MAIN_GB)//gb); w = min(cap, w)
    if w < 1: return 0, 0
    w = w//2*2 if w > 1 else 1; return w, max(1, cap//w)


def wait_for(gb):
    said = 0.
    while True:
        if (WORK/'STOP').exists(): say('STOP file: ended by hand'); sys.exit(4)
        w, t = layout(gb)
        if w: return w, t
        if time.time()-said > 600: said = time.time(); say(f'waiting: {free():.1f} GB of RAM free, {KEEP:g} GB must stay free')
        time.sleep(20)


def need(D):
    """GB per worker: from the last order of this mesh, before the first one a careful guess."""
    return state.get('gb', {}).get(D, GB)


def run(make, gb=1.5, py=PY, size=None):
    """One step in its own process group, repeated if it had to be ended. make(workers, threads) -> arguments, or a list of (python, arguments) that run side by side with one thread each. Returns the exit code."""
    global child
    fails = 0
    while True:
        w, t = wait_for(gb); a = make(w, t); many = isinstance(a, list); C = [[str(x) for x in (q, '-u', '-W', 'ignore', '-m', *b)] for q, b in (a if many else [(py, a)])]; a = [' '.join(c[5:]) for c in C] if many else C[0][5:]; e = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MKL_DYNAMIC='FALSE', TMPDIR=str(H/'tmp'), PYTHONDONTWRITEBYTECODE='1', MALLOC_MMAP_THRESHOLD_='1000000', MALLOC_TRIM_THRESHOLD_='1000000', TRAXIS_DATA=str(H/'dataset-1700'), PYPARDISO_MKL_RT=str(H/'venv-tables/lib/libmkl_rt.so.3'))
        ended = None; low = collections.deque(maxlen=3); s0 = swapped(); lowest = free(); f0 = lowest; t0 = time.time()
        with lock: child = subprocess.Popen(['bash', '-c', ' & '.join(map(shlex.join, C))+' & r=0; for j in $(jobs -p); do wait $j || r=1; done; exit $r'] if many else C[0], cwd=ROOT, env=e, start_new_session=True, stdin=subprocess.DEVNULL)
        if paused: pause(True)
        while child.poll() is None:
            time.sleep(1); f = free(); lowest = min(lowest, f); low.append(f)
            if (WORK/'STOP').exists(): end('STOP file'); child.wait(); say('ended by hand'); sys.exit(4)
            if f < LOW: ended = f'{f:.1f} GB of RAM free, below {LOW:g}'
            elif len(low) == 3 and max(low) < KEEP: ended = f'{f:.1f} GB of RAM free, below {KEEP:g}'
            elif swapped()-s0 > 200: ended = f'{swapped()-s0:.0f} MB went to swap'
            if ended: end(ended); child.wait(); break
        c = child.returncode; state['largest_use_gb'] = max(state.get('largest_use_gb', 0), round(f0-lowest, 2)); state['lowest_free_gb'] = min(state.get('lowest_free_gb', 99), round(lowest, 2)); save()
        if ended:                                                  # less memory per try: plan more per worker
            gb *= 1.25; time.sleep(60)
            while free() < KEEP+2: time.sleep(20)
            continue
        if c == -signal.SIGKILL: time.sleep(5); continue          # ended by the watch for fewer threads
        if c == 0 and size: state.setdefault('gb', {})[size] = round(min(3., max(.4, 1.15*(f0-lowest-MAIN_GB)/w)), 2); save()
        if c in (0, 3): say(f'done ({time.time()-t0:.0f} s, lowest free RAM {lowest:.1f} GB, used about {f0-lowest:.1f} GB): {" ".join(a)}'); return c
        fails += 1; say(f'exit code {c}: {" ".join(a)}')
        if fails == 2 or many or a[1] != 'order': say('STOPPED: a step failed'); sys.exit(1)
        time.sleep(30)


R = 'examples.dsm_rounded'; P = 'examples.dsm_rounded_plates'


def times():
    """Hours of the rest from the timed orders, at the present number of threads; order counts of the sharp tables."""
    out = {}
    for D, d in SIZES:
        s = next((json.loads(p.read_text()) for p in (WORK/'orders').glob(f'D{D}_d{d}_rho*/state.json')), None)
        if not s or not s['orders']: continue
        o = s['orders']; m = statistics.fmean(v['wall_s'] for v in o.values()); n = {'20': 21, '30': 28, '40': 35}[D]; left = 0 if 'N' in s else max(0, n-len(o)); out[D] = dict(seconds_per_order=round(m), orders=n, left=left, hours_left=round(left*(m+8)/3600, 2), hours_all=round(n*(m+8)/3600, 2))
    out['checks, plates, glue parts, comparison'] = dict(hours_left=.25, hours_all=.25); return out


def once(name, make, **k):
    if name in state['done']: return
    say(f'start: {name}'); run(make, **k); state['done'][name] = now(); save(); say(f'passed: {name}')


def first():
    for D, d, n in REPEAT: once(f'sharp {D} x {d} order {n} again', lambda w, t, D=D, d=d, n=n: (R, 'repeat', D, d, n, w), gb=.8)
    once('mode signs of the three meshes', lambda w, t: (R, 'modes'), gb=1.); once('P05 again from the sharp tables', lambda w, t: (P, 'same'), gb=1., py=PLATE_PY)
    for D, d in SIZES: once(f'timed order {D} x {d}', lambda w, t, D=D, d=d: (R, 'order', D, d, w, t, TIMED), gb=need(D), size=D)
    T = times(); state['estimate'] = T; h = sum(v['hours_left'] for v in T.values()); state['estimate_hours'] = h; save(); say('estimate: '+json.dumps(T)); say(f'about {h:.1f} hours in all: {"under" if h < HOURS else "NOT under"} {HOURS:g}')


def everything():
    first()
    if state['estimate_hours'] >= HOURS and not (WORK/'GO').exists(): say('over 12 hours: Hunter must decide (go on: touch outputs/rounded/GO and start again)'); sys.exit(5)
    for D, d in SIZES:
        if f'table {D} x {d}' in state['done']: continue
        while run(lambda w, t: (R, 'order', D, d, w, t), gb=need(D), size=D) != 3: say('left: '+json.dumps({k: v['hours_left'] for k, v in times().items()}))
        once(f'table {D} x {d}', lambda w, t: (R, 'finish', D, d))
    for n in ('make', 'compare'): once(n, lambda w, t, n=n: (P, n), gb=1., py=PLATE_PY)
    say('ALL DONE')


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': sys.exit('start it with tools/rounded_run.sh')
    WORK.mkdir(parents=True, exist_ok=True); (WORK/'STOP').unlink(missing_ok=True); os.sched_setaffinity(0, CORES); state.update(json.loads((WORK/'state.json').read_text()) if (WORK/'state.json').exists() else dict(threads=THREADS, done={}))
    say(f'START {sys.argv[1]}: at most {state["threads"]} threads on cores 8-23, nice {os.nice(0)}, {free():.1f} GB of RAM free, AI training {"runs" if ai() else "does not run"}'); threading.Thread(target=monitor, daemon=True).start()
    try: dict(first=first, all=everything)[sys.argv[1]]()
    except KeyboardInterrupt: end('Ctrl+C')
    finally: end('the run is over')
