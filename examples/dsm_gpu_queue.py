"""Sequential GPU job runner for the DSM runs (local only). Jobs: one per line in outputs/dsm/gpu_queue/jobs.txt, e.g.
  examples.dsm_stage3 guarded two P1
  examples.dsm_stage5 guarded abs healthy T --map
The file is re-read before every job, so jobs can be appended while it runs. Each job is started only when the GPU is idle
(< 1500 MiB used by others) and RAM / swap / disk allow it (the job's own guard re-checks). Finished jobs are recorded in
done.json (exit code, times); a job whose guard refuses is retried after 5 min, up to 6 times. A file STOP stops the runner
after the current job.
  python -m examples.dsm_gpu_queue
"""
import json
import subprocess
import sys
import time
from pathlib import Path

Q = Path('outputs/dsm/gpu_queue'); JOBS = Q/'jobs.txt'; DONE = Q/'done.json'; STOP = Q/'STOP'; LOG = Q/'runner.log'


def log(msg):
    Q.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S  ')+msg+'\n')


def gpu_used():
    g = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return float(g.split()[0])


def main():
    done = json.loads(DONE.read_text()) if DONE.exists() else []; tries = {}
    log(f'runner start (pid {__import__("os").getpid()})')
    while not STOP.exists():
        jobs = [j.strip() for j in JOBS.read_text().splitlines() if j.strip() and not j.startswith('#')] if JOBS.exists() else []
        finished = {d['job'] for d in done if d['rc'] == 0 or d.get('final')}
        todo = [j for j in jobs if j not in finished]
        if not todo: log('queue empty: runner exits'); return 0
        job = todo[0]
        while gpu_used() > 1500 and not STOP.exists(): time.sleep(30)
        t0 = time.time(); log(f'START {job}')
        out = Q/('log_'+job.replace(' ', '_').replace('.', '_').replace('--', '')+'.txt')
        with out.open('w') as fh: rc = subprocess.run([sys.executable, '-m', *job.split()], stdout=fh, stderr=subprocess.STDOUT).returncode
        refused = 'REFUSED' in out.read_text(errors='replace')
        tries[job] = tries.get(job, 0)+1; final = rc == 0 or not refused or tries[job] >= 6
        done.append(dict(job=job, rc=rc, refused=refused, start=t0, wall_s=time.time()-t0, final=final)); DONE.write_text(json.dumps(done, indent=1))
        log(f'END {job}: rc {rc}{" (guard refused)" if refused else ""}, {(time.time()-t0)/60:.1f} min')
        if refused and not final: time.sleep(300)
        if rc != 0 and not refused: log(f'job failed (rc {rc}); continuing with the next job')
    log('STOP file: runner exits'); return 0


if __name__ == '__main__':
    sys.exit(main())
