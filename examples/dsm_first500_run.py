"""The 510 plates of F500_plan.json: one command that starts the run and, given again, continues it.

  python plates510.py run       start or continue; refuses until setup, check and test have passed on this computer
  python plates510.py status    progress and refused plates; changes nothing
  python plates510.py verify    every checksum of plates, walls and fits; changes nothing
  python plates510.py stop      the run ends after its running jobs

Data folder (dsm_data): plates/ (accepted, format 2), refused/ (signals, labels, failed check), walls/ and fits/ (with version and checksum), shared/ (healthy response), run/ (log, records, inputs).
Order: a plate is made as soon as its walls and fits exist. At least 3 GB of RAM stay free: jobs start only with 0.5 GB to spare, and the newest own job is ended (and redone later) when less than 3.3 GB are free.
Stops, after the running jobs have finished: more than 10 % of the plan refused (5 % until the amendment docs/dataset510-amendment-1.md), a plate that does not converge or has bad values, any failed check or job. Stop by hand: Ctrl+C, or the stop command (file run/STOP; the next start removes it).
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_dataset_run as dr, dsm_first500 as f5, dsm_ram as ram, dsm_response as rs, dsm_store as st

LIMIT = .10; WORKERS = 8; START, STOP = ram.RESERVE_GB+.5, ram.RESERVE_GB+.3; DISK_GB = 10.
OWN = ('dsm_data', 'dsm_first500', 'dsm_first500_kit', 'dsm_first500_run', 'dsm_dataset_run', 'dsm_dataset_json', 'dsm_ram')                   # plan and bookkeeping: do not touch the numbers

_WHY = 'not possible with this method: the straight path between its recesses (97.5, 85.0) and (347.5, 82.5), reflected once at the plate edge y = 0, makes 33.8 degrees with that edge; the wall calculation needs at least 34.4 (3*DELTA in traxis/dsm_walls_fast.py: "straight path too oblique for the fixed contour")'
NOT_POSSIBLE = {'F395': _WHY, 'F396': _WHY}                   # planned plates that are not made (user, 2026-12-25); all other walls of the plan pass this rule


class Halt(RuntimeError): pass


def caps(n):
    """Jobs of one kind at the same time, for n workers. 8 workers: 8 walls, 3 fits, 4 plates."""
    p = max(1, n//2); return dict(wall=n, fit=max(1, (3*n+4)//8), plate1=p, plate2=p)


def awake(on):
    """Windows: no automatic sleep while the run is going (closing the lid or shutting down still ends it)."""
    if sys.platform == 'win32': import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def code():
    """Checksum of every module of this repository that takes part in walls, fits and plates."""
    from examples import dsm_assemble, dsm_fits_quick, dsm_holdout4_cmp, dsm_rw_assemble; import examples.dataset_step2_axisym                # imported late by the generator
    f = {k: Path(m.__file__) for k, m in list(sys.modules.items()) if k.startswith(('examples.', 'traxis.')) and getattr(m, '__file__', None) and k.split('.')[-1] not in OWN}; return {k: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for k, p in sorted(f.items())}


def job(kind, a, q):
    t = time.process_time(); w = time.time()
    try:
        root = Path(a['root'])
        if kind == 'wall': mat = dp.pf.Material(); L = dp.wall_limits(mat); dp.build_wall(mat, L, dp.wall_path(root/'walls', *a['wall'], L), *a['wall'], sealed=True); r = {}
        elif kind == 'fit': dp.Bench(root/'walls', root/'fits', sealed=True).fits(a['fit'], dp.pl.Clock()); r = {}
        else:
            p = a['plate']; r = dp.make(dp.Bench(root/'walls', root/'fits', sealed=True, shared=root/'shared'), p['plate'], p['defects'], Path(a['out'])/'plates', refused=Path(a['out'])/'refused', extra={k: p[k] for k in ('split', 'kind', 'group') if k in p}); r.pop('signals', None)
        q.put(dict(ok=True, cpu_s=time.process_time()-t, wall_s=time.time()-w, peak_gb=ram.peak_gb(), result=r))
    except BaseException as e: q.put(dict(ok=False, error=f'{type(e).__name__}: {e}'))


class Run:
    PLAN = 'F500_plan.json'; DISK = DISK_GB

    def __init__(self, root=None, out=None, plates=None, limit=LIMIT, workers=WORKERS):
        """root: walls, fits, shared; out: plates, refused, run (other folder only for tests)."""
        root = root or dd.DATA; self.root, self.out = Path(root), Path(out or root); self.full = plates is None; self.workers = workers; self.cap = caps(workers); self.took = {}; self.dir = self.out/'run'; self.plan_file = dj.RES/self.PLAN; P = json.loads(self.plan_file.read_text(encoding='utf-8'))['plates']
        self.plates = [P[i] for i in np.random.default_rng(f5.SEED).permutation(len(P))] if plates is None else [p for n in plates for p in P if p['plate'] == n]; self.most = int(limit*len(self.plates)+1e-9); self.skip = {p['plate']: NOT_POSSIBLE[p['plate']] for p in self.plates if p['plate'] in NOT_POSSIBLE}; self.rec = self.dir/'records.jsonl'; self.last = 0.

    def log(self, s):
        s = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {s}'; print(s, flush=True)
        with open(self.dir/'run.log', 'a', encoding='utf-8') as f: f.write(s+'\n')

    def records(self):
        """{plate: record}. A line cut off by a crash is ignored: its plate is made again."""
        out = {}
        for l in self.rec.read_text(encoding='utf-8').splitlines() if self.rec.exists() else []:
            try: r = json.loads(l); out[r['plate']] = r
            except (json.JSONDecodeError, KeyError): pass
        return out

    def file(self, r): return self.out/('plates' if r['accepted'] else 'refused')/f'{r["plate"]}.npz'

    # ------------------------------------------------------------------------------------------------ start
    def lock(self):
        p = self.dir/'running.json'
        if p.exists():
            o = json.loads(p.read_text())
            if psutil.pid_exists(o['pid']) and abs(psutil.Process(o['pid']).create_time()-o['created']) < 2: raise Halt(f'the run is already going (process {o["pid"]})')
        st.dump(p, dict(pid=os.getpid(), created=psutil.Process().create_time())); return p

    def sizes(self): return dp.SIZES

    def failed(self, kind, name, error, J):
        """True if the run may go on after this failed job (extra plates only); a text: a reason to stop."""
        return False

    def fixed(self):
        """Plan, code and inputs must be those of the first start; otherwise one dataset would mix two versions."""
        now = dict(plan=hashlib.sha256(json.dumps(json.loads(self.plan_file.read_text(encoding='utf-8'))['plates'], sort_keys=True).encode()).hexdigest(), format=rs.FORMAT, healthy=st.check(self.root/'shared'/rs.HEALTHY)['sha256'], code=code(),
                   tables={f'D{D}_d{d:g}': (dp.table(D, d), st.sha(dp.table_path(D, d)))[1] for D, d in self.sizes()}, material={p.name: st.sha(p) for p in sorted(dp.pf.CACHE.glob('all_*.npy'))+[dp.pf.CACHE.parent/'CW.npy']}, records={s: st.sha(dp.ft.BIG/f'thin_{s}/records.npz') for s in ('P1', 'P2')})
        for k, v in json.loads((dj.RES/'healthy_maps.json').read_text(encoding='utf-8'))['files'].items():                  # 24 GB: size only, the checksum is on record
            if (dp.ft.BIG/k).stat().st_size != v['bytes']: raise Halt(f'healthy map {k}: other size than on record')
        p = self.dir/'inputs.json'
        if not p.exists(): st.dump(p, dict(now, commit=st.commit())); return
        old = json.loads(p.read_text()); bad = [k if not isinstance(v, dict) else f'{k}: '+', '.join(q for q in v if old[k].get(q) != v[q]) for k, v in now.items() if old[k] != v]
        if bad: raise Halt('changed since the first start of this run: '+'; '.join(bad))

    def done(self):
        """Finished plates, checked against their checksum. A plate without a finished record is made again."""
        R = self.records()
        for r in R.values():
            if r.get('file') and (not self.file(r).exists() or st.sha(self.file(r)) != r['file']['sha256']): raise Halt(f'{r["plate"]}: file missing or checksum differs from the record')
        return R

    def tidy(self):
        """Unfinished files of ended own jobs: X.<process id>.npz / .npy / .tmp and .tmp.npz in the folders of this run."""
        for d in (self.root/'walls', self.root/'fits', self.out/'plates', self.out/'refused'):
            for p in d.glob('*'):
                s = p.name.split('.'); s = s[-2] if len(s) >= 3 else ''
                if (s.isdigit() and int(s) > 99 and not psutil.pid_exists(int(s))) or p.name.endswith('.tmp.npz'): p.unlink()

    # ------------------------------------------------------------------------------------------------ run
    def stop_reason(self, R):
        n = [r for r in R.values() if not r['accepted']]
        if len(n) > self.most: return f'{len(n)} of {len(self.plates)} planned plates are refused (more than {self.most})'
        if (self.dir/'STOP').exists(): return 'run/STOP exists'
        if shutil.disk_usage(self.out).free/dr.GB < self.DISK: return f'less than {self.DISK:g} GB free on the disk'

    def finish(self, p, r):
        """Record of one plate, written and flushed before the next step. Returns a reason to stop, or None."""
        x = r['result']; bad = x['problems']; f = x.get('file') or {}; line = dict(plate=p['plate'], accepted=x['accepted'], problems=bad, split=p['split'], kind=p['kind'], defects=x['defects'], checks=x.get('checks'), rebuilt=x.get('rebuilt'), bounces=x.get('bounces'), walls=x.get('walls'), file=f or None, cpu_s=r['cpu_s'], wall_s=r['wall_s'], peak_gb=r['peak_gb'], time=time.strftime('%Y-%m-%d %H:%M:%S'))
        if not x['accepted']: (self.out/'refused').mkdir(parents=True, exist_ok=True); st.dump(self.out/f'refused/{p["plate"]}.json', {**line, 'failed_check': bad})
        with open(self.rec, 'a', encoding='utf-8') as h: h.write(json.dumps(line, default=float)+'\n'); h.flush(); os.fsync(h.fileno())
        if not x['accepted'] and not all(b.startswith('causality') for b in bad): return f'{p["plate"]}: {"; ".join(bad)}'

    def jobs(self, R):
        """Walls, fits and plates still to do, a plate right after what it needs. {name: (kind, args, needs)}"""
        J = {}; L = dp.wall_limits(dp.pf.Material()); root = str(self.root)
        for p in self.plates:
            if p['plate'] in R or p['plate'] in self.skip: continue
            dp.check_plate(p['defects']); need = []; pts = [dr.pt(q) for q in p['defects']]
            for a in pts:
                n = f'fit {a}'; need.append(n)
                if n not in J and not st.ready(self.root/f'fits/x{a[0]:g}_y{a[1]:g}.npy'): J[n] = ('fit', dict(root=root, fit=a), [])
                for b in pts:
                    w = dp.wall_class(a, b)[1:]; n = f'wall {w[0]} -> {w[1]}'; need.append(n)
                    if n not in J and not st.ready(dp.wall_path(self.root/'walls', *w, L)): J[n] = ('wall', dict(root=root, wall=w), [])
            J[p['plate']] = (f'plate{len(pts)}', dict(root=root, out=str(self.out), plate=p), need)
        return {k: (kind, a, [n for n in need if n in J]) for k, (kind, a, need) in J.items()}

    def go(self):
        if self.full:
            from examples import dsm_first500_kit as kit
            if (m := kit.missing()): raise Halt('the run does not start: '+'; '.join(m))
        for d in ('run', 'plates', 'refused'): (self.out/d).mkdir(parents=True, exist_ok=True)
        lock = self.lock(); (self.dir/'STOP').unlink(missing_ok=True); awake(True)
        try: return self.work()
        finally: awake(False); lock.unlink(missing_ok=True)

    def work(self):
        self.fixed(); self.tidy(); R = self.done(); J = self.jobs(R)
        if self.skip: st.dump(self.dir/'not_possible.json', self.skip); self.log(f'not possible with this method, not made: {", ".join(self.skip)} (reason in run/not_possible.json)')
        n = [sum(v[0] == k or v[0].startswith(k) for v in J.values()) for k in ('wall', 'fit', 'plate')]; self.log(f'{"continue" if R else "start"}: {len(R)} of {len(self.plates)} plates finished; to do: {n[0]} walls, {n[1]} fits, {n[2]} plates; up to {self.workers} workers')
        ctx = mp.get_context('spawn'); run = []; low = ram.free_gb(); ended = 0; count = 0; total = len(J); why = self.stop_reason(R); t0 = time.time(); byname = {p['plate']: p for p in self.plates}; waited = 0.
        try:
            while J or run:
                for j in list(run):
                    pr, q, name, kind, spec = j
                    if q.empty() and pr.is_alive(): continue
                    try: r = q.get(timeout=5)
                    except Exception: r = dict(ok=False, error=f'process ended with code {pr.exitcode}')
                    pr.join(30); run.remove(j); count += 1
                    if not r['ok'] and (g := self.failed(kind, name, r['error'], J)): why = why or (g if isinstance(g, str) else None); continue
                    if not r['ok']: why = why or f'{name}: {r["error"]}'; self.log(f'FAILED {name}: {r["error"]}'); continue
                    for v in J.values():
                        if name in v[2]: v[2].remove(name)
                    note = ''; self.took[name] = (kind, r['wall_s'])
                    if kind.startswith('plate'):
                        w = self.finish(byname[name], r); R[name] = r['result']; k = sum(not x['accepted'] for x in R.values()); note = f' {"accepted" if r["result"]["accepted"] else "REFUSED "+"; ".join(r["result"]["problems"])}; {len(R)} of {len(self.plates)} plates, {k} refused'; why = why or w or self.stop_reason(R)
                    self.log(f'{name}: {r["cpu_s"]:.0f} CPU-s, {r["peak_gb"]:.2f} GB{note}')
                why = why or ('run/STOP exists' if (self.dir/'STOP').exists() else None)
                free = ram.free_gb(); low = min(low, free)
                if free < STOP and run: pr, q, name, kind, spec = run.pop(); pr.kill(); pr.join(); J = {name: spec, **J}; ended += 1; self.log(f'{free:.2f} GB free: ended {name}, redone later'); time.sleep(3); continue
                if why and not run: break
                if not why and J and len(run) < self.workers:
                    busy = [x[3] for x in run]; name = next((k for k, v in J.items() if not v[2] and busy.count(v[0]) < self.cap[v[0]] and (not v[0].startswith('plate') or sum(b.startswith('plate') for b in busy) < self.cap['plate1'])), None)
                    if name is not None:
                        grow = 0.
                        for x in run:
                            try: grow += max(0., dr.NEED[x[3]]-psutil.Process(x[0].pid).memory_info().rss/dr.GB)
                            except psutil.Error: pass
                        if free-grow-dr.NEED[J[name][0]] >= START: spec = J.pop(name); q = ctx.Queue(); pr = ctx.Process(target=job, args=(spec[0], spec[1], q)); pr.start(); run.append((pr, q, name, spec[0], spec)); waited = 0.; time.sleep(.3); continue
                        if not run:
                            if waited == 0. or time.time()-waited > 600: waited = time.time(); self.log(f'waiting for memory: {name} needs {dr.NEED[J[name][0]]:.2f} GB, {free:.2f} GB free, {START:g} GB stay free')
                time.sleep(.5)
        except KeyboardInterrupt: why = 'stopped by hand'
        finally:
            for x in run: x[0].kill(); x[0].join()
        ok = sum(x['accepted'] for x in R.values()); s = dict(finished=len(R)+len(self.skip) == len(self.plates) and not why, stopped=why, plates=len(R), of=len(self.plates), accepted=ok, refused=len(R)-ok, not_possible=sorted(self.skip), hours=(time.time()-t0)/3600, lowest_free_gb=low, ended_for_memory=ended, time=time.strftime('%Y-%m-%d %H:%M:%S')); st.dump(self.dir/'last.json', s)
        self.log(('FINISHED' if s['finished'] else f'STOPPED: {why}')+f'. {ok} accepted, {len(R)-ok} refused, {len(self.skip)} not possible, {len(self.plates)-len(R)-len(self.skip)} not made; lowest free RAM {low:.2f} GB'+('' if s['finished'] else '. The same command continues.')); return s

    # ------------------------------------------------------------------------------------------------ looking only
    def status(self):
        R = self.records(); k = sum(not r['accepted'] for r in R.values()); print(f'{len(R)} of {len(self.plates)} plates, {len(R)-k} accepted, {k} refused (stops above {self.most}), {len(self.skip)} not possible; walls {len(list((self.root/"walls").glob("*.npz.json")))}, fits {len(list((self.root/"fits").glob("*.npy.json")))}; free RAM {ram.free_gb():.1f} GB')
        for n, w in self.skip.items(): print(' not possible', n, w)
        for r in R.values():
            if not r['accepted']: print(' refused', r['plate'], r['defects'], r['problems'])
        if (self.dir/'run.log').exists(): print(*(self.dir/'run.log').read_text(encoding='utf-8').splitlines()[-3:], sep='\n')

    def verify(self):
        n = 0
        for d in ('walls', 'fits', 'shared'):
            for p in (self.root/d).glob('*.json'): st.check(str(p)[:-5]); n += 1
        print(f'{n} walls, fits and shared files: checksums right'); R = self.done(); print(f'{len(R)} plates: checksums right')


if __name__ == '__main__':
    a = sys.argv[1] if len(sys.argv) > 1 else 'status'
    try:
        if a == 'run':
            from examples import dsm_first500_kit as kit
            if (m := kit.missing()): raise Halt('the run does not start: '+'; '.join(m))
            safe = max(1, kit.workers()[0]); n = min(int(sys.argv[2]), safe) if len(sys.argv) > 2 else safe; sys.exit(0 if Run(workers=n).go()['finished'] else 1)
        elif a == 'stop': R = Run(); R.dir.mkdir(parents=True, exist_ok=True); (R.dir/'STOP').touch(); print('the run ends when its running jobs are finished (up to about 10 minutes)')
        else: dict(status=Run().status, verify=Run().verify)[a]()
    except (Halt, st.BadFile) as e: print(f'STOPPED: {e}'); sys.exit(2)
