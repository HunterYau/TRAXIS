"""The 510 plates on another computer: setup, check and test. The run starts only when all three have passed on this computer, with this data folder and this code.

Use   python plates510.py setup | check | test   (dataset510/README.md). Everything read or written lies in this repository or in the data folder.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import hashlib
import json
import platform
import shutil
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import psutil

from examples import dsm_data as dd, dsm_first500_run as fr, dsm_ram as ram, dsm_response as rs, dsm_store as st

MANIFEST = dd.KIT/'manifest.json'; PASSED = dd.KIT/'passed.json'; LOCK = dd.KIT/'requirements-lock.txt'; GB = 2.**30
TEST = ('F123', 'F442', 'F296'); LIMIT = 1e-5; SIZE_MB = dict(wall=80, fit=81, plate=3.7); MAX_WORKERS = 16; MAIN_GB = .2; LEAST_GB = fr.START+MAIN_GB+max(fr.dr.NEED.values())                 # F123: wall and fit built anew; F442, F296 (two recesses): from their stored ones


# ------------------------------------------------------------------------------------------------------------ what has passed
def now(): return time.strftime('%Y-%m-%d %H:%M:%S')


def passed(): return json.loads(PASSED.read_text(encoding='utf-8')) if PASSED.exists() else {}


def key():
    """What a passed step is valid for."""
    c = {**fr.code(), **{n: st.sha(p) for n in fr.OWN for p in [dd.ROOT/f'examples/{n}.py']}}; h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
    return dict(data=str(dd.DATA.resolve()).lower(), computer=platform.node(), manifest=h(json.loads(MANIFEST.read_text(encoding='utf-8'))), code=h(c), packages=packages()[0])


def packages():
    """(installed versions, problems) against the lock file."""
    want = dict(l.split()[0].split('==') for l in LOCK.read_text(encoding='utf-8').splitlines() if '==' in l); have = {'python': platform.python_version()}; bad = []
    for n, v in want.items():
        try: have[n] = version(n)
        except PackageNotFoundError: have[n] = 'missing'
        if have[n] != v: bad.append(f'{n} {have[n]} instead of {v}')
    if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32: bad.append(f'Python {platform.python_version()} instead of 3.12, 64 bit')
    return have, bad


def record(step, **info): p = passed(); p[step] = dict(key(), time=now(), **info); st.dump(PASSED, p)


def missing(steps=('setup', 'check', 'test')):
    """Steps that have not passed here, in words. Empty: the run may start."""
    p = passed(); k = key(); out = [b for b in packages()[1]]
    for s in steps:
        if s not in p: out.append(f'{s} has not passed yet'); continue
        d = [x for x in k if p[s].get(x) != k[x] and not (s != 'test' and x == 'code')]                # new code needs a new test, not a new look at the data
        if d: out.append(f'{s} has to be repeated (changed: {", ".join(d)})')
    return out


# ------------------------------------------------------------------------------------------------------------ setup
def setup():
    """After the packages are installed: small tables of the repository into the data folder."""
    have, bad = packages()
    if bad: raise fr.Halt('; '.join(bad))
    if not (dd.DATA/'manifest.json').exists(): raise fr.Halt(f'{dd.DATA} holds no manifest.json: not the data folder')
    n = 0
    for f, i in json.loads(MANIFEST.read_text(encoding='utf-8'))['files'].items():
        p = dd.DATA/f
        if i['from'] == 'repository' and not (p.exists() and p.stat().st_size == i['bytes']): p.parent.mkdir(parents=True, exist_ok=True); t = Path(f'{p}.tmp'); shutil.copyfile(dd.KIT/f, t); os.replace(t, p); n += 1
    record('setup'); print(f'setup PASSED: {have}; data folder {dd.DATA}; {n} small tables copied into it')


# ------------------------------------------------------------------------------------------------------------ check
def workers():
    """Safe number of workers: one per physical core, at most what fits into the memory that is free now beside the 3 GB reserve."""
    c = psutil.cpu_count(logical=False) or max(1, (psutil.cpu_count() or 2)//2); m = int((ram.free_gb()-fr.START-MAIN_GB)//fr.dr.NEED['wall']); return max(0, min(c, m, MAX_WORKERS)), c


def check():
    """Quick things first; the checksums (minutes) only if those are right."""
    bad = packages()[1]; m = json.loads(MANIFEST.read_text(encoding='utf-8')); d = dd.DATA/'manifest.json'; F = m['files']; total = sum(i['bytes'] for i in F.values())
    if not d.exists() or json.loads(d.read_text(encoding='utf-8')) != m: raise fr.Halt(f'check FAILED: {d}: missing, or not the manifest of this repository version')
    for f, i in F.items():
        n = (dd.DATA/f).stat().st_size if (dd.DATA/f).exists() else None
        if n != i['bytes']: bad.append(f'{f}: '+('missing' if n is None else f'{n} bytes instead of {i["bytes"]}')+', copy it again')
    if len(str(dd.DATA.resolve())) > 170: bad.append('path of the data folder is too long for Windows (170 characters at most)')
    try: p = dd.DATA/f'write.{os.getpid()}.tmp'; p.write_text('x'); p.unlink()
    except OSError as e: bad.append(f'cannot write into the data folder: {e}')
    if not bad:
        R = fr.Run(); J = R.jobs(R.records()); n = {k: sum(v[0].startswith(k) for v in J.values()) for k in SIZE_MB}; need = sum(n[k]*SIZE_MB[k] for k in n)*1e6/GB+fr.DISK_GB; free = shutil.disk_usage(dd.DATA).free/GB
        print(f'to do: {n["wall"]} walls, {n["fit"]} fits, {n["plate"]} plates; disk: {need:.0f} GB needed, {free:.0f} GB free')
        if free < need: bad.append(f'disk: {free:.0f} GB free, {need:.0f} GB needed')
    w, c = workers(); v = psutil.virtual_memory(); g = ram.free_gb(); print(f'RAM: {v.total/GB:.1f} GB, {g:.1f} GB free ({LEAST_GB:.1f} GB needed, 3 GB of it stay free); {c} cores, {psutil.cpu_count()} threads; safe number of workers now: {w}', flush=True)
    if g < LEAST_GB: bad.append(f'RAM: {g:.2f} GB free, at least {LEAST_GB:.2f} GB needed; close other programs')
    if bad: raise fr.Halt('check FAILED: '+'; '.join(bad[:20])+(f'; and {len(bad)-20} more' if len(bad) > 20 else ''))
    t = last = time.time(); done = 0; print(f'{len(F)} files, {total/1e9:.1f} GB: comparing SHA256', flush=True)
    for f, i in F.items():
        h = hashlib.sha256()
        with open(dd.DATA/f, 'rb') as g:
            while b := g.read(2**24):
                h.update(b); done += len(b)
                if time.time()-last > 15: last = time.time(); print(f'  {done/1e9:.1f} of {total/1e9:.1f} GB', flush=True)
        if h.hexdigest() != i['sha256']: bad.append(f'{f}: wrong checksum, copy it again')
    if bad: raise fr.Halt('check FAILED: '+'; '.join(bad[:20]))
    record('check', workers=w, cores=c); print(f'all checksums right ({time.time()-t:.0f} s)\ncheck PASSED')


# ------------------------------------------------------------------------------------------------------------ test
def test():
    """3 sample plates on this computer against the stored signals of the first computer, every signal within 1e-5. Works in <data>/test only."""
    if (m := missing(('setup', 'check'))): raise fr.Halt('test: '+'; '.join(m))
    T = dd.DATA/'test'; root, out = T/'store', T/'out'; [shutil.rmtree(p, ignore_errors=True) for p in (root, out)]; [(root/d).mkdir(parents=True) for d in ('walls', 'fits')]; shutil.copytree(dd.DATA/'shared', root/'shared'); R = fr.Run(root=root, out=out, plates=list(TEST), limit=0., workers=max(1, min(3, workers()[0])))
    L = fr.dp.wall_limits(fr.dp.pf.Material()); files = lambda q: {f'fits/x{a[0]:g}_y{a[1]:g}.npy' for a in q}|{'walls/'+fr.dp.wall_path('.', *fr.dp.wall_class(a, b)[1:], L).name for a in q for b in q}; pts = {p['plate']: [fr.dr.pt(q) for q in p['defects']] for p in R.plates}
    for f in sorted(set().union(*(files(pts[n]) for n in TEST[1:]))): [shutil.copyfile(st.side(dd.DATA/f) if s else dd.DATA/f, st.side(root/f) if s else root/f) for s in (0, 1)]
    r = R.go(); bad = [] if r['finished'] else [f'stopped: {r["stopped"]}']; res = {}
    for n in TEST if not bad else ():
        with np.load(out/f'plates/{n}.npz') as a, np.load(dd.DATA/f'reference/{n}.npz') as b:
            same = all(np.array_equal(a[k], b[k]) for k in ('t', 'transmitter', 'receiver', 'burst_hz')) and json.loads(str(a['meta']))['defects'] == json.loads(str(b['meta']))['defects']; res[n] = rs.error(a['y'].astype(float), b['y'].astype(float)) if same else float('inf'); bit = np.array_equal(a['y'], b['y'])
        print(f'{n}: largest difference of 392 signals {res[n]:.1e} (limit {LIMIT:g}){", bit-identical" if bit else ""}{"; wall and fit built on this computer" if n == TEST[0] else ""}')
        if not res[n] <= LIMIT: bad.append(f'{n}: differs by {res[n]:.1e}')
    if bad: raise fr.Halt(f'test FAILED: {"; ".join(bad)}. Files kept in {T}')
    s = {k: round(v[1]) for k, v in R.took.items()}; shutil.rmtree(root); shutil.rmtree(out); record('test', differences=res, seconds=s); print(f'seconds per job: {s}\ntest PASSED')


if __name__ == '__main__':
    try: dict(setup=setup, check=check, test=test)[sys.argv[1]]()
    except (fr.Halt, st.BadFile) as e: print(f'STOPPED: {e}'); sys.exit(2)
