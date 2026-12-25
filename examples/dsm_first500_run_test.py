"""I2: the runner on test folders (plates of the 28-plate sample, whose signals are known). Nothing here is a dataset plate.

  python -m examples.dsm_first500_run_test refusal|killed|damaged|memory|build
"""
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

from examples import dsm_dataset_json as dj, dsm_first500 as f5, dsm_first500_run as fr, dsm_ram as ram, dsm_store as st

T = f5.BIG/'test_run'


def fresh(n): p = T/n; shutil.rmtree(p, ignore_errors=True); return p


def same(out, names):
    """Signals of finished plates equal those of the sample, bit for bit."""
    return all(np.array_equal(np.load(out/f'plates/{n}.npz')['y'], np.load(f5.BIG/f'sample/{n}.npz')['y']) for n in names)


def refusal():
    """F413 is refused by the 0.5 % limit. Allowed 0: the run stops, plates not yet started stay undone. Allowed 2 of 10: the same folder continues to the end."""
    N = ['F413', 'F123', 'F080', 'F077', 'F129', 'F141', 'F060', 'F165', 'F454', 'F120']; out = fresh('refusal'); a = fr.Run(out=out, plates=N, limit=0.).go(); b = fr.Run(out=out, plates=N, limit=.2).go(); j = json.loads((out/'refused/F413.json').read_text()); z = np.load(out/'refused/F413.npz'); m = json.loads(str(z['meta']))
    return dict(first=a, second=b, refused_json={k: j[k] for k in ('plate', 'defects', 'failed_check')}, stopped_early='refused' in (a['stopped'] or '') and a['plates'] < 10, finished=b['finished'] and b['accepted'] == 9 and b['refused'] == 1, separate=not (out/'plates/F413.npz').exists() and m['accepted'] is False and bool(m['refused']) and z['y'].shape == (56, 7, 1806), signals_as_before=same(out, N[1:]))


def killed():
    """The whole process tree is killed without warning after 2 plates; the same command continues; finished files are not touched."""
    N = ['F442', 'F190', 'F383', 'F296', 'F060', 'F165', 'F454']; out = fresh('killed'); code = f'from examples import dsm_first500_run as fr\nif __name__ == "__main__": fr.Run(out=r"{out}", plates={N!r}, limit=.2).go()'; p = subprocess.Popen([sys.executable, '-W', 'ignore', '-c', code]); rec = out/'run/records.jsonl'
    while p.poll() is None and not (rec.exists() and len(rec.read_text().splitlines()) >= 2): time.sleep(.3)
    q = psutil.Process(p.pid); L = q.children(recursive=True)+[q]; [x.kill() for x in L]; psutil.wait_procs(L, 20); open(rec, 'a').write('{"plate": "F060", "acc'); before = {x.name: (x.stat().st_mtime_ns, st.sha(x)) for x in (out/'plates').glob('F*.npz') if any(x.stem == json.loads(l)['plate'] for l in rec.read_text().splitlines()[:-1])}
    r = fr.Run(out=out, plates=N, limit=.2).go(); after = {k: ((out/'plates'/k).stat().st_mtime_ns, st.sha(out/'plates'/k)) for k in before}
    return dict(finished_before=list(before), result=r, untouched=before == after and len(before) >= 2, finished=r['finished'] and r['accepted'] == 7, signals_as_before=same(out, N), leftovers=[x.name for x in (out/'plates').iterdir() if x.stem not in N])


def damaged():
    """One byte of a stored fit is changed (in a copy): the run stops and saves no plate; the same for a changed finished plate."""
    root = fresh('damaged_store'); out = fresh('damaged'); [(root/d).mkdir(parents=True) for d in ('walls', 'fits')]; shutil.copytree(f5.BIG/'shared', root/'shared'); R = fr.Run(plates=['F123']); L = fr.dp.wall_limits(fr.dp.pf.Material()); q = R.plates[0]['defects'][0]; c = fr.dr.pt(q)
    for f in (fr.dp.wall_path(f5.BIG/'walls', *fr.dp.wall_class(c, c)[1:], L), f5.BIG/f'fits/x{c[0]:g}_y{c[1]:g}.npy'):
        for g in (f, st.side(f)): shutil.copy2(g, root/g.parent.name/g.name)
    p = root/f'fits/x{c[0]:g}_y{c[1]:g}.npy'; h = open(p, 'r+b'); h.seek(5_000_000); b = h.read(1); h.seek(5_000_000); h.write(bytes([b[0] ^ 1])); h.close(); a = fr.Run(root=root, out=out, plates=['F123']).go(); none = not list((out/'plates').glob('*.npz'))
    shutil.copy2(f5.BIG/p.parent.name/p.name, p); ok = fr.Run(root=root, out=out, plates=['F123']).go(); z = out/'plates/F123.npz'; h = open(z, 'r+b'); h.seek(1_000_000); h.write(b'\x00\x01\x02\x03'); h.close()
    try: fr.Run(root=root, out=out, plates=['F123']).go(); found = ''
    except fr.Halt as e: found = str(e)
    return dict(damaged_fit=a, no_plate_saved=none, stopped='checksum' in (a['stopped'] or ''), repaired=ok['finished'], damaged_plate=found, plate_found='checksum' in found)


def memory():
    """Free RAM reported below the limit once: the newest own job is ended and made again."""
    out = fresh('memory'); real = ram.free_gb; t = [None]
    def low():
        n = len(psutil.Process().children())
        if t[0] is None and n >= 2: t[0] = time.time()
        return 3.1 if t[0] and 3 < time.time()-t[0] < 3.6 else real()
    ram.free_gb = low; r = fr.Run(out=out, plates=['F123', 'F080'], limit=.5).go(); return dict(result=r, ended=r['ended_for_memory'] >= 1, finished=r['finished'], signals_as_before=same(out, ['F123', 'F080']))


def build():
    """Empty store: the runner builds the wall and the fit of F123 itself; both equal the stored ones, and so do the signals."""
    root = fresh('build_store'); out = fresh('build'); shutil.copytree(f5.BIG/'shared', root/'shared'); [(root/d).mkdir() for d in ('walls', 'fits')]; r = fr.Run(root=root, out=out, plates=['F123']).go(); f = lambda d: [(p.name, np.load(p)) for p in (root/d).iterdir() if p.suffix in ('.npz', '.npy')]; (wn, w), (fn, c) = f('walls')[0], f('fits')[0]; W = np.load(f5.BIG/f'walls/{wn}')
    return dict(result=r, info=[json.loads(p.read_text()) for d in ('walls', 'fits') for p in (root/d).glob('*.json')], wall_as_stored=all(np.array_equal(w[k], W[k]) for k in W.files if k != 'meta'), fit_as_stored=bool(np.array_equal(c, np.load(f5.BIG/f'fits/{fn}'))), finished=r['finished'], signals_as_before=same(out, ['F123']))


if __name__ == '__main__':
    n = sys.argv[1]; r = globals()[n](); r['passed'] = all(v for v in r.values() if isinstance(v, bool)) and not r.get('leftovers'); dj.dump(f'I2_{n}.json', r); print(json.dumps(r, indent=1, default=str)); print(n, 'PASSED' if r['passed'] else 'FAILED')
