"""Is this computer ready?  python -m reconstruction_ai.large ready

Looks at the GPU, all files, the split labels, the healthy data and the glue, and names everything that is missing or wrong. Trains nothing and changes nothing; it only writes TRAXIS-ai/ready.json.
Labels, positions and shapes of the test plates are looked at (this is needed to check the distances), but no result is."""
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np
import psutil
import torch

from . import glue, labels
from .core import DT, HERE, KHZ, places, save_json
from .store import has_new, parts_file, plate_files, sha

TOOL = '5096382e79c6d8c28070d285597e678004569e10'; NEEDS = ('examples', 'traxis', 'dataset510/glue', 'dataset510/tables/material', 'docs/research-results/dsm'); LIMIT = 1e-4


class Report:
    def __init__(self): self.rows = []; self.facts = {}
    def __call__(self, ok, what, text): self.rows.append(dict(ok=ok, what=what, text=text)); print({True: 'OK     ', False: 'PROBLEM', None: 'NOTE   '}[ok], f'{what}: {text}', flush=True); return ok


def computer(R, work):
    if sys.version_info[:2] != (3, 12): R(None, 'Python', f'{sys.version.split()[0]}; tested with 3.12')
    if not torch.cuda.is_available(): return R(False, 'GPU', f'PyTorch {torch.__version__} finds no GPU. Is the NVIDIA driver new enough? See LINUX.md')
    p = torch.cuda.get_device_properties(0)
    try: a = torch.randn(1500, 1500, device='cuda'); e = float(((a@a).cpu()-a.cpu()@a.cpu()).abs().max()); f = float((torch.fft.irfft(torch.fft.rfft(a), 1500)-a).abs().max())
    except RuntimeError as x: return R(False, 'GPU', f'{p.name} can not calculate with this PyTorch: {str(x)[:200]}')
    R(e < .05 and f < 1e-4, 'GPU', f'{p.name}, {p.total_memory/2**30:.0f} GB, PyTorch {torch.__version__}; a test calculation is right'); free = torch.cuda.mem_get_info()[0]/p.total_memory
    if free < .85: R(None, 'GPU', f'{1-free:.0%} of its memory is in use by other programs')
    at = work
    while not at.exists(): at = at.parent
    m = psutil.virtual_memory(); d = shutil.disk_usage(at).free/1e9; R(d > 25, 'disk', f'{d:.0f} GB free at {at} (about 15 GB are needed)'); R(m.available > 8e9, 'RAM', f'{m.available/1e9:.0f} of {m.total/1e9:.0f} GB free'); return True


def look(files):
    """Labels and facts of every plate file -> list of plates as the dataset would hold them."""
    out = []
    for f in files:
        with np.load(f, allow_pickle=False) as z: m = json.loads(str(z['meta'])); keys = set(z.files)
        out.append(dict(id=f.stem, file=f, split=m.get('split'), healthy=m.get('healthy_sha256'), accepted=m.get('accepted', True), spectra={'response', 'response_direct', 'response_drive'} <= keys, defects=[[d['x'], d['y'], d['diameter'], d['depth']] for d in m['defects']], senders=list(range(8))))
    return out


def plates(R, s, P, where):
    want = s['expected_plates']; n = {k: sum(p['file'].parent.name == k for p in P) for k in labels.LABELS}; R(n == want, 'plates', ', '.join(f'{k} {n[k]} (expected {want[k]})' for k in n)); some = lambda v: f"{len(v)}, for example {', '.join(map(str, v[:3]))}"
    if len({p['id'] for p in P}) < len(P): R(False, 'plate names', 'some names are used twice')
    index = where/'index.csv'
    if not index.exists(): R(False, 'index.csv', 'missing')
    else:
        rows = list(csv.DictReader(index.open(encoding='utf-8-sig', newline=''))); names = {p['id'] for p in P}; col = next((c for c in (rows[0] if rows else {}) if sum(Path(str(r[c])).name.removesuffix('.npz') in names for r in rows) > len(rows)/2), None)
        if col is None: R(None, 'index.csv', f'{len(rows)} lines; no column with the plate names found, so not compared')
        else: listed = {Path(str(r[col])).name.removesuffix('.npz') for r in rows}; R(names <= listed, 'index.csv', f'{len(rows)} lines, all plate files are listed' if names <= listed else f'plates that are not listed: {some(sorted(names-listed))}'); extra = listed-names; extra and R(None, 'index.csv', f'lists plates without a file: {some(sorted(extra))}')
    bad = [p['id'] for p in P if p['split'] not in labels.LABELS or p['file'].parent.name not in ('', p['split'])]; R(not bad, 'labels', f'wrong or missing: {some(bad)}' if bad else 'every plate is labelled, and lies in the folder of its label')
    if refused := [p['id'] for p in P if not p['accepted']]: R(False, 'plates', f'refused by the simulator: {some(refused)}')
    if bad: return
    c = s['split']; sizes = sorted({tuple(d[2:]) for p in P for d in p['defects']}); R(None, 'hole sizes', f"{len(sizes)}: {', '.join(f'{a:g}x{b:g}' for a, b in sizes)}"); one = {k: [p for p in P if p['split'] == k] for k in labels.LABELS}; shapes, within = c['new_shapes']['shapes'], c['new_shapes']['within_mm']
    if v := [p['id'] for k in ('train', 'validation') for p in one[k] if has_new(p, shapes, within)]: R(False, 'special shapes', f'outside the final test: {some(v)}')
    R(None, 'special shapes', f"{sum(has_new(p, shapes, within) for p in one['test'])} of the test plates in TRAXIS-dataset have one")
    for a, b in (('train', 'validation'), ('train', 'test')):
        r = labels.nearest(one[a], one[b])
        if r: R(r[0] >= c['apart_mm']-1e-6, 'distance', f'{a} to {b}: smallest {r[0]:.2f} mm ({r[1]}, {r[2]}), at least {c["apart_mm"]:g} is needed')
    near = labels.near_real(P, c['real_test_plates']); q = labels.report_real(P, near, c['real_test_plates']); q.pop('plates'); R.facts['near_the_real_test_plates'] = q; R(None, 'real test plates', f"{q['training_plates_left_out']} training plates ({q['with_one_hole']} with one hole, {q['with_two_holes']} with two) have a hole within {q['within_mm']:g} mm and will be left out: {q['by_real_hole']}")


def check_parts(R, what, P, folder):
    """Every plate has its own parts file, and the parts add up to its signals. -> {plate: file}, problems"""
    parts = {p['id']: parts_file(folder, p['file']) for p in P}; none = [k for k, v in parts.items() if v is None]
    if none: R(False, what, f"{len(none)} of {len(P)} plates have none in {folder}, for example {', '.join(none[:3])}")
    have = [p for p in P if parts[p['id']]]; wrong = []; t = time.time()
    for i, p in enumerate(have):
        try:
            with np.load(p['file'], allow_pickle=False) as z: glue.read_parts(parts[p['id']], sha(p['file']), *(z[k] for k in ('response', 'response_direct', 'response_drive')))
        except (ValueError, KeyError, OSError) as x: wrong.append(f"{p['id']} ({x})")
        if time.time()-t > 30: t = time.time(); print(f'        glue parts: {i+1} of {len(have)}', flush=True)
    if have: R(not wrong, what, f'{len(wrong)} wrong, for example {wrong[0]}' if wrong else f'{len(have)} files belong to their plates and add up')
    return parts, wrong


def unseen(R, s, P, at, folder):
    """The plates with hole sizes that only the final test sees. folder: their glue parts."""
    want = s['unseen_sizes']['count']; what = 'unseen sizes'; files = plate_files(at['unseen']) if at['unseen'].is_dir() else []; some = lambda v: f"{len(v)}, for example {', '.join(v[:3])}"; c = s['split']; R(len(files) == want, what, f"{len(files)} plates in {at['unseen']} (expected {want})")
    if not files: return
    Q = look(files); shapes, within = c['new_shapes']['shapes'], c['new_shapes']['within_mm']; bad = [p['id'] for p in Q if p['split'] != 'test']; R(not bad, what, f'not labelled test: {some(bad)}' if bad else 'all are labelled test'); known = [p['id'] for p in Q if not has_new(p, shapes, within)]; R(not known, what, f'without an unseen size: {some(known)}' if known else 'every plate has an unseen size: '+', '.join(sorted({f'{d[2]:g}x{d[3]:g}' for p in Q for d in p['defects']})))
    if refused := [p['id'] for p in Q if not p['accepted']]: R(False, what, f'refused by the simulator: {some(refused)}')
    r = labels.nearest([p for p in P if p['split'] in ('train', 'validation')], Q); r and R(r[0] >= c['apart_mm']-1e-6, what, f'smallest distance to a training or validation hole {r[0]:.2f} mm, at least {c["apart_mm"]:g} is needed')
    codes = {p['healthy'] for p in P}; other = [p['id'] for p in Q if p['healthy'] not in codes]; R(not other, what, f'made with another healthy file: {some(other)}' if other else 'made with the same healthy file as the other plates')
    if folder is None: return R(None, what, 'glue parts not checked: name their folder with --unseen-parts FOLDER')
    if not all(p['spectra'] for p in Q): return R(False, what, 'plate files without frequency responses')
    check_parts(R, 'glue parts of the unseen sizes', Q, folder)


def data(R, s, P, at):
    """Healthy file, glue parts of every plate, and the comparison with the original tool."""
    found = [p for p in at['healthy'] if p.exists()]
    if not found: return R(False, 'healthy data', f"healthy_response.npz is missing. Copy it to {at['healthy'][0]}")
    H = found[0]; code = sha(H); other = [p['id'] for p in P if p['healthy'] != code]; R(not other, 'healthy data', f"{H}: {len(P)-len(other)} of {len(P)} plates were made with it"+(f'; not {other[0]}' if other else ''))
    with np.load(H, allow_pickle=False) as z:
        if missing := {'response', 'y', 't', 'burst_filter', 'band_window', 'scale'}-set(z.files): return R(False, 'healthy data', f'without {sorted(missing)}')
        q = [int(np.flatnonzero(np.isclose(z['burst_hz'], k*1e3))[0]) for k in KHZ]; y = z['y'][:, q]; e = z['scale']*np.real((z['response'][:, None]*z['burst_filter'][q][None])@np.exp(2j*np.pi*np.outer(z['frequency_hz'], z['t']))); err = float((np.linalg.norm(e-y, axis=2)/np.linalg.norm(y, axis=2)).max()); R(err < 1e-4, 'healthy data', f'{len(y)*5} signals; signals and frequency responses agree within {err:.0e}')
    if not all(p['spectra'] for p in P): return R(False, 'glue', f"{sum(not p['spectra'] for p in P)} plate files hold no frequency responses (format 2 is needed)")
    parts, wrong = check_parts(R, 'glue parts', P, at['parts']); have = [p for p in P if parts[p['id']]]
    good = [p for p in have if p['split'] == 'train' and not any(w.startswith(p['id']+' ') for w in wrong)]
    if good and torch.cuda.is_available(): against_tool(R, H, [next(iter(q), None) for q in ([p for p in good if len(p['defects']) == n] for n in (1, 2))], parts)


def against_tool(R, healthy, some, parts):
    some = [p for p in some if p]; repo = HERE.parents[1]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        a = subprocess.run(['git', 'archive', TOOL, *NEEDS], capture_output=True, cwd=repo)
        if a.returncode: return R(False, 'glue and positions against the tool', 'the branch research/glue-table is not here: git fetch origin research/glue-table')
        tarfile.open(fileobj=io.BytesIO(a.stdout)).extractall(d, filter='data'); out = Path(d)/'tool.npz'; files = [str(Path(q).resolve()) for p in some for q in (p['file'], parts[p['id']])]; r = subprocess.run([sys.executable, '-B', str(HERE/'glue_tool.py'), 'signals', str(Path(healthy).resolve()), str(out), *files], capture_output=True, text=True, cwd=d)
        if r.returncode: return R(False, 'glue and positions against the tool', r.stderr.strip()[-400:])
        with np.load(out) as z: ref = {k: z[k] for k in z.files}
    G = glue.Glue([glue.read_healthy(healthy)], len(some), ref['0_0_defect'].shape[2], torch.ones(5)); o = torch.arange(280, device='cuda'); U, M = (torch.tensor(ref[k], dtype=torch.float32, device='cuda') for k in ('um', 'mm')); worst = dict(healthy=0., defect=0., damaged=0.)
    for i, p in enumerate(some):
        with np.load(p['file'], allow_pickle=False) as z: G.put(i, glue.read_parts(parts[p['id']], sha(p['file']), *(z[k] for k in ('response', 'response_direct', 'response_drive'))))
        for j in range(len(U)):
            got = [y.cpu().numpy() for y in G.signals(0*o+i, 0*o, 0*o, o, U[j:j+1], U[j:j+1], (M[j:j+1], M[j:j+1]))]; want = [ref[f'{i}_{j}_{k}'].reshape(280, -1) for k in ('healthy', 'defect')]
            for k, y, t in (('healthy', got[0], want[0]), ('defect', got[1], want[1]), ('damaged', got[0]+got[1], want[0]+want[1])): worst[k] = max(worst[k], float((np.linalg.norm(y-t, axis=1)/np.linalg.norm(t, axis=1)).max()))
    R.facts['glue_and_positions_against_the_tool'] = worst; R(max(worst.values()) <= LIMIT, 'glue and positions against the tool', f"largest difference on the GPU: healthy signals {worst['healthy']:.1e}, hole signal {worst['defect']:.1e}, whole damaged scan {worst['damaged']:.1e}; {len(some)} plates with {len(U)} draws (limit {LIMIT:g})")


def ready(settings, unseen_parts=None):
    R = Report(); at = places(settings); computer(R, at['work']); files = plate_files(at['plates']) if at['plates'].is_dir() else []
    if not files: R(False, 'plates', f"no plate files in {at['plates']}")
    else: P = look(files); plates(R, settings, P, at['plates']); data(R, settings, P, at); unseen(R, settings, P, at, unseen_parts)
    bad = [r for r in R.rows if r['ok'] is False]; save_json(at['work']/'ready.json', dict(ready=not bad, rows=R.rows, **R.facts)); print('\nREADY' if not bad else f'\nNOT READY: {len(bad)} problems'); return not bad
