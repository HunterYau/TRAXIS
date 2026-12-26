"""Checks the glue parts independently and packs everything else that is worth keeping into TRAXIS-extras (user, 2026-12-26). Only copies; deletes and changes nothing outside its own output files. Can be given again.

  python tools/pack_extras.py glue        number, largest error and failures of the S0/A0 parts, read back from the files -> glue_parts/SUMMARY.json
  python tools/pack_extras.py pack        git bundles, tables, shared, plans, records, refused plates, logs, README
  python tools/pack_extras.py sums        SHA256SUMS.txt over everything, written last, and read back
"""
import csv
import hashlib
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

H = Path('/mnt/nvme/hunter'); E = H/'TRAXIS-extras'; D = H/'TRAXIS-dataset'; DATA = H/'dataset-1700'; OLD = H/'data/usb_import/dataset-510-package'; X = H/'TRAXIS-extra'; RES = X/'docs/research-results'; PREP = RES/'dsm/dataset_prep'; U = E/'final_test_unseen_sizes'; LIMIT = 1e-5
PAIRS = [(c, r) for c in range(8) for r in range(8) if r != c]; SETS = {'train': D/'train', 'validation': D/'validation', 'test': D/'test', 'final_test_unseen_sizes': U/'plates'}


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def part(a):
    """Error of the sum of the stored parts, against the spectra stored in the plate (same formula as the tool, single precision as stored)."""
    s, plate = a; q = E/'glue_parts'/s/f'{plate.stem}.parts.npz'
    if not q.exists(): return s, plate.stem, None, 'no parts file', ''
    h = sha(plate)
    with np.load(plate) as z, np.load(q) as p:
        P = p['parts'].astype(complex); a, b = z['response_direct'], z['response_drive']; t = P.sum((1, 3)); f = lambda u, v: float((np.linalg.norm(u-v, axis=-1)/np.linalg.norm(v, axis=-1)).max()); e = max(f(np.stack([t[c, r] for c, r in PAIRS]), a), f(np.stack([t[c, c] for c in range(8)]), b))
        return s, plate.stem, e, '' if P.shape[:4] == (8, 2, 8, 2) and str(p['plate_sha256']) == h and np.isfinite(P).all() and e <= LIMIT else f'wrong: {e:.1e}', h


def glue():
    J = [(s, p) for s, d in SETS.items() for p in sorted(d.glob('*.npz'))]
    with mp.Pool(8) as pool: R = pool.map(part, J, 8)
    index = {r['plate']: r['sha256'] for r in csv.DictReader(open(D/'index.csv'))}; changed = [n for s, n, e, w, h in R if s in ('train', 'validation', 'test') and h and index.get(n) != h]; out = dict(limit=LIMIT, sets={})
    for s in SETS: r = [x for x in R if x[0] == s]; k = [x for x in r if not x[3]]; stray = {p.name[:-10] for p in (E/'glue_parts'/s).glob('*.parts.npz')}-{x[1] for x in r}; out['sets'][s] = dict(plates=len(r), done=len(k), largest_error=max((x[2] for x in k), default=None), failures={x[1]: x[3] for x in r if x[3]}, parts_without_plate=sorted(stray))
    out.update(dataset_plates_in_index=len(index), dataset_plates_changed=changed, passed=not changed and all(v['plates'] and v['done'] == v['plates'] and not v['parts_without_plate'] for v in out['sets'].values()) and sum(out['sets'][s]['plates'] for s in ('train', 'validation', 'test')) == len(index))
    (E/'glue_parts/SUMMARY.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print('glue parts', 'PASSED' if out['passed'] else 'NOT ALL RIGHT'); return out['passed']


def copy(a, b):
    b.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(a, b)
    if sha(a) != sha(b): raise SystemExit(f'{b}: copy differs')


def tree(a, b, skip=('STOP', 'running.json')):
    n = 0
    for p in sorted(a.rglob('*')):
        if p.is_file() and p.name not in skip: copy(p, b/p.relative_to(a)); n += 1
    return n


def git(d, *a): return subprocess.run(['git', '-C', str(d), *a], capture_output=True, text=True, check=True).stdout.strip()


def pack():
    note = []; (E/'git').mkdir(parents=True, exist_ok=True)
    for n in ('TRAXIS', 'TRAXIS-extra', 'TRAXIS-glue'):
        b = E/f'git/{n}.bundle'; t = b.with_suffix('.tmp'); git(H/n, 'bundle', 'create', '-q', str(t), '--all', 'HEAD'); t.replace(b); git(H/n, 'bundle', 'verify', '-q', str(b)); head = git(H/n, 'rev-parse', 'HEAD'); assert f'{head} HEAD' in git(H/n, 'bundle', 'list-heads', str(b)).splitlines(), n
        q = H/f'tmp/bundle_{n}_{int(time.time())}'; subprocess.run(['git', 'clone', '-q', '--bare', str(b), str(q)], check=True, capture_output=True); ok = git(q, 'cat-file', '-t', head) == 'commit' and git(q, 'rev-parse', f'{head}^{{tree}}') == git(H/n, 'rev-parse', 'HEAD^{tree}'); assert ok, n; shutil.rmtree(q)          # own test clone only
        note.append(f'  {n}.bundle  branch {git(H/n, "branch", "--show-current")}, last commit {head[:7]}, not committed: {git(H/n, "status", "--short") or "nothing"}')
    if (H/'TRAXIS/run.out').exists(): copy(H/'TRAXIS/run.out', E/'logs/510_run.out')
    T = sorted((DATA/'tables/scattering').glob('D*.npz')); [copy(p, E/f'tables/scattering/{p.name}') for p in T]; [copy(p, E/f'tables/checks/{p.name}') for p in sorted((RES/'dataset-step2/tables_v7').glob('table_*1800*.json'))]; copy(RES/'dsm/stage2/C4_C7_C8.json', E/'tables/checks/D40_d2_C4_C7_C8.json'); [copy(PREP/n, E/f'tables/checks/{n}') for n in ('E1700_tables.json', 'U40_tables.json')]; [copy(p, E/f'tables/logs/{p.name}') for p in sorted((X/'outputs/extra_tables').glob('*')) if p.is_file()]
    K = {**json.loads((PREP/'E1700_tables.json').read_text())['tables'], **json.loads((PREP/'U40_tables.json').read_text())['tables']}; proof = json.loads((PREP/'E1700_tables.json').read_text())['proof']; f = lambda v: v if isinstance(v, str) else 'FAILED: '+'; '.join(v)
    with open(E/'tables/tables.csv', 'w', newline='') as h:
        w = csv.writer(h); w.writerow(['table', 'used_for', 'max_residual', 'C4', 'C4_median', 'C4_absolute', 'C7', 'C8', 'project_checks', 'old_rule', 'corrected_rule', 'note'])
        for p in T:
            D_, d = p.stem[1:].split('_d'); n = f'{D_} x {d}'; r = K.get(n)
            if r: w.writerow([n, 'final test only' if (float(D_), float(d)) in {(25, 1), (25, 1.75), (35, 1), (35, 1.75)} else 'extra plates', *(r[k] for k in ('max_residual', 'C4', 'C4_median', 'C4_absolute', 'C7', 'C8')), 'passed' if all(v['passed'] for v in r['project_checks'].values()) else 'FAILED', f(r['old_rule']), f(r['corrected_rule']), ''])
            elif n == '20 x 2': w.writerow([n, '510 and extra plates', *(proof[k] for k in ('max_residual', 'C4', 'C4_median', 'C4_absolute', 'C7', 'C8')), 'passed', 'reference', 'reference', f'values of the table built again here; largest difference to this stored one {proof["largest_difference"]:.1e}'])
            elif n == '40 x 2': r = json.loads((RES/'dsm/stage2/C4_C7_C8.json').read_text()); r = r[0] if isinstance(r, list) else r; w.writerow([n, '510 and extra plates', '', r['C4']['worst'], r['C4']['median'], r['C4']['worst_abs_rel_freq_max'], r['C7'], r['C8_rel_freq_max'], 'C4 and C7 passed', '', '', 'residuals: table_D40_d2_mid1800*.json (built in parts)'])
            else: r = json.loads((RES/f'dataset-step2/tables_v7/table_{p.stem}_g1800.json').read_text()); w.writerow([n, '510 and extra plates', r['max_residual'], *['']*5, 'residual passed' if r['max_residual'] <= 1e-9 else 'residual FAILED', '', '', 'only the residual is on record for this older table'])
    [copy(DATA/f'tables/{p.relative_to(DATA/"tables")}', E/f'tables/{p.relative_to(DATA/"tables")}') for p in [DATA/'tables/CW.npy', *(DATA/'tables/material').rglob('*')] if p.is_file() and p.stat().st_size < 3e8]
    copy(DATA/'manifest.json', E/'manifest_510_package.json'); tree(DATA/'shared', E/'shared'); [copy(p, E/f'plans/{p.name}') for p in sorted([*PREP.glob('F500_*.json'), *PREP.glob('E1700_*'), *PREP.glob('U40_*')])]; copy(H/'linux-tables.patch', E/'plans/linux-tables.patch')
    n = dict(run510=tree(OLD/'run', E/'runs/510/run')+tree(OLD/'refused', E/'runs/510/refused'))
    for g in ('positions', 'trial', 'A', 'B', 'C', 'D'):
        for k in ('run', 'refused'):
            if (DATA/f'extra/{g}/{k}').is_dir(): n[g] = n.get(g, 0)+tree(DATA/f'extra/{g}/{k}', E/f'runs/extra_1700/{g}/{k}')
    [copy(p, E/f'logs/{p.name}') for p in (X/'outputs/pipeline.log', X/'outputs/pipeline_status.txt', X/'outputs/positions.log', X/'outputs/REPORT.txt', X/'outputs/extras/unseen_tables.log') if p.exists()]; m = {g: len(list((E/f'runs/{g}/refused').glob('*.npz'))) for g in ('510', *(f'extra_1700/{x}' for x in 'ABCD'))}; print('files copied', n, 'refused plates', m, 'tables', len(T)); G = json.loads((E/'glue_parts/SUMMARY.json').read_text()); size = lambda d: sum(p.stat().st_size for p in d.rglob('*') if p.is_file())/1e9
    (E/'README.txt').write_text(f"""TRAXIS-extras: everything beside TRAXIS-dataset that is worth keeping. Made on 2026-12-26.

glue_parts/   S0 and A0 parts of every plate (same folder names as TRAXIS-dataset, and final_test_unseen_sizes). Needed to change the 30 um glue afterwards.
              Done: {', '.join(f'{k} {v["done"]} of {v["plates"]}' for k, v in G['sets'].items())}. Largest error {max(v['largest_error'] or 0 for v in G['sets'].values()):.1e} (limit 1e-5). SUMMARY.json has the details.
              Use, from a clone of git/TRAXIS-glue.bundle (dataset510/GLUE.md):
                G = Glue('shared/healthy_response.npz'); a = G.adjust(plate_file, parts_file, {{'P1': 15., ..., 'P8': 47.}}); healthy, defect = G.signals(a)
              Each parts file belongs to one exact plate file (checksum inside).
final_test_unseen_sizes/   plates with hole sizes that occur nowhere else. ONLY for the final test, never for training or for choosing settings.
check_25x1.4/ one plate for the comparison with the direct simulation. Not part of any dataset.
git/          the three code folders with all local commits; get one back with: git clone git/TRAXIS-extra.bundle
{chr(10).join(note)}
tables/       {len(T)} hole tables (scattering/), their check results (tables.csv, checks/) and build logs. For 7 of the 9 older tables only the residual is on record.
shared/       signals of the plate without holes
plans/        plans of all runs, their checks, and the list of the 460 positions
runs/         logs, records and refused plates of the 510 and the 1,700 plates. Refused plates must not be used.
logs/         logs of the whole work
SHA256SUMS.txt   checksums; check with: sha256sum -c SHA256SUMS.txt (Linux) or Get-FileHash (Windows)

NOT in here: fits ({size(DATA/'fits'):.0f} GB) and walls ({size(DATA/'walls'):.0f} GB), in /mnt/nvme/hunter/dataset-1700. The glue parts are finished, so they are needed only for making new plates or for splitting again.
""", encoding='utf-8'); return True


def sums():
    from concurrent.futures import ThreadPoolExecutor
    F = sorted(p for p in E.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt' or p.is_file() and p.parent != E)
    with ThreadPoolExecutor(8) as x: S = list(x.map(sha, F))
    (E/'SHA256SUMS.txt').write_text(''.join(f'{s}  {p.relative_to(E).as_posix()}\n' for s, p in zip(S, F)), encoding='utf-8'); r = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=E, capture_output=True, text=True); print(f'{len(F)} files, {sum(p.stat().st_size for p in F)/1e9:.2f} GB; read back:', 'all right' if r.returncode == 0 else r.stdout[-500:]); return r.returncode == 0


if __name__ == '__main__': sys.exit(0 if dict(glue=glue, pack=pack, sums=sums)[sys.argv[1]]() else 1)
