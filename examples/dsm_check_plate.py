"""One plate with the normal method, for an independent check of a new table against a direct simulation on another computer (user, 2026-12-26). Never part of the dataset.

  python -m examples.dsm_check_plate <folder>      332.5, 422.5 mm, 25 x 1.4 mm -> <folder>/H25.npz, its SHA256, the log and the table

Same runner, checks and limits as all plates; a missing fit or wall is calculated into the data folder. If the plate is refused, its signals are saved all the same, marked as refused.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_first500_kit as kit, dsm_first500_run as fr, dsm_store as st

dp = fr.dp; PLATE = dict(plate='H25', split='check', kind='table_check', group='check', defects=[dict(x=332.5, y=422.5, diameter=25, depth=1.4)])


def main(folder):
    if (m := kit.missing()): raise fr.Halt('; '.join(m))                                                # before dsm_extra_run is imported: it is not part of the tested code list
    from examples import dsm_extra_run as xr
    F = Path(folder); W = F/'work'; W.mkdir(parents=True, exist_ok=True); plan = W/'plan.json'; plan.write_text(json.dumps(dict(plates=[PLATE]), indent=1), encoding='utf-8')

    class One(xr.Extra): PLAN = str(plan)                                                               # an absolute path replaces the folder of the plans
    R = One(W, ['H25'], limit=1., workers=2); s = R.go(); r = R.records().get('H25')
    if not r: print('H25 NOT MADE:', s['stopped']); return False
    a, b = json.loads((R.dir/'inputs.json').read_text()), json.loads((xr.HOME/'D/run/inputs.json').read_text()); same = all(a['code'].get(k) == v for k, v in b['code'].items() if k != 'examples.dsm_extra_run') and all(a[k] == b[k] for k in ('format', 'healthy', 'material', 'records')) and all(b['tables'][k] == v for k, v in a['tables'].items())
    for p, q in ((R.file(r), F/'H25.npz'), (dp.table_path(25, 1.4), F/'D25_d1.4.npz'), (R.dir/'run.log', F/'H25.log'), (R.dir/'records.jsonl', F/'H25_record.json')): shutil.copyfile(p, q)
    (F/'SHA256SUMS.txt').write_text(''.join(f'{hashlib.sha256((F/n).read_bytes()).hexdigest()}  {n}\n' for n in ('H25.npz', 'D25_d1.4.npz', 'H25.log', 'H25_record.json')), encoding='utf-8')
    with np.load(F/'H25.npz') as z: m = json.loads(str(z['meta'])); print('meta', {k: m.get(k) for k in ('plate', 'split', 'kind', 'accepted', 'defects', 'bounces')}, 'y', z['y'].shape, 'finite', bool(np.isfinite(z['y']).all()), 'keys', list(z.keys()))
    print('checks', json.dumps(r['checks'])); print('problems', r['problems']); print('same code, material, healthy maps and tables as the extra plates:', same); print('H25', 'PASSED the normal checks' if r['accepted'] else 'REFUSED (signals saved for this comparison only)'); return same


if __name__ == '__main__':
    try: sys.exit(0 if main(sys.argv[1]) else 1)
    except (fr.Halt, st.BadFile) as e: print(f'STOPPED: {e}'); sys.exit(2)
