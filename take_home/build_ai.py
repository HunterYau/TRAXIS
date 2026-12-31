"""Used once on Wemby: collects the frozen AIs, settings and healthy data in TRAXIS-takehome/ai. The numbers inside the AIs are not changed; only notes that name Linux folders are shortened in the copies the program loads.
The untouched originals lie in ai/originals.   python -m take_home.build_ai WEMBY_HOME OUT"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

A, OUT = Path(sys.argv[1]), Path(sys.argv[2]); W = A/'TRAXIS-ai'; ORIGINAL = OUT/'originals'; ORIGINAL.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); read = lambda p: json.loads(Path(p).read_text())
MODEL, SELECTOR = 'b84d02d54ad8fa878f76fa51b0f5d79323e574189a101dfaa1bb144b0a3d55d1', '60cd6ba8172651802e32844ecad168cc4e2c19bff41993eaf58244c1a19b769b'


def put(a, name): shutil.copy2(a, ORIGINAL/name); assert sha(a) == sha(ORIGINAL/name)


def short(o):
    """No Linux folders in texts."""
    if isinstance(o, dict): return {k: short(v) for k, v in o.items()}
    if isinstance(o, list): return [short(v) for v in o]
    return o.replace(str(A)+'/', '').replace(str(A), '.') if isinstance(o, str) else o


put(W/'varied_4/work/reconstruction_tuned.pt', 'reconstruction_tuned.pt'); put(W/'plates-work/adaptive_real_life/selector.pt', 'adaptive_selector.pt'); put(W/'plates-work/adaptive_real_life/tables.json', 'adaptive_tables.json'); put(W/'plates-work/adaptive/tables.json', 'first_round_tables.json'); put(W/'varied_5/work/adaptive/tables.json', 'new_tables.json'); put(W/'varied_7/results/pattern.json', 'pattern.json'); put(W/'results/adaptive_real_life/up_to_70/lists.json', 'lists_to_70.json')
assert sha(ORIGINAL/'reconstruction_tuned.pt') == MODEL and sha(ORIGINAL/'adaptive_selector.pt') == SELECTOR
z = torch.load(ORIGINAL/'reconstruction_tuned.pt', map_location='cpu', weights_only=True); y = dict(z, settings=json.dumps(short(json.loads(z['settings']))), provenance=json.dumps(short(json.loads(z['provenance'])))); torch.save(y, OUT/'reconstruction_ai.pt'); q = torch.load(OUT/'reconstruction_ai.pt', map_location='cpu', weights_only=True)
assert all(torch.equal(q['model'][k], z['model'][k]) for k in z['model']) and all(torch.equal(q['start'][k], z['start'][k]) for k in z['start']) and q['scale'] == z['scale'] and q['model_config'] == z['model_config']
shutil.copy2(ORIGINAL/'adaptive_selector.pt', OUT/'adaptive_ai.pt'); info = read(W/'plates/dataset.json'); lists = read(ORIGINAL/'lists_to_70.json'); t = read(ORIGINAL/'adaptive_tables.json'); new = read(ORIGINAL/'new_tables.json')['fixed_list']; new70 = next(v for k, v in lists.items() if k == 'old')
speeds = {json.dumps(json.loads(l)['speeds'], sort_keys=True) for l in (W/'plates/plates.jsonl').read_text().splitlines()}; assert len(speeds) == 1; key = {json.loads(l)['healthy'] for l in (W/'plates/plates.jsonl').read_text().splitlines()}; assert len(key) == 1; key = key.pop()
import numpy as np; np.save(OUT/'healthy_signals.npy', np.nan_to_num(np.load(W/f'plates/healthy/{key}.npy')).astype(np.float64)*np.asarray(info['unit_v'])[np.asarray(__import__('reconstruction_ai.large.core', fromlist=['x']).FREQ)][:, None])          # in volts
shutil.copy2(W/f'plates/healthy/{key}.glue.npz', OUT/'healthy_glue.npz')
with np.load(A/'TRAXIS-extras/shared/healthy_response.npz') as z: np.savez(OUT/'filter.npz', frequency_hz=z['frequency_hz'], filter=z['filter'], burst_hz=z['burst_hz'], burst_filter=z['burst_filter'])
setup = dict(what='Everything the program needs beside the two AIs. Nothing here may be changed: the AIs were made with exactly these numbers.', plate_mm=[500, 500, 3.175], pzts_mm=dict(P1=[40, 40], P2=[250, 40], P3=[460, 40], P4=[460, 250], P5=[460, 460], P6=[250, 460], P7=[40, 460], P8=[40, 250]), usual_volts=info['unit_v'], frequencies_khz=info['frequencies_khz'], wave_speeds=json.loads(speeds.pop()),
             adaptive_tables=dict(rule=t['rule'], sensitivity=t['sensitivity'], change_level=t['change_level']), orders={'my pattern': read(ORIGINAL/'pattern.json')['list'], 'old fixed list': new70, 'new fixed list': new}, originals={p.name: sha(p) for p in sorted(ORIGINAL.iterdir())})
assert setup['orders']['old fixed list'][:30] == read(ORIGINAL/'first_round_tables.json')['fixed_list'][:30], 'the old list'
(OUT/'setup.json').write_text(json.dumps(setup, indent=1)); (OUT/'settings.json').write_text(json.dumps(json.loads(q['settings']), indent=1))
for p in OUT.iterdir():
    if p.is_file() and p.suffix != ".npy" and p.name != "first_guess_table.pt": assert b'/mnt/nvme' not in p.read_bytes(), p
for p in ('reconstruction_ai.pt',): import zipfile; assert not any(b'/mnt/nvme' in zipfile.ZipFile(OUT/p).read(n) for n in zipfile.ZipFile(OUT/p).namelist()), p
print('ok', sorted(p.name for p in OUT.iterdir()))
