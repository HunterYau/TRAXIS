"""Data package for another computer: copies everything the 510-plate run needs and GitHub does not hold, and writes the manifest (sizes, SHA256). Originals are only read.

  python -m examples.dsm_first500_package --maps <folder with thin_P1, thin_P2> --first500 <folder with walls, fits, shared, sample> --tables <outputs/dsm> --to <new folder>

An interrupted copy continues. Every copied file is read back afterwards by `plates510.py check`.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from examples import dsm_data as dd, dsm_dataset_plate as dp, dsm_dataset_run as dr


def copy(a, b):
    """Copies a to b and returns (bytes, SHA256 of what was read)."""
    h = hashlib.sha256(); n = 0; b.parent.mkdir(parents=True, exist_ok=True); t = Path(f'{b}.part'); w = None if b.exists() and b.stat().st_size == a.stat().st_size else open(t, 'wb')
    with open(a, 'rb') as f:
        while x := f.read(2**24):
            h.update(x); n += len(x)
            if w: w.write(x)
    if w: w.close(); os.replace(t, b)
    return n, h.hexdigest()


def main():
    p = argparse.ArgumentParser(); [p.add_argument(f'--{k}', type=Path, required=True) for k in ('maps', 'first500', 'tables', 'to')]; a = p.parse_args(); O = a.first500; S = json.loads((dd.RES/'F500_sample.json').read_text(encoding='utf-8'))['plates']; ok = [n for n, v in S.items() if v['accepted']]
    F = {f'maps/thin_{s}/{f}': a.maps/f'thin_{s}/{f}' for s in ('P1', 'P2') for f in ('records.npz', 'map_nodes.npz', 'map_by_node.npy')}
    F.update({f'tables/fits/{q.name}': q for q in sorted((a.tables/'fits_thin').glob('[PQ]*.npz'))}); F.update({f'tables/material/all_{k}.npy': a.tables/f'plate_fast/material/all_{k}.npy' for k in ('plane', 'flex')})
    mat = argparse.Namespace(k=__import__('numpy').load(dd.KIT/'tables/material/all_k.npy')); L = dp.wall_limits(mat)
    for n in ok:
        P = [dr.pt(q) for q in S[n]['defects']]; F[f'reference/{n}.npz'] = O/f'sample/{n}.npz'; names = [f'fits/x{u[0]:g}_y{u[1]:g}.npy' for u in P]+['walls/'+dp.wall_path('.', *dp.wall_class(u, v)[1:], L).name for u in P for v in P]
        for f in names: F[f] = O/f; F[f'{f}.json'] = O/f'{f}.json'
    F.update({f'shared/healthy_response.npz{e}': O/f'shared/healthy_response.npz{e}' for e in ('', '.json')}); old = json.loads((dd.RES/'healthy_maps.json').read_text(encoding='utf-8'))['files']; M = {}
    lost = [str(v) for v in F.values() if not v.exists()]
    if lost: raise SystemExit(f'missing: {lost}')
    print(len(F), 'files', sum(v.stat().st_size for v in F.values())/1e9, 'GB', flush=True)
    for f, s in F.items():
        n, h = copy(s, a.to/f); M[f] = {'from': 'package', 'bytes': n, 'sha256': h}; r = old.get(f[5:]) if f.startswith('maps/') else json.loads(Path(f'{s}.json').read_text(encoding='utf-8')) if f.startswith(('walls/', 'fits/', 'shared/')) and not f.endswith('.json') else None
        if r and (r['sha256'], r['bytes']) != (h, n): raise SystemExit(f'{s}: differs from its checksum on record')
        if n > 1e9: print(f, h, flush=True)
    for q in sorted((dd.KIT/'tables').rglob('*.np*')): b = q.read_bytes(); M[q.relative_to(dd.KIT).as_posix()] = {'from': 'repository', 'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
    t = {k: dict(files=sum(v['from'] == k for v in M.values()), bytes=sum(v['bytes'] for v in M.values() if v['from'] == k)) for k in ('package', 'repository')}; j = json.dumps(dict(what='input files of the 510-plate run; "repository": small tables that setup copies from the repository into this folder', totals=t, files=M), indent=1)
    for d in (a.to, dd.KIT): (d/'manifest.json').write_text(j, encoding='utf-8', newline='\n')
    if (dd.KIT/'README.md').exists(): shutil.copyfile(dd.KIT/'README.md', a.to/'README.md')
    print(json.dumps(t))


if __name__ == '__main__': main()
