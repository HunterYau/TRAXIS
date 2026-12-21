"""Stage 3 manifest: SHA256, size and acceptance of every direct-simulation output in outputs/dsm/stage3
  python -m examples.dsm_stage3_manifest  -> docs/research-results/dsm/stage3/manifest.json"""
import hashlib
import json
from pathlib import Path

ROOT = Path('outputs/dsm/stage3'); OUT = Path('docs/research-results/dsm/stage3/manifest.json')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''): h.update(blk)
    return h.hexdigest()


if __name__ == '__main__':
    runs = {}
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir(): continue
        r = json.loads((d/'result.json').read_text()) if (d/'result.json').exists() else {}
        runs[d.name] = dict(result={k: r.get(k) for k in ('completed', 'accepted', 'max_residual', 'stability', 'peak_rss_gb', 'wall_s')},
                            files={f.name: dict(bytes=f.stat().st_size, sha256=sha(f)) for f in sorted(d.iterdir()) if f.is_file()})
        print(d.name, runs[d.name]['result'], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(note='Stage 3 direct simulations (outputs/dsm/stage3, gitignored); SHA256 of every file', runs=runs,
                                   all_accepted=all(v['result'].get('accepted') for v in runs.values())), indent=1))
