"""Verify copied results without contacting the pod or changing any files."""
import argparse,json
from pathlib import Path
from examples.defect_h100_study import sha


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--directory',type=Path,required=True);a=p.parse_args();root=a.directory.resolve()
    manifest=json.loads((root/'results-manifest.json').read_bytes());bad=[]
    for name,info in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:bad.append(name)
    if bad:raise ArithmeticError(('Archive verification failed',bad))
    print(f"Verified {len(manifest['files'])} result files; no remote or pod lifecycle operations")
if __name__=='__main__':main()
