"""Credential-free verified OFFLINE bundle; never uploads, connects or runs."""
import argparse,hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);archive=a.output/'traxis-defect-optimized.tar.gz'
    if archive.exists():raise FileExistsError('Preserve existing bundle; use a new output folder')
    files=[]
    for folder in ('traxis','examples','tests'):files.extend(p for p in (ROOT/folder).glob('*.py') if p.is_file() and not p.is_symlink())
    files.extend((ROOT/'configs').rglob('*.json'));files.append(ROOT/'AGENTS.md')
    for folder in ('offline/defect-h100','offline/defect-optimized','docs/evidence/defect-launch-preparation','docs/evidence/defect-acceleration-v2'):files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and not p.is_symlink())
    files.extend([ROOT/'docs/defect-h100-launch-package.md',ROOT/'docs/defect-acceleration-v2.md']);manifest={}
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for p in sorted(set(files)):
            if p.suffix not in ('.py','.json','.md','.txt','.sh','.ps1','.csv','.png','.pdf','.svg') and p.name!='Dockerfile':raise ValueError(('Unexpected archive file',p))
            data=p.read_bytes()
            if any(b'-----BEGIN '+k+b' PRIVATE KEY-----' in data for k in (b'OPENSSH',b'RSA',b'EC',b'ENCRYPTED')):raise ValueError('Private key detected; bundle refused')
            rel=p.relative_to(ROOT).as_posix();manifest[rel]=hashlib.sha256(data).hexdigest();tar.add(p,arcname='TRAXIS/'+rel,recursive=False)
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            if not m.isfile() or hashlib.sha256(tar.extractfile(m).read()).hexdigest()!=manifest[m.name.removeprefix('TRAXIS/')]:raise ArithmeticError('Archive byte verification failed')
    report=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=manifest,automatic_remote_execution=False,launch_inactive=True)
    (a.output/'bundle-sha256.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,files=len(manifest),verified=True,remote_operations=0),indent=2))

if __name__=='__main__':main()
