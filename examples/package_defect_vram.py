"""Build/byte-verify an OFFLINE archive; no upload, network or execution."""
import argparse,hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);archive=a.output/'traxis-defect-vram-candidate.tar.gz'
    if archive.exists():raise FileExistsError('Preserve existing bundle; choose a new output folder')
    files=[]
    for folder in ('traxis','examples','tests'):files.extend(p for p in (ROOT/folder).glob('*.py') if p.is_file() and not p.is_symlink())
    files.extend((ROOT/'configs').rglob('*.json'));files.append(ROOT/'AGENTS.md')
    for folder in ('offline/defect-h100','offline/defect-optimized','offline/defect-targeted','offline/defect-structured-mass','offline/defect-regional','docs/evidence/defect-regional-performance','docs/evidence/defect-overhead-performance','offline/defect-overhead','offline/defect-throughput','docs/evidence/defect-throughput-qualification','offline/defect-vram','docs/evidence/defect-vram-tradeoffs','docs/evidence/defect-mass-algorithms','docs/evidence/defect-launch-preparation','docs/evidence/defect-acceleration-v2','docs/evidence/defect-targeted-performance'):files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and not p.is_symlink())
    for folder in ('docs/evidence/defect-reflection-fix','docs/evidence/defect-deep-launch-audit'):files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and not p.is_symlink())
    files.extend(ROOT/'docs'/name for name in ('defect-h100-launch-package.md','defect-acceleration-v2.md','defect-targeted-performance.md','defect-mass-algorithms.md','defect-regional-performance.md','defect-overhead-performance.md','defect-throughput-qualification.md','defect-vram-tradeoffs.md','defect-reflection-matching-fix.md','defect-deep-launch-audit.md','defect-json-reporting-fix.md'));manifest={}
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for p in sorted(set(files)):
            if p.is_symlink() or not p.resolve().is_relative_to(ROOT):raise ValueError('Archive path escape')
            if p.suffix not in ('.py','.json','.md','.txt','.sh','.ps1','.csv','.png','.pdf','.svg') and p.name!='Dockerfile':raise ValueError(('Unexpected file',p))
            data=p.read_bytes()
            if any(b'-----BEGIN '+k+b' PRIVATE KEY-----' in data for k in (b'OPENSSH',b'RSA',b'EC',b'ENCRYPTED')):raise ValueError('Private key detected')
            rel=p.relative_to(ROOT).as_posix();manifest[rel]=hashlib.sha256(data).hexdigest();tar.add(p,arcname='TRAXIS/'+rel,recursive=False)
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            if not m.isfile() or hashlib.sha256(tar.extractfile(m).read()).hexdigest()!=manifest[m.name.removeprefix('TRAXIS/')]:raise ArithmeticError('Archive verification failed')
    result=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=manifest,automatic_remote_execution=False,launch_inactive=True);(a.output/'bundle-sha256.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(archive=str(archive),files=len(manifest),bytes=archive.stat().st_size,verified=True,remote_operations=0),indent=2))

if __name__=='__main__':main()
