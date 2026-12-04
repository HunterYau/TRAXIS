"""Offline, credential-free source bundle. Never connects or executes remotely."""
import argparse,hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    files=[]
    for folder in ('traxis','examples','tests'):
        files.extend(p for p in (ROOT/folder).glob('*.py') if p.is_file() and not p.is_symlink())
    files.extend((ROOT/'configs').rglob('*.json'))
    files.extend([ROOT/'AGENTS.md'])
    files.extend(p for p in (ROOT/'offline/defect-h100').rglob('*') if p.is_file())
    files.extend(p for p in (ROOT/'docs/evidence/defect-launch-preparation').rglob('*') if p.is_file())
    files.extend([ROOT/'docs/defect-h100-launch-package.md'])
    archive=a.output/'traxis-defect-h100.tar.gz';manifest={}
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for file in sorted(set(files)):
            if not file.exists():raise FileNotFoundError(file)
            relative=file.relative_to(ROOT).as_posix()
            # Strict extensions and source directories; no .git, results,
            # environments, keys, credentials, binary caches or autostarters.
            if file.suffix not in ('.py','.json','.md','.txt','.sh','.ps1','.csv','.png','.pdf','.svg') and file.name!='Dockerfile':raise ValueError(('Unexpected bundle file',relative))
            data=file.read_bytes()
            if any((b'-----BEGIN '+kind+b' PRIVATE KEY-----') in data for kind in (b'OPENSSH',b'RSA',b'EC',b'ENCRYPTED')):raise ValueError(('Private key material detected; bundle refused',relative))
            manifest[relative]=hashlib.sha256(data).hexdigest();tar.add(file,arcname='TRAXIS/'+relative,recursive=False)
    (a.output/'bundle-sha256.json').write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=manifest,automatic_remote_execution=False),indent=2)+'\n')
    # Read-back checks every archived byte, not merely the tar directory.
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            rel=member.name.removeprefix('TRAXIS/')
            if not member.isfile() or hashlib.sha256(tar.extractfile(member).read()).hexdigest()!=manifest[rel]:raise ArithmeticError('Bundle read-back failed')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,files=len(manifest),verified=True,remote_operations=0),indent=2))
if __name__=='__main__':main()
