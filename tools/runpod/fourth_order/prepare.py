"""Offline source package; excludes old outputs, environments and credentials."""
import argparse,hashlib,io,json,subprocess,tarfile
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[3]
CODE_DIRS={'traxis','examples','tests','configs','docs','tools'}
TOP={'pyproject.toml','requirements-plots.txt','README.md','AGENTS.md','.gitattributes','.gitignore'}
FORBIDDEN={'.git','.venv','.venv-runpod','__pycache__','.ssh','.codex','.agents','.aws','cache'}


def digest(data):return hashlib.sha256(data).hexdigest()


def allowed(name):
    parts=Path(name).parts
    return bool(parts and not FORBIDDEN.intersection(parts) and not Path(name).name.startswith('.env')
        and Path(name).suffix not in ('.pem','.key','.pfx') and (parts[0] in CODE_DIRS or name in TOP))


def build(destination):
    destination=Path(destination).resolve();destination.relative_to((PROJECT/'outputs').resolve())
    if destination.exists():raise FileExistsError('Choose a new bundle folder; existing bundles are preserved')
    git=['git','-c','safe.directory='+PROJECT.as_posix()]
    names=subprocess.check_output(git+['ls-files','-z','--cached','--others','--exclude-standard'],cwd=PROJECT).decode().split('\0')
    payload={}
    for name in sorted(set(filter(None,names))):
        if not allowed(name):continue
        path=PROJECT/name;path.resolve().relative_to(PROJECT)
        if any(parent.is_symlink() for parent in (path,*path.parents)):raise ValueError('Linked source rejected')
        data=path.read_bytes()
        if path.suffix=='.sh':data=data.replace(b'\r\n',b'\n')
        if any(line.strip().startswith(b'-----BEGIN ') and b'PRIVATE KEY' in line for line in data.splitlines()):raise ValueError('Private key material rejected')
        payload[name.replace('\\','/')]=data
    required=['tools/runpod/fourth_order/run.sh','tools/runpod/fourth_order/setup.sh','configs/fourth-order-runpod.json','traxis/fourth_lts_research.py','traxis/gpu_fourth_lts_research.py']
    if any(p not in payload for p in required):raise ValueError('Incomplete source selection')
    manifest=dict(schema=1,files={n:digest(d) for n,d in payload.items()},
        git_head=subprocess.check_output(git+['rev-parse','HEAD'],cwd=PROJECT,text=True).strip(),
        scope='Bounded fourth-order validation and GPU-cost package, not full-plate execution',target_gpu='H100 PCIe 80 GB',target_host_ram_bytes=251000000000,
        dependencies='Pinned Linux CPython 3.12 / CuPy 14.2.0 / CUDA 12.9',
        excluded=['Old results and large outputs','Virtual environments and OS artifacts','Git internals and other worktrees','SSH keys/API credentials'],
        pod_operations=0,simulations_started=0)
    destination.mkdir(parents=True,exist_ok=False);archive=destination/'traxis-fourth-order-h100.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,data in [*payload.items(),('fourth-order-manifest.json',(json.dumps(manifest,indent=2)+'\n').encode())]:
            entry=tarfile.TarInfo('TRAXIS/'+name);entry.size=len(data);entry.mode=0o644;tar.addfile(entry,io.BytesIO(data))
    with tarfile.open(archive) as tar:
        for name,data in payload.items():
            if digest(tar.extractfile('TRAXIS/'+name).read())!=digest(data):raise ValueError('Archive verification failed')
    (destination/'transfer-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (destination/'SHA256SUMS').write_text(digest(archive.read_bytes())+'  '+archive.name+'\n',encoding='ascii')
    return dict(archive=str(archive),bytes=archive.stat().st_size,files=len(payload),checksums_passed=True,full_plate_simulations=0,pod_operations=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--destination',type=Path,required=True);a=p.parse_args();print(json.dumps(build(a.destination),indent=2))
