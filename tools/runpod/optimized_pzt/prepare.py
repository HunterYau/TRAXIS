"""Offline full-study source/plan package. No compute or network operations."""
import argparse,hashlib,io,json,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from tools.runpod.fourth_order.prepare import allowed
from tools.runpod.optimized_pzt.preflight import validate


def main():
    a=argparse.ArgumentParser(__doc__);a.add_argument('--roots',type=Path,nargs='+',required=True);a.add_argument('--destination',type=Path,required=True);p=a.parse_args()
    dest=p.destination.resolve();dest.relative_to(ROOT/'outputs')
    if dest.exists():raise FileExistsError('Use a new bundle folder')
    payload={};roots=[]
    for root in p.roots:
        root=root.resolve();relative=root.relative_to(ROOT);validate(root);roots.append(relative.as_posix())
        if json.loads((root/'status.json').read_text())['status']!='prepared':raise ValueError('Package only unstarted plans')
        for name in ('plan.json','status.json','SCHEDULE.txt'):payload[(relative/name).as_posix()]=(root/name).read_bytes()
    g=['git','-c','safe.directory='+ROOT.as_posix()]
    names=subprocess.check_output(g+['ls-files','-z','--cached','--others','--exclude-standard'],cwd=ROOT).decode().split('\0')
    for name in sorted(set(filter(None,names))):
        if not allowed(name):continue
        path=ROOT/name;path.resolve().relative_to(ROOT)
        if any(p.is_symlink() for p in (path,*path.parents)):raise ValueError('Linked input rejected')
        data=path.read_bytes()
        if path.suffix=='.sh':data=data.replace(b'\r\n',b'\n')
        if any(line.strip().startswith(b'-----BEGIN ') and b'PRIVATE KEY' in line for line in data.splitlines()):raise ValueError('Private key rejected')
        payload[name.replace('\\','/')]=data
    manifest=dict(files={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()},prepared_roots=roots,full_plate_runner_included=True,
        target='H100 PCIe 80 GB VRAM / 251 GB host RAM',simulations_started=0,pod_operations=0,old_outputs_included=False)
    dest.mkdir(parents=True,exist_ok=False);archive=dest/'traxis-optimized-pzt-full.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for name,data in [*payload.items(),('optimized-pzt-manifest.json',(json.dumps(manifest,indent=2)+'\n').encode())]:
            entry=tarfile.TarInfo('TRAXIS/'+name);entry.size=len(data);entry.mode=0o644;t.addfile(entry,io.BytesIO(data))
    with tarfile.open(archive) as t:
        for name,h in manifest['files'].items():
            if hashlib.sha256(t.extractfile('TRAXIS/'+name).read()).hexdigest()!=h:raise ValueError('Archive checksum verification failed')
    (dest/'transfer-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (dest/'SHA256SUMS').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,files=len(payload),verified=True,full_simulations_started=0),indent=2))

if __name__=='__main__':main()
