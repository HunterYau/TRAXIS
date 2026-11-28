"""Explicit launch/export and PC download watcher. Contains no pod API actions."""
import argparse,hashlib,json,os,re,shlex,subprocess,sys,tarfile,time
from datetime import datetime,timezone
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from study import save


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def study_root(path):
    root=Path(path).resolve();root.relative_to(PROJECT/'outputs');return root


def alive(root):
    import psutil
    owner=Path(root)/'launcher.json'
    if not owner.exists():return False
    r=json.loads(owner.read_text())
    try:p=psutil.Process(r['pid']);return p.status()!=psutil.STATUS_ZOMBIE and abs(p.create_time()-r['created_unix'])<1
    except psutil.NoSuchProcess:return False


def launch(root,python):
    import psutil
    root=study_root(root);root.mkdir(parents=True,exist_ok=True)
    if alive(root):raise RuntimeError('This queue is already running')
    from preflight import plan,verify_archive_sources
    plan()
    if not verify_archive_sources()['packaged_manifest_present']:raise ValueError('Use the verified package')
    python=Path(python).absolute()
    if not python.is_file():raise FileNotFoundError(python)
    # .absolute(), not .resolve(): preserve the Linux virtualenv symlink.
    args=[str(python),'-u',str(PROJECT/'tools/runpod/fourth_order/study.py'),'--run','--root',str(root)]
    with (root/'scheduler.log').open('ab',buffering=0) as f:
        proc=subprocess.Popen(args,cwd=PROJECT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
            **(dict(start_new_session=True) if os.name!='nt' else dict(creationflags=subprocess.CREATE_NO_WINDOW)))
    save(root/'launcher.json',dict(pid=proc.pid,created_unix=psutil.Process(proc.pid).create_time(),pod_stop=False))
    print(json.dumps(dict(pid=proc.pid,log=str(root/'scheduler.log'),pod_left_running=True)))


def export(root):
    root=study_root(root)
    if alive(root):raise RuntimeError('Wait for completion/interruption before a consistent export')
    state=json.loads((root/'status.json').read_text())
    if state['status'] not in ('completed','failed','interrupted'):raise ValueError('Queue status is not terminal')
    files=[p for p in root.rglob('*') if p.is_file() and 'cache' not in p.relative_to(root).as_posix().lower()]
    if any(p.is_symlink() for p in files):raise ValueError('Linked outputs rejected')
    manifest={p.relative_to(root).as_posix():sha(p) for p in files}
    digest=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    dest=PROJECT/'outputs/fourth-order-exports';dest.mkdir(parents=True,exist_ok=True);archive=dest/(digest+'.tar.gz')
    receipt=dest/(digest+'.json');save(receipt,manifest)
    if not archive.exists():
        with tarfile.open(archive,'w:gz') as t:
            for file in files:t.add(file,arcname='study/'+file.relative_to(root).as_posix(),recursive=False)
            t.add(receipt,arcname='download-sha256.json',recursive=False)
    return dict(archive=str(archive),sha256=sha(archive),files=len(files),pod_left_running=True)


def watch(a):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*',a.host or '') or not 1<=a.port<=65535:raise ValueError('Valid current TCP SSH endpoint required')
    if not re.fullmatch(r'/workspace/[A-Za-z0-9_-]+/TRAXIS',a.remote_project or ''):raise ValueError('Use an isolated /workspace/NAME/TRAXIS checkout')
    if not re.fullmatch(r'outputs/simulation-runs/[A-Za-z0-9_-]+',a.remote_root):raise ValueError('Invalid remote output root')
    output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=True)
    options=['-i',str(a.key.resolve(strict=True)),'-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(a.known_hosts.resolve(strict=True))]
    prefix='cd '+shlex.quote(a.remote_project)+' && .venv-runpod/bin/python tools/runpod/fourth_order/remote.py '
    def ssh(command):return subprocess.check_output(['ssh',*options,'-p',str(a.port),'root@'+a.host,command],text=True,timeout=300)
    while True:
        try:
            data=json.loads(ssh(prefix+'status --root '+shlex.quote(a.remote_root)))
            print(json.dumps(data),flush=True)
            if not data['alive'] and data['status'].get('status') in ('completed','failed','interrupted'):
                info=json.loads(ssh(prefix+'export --root '+shlex.quote(a.remote_root)))
                if not re.fullmatch(re.escape(a.remote_project)+r'/outputs/fourth-order-exports/[0-9a-f]{16}\.tar\.gz',info['archive']):raise ValueError('Unexpected archive path')
                dest=output/('fourth-order-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));dest.mkdir(exist_ok=False)
                local=dest/'results.tar.gz';subprocess.run(['scp',*options,'-P',str(a.port),'root@'+a.host+':'+info['archive'],str(local)],check=True,timeout=3600)
                if sha(local)!=info['sha256']:raise ValueError('Archive checksum mismatch')
                with tarfile.open(local) as t:
                    for member in t.getmembers():
                        (dest/member.name).resolve().relative_to(dest)
                        if not(member.isfile() or member.isdir()):raise ValueError('Link/special output rejected')
                    t.extractall(dest,filter='data')
                manifest=json.loads((dest/'download-sha256.json').read_text())
                for name,want in manifest.items():
                    file=(dest/'study'/name).resolve();file.relative_to(dest/'study')
                    if sha(file)!=want:raise ValueError('Output checksum mismatch: '+name)
                save(output/'download-verified.json',dict(destination=str(dest),files=len(manifest),pod_left_running=True))
                print('Results downloaded and verified. Pod left running. '+str(dest),flush=True);return
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
            print(type(exc).__name__+': waiting/retrying in 30 seconds; pod unchanged.',flush=True)
        time.sleep(30)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('action',choices=['launch','status','export','watch']);p.add_argument('--root',type=Path,default=Path('outputs/simulation-runs/fourth-order-h100-001'))
    p.add_argument('--python',type=Path,default=Path(sys.executable));p.add_argument('--host');p.add_argument('--port',type=int)
    p.add_argument('--key',type=Path);p.add_argument('--known-hosts',type=Path);p.add_argument('--remote-project');p.add_argument('--remote-root',default='outputs/simulation-runs/fourth-order-h100-001');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.action=='launch':launch(a.root,a.python)
    elif a.action=='export':print(json.dumps(export(a.root)))
    elif a.action=='watch':watch(a)
    else:
        root=study_root(a.root);path=root/'status.json'
        print(json.dumps(dict(status=json.loads(path.read_text()) if path.exists() else dict(status='not_started'),alive=alive(root))))

if __name__=='__main__':main()
