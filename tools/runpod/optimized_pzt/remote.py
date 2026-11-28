"""Explicit full-study launch; reuse verified export/download utilities only."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from tools.runpod.fourth_order.remote import alive,export,watch,study_root
from examples.optimized_pzt_convergence import save
from tools.runpod.quiet_watch import quiet_function


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('action',choices=['launch','status','export','watch']);p.add_argument('--root',type=Path,default=Path('outputs/simulation-runs/optimized-pzt-fixed-step-001'))
    p.add_argument('--python',type=Path,default=Path(sys.executable));p.add_argument('--reuse',type=Path,nargs='*',default=[]);p.add_argument('--allow-numerical-positivity',action='store_true')
    p.add_argument('--host');p.add_argument('--port',type=int);p.add_argument('--key',type=Path);p.add_argument('--known-hosts',type=Path)
    p.add_argument('--remote-project');p.add_argument('--remote-root',default='outputs/simulation-runs/optimized-pzt-fixed-step-001');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='watch':quiet_function(watch)(a);return
    root=study_root(a.root)
    if a.action=='export':print(json.dumps(export(root)));return
    if a.action=='status':
        path=root/'status.json';print(json.dumps(dict(status=json.loads(path.read_text()) if path.exists() else dict(status='not_started'),alive=alive(root))));return
    from tools.runpod.optimized_pzt.preflight import validate
    import psutil
    validate(root)
    if alive(root):raise RuntimeError('This study is already running')
    python=a.python.absolute()
    if not python.is_file():raise FileNotFoundError(python)
    command=[str(python),'-u','-m','examples.optimized_pzt_convergence','--run','--root',str(root)]
    if a.reuse:command+=['--reuse',*[str(p.absolute()) for p in a.reuse]]
    if a.allow_numerical_positivity:command+=['--allow-numerical-positivity']
    root.mkdir(parents=True,exist_ok=True)
    with (root/'scheduler.log').open('ab',buffering=0) as f:
        proc=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
            **(dict(start_new_session=True) if os.name!='nt' else dict(creationflags=subprocess.CREATE_NO_WINDOW)))
    save(root/'launcher.json',dict(pid=proc.pid,created_unix=psutil.Process(proc.pid).create_time(),pod_stop=False))
    print(json.dumps(dict(pid=proc.pid,debug_log=str(root/'scheduler.log'),pod_left_running=True)))

if __name__=='__main__':main()
