"""Resumable bounded validation queue. No full-plate or pod lifecycle operations."""
import argparse,hashlib,json,os,subprocess,sys,time,unittest
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(Path(__file__).parent))
from preflight import plan,verify_archive_sources,check_gpu
from summary import collect


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');tmp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def completed(folder,signature):
    p=Path(folder)/'completed.json'
    if not p.exists():return False
    r=json.loads(p.read_text())
    if r.get('signature')!=signature:return False
    if not r.get('files'):return False
    for name,want in r['files'].items():
        file=(Path(folder)/name).resolve()
        try:file.relative_to(Path(folder).resolve().parents[1])
        except ValueError:raise ValueError('Task receipt escapes the study directory')
        if not file.is_file() or sha(file)!=want:return False
    return True


def command(task,root):
    result=[sys.executable,'-u',str(PROJECT/'tools/runpod/fourth_order/entry.py'),task['script'],*task.get('args',[]),'--output',str(root/task['output'])]
    if task['script']=='examples/fourth_lts_gpu_cost.py':result+=['--local-cuda-root',str(PROJECT)]
    return result


def run(root):
    p=plan();proof=verify_archive_sources();root=Path(root).resolve();root.relative_to(PROJECT/'outputs')
    if not proof['packaged_manifest_present']:raise ValueError('Run the verified packaged checkout, not an untracked source copy')
    root.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256(json.dumps(dict(plan=p,sources=proof,manifest=sha(PROJECT/'fourth-order-manifest.json') if (PROJECT/'fourth-order-manifest.json').exists() else 'unpackaged'),sort_keys=True).encode()).hexdigest()
    gpu=check_gpu(p);save(root/'preflight.json',gpu);tick=time.perf_counter()
    state=dict(status='running',scope=p['scope'],full_plate_simulations=0,pod_lifecycle_actions=False,total_tasks=len(p['queue']))
    log=root/'console.log';prior=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
    before=prior.get('total_elapsed_seconds',0.)
    def event(**extra):
        state.update(extra,total_elapsed_seconds=before+time.perf_counter()-tick)
        state['stopwatch']=time.strftime('%H:%M:%S',time.gmtime(state['total_elapsed_seconds']))
        save(root/'status.json',state)
        with log.open('a',encoding='utf-8') as f:f.write(json.dumps(state)+'\n')
        print(json.dumps(state),flush=True)
    process=None
    try:
        for i,task in enumerate(p['queue']):
            folder=root/'tasks'/task['id'];folder.mkdir(parents=True,exist_ok=True)
            if completed(folder,identity):event(task=task['id'],phase='reused_completed',tasks_completed=i+1,percent=100*(i+1)/len(p['queue']));continue
            event(task=task['id'],phase='component_check',tasks_completed=i,percent=100*i/len(p['queue']),task_started_unix=time.time())
            save(folder/'attempt.json',dict(signature=identity,status='running',started_unix=time.time()))
            task_tick=time.perf_counter();env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS=str(p['cpu_threads']),OMP_NUM_THREADS=str(p['cpu_threads']))
            # No shell interpolation; persistent logs survive SSH/Codex closure.
            with (folder/'worker.log').open('a',encoding='utf-8') as stream:
                process=subprocess.Popen(command(task,root),cwd=PROJECT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                save(folder/'process.json',dict(pid=process.pid))
                for j,line in enumerate(process.stdout):
                    stream.write(line);stream.flush();print(line.rstrip(),flush=True)
                    # Percentage is task-queue progress, never plate timestep progress.
                    event(last_output=line.strip()[-600:],task_elapsed_seconds=time.perf_counter()-task_tick,
                        percent=100*(i+min(.99,(j+1)/task['expected_progress_lines']))/len(p['queue']))
                code=process.wait()
            if code:raise RuntimeError(f"{task['id']} exited {code}; inspect {folder/'worker.log'}. Completed tasks remain saved.")
            result_dir=root/task['output']
            # Receipts may reference sibling output directories; validated containment.
            files={os.path.relpath(path,folder):sha(path) for path in result_dir.rglob('*') if path.is_file() and 'cache' not in str(path).lower()}
            save(folder/'completed.json',dict(signature=identity,seconds=time.perf_counter()-task_tick,files=files))
            event(tasks_completed=i+1,percent=100*(i+1)/len(p['queue']))
        suite=unittest.defaultTestLoader.discover(str(PROJECT/'tests'),pattern='test_fourth_lts_research.py')
        with (root/'tests.log').open('w',encoding='utf-8') as stream:r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        save(root/'tests.json',dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped)))
        if not r.wasSuccessful():raise RuntimeError('Component regression tests failed')
        collect(root);event(status='completed',phase='results_saved',percent=100.,pod_left_running=True)
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        try:collect(root)
        except Exception as report_error:state['report_error']=str(report_error)
        event(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',phase='stopped_after_failure',error=str(exc),pod_left_running=True)
        raise


def main():
    a=argparse.ArgumentParser(__doc__);a.add_argument('--root',type=Path,default=Path('outputs/simulation-runs/fourth-order-h100-001'));a.add_argument('--run',action='store_true');args=a.parse_args()
    if not args.run:
        print(json.dumps(dict(prepared=True,plan=plan(),commands=[command(t,args.root) for t in plan()['queue']],full_simulations_started=0),indent=2));return
    run(args.root)

if __name__=='__main__':main()
