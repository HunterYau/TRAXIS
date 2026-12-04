"""Sequential, checkpointed LOCAL component qualification, never RunPod.

Fresh subprocesses release verification factors between jobs on the 16-GB PC.
The selected PZT-only basis is qualified before any performance recommendation.
GPU timing is launched separately after this CPU verification queue finishes.
"""
import argparse,json,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',default='modal32',choices=['modal32','responseMHz','enriched16','enriched32'])
    p.add_argument('--tighten-charge',type=int,choices=[1536,2048])
    a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);logs=out/'logs';logs.mkdir(exist_ok=True)
    common=['--output',str(out)];jobs=[]
    for g in ('intact','recessed'):
        jobs.append((f'voltage-{g}-{a.variant}','examples.qualify_fine_pzt_modes',common+['--geometry',g,'--variant',a.variant,'--modes','2048']))
    jobs.append(('voltage-comparison','examples.qualify_fine_pzt_modes',common+['--phase','compare','--variant',a.variant,'--modes','2048']))
    for v in ('reference',a.variant):
        for g in ('intact','recessed'):
            jobs.append((f'charge-{g}-{v}','examples.qualify_fine_pzt_charge',common+['--geometry',g,'--variant',v]))
    jobs.append(('charge-comparison','examples.qualify_fine_pzt_charge',common+['--compare','--variant',a.variant]))
    for g in ('intact','recessed'):
        jobs.append((f'ports-{g}-{a.variant}','examples.qualify_fine_pzt_ports',common+['--geometry',g,'--variant',a.variant]))
    if a.tighten_charge:
        jobs=[]
        for v in ('reference',a.variant):
            for g in ('intact','recessed'):
                jobs.append((f'charge-{g}-{v}-{a.tighten_charge}','examples.qualify_fine_pzt_charge',common+
                    ['--geometry',g,'--variant',v,'--modes',str(a.tighten_charge),'--frequencies','100000','150000','200000']))
        jobs.append(('charge-comparison','examples.qualify_fine_pzt_charge',common+
            ['--compare','--variant',a.variant,'--modes',str(a.tighten_charge)]))
    state=dict(variant=a.variant,jobs=[dict(name=n,module=m,args=args,status='pending') for n,m,args in jobs],
               full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    suffix='' if not a.tighten_charge else f'-charge{a.tighten_charge}'
    status=out/f'schedule-{a.variant}{suffix}.json';start=time.perf_counter()
    if status.exists():shutil.copy2(status,status.with_name(status.stem+f'-attempt-{time.time_ns()}.json'))
    for j,(name,module,args) in enumerate(jobs):
        state['current_job']=j;state['jobs'][j]['status']='running';status.write_text(json.dumps(state,indent=2)+'\n')
        print('LOCAL COMPONENT QUALIFICATION',j+1,'/',len(jobs),name,flush=True)
        code='import sys,runpy;sys.path.insert(0,'+repr(str(ROOT))+');sys.argv='+repr([name,*args])+';runpy.run_module('+repr(module)+",run_name='__main__')"
        tick=time.perf_counter()
        with (logs/f'{name}-{int(time.time())}.txt').open('w',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,'-c',code],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                   text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            state['child_pid']=child.pid;status.write_text(json.dumps(state,indent=2)+'\n')
            for line in child.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            result=child.wait()
        state['jobs'][j].update(status='complete' if result==0 else 'failed',returncode=result,wall_s=time.perf_counter()-tick)
        state['total_wall_s']=time.perf_counter()-start;status.write_text(json.dumps(state,indent=2)+'\n')
        if result:raise SystemExit(result)
        if name=='voltage-comparison':
            report=json.loads((out/f'comparison-{a.variant}-2048.json').read_bytes())
            if not report['preferred_pass']:
                state['acceptance']='voltage failed preferred 0.1%; no recommendation';status.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(2)
        # A weak charge observable is retained and flagged even on a failed
        # gate, allowing the requested interface diagnostics to finish.
    state['status']='CPU qualification queue complete';state['total_wall_s']=time.perf_counter()-start
    status.write_text(json.dumps(state,indent=2)+'\n')
    print('CPU component qualification queue complete',flush=True)


if __name__=='__main__':main()
