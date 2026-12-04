"""Independently rank four methods on a 6-mm bonded component, never a plate.

python -m examples.qualify_defect_methods --output outputs/... --phase spatial
python -m examples.qualify_defect_methods --output outputs/... --phase temporal
All comparisons retain full 350-us burst/ringdown records analytically.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse, gc, hashlib, json, time, threading
from pathlib import Path
import numpy as np
import psutil
from traxis.defect_method_qualification import (DiscreteBurst, matched_step, compare,
    difference, cpu_step_cost, bytes_owned, waveform)
from traxis.defect_modal_validation import ModalCoupon
from traxis.defect_workload_research import ThicknessSubspace
from traxis.fine_pzt_reduction_research import FineCoupledCMS, ProjectedExactComponent
from examples.defect_unified_gpu_audit import refined_small
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


class PeakMemory:
    def __enter__(self):
        self.process=psutil.Process();self.before=self.peak=self.process.memory_info().rss
        self.stop=threading.Event()
        def poll():
            while not self.stop.wait(.01):self.peak=max(self.peak,self.process.memory_info().rss)
        self.thread=threading.Thread(target=poll,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.peak=max(self.peak,self.process.memory_info().rss)
        self.stop.set();self.thread.join()
    def report(self):return dict(rss_before_bytes=self.before,peak_rss_bytes=self.peak,
                                  sampled_increment_bytes=max(0,self.peak-self.before))


def archive(path,records):
    arrays={}
    for (f,mode),record in records.items():
        for key,value in vars(record).items():arrays[f'{f}_{mode}_{key}']=value
    if path.exists():raise ValueError('Never overwrite an existing waveform archive')
    np.savez_compressed(path,**arrays)


def load(path):
    from types import SimpleNamespace
    with np.load(path) as z:
        return {(f,mode):SimpleNamespace(**{k[len(f'{f}_{mode}_'):]:z[k].item()
                   if z[k].ndim==0 else z[k] for k in z.files if k.startswith(f'{f}_{mode}_')})
                for f in FREQUENCIES for mode in ('S0','A0')}


def modal_records(modal):
    return {(f,mode):modal.coefficients(f,mode) for f in FREQUENCIES for mode in ('S0','A0')}


def metrics(out,name,reference,candidate):
    rows=[]
    for geometry in ('intact','recessed'):
        for key,a in reference[geometry].items():
            row=dict(geometry=geometry,frequency_hz=key[0],mode=key[1],**compare(a,candidate[geometry][key]))
            rows.append(row)
    for key in reference['intact']:
        a=difference(reference['intact'][key],reference['recessed'][key])
        b=difference(candidate['intact'][key],candidate['recessed'][key])
        rows.append(dict(geometry='defect_difference',frequency_hz=key[0],mode=key[1],**compare(a,b)))
    result=dict(name=name,rows=rows,worst_percent=max(r['error_percent'] for r in rows),
        worst_upper_percent=max(r['upper_percent'] for r in rows),
        preferred_pass=all(r['upper_percent']<.1 for r in rows),overall_pass=all(r['upper_percent']<1 for r in rows))
    save(out/f'{name}-errors.json',result)
    print('COMPLETE',name,'worst',result['worst_percent'],'upper',result['worst_upper_percent'],flush=True)
    return result


def spatial(out):
    records={}; setup={}; models={}; modal={}; costs={}; details={}
    for geometry in ('intact','recessed'):
        tick=time.perf_counter()
        with PeakMemory() as mem:model=refined_small(geometry)
        models[geometry]=model
        assembly=dict(seconds=time.perf_counter()-tick,**mem.report(),physical_dofs=model.nd)
        if model.nd>2200:raise MemoryError('This study only permits bounded component models')
        specs=[('exact',None),('hp3',3),('hp5',5),('hp7',7)]
        specs += [(f'pzt{degree}',degree) for degree in (2,3,4,5,6)]
        for name,degree in specs:
            done=out/f'{geometry}-{name}.json';path=out/f'{geometry}-{name}.npz'
            if done.exists() and path.exists():
                records[geometry,name]=load(path);setup[geometry,name]=json.loads(done.read_bytes());continue
            print('SETUP',geometry,name,flush=True);tick=time.perf_counter()
            with PeakMemory() as mem:
                if name.startswith('pzt'):
                    op=FineCoupledCMS(model,degree=degree,full_static=True,
                                      cache=out/f'basis-{geometry}-{name}')
                else:op=ProjectedExactComponent(model,host_degree=degree)
            prep=time.perf_counter()-tick
            tick=time.perf_counter();oracle=ModalCoupon(model,op.r);qualification_setup=time.perf_counter()-tick
            values=modal_records(oracle);archive(path,values)
            timing=cpu_step_cost(op)
            memory=bytes_owned(op)
            data=dict(name=name,geometry=geometry,assembly=assembly,preprocessing_s=prep,
                verification_eigensystem_s=qualification_setup,verification_not_runtime=True,
                dofs=op.n,ordinary_stable_step_s=2/oracle.omega[-1],
                resident_numeric_storage_bytes=memory,memory=mem.report(),cpu=timing,
                report=op.report,retained_contact=True,consistent_mass=True,all_electrical_dofs=True)
            save(done,data);records[geometry,name]=values;setup[geometry,name]=data
            if name=='exact':
                modal[geometry]=oracle;costs[geometry]=timing
            del op,oracle;gc.collect()
    summary=[]
    refs={g:records[g,'exact'] for g in ('intact','recessed')}
    for name in ('hp3','hp5','hp7','pzt2','pzt3','pzt4','pzt5','pzt6'):
        entry=metrics(out,name,refs,{g:records[g,name] for g in refs})
        entry['per_geometry']={}
        for g in refs:
            a=setup[g,'exact'];b=setup[g,name]
            entry['per_geometry'][g]=dict(reference=a,candidate=b,
                measured_step_speedup=a['cpu']['step_median_s']/b['cpu']['step_median_s'],
                same_step_execution_only=True)
        summary.append(entry)
    save(out/'spatial-summary.json',dict(candidates=summary,scope='6-mm component, coarser in-plane than frozen fine mesh',
        all_modes=True,recording_s=350e-6,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


def temporal(out):
    refs={g:load(out/f'{g}-exact.npz') for g in ('intact','recessed')}
    models={};oracles={};ops={};report={};cpu={}
    for g in refs:
        model=refined_small(g);models[g]=model;tick=time.perf_counter()
        op=ProjectedExactComponent(model);prep=time.perf_counter()-tick
        oracle=ModalCoupon(model,op.r);oracles[g]=oracle;ops[g]=op
        report[g]=dict(preprocessing_s=prep,dofs=op.n,resident_numeric_storage_bytes=bytes_owned(op))
    # First boundary of the connected scalar stability interval (0, cutoff).
    # For P=I every physical eigenmode is filtered by the same polynomial.
    from numpy.polynomial import Polynomial
    from traxis.fourth_lts_research import cheb4_coefficients
    choices=[('lf2',2),('fourth',2)]+[('cheb4',s) for s in (3,4,6,8)]
    summary=[]
    for method,stages in choices:
        tick=time.perf_counter();x=Polynomial([0.,1.])
        coeff=(0.,) if method=='lf2' else ((1/12,) if method=='fourth' else cheb4_coefficients(stages))
        poly=x-x*x*Polynomial(coeff)
        roots=np.r_[poly.roots(),(poly-4).roots()]
        roots=[float(z.real) for z in roots if abs(z.imag)<1e-7 and z.real>1e-6]
        boundary=min(roots);cutoff=min(np.sqrt(boundary)/o.omega[-1] for o in oracles.values())
        root_prep=time.perf_counter()-tick
        for g in refs:cpu[g,method,stages]=cpu_step_cost(ops[g],method,stages)
        for fraction in (.6,.85,.98):
            H=matched_step(cutoff*fraction);name=f'{method}-{stages}-{fraction}'
            if (out/f'{name}-summary.json').exists():
                summary.append(json.loads((out/f'{name}-summary.json').read_bytes()));continue
            print('TEMPORAL',name,'H ns',H*1e9,flush=True)
            candidate={};certificates={}
            for g,oracle in oracles.items():
                disc=DiscreteBurst(oracle,H,method,stages)
                if not disc.stable:raise ArithmeticError('Polynomial bound failed on actual spectrum')
                candidate[g]={(f,m):disc.coefficients(f,m) for f in FREQUENCIES for m in ('S0','A0')}
                certificates[g]=disc.report
                path=out/f'{g}-{name}.npz'
                if not path.exists():archive(path,candidate[g])
            entry=metrics(out,name,refs,candidate)
            entry.update(H_s=H,method=method,stages=stages,stability=certificates,
                scalar_connected_stability_limit_s=cutoff,stability_bound_setup_s=root_prep,
                per_geometry={g:dict(cpu=cpu[g,method,stages],setup=report[g],
                    measured_cpu_ms_per_simulated_us=cpu[g,method,stages]['step_median_s']/H*.001)
                    for g in refs},region='P=I; no regional speedup assumed')
            save(out/f'{name}-summary.json',entry);summary.append(entry)
        del candidate;gc.collect()
    save(out/'temporal-summary.json',dict(candidates=summary,all_modes=True,recording_s=350e-6,
        source='Unfitted theoretical S0/A0 prescribed motion, five-cycle Hann burst; exact force derivatives',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['spatial','temporal'],required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    if psutil.virtual_memory().available<1.2*2**30:raise MemoryError('Component plan needs 1.2 GiB free RAM')
    out.mkdir(parents=True,exist_ok=True)
    provenance={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__).resolve(),ROOT/'traxis/defect_method_qualification.py')}
    previous=out/'qualification-source.json'
    if previous.exists() and json.loads(previous.read_bytes())!=provenance:
        raise ValueError('Qualification source changed; preserve previous output and use a new directory')
    save(previous,provenance)
    tick=time.perf_counter();spatial(out) if a.phase=='spatial' else temporal(out)
    print('PHASE DONE',a.phase,time.perf_counter()-tick,'seconds',flush=True)


if __name__=='__main__':main()
