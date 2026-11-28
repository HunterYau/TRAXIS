"""Predeclared matched-accuracy grid using exact discrete modal responses."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,solve_triangular
from examples.component_lts_accuracy import model
from examples.time_workload_component_check import pulse
from examples.gll_mass_temporal_remedies import analytic_trace
from examples.fourth_lts_component_study import metrics
from traxis.discrete_wave_reference import hann_discrete_trace
from traxis.fourth_lts_research import ME4Component,source_lift
from traxis.lts_configuration_research import ComponentSpectrum,stabilized_split_step


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    m=model(Path(__file__).resolve().parents[1]);sp=ComponentSpectrum(m.K,m.M,m.fine,max_ratio=8);A=sp.S;n=len(A);I=np.eye(n)
    lam,V=eigh(m.K,m.M);load=solve_triangular(sp.L,m.g,lower=True);probe=load/m.C;rows=[];cases=[]
    candidates=[('lf2',p,h) for p in (2,4,8) for h in (1.88,3.76,6.,9.4,18.8,37.6)]+[
        ('me4',p,h) for p in (1,2,4,8) for h in (18.8,28.2,37.6,42.3,47.,56.4,75.2)]
    for method,p,Hns in candidates:
        tick=time.perf_counter();H=Hns*1e-9;label=f'{method}-p{p}-H{Hns}'
        if method=='me4':
            c=ME4Component(A,m.fine,H,p);B=c.B;root=c.root;inverse=c.inverse_root;q,d=c.lifted(load)
        else:
            B=sp.matrix(H,p,.05);root=I;inverse=I;d=np.zeros(n);z=np.zeros(n)
            q=stabilized_split_step(z,z,H,p,lambda x:A@x,lambda x:A@(x*m.fine),load,nu=.05)
        C=root@B@inverse;e,U=eigh((C+C.T)/2);stable=bool(e[0]>0 and e[-1]<3.8)
        record=dict(label=label,method=method,ratio=p,H_ns=Hns,stable=stable,passes_existing_3p8_margin=stable,theoretically_stable=bool(e[0]>0 and e[-1]<4.),minimum=float(e[0]),maximum=float(e[-1]),
            physical_initialization_seconds=time.perf_counter()-tick)
        if stable:
            weights=(probe@inverse@U)*(U.T@root@q);stride=max(1,round(9.4/Hns));indices=np.arange(0,int(350e-6/H)+1,stride);t=indices*H
            for f in range(50000,300001,50000):
                y=hann_discrete_trace(e,weights,H,f,indices)+(probe@d)*pulse(f,t,0).real
                ref,_=analytic_trace(lam,V,-m.g[:,None],np.zeros((n,1)),np.ones((1,1)),m.g,np.zeros(1),m.C,f,t)
                rows.append(dict(label=label,method=method,ratio=p,H_ns=Hns,frequency_hz=f,native_observation_stride=stride,**metrics(y,ref[:,0],t,f)))
            record['worst_raw_error_percent']=max(r['raw_l2_error_percent'] for r in rows if r['label']==label)
        record['verification_wall_s']=time.perf_counter()-tick;cases.append(record)
        (out/'matched.json').write_text(json.dumps(dict(cases=cases,rows=rows,full_plate_simulations=0,scope='Exact discrete component response, native-node observations, no recurrence time marching'),indent=2)+'\n')
        print(label,'stable',stable,'worst',record.get('worst_raw_error_percent'),flush=True)

if __name__=='__main__':main()
