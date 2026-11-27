"""Independent random steps and small dense callback costs, not a simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
from examples.component_lts_accuracy import model
from traxis.lts_configuration_research import ComponentSpectrum,stabilized_split_step
from traxis.local_time import split_lf2_step

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    m=model(Path(__file__).resolve().parents[1]);s=ComponentSpectrum(m.K,m.M,m.fine,max_ratio=1)
    A=s.S;AP=A[:,m.fine];rng=np.random.default_rng(283);u=rng.normal(size=len(A));old=rng.normal(size=len(A));load=rng.normal(size=len(A));load[~m.fine]=0.;H=9.4e-9
    rows=[]
    for p in (2,3,4,8):
        full=lambda x:A@x;local=lambda x:AP@x[m.fine]
        legacy=lambda:split_lf2_step(old,u,H,p,full,local,m.fine,load,lambda _:1.,0.)
        improved=lambda:stabilized_split_step(old,u,H,p,full,local,load)
        error=float(np.linalg.norm(legacy()-improved())/np.linalg.norm(legacy()))
        if error>1e-12:raise ArithmeticError((p,error))
        measurements=[]
        for action in (legacy,improved):
            for _ in range(4):action()
            batches=[]
            for _ in range(3):
                start=time.perf_counter()
                for _ in range(100):action()
                batches.append((time.perf_counter()-start)/100)
            measurements.append(dict(median_seconds=float(np.median(batches)),samples_seconds=batches))
        rows.append(dict(ratio=p,old_local_actions=1 if p==2 else p,new_local_actions=p-1,full_actions=1,
            relative_step_error=error,old=measurements[0],delta=measurements[1],cpu_step_speedup=measurements[0]['median_seconds']/measurements[1]['median_seconds']))
    projection=[]
    for full_over_local in (1.,2.,4.,10.):
        for p in (2,3,4,8):
            cost=(full_over_local+p-1)/p;baseline=(full_over_local+1)/2
            projection.append(dict(ratio=p,full_over_local=full_over_local,ideal_speedup_at_same_fine_h=baseline/cost,
                qualification='Requires p*h coarse step to pass stability and accuracy; ignores setup/vector overhead'))
    args.output.write_text(json.dumps(dict(rows=rows,projections=projection,full_plate_simulations=0),indent=2));print(json.dumps(rows))
if __name__=='__main__':main()
