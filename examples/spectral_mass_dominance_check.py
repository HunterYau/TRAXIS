"""Small scalar PZT mass eigenvalue checks; no mechanics/time integration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import eigsh
from traxis.spectral_partial import component
from traxis.spectral_mass_research import gll_diagonal
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<1.5*2**30:raise MemoryError('Need 1.5 GiB component headroom')
    root=Path(__file__).resolve().parents[1]
    material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    rows=[]
    for rings in (6,8):
        tick=time.perf_counter();geo=DiskGeometry((.02,.02),.005,.0005,'top',1)
        d=component(geo,material,rings=rings,sectors=64,layers=1)
        dg=gll_diagonal(d.mesh,material.density_kg_m3);scale=sparse.diags(1/np.sqrt(dg))
        A=(scale@d.scalar_mass@scale).tocsr()
        record=dict(rings=rings,nodes=d.n,positive_gll_mass=bool(np.all(dg>0)))
        for label,which in [('minimum','SA'),('maximum','LA')]:
            val,vec=eigsh(A,k=1,which=which,tol=1e-10,maxiter=300,ncv=24,v0=np.random.default_rng(912).normal(size=d.n))
            residual=float(np.linalg.norm(A@vec[:,0]-val[0]*vec[:,0]))
            record[label]=float(val[0]);record[label+'_absolute_residual']=residual
            if residual>1e-8:raise ArithmeticError(record)
        record.update(seconds=time.perf_counter()-tick,qualification='Numerical scalar mass comparison only; not a certified full-system LTS bound')
        rows.append(record);print(json.dumps(record),flush=True)
    args.output.write_text(json.dumps(dict(cases=rows,full_plate_simulations=0),indent=2))
if __name__=='__main__':main()
