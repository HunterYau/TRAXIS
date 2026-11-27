"""Small free-body port-force moment and abrupt-source transient checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,solve
from traxis.pzt_component_research import body,CraigBampton


def trace(K,M,g,C,t,f=150000.):
    lam,V=eigh(K,M);largest=lam[-1];rigid=lam<1e-9*largest;projection=V.T@g
    if np.linalg.norm(projection[rigid])>1e-8*np.linalg.norm(projection):raise ArithmeticError('Port force is not self-equilibrated')
    lam=lam[~rigid];projection=projection[~rigid];omega=np.sqrt(lam);w=2*np.pi*f
    weight=-projection**2/(C*(lam-w*w));out=[]
    for first in range(0,len(t),256):
        x=t[first:first+256]
        out.extend(np.sin(w*x)*weight.sum()-np.sin(x[:,None]*omega)@(weight*w/omega))
    return np.array(out)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    c=body(Path(__file__).resolve().parents[1],rings=2,sides=16);t=np.linspace(0,2e-6,8001)
    reference=trace(c.Kopen,c.M,c.g,c.C,t);curvature=c.g@solve(c.M,c.g,assume_a='pos')/c.C;rows=[]
    for modes,degree,mass in [(24,None,False),(64,None,False),(24,8,False),(24,8,True)]:
        r=CraigBampton(c,modes,electrical_attachment=True,inertia_degree=degree,mass_attachment=mass)
        actual=trace(r.Kopen,r.M,r.g,r.C,t);cr=r.g@solve(r.M,r.g,assume_a='pos')/r.C
        row=dict(modes=modes,inertia_degree=degree,mass_attachment=mass,reduced_dofs=len(r.M),
            curvature_error_percent=float(100*abs(cr/curvature-1)))
        for span in (2e-9,20e-9,2e-6):
            select=t<=span;row[f'raw_error_percent_to_{span:g}s']=float(100*np.linalg.norm(actual[select]-reference[select])/np.linalg.norm(reference[select]))
        rows.append(row);print(row,flush=True)
    args.output.write_text(json.dumps(dict(rows=rows,scope='isolated open PZT with externally applied piezoelectric port-shaped mechanical force; not a voltage-driven open port or plate',full_plate_simulations=0),indent=2))
if __name__=='__main__':main()
