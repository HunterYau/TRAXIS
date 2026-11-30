"""Tiny paired defect/intact LF2 test, calling the unchanged production recurrence.

Full generalized eigenbasis supplies independent, exact sinusoidal-startup
traces. No reduced modes, fitted phase, spatial filtering or full plate runs.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh,solve
from scipy.sparse.csgraph import connected_components
from traxis.config import Plate,CircularRecess,Material
from traxis.recess_hex import make_recess_mesh
from traxis.defect_accuracy import assemble_reference
from traxis.defect_piezo_research import make_component,CoupledDefectReference
from traxis.local_time import lf2_step
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_audit import ROOT,save,FREQUENCIES


def prepare(defective,component):
    plate=Plate(.012,.012,.003175);recess=CircularRecess(.006,.006,.002,.0012)
    mesh=make_recess_mesh(plate,recess,1,geometry_order=1,defective=defective)
    host=assemble_reference(mesh,Material(),gll=True)
    model=CoupledDefectReference(host,component,[(.0025,.006),(.0095,.006)])
    ns=len(mesh.points_m);xyz=mesh.points_m;edge=np.flatnonzero((xyz[:,0]<1e-12)|(xyz[:,0]>.012-1e-12)|
        (xyz[:,1]<1e-12)|(xyz[:,1]>.012-1e-12))
    fixed=np.concatenate([edge+c*ns for c in range(3)]);free=np.setdiff1d(np.arange(model.ndof),fixed)
    g=model.g[free];m=model.m[free][:,free].toarray()
    k=model.k[free][:,free].toarray()+np.outer(g[:,1],g[:,1])/model.cap[1]
    a=solve(m,k,assume_a='pos');load=solve(m,-g[:,0],assume_a='pos')
    lam,v=eigh(k,m)
    if lam.min()<=0:raise ArithmeticError('Clamped component is not positive definite')
    # Close the source/contact/defect selection over COMPLETE mass blocks.
    _,labels=connected_components(sparse.csr_matrix(m!=0),directed=False)
    seed=abs(load)>np.max(abs(load))*1e-14
    fine=np.isin(labels,np.unique(labels[seed]))
    commutator=m*fine[None,:]-fine[:,None]*m
    closure=float(np.linalg.norm(commutator)/np.linalg.norm(m))
    if closure>1e-12 or np.max(abs(load[~fine]),initial=0)>1e-12*np.linalg.norm(load):
        raise ArithmeticError('Fine projection violates mass closure or source support')
    return dict(k=k,m=m,a=a,load=load,lam=lam,v=v,fine=fine,
        projection=v.T@(-g[:,0]),observation=(g[:,1]@v)/model.cap[1],observation_vector=g[:,1]/model.cap[1],
        mass_closure_relative=closure,ndof=len(free),fine_dofs=int(fine.sum()),
        central_difference_limit_s=float(2/np.sqrt(lam.max())))


def exact(model,w,t):
    omega=np.sqrt(model['lam']);den=model['lam']-w*w
    if np.min(abs(den)/model['lam'])<1e-10:
        raise ArithmeticError('Sinusoidal exact reference is too close to a component resonance')
    return model['projection'][:,None]*(np.sin(w*t)[None,:]-(w/omega)[:,None]*np.sin(omega[:,None]*t))/den[:,None]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'outputs') or output.exists():raise ValueError('Use a new outputs directory')
    output.mkdir(parents=True);start=time.perf_counter()
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=make_component(DiskGeometry((0.,0.),.0012,.0002,'top',1),material,sectors=4)
    models=[prepare(False,component),prepare(True,component)];rows=[];spectra=[]
    for h in (9.4e-9,4.7e-9,2.35e-9):
        steps=int(np.ceil(2e-6/h));H=2e-6/steps;t=np.arange(steps+1)*H
        stable=True
        for j,model in enumerate(models):
            a,p=model['a'],model['fine'];effective=a-H*H/16*(a*p[None,:])@a
            keff=model['m']@effective;asym=np.linalg.norm(keff-keff.T)/np.linalg.norm(keff)
            if asym>1e-10:raise ArithmeticError('LTS effective operator is not mass self-adjoint')
            eigenvalues=eigh((keff+keff.T)/2,model['m'],eigvals_only=True)*H*H
            passed=bool(eigenvalues.min()>=-1e-12 and eigenvalues.max()<4)
            stable &= passed
            spectra.append(dict(defective=bool(j),H_s=H,h_s=H/2,passed=passed,
                minimum_H2_eigenvalue=float(eigenvalues.min()),maximum_H2_eigenvalue=float(eigenvalues.max()),
                mass_self_adjoint_relative_error=float(asym),**{k:model[k] for k in
                    ('mass_closure_relative','ndof','fine_dofs','central_difference_limit_s')}))
        if not stable:continue
        for f in FREQUENCIES:
            w=2*np.pi*f;traces=[];truths=[]
            for model in models:
                modal=exact(model,w,t);truth=model['observation']@modal
                previous=np.zeros(model['ndof']);current=model['v']@modal[:,1]
                observation=model['observation_vector']
                trace=np.zeros(len(t));trace[1]=observation@current
                a=model['a'];local=a*model['fine'][None,:]
                for j in range(1,steps):
                    following=lf2_step(previous,current,H,2,lambda x:a@x,lambda x:local@x,
                        model['fine'],model['load'],lambda time:np.sin(w*time),t[j])
                    trace[j+1]=observation@following;previous,current=current,following
                truths.append(truth);traces.append(trace)
            delta=traces[1]-traces[0];exact_delta=truths[1]-truths[0]
            rows.append(dict(frequency_hz=f,H_s=H,h_s=H/2,steps=steps,
                intact_voltage_relative_percent=float(100*np.linalg.norm(traces[0]-truths[0])/np.linalg.norm(truths[0])),
                defect_voltage_relative_percent=float(100*np.linalg.norm(traces[1]-truths[1])/np.linalg.norm(truths[1])),
                defect_difference_relative_percent=float(100*np.linalg.norm(delta-exact_delta)/np.linalg.norm(exact_delta)),
                defect_difference_absolute_rms_v=float(np.linalg.norm(delta-exact_delta)/np.sqrt(len(t)))))
            np.savez_compressed(output/f'{f//1000}khz-{H*1e9:.4f}ns.npz',time_s=t,
                intact_voltage_v=traces[0],defect_voltage_v=traces[1],exact_intact_voltage_v=truths[0],exact_defect_voltage_v=truths[1])
        save(output/'temporal-defect.json',dict(stability=spectra,records=rows))
        print(f'Tiny defect LF2 check H={H*1e9:.4f} ns complete',flush=True)
    save(output/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,
        scope='2 us tiny Q1 faceted host, Q2 bodies, clamped sides; exact startup at first step isolates recurrence error. Not production mesh/geometry validation.',
        frequency_hz=FREQUENCIES,all_requested_steps_stable=all(r['passed'] for r in spectra),
        full_plate_simulations=0,production_lts_modified=False))


if __name__=='__main__':main()
