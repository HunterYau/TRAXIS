"""Small oversampled response-dependent interface reduction, all forces kept.

Builds a trace space from local equation transfer operators, not recordings.
Then reduces the SHARED host/PZT trace consistently. Tests unseen geometry
and held-out frequencies, including omitted-port constraint reactions.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky,solve_triangular,svd
from scipy.sparse.linalg import splu
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error
from traxis.defect_workload_research import prescribed_profile


def data(model):
    fixed=model.boundary_indices()[-1];free=np.setdiff1d(np.arange(model.nd),fixed)
    _,outer,additional,_=model.boundary_indices();outer=np.setdiff1d(outer,additional)
    d=splu(model.di);b=model.bi.toarray();k=model.k+sparse.csr_matrix(b@d.solve(b.T)+np.outer(model.g,model.g)/model.cap)
    n=len(model.body.points_m);low=np.flatnonzero(abs(model.body.points_m[:,2])<1e-14)
    trace=model.t[np.r_[low,low+n,low+2*n]][:,free].tocsr();trace=trace[np.diff(trace.indptr)>0]
    if not np.all(np.diff(trace.indptr)==1) or not np.all(trace.data==1.):raise ValueError('Small nested trace must be nodal')
    ports=trace.indices.copy();return free,outer,k.tocsc(),ports


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);model=fixture('intact',True);free,outer,k,ports=data(model)
    w=model.m[free][:,free][ports][:,ports].toarray();l=cholesky(w,lower=True);transfers=[];tick=time.perf_counter()
    for f in FREQUENCIES:
        a=k-(2*np.pi*f)**2*model.m;fac=splu(a[free][:,free].tocsc(),permc_spec='MMD_AT_PLUS_A')
        transfer=-fac.solve(a[free][:,outer].toarray())[ports];white=l.T@transfer
        transfers.append(white/np.linalg.norm(white))
    u,s,_=svd(np.column_stack(transfers),full_matrices=False);basis=solve_triangular(l.T,u,lower=False);setup=time.perf_counter()-tick
    records=[]
    for geometry in ('intact','recessed'):
        model=fixture(geometry,True);free,outer,k,ports=data(model);remainder=np.setdiff1d(np.arange(len(free)),ports)
        for f in [*FREQUENCIES,75000,175000,275000]:
            a=k-(2*np.pi*f)**2*model.m;aff=a[free][:,free].tocsc();factor=splu(aff,permc_spec='MMD_AT_PLUS_A')
            rhs=np.column_stack([-(a@prescribed_profile(model,f,mode))[free] for mode in ('S0','A0')]);reference=factor.solve(rhs.real)+1j*factor.solve(rhs.imag)
            for rank in (8,16,24,32,40,len(ports)):
                rr=np.r_[remainder,np.repeat(ports,rank)];cc=np.r_[np.arange(len(remainder)),np.tile(np.arange(rank)+len(remainder),len(ports))]
                values=np.r_[np.ones(len(remainder)),basis[:,:rank].ravel()]
                r=sparse.coo_matrix((values,(rr,cc)),shape=(len(free),len(remainder)+rank)).tocsr()
                ar=(r.T@aff@r).tocsc();scale=1/np.sqrt(abs(ar.diagonal()));balanced=sparse.diags(scale)@ar@sparse.diags(scale)
                tick=time.perf_counter();fac=splu(balanced.tocsc(),permc_spec='MMD_AT_PLUS_A');b=scale[:,None]*(r.T@rhs)
                q=scale[:,None]*(fac.solve(b.real)+1j*fac.solve(b.imag));actual=r@q;elapsed=time.perf_counter()-tick
                for j,mode in enumerate(('S0','A0')):
                    vr=model.g[free]@reference[:,j]/model.cap;v=model.g[free]@actual[:,j]/model.cap
                    reaction=(aff@actual-rhs)[:,j]
                    records.append(dict(geometry=geometry,frequency_hz=f,mode=mode,rank=rank,full_port_dofs=len(ports),held_out=f not in FREQUENCIES,
                        voltage_v=v,reference_voltage_v=vr,voltage_error_percent=100*abs(v-vr)/abs(vr),
                        omitted_port_reaction_over_source_percent=100*np.linalg.norm(reaction[ports])/np.linalg.norm(rhs[:,j]),
                        solve_s=elapsed,reduced_free_dofs=r.shape[1]))
            print('response-dependent shared port',geometry,f//1000,'complete',flush=True)
    delta=[]
    for rank in (8,16,24,32,40,len(ports)):
        for f in [*FREQUENCIES,75000,175000,275000]:
            for mode in ('S0','A0'):
                a=next(r for r in records if r['geometry']=='intact' and r['frequency_hz']==f and r['mode']==mode and r['rank']==rank)
                b=next(r for r in records if r['geometry']=='recessed' and r['frequency_hz']==f and r['mode']==mode and r['rank']==rank)
                vr=b['reference_voltage_v']-a['reference_voltage_v'];v=b['voltage_v']-a['voltage_v']
                delta.append(dict(rank=rank,frequency_hz=f,mode=mode,error_percent=100*abs(v-vr)/abs(vr)))
    save(out/'response-port.json',dict(setup_s=setup,singular_values=s.tolist(),records=records,defect_voltage=delta,
        training_scope='Equation-derived intact local outer-boundary-to-contact transfers; no recorded waveforms used for basis construction',
        limitation='Projected interface mass mixes Cartesian components; optimized GPU mass adapter not implemented',full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
