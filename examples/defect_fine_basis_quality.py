"""Independent fine PZT fixed-interface resonances and initial port moment."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import splu,eigsh,LinearOperator
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save
from traxis.fine_pzt_reduction_research import SparseMassLiftBasis
from traxis.dynamic_pzt_port_research import prepare_dynamic_body
from traxis.defect_extruded_optimization import SeparatedDielectric


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--basis-cache',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    model=fixture('intact');basis=SparseMassLiftBasis(model,full_static=True,cache=args.basis_cache);ops=prepare_dynamic_body(model,basis)
    b,i=basis.b,basis.i;mi=ops.mass[i][:,i].tocsc();ki=ops.k[i][:,i];bi=ops.bi[i];gi=ops.g[i]
    electric=SeparatedDielectric(model.body_tensor,model.pzt_material.stress_charge[2]);s=model.scale_i;v=model.scale_v;ne=len(model.inside);rows=[]
    for open_circuit in (False,True):
        def action(x):return ki@x+bi@electric.solve(bi.T@x)+(gi*(gi@x)/model.cap if open_circuit else 0.)
        if open_circuit:
            lifted=sparse.bmat([[ki,bi*s,sparse.csc_matrix(gi[:,None]*v)],[bi.T*s,-model.di*s*s,sparse.csc_matrix((ne,1))],
                [sparse.csc_matrix(gi[None]*v),sparse.csc_matrix((1,ne)),sparse.csc_matrix([[-model.cap*v*v]])]],format='csc')
        else:lifted=sparse.bmat([[ki,bi*s],[bi.T*s,-model.di*s*s]],format='csc')
        factor=splu(lifted,permc_spec='MMD_AT_PLUS_A')
        def inverse(x):return factor.solve(np.r_[x,np.zeros(lifted.shape[0]-len(i))])[:len(i)]
        kop=LinearOperator(ki.shape,matvec=action,dtype=float);inv=LinearOperator(ki.shape,matvec=inverse,dtype=float)
        values,modes=eigsh(kop,k=12,M=mi,sigma=0.,OPinv=inv,which='LM',tol=1e-11,v0=np.sin(np.arange(len(i))+.17))
        order=np.argsort(values);values=values[order];modes=modes[:,order]
        local=basis.open_k if open_circuit else basis.k
        reduced=eigh(local[basis.nb:,basis.nb:],eigvals_only=True,subset_by_index=[0,11])
        shift=100*(np.sqrt(reduced/values)-1)
        rows.append(dict(open_circuit=open_circuit,reference_hz=(np.sqrt(values)/(2*np.pi)).tolist(),
            reduced_hz=(np.sqrt(reduced)/(2*np.pi)).tolist(),relative_frequency_shift_percent=shift.tolist(),
            reference_eigen_residuals=[float(np.linalg.norm(action(modes[:,j])-values[j]*(mi@modes[:,j]))/np.linalg.norm(action(modes[:,j]))) for j in range(12)]))
    ref=float(ops.g@splu(ops.mass.tocsc()).solve(ops.g));nb=basis.nb
    new=float(basis.g[:nb]@np.linalg.solve(basis.surface_mass,basis.g[:nb])+basis.g[nb:]@basis.g[nb:])
    c,e,eps=model.pzt_material.stress_charge
    ti_defect=max(abs(c[0,0]-c[1,1]),abs(c[0,2]-c[1,2]),abs(c[3,3]-c[4,4]),abs(c[5,5]-.5*(c[0,0]-c[0,1])))/np.linalg.norm(c)
    save(out/'quality.json',dict(resonances=rows,initial_charge_acceleration_moment_reference=ref,
        initial_charge_acceleration_moment_reduced=new,initial_moment_relative_error=abs(new-ref)/abs(ref),
        material_inplane_TI_coefficient_defect=ti_defect,
        scope='Original fine PZT, full electrical equations, fixed interface eigenproblem; not full-plate resonance or LTS certification',full_plate_simulations=0,runpod_operations=0))
    print('fine resonance first8 maximum shift %',max(abs(x) for r in rows for x in r['relative_frequency_shift_percent'][:8]),'initial moment error',abs(new-ref)/abs(ref),flush=True)


if __name__=='__main__':main()
