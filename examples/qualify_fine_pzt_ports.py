"""Fine PZT interface forces and clamped-electrode charge on frozen traces.

Only local body solves are performed. Compliant whole-component charge has
its separate transient qualification; this clamped check is not substituted.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse.linalg import splu
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.fine_pzt_reduction_research import SparseMassLiftBasis
from traxis.fine_pzt_basis_variants import OPTIONS
from traxis.defect_extruded_optimization import solve_real_factor


class PortOracle:
    def __init__(self,model,basis):
        self.model=model;self.basis=basis;c,e,eps=model.pzt_material.stress_charge
        self.assembly=model.body_tensor.assemble(c,e,eps,model.pzt_material.density_kg_m3)
        a=self.assembly;ids=basis.allowed
        self.k=a.stiffness[ids][:,ids].tocsc();self.m=a.mass[ids][:,ids].tocsc()
        self.bi=a.coupling[ids][:,model.inside].tocsc();self.di=splu(model.di)
        self.g=np.asarray(a.coupling@model.psi)[ids];self.b=basis.b;self.i=basis.i
        self.scale=1/np.sqrt(np.maximum(self.k.diagonal()[self.i],1e-100))
        self.es=1/np.sqrt(model.di.diagonal())
        self.bb=self.bi[self.i];self.gb=self.g[self.i];self.cap=model.cap

    def solve(self,f,ub,*,drive=None):
        w=2*np.pi*f;i=self.i;b=self.b;ne=len(self.model.inside);s=sparse.diags(self.scale)
        mechanical=(self.k-w*w*self.m).tocsc();bij=self.bb
        es=sparse.diags(self.es);electric=(es@self.model.di@es).tocsc()
        gc=self.gb/np.sqrt(self.cap) if drive is None else np.zeros(len(i))
        mat=sparse.bmat([[s@mechanical[i][:,i]@s,s@bij@es,sparse.csc_matrix((self.scale*gc)[:,None])],
            [es@bij.T@s,-electric,sparse.csc_matrix((ne,1))],
            [sparse.csc_matrix((self.scale*gc)[None,:]),sparse.csc_matrix((1,ne)),sparse.csc_matrix([[-1.]])]],format='csc')
        rhs0=-mechanical[i][:,b]@ub
        if drive is not None:rhs0-=self.gb*drive
        rhs=np.r_[self.scale*rhs0,-self.es*(self.bi[b].T@ub),
                  -(self.g[b]@ub)/np.sqrt(self.cap) if drive is None else 0.]
        factor=splu(mat,permc_spec='MMD_AT_PLUS_A');result=solve_real_factor(factor,rhs)
        u=np.zeros(len(self.g),complex);u[b]=ub;u[i]=self.scale*result[:len(i)]
        V=self.g@u/self.cap if drive is None else drive
        eta=solve_real_factor(self.di,self.bi.T@u)
        reaction=mechanical@u+self.bi@eta+self.g*V
        return u,reaction[b],V,dict(factor_nnz=factor.nnz,
            internal_mechanical_residual=float(np.linalg.norm(reaction[i])/max(np.linalg.norm(reaction[b]),1e-300)))

    def electrical(self,u,V):
        a=self.assembly;model=self.model
        full=np.zeros(3*len(model.body.points_m),complex);full[self.basis.allowed]=u
        phi=model.psi.astype(complex)*V
        phi[model.inside]+=solve_real_factor(self.di,a.coupling[:,model.inside].T@full)
        residual=a.dielectric@phi-a.coupling.T@full
        upper=np.flatnonzero(abs(model.body.points_m[:,2]-model.body.points_m[:,2].max())<1e-14)
        algebra=model.cap*V-self.g@u;reconstructed=residual[upper].sum()
        scale=max(abs(model.cap*V)+abs(self.g@u),1e-300)
        return dict(net_top_charge_c=reconstructed,algebraic_top_charge_c=algebra,
            reconstructed_relative_residual=float(abs(reconstructed-algebra)/scale),
            interior_relative_residual=float(np.linalg.norm(residual[model.inside])/max(np.linalg.norm(a.coupling.T@full),scale)))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed'],required=True);p.add_argument('--variant',choices=OPTIONS,default='degree6')
    a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    if psutil.virtual_memory().available<1.2*2**30:raise MemoryError('Need 1.2 GiB component port-check headroom')
    complete=out/f'ports-{a.geometry}-{a.variant}.json'
    if complete.exists():print('Port checkpoint complete',flush=True);return
    tick=time.perf_counter();model=fixture(a.geometry)
    basis=SparseMassLiftBasis(model,cache=out/f'basis-{a.variant}',**OPTIONS[a.variant]);oracle=PortOracle(model,basis)
    nb=basis.nb;mass=sparse.block_diag([sparse.csc_matrix(basis.surface_mass),sparse.eye(basis.nr)],format='csc')
    rng=np.random.default_rng(61);x=rng.normal(size=(nb+basis.nr,2));physical=basis.t@x
    mass_error=float(np.linalg.norm(mass@x-basis.t.T@(oracle.m@physical))/np.linalg.norm(mass@x))
    physical_k=oracle.k@physical+oracle.bi@solve_real_factor(oracle.di,oracle.bi.T@physical)
    stiffness_error=float(np.linalg.norm(basis.k@x-basis.t.T@physical_k)/np.linalg.norm(basis.k@x))
    contact=model.t[basis.allowed[basis.b]][:,:3*model.nh];host=rng.normal(size=3*model.nh);force=rng.normal(size=nb)
    work_error=float(abs(host@(contact.T@force)-(contact@host)@force)/max(abs((contact@host)@force),1e-300))
    if max(mass_error,stiffness_error,work_error)>2e-9:raise ArithmeticError('Fine PZT algebra/work transfer failed')
    baseline=ROOT/'outputs/defect-resolution-transfer/run-001'/('candidates' if a.geometry=='intact' else 'defect-candidates')/'defect-floor2p5um-deep16-angular4'
    rows=[];driven=[]
    for f in FREQUENCIES:
        mark=time.perf_counter();dynamic=basis.open_k-(2*np.pi*f)**2*mass.toarray()
        factor=lu_factor(dynamic[nb:,nb:])
        with np.load(baseline/f'{f}.npz') as z:
            for mode in ('S0','A0'):
                frozen=np.asarray(model.t@z[mode+'_mechanical_displacement_m'])[basis.allowed]
                ub=frozen[basis.b]
                exact,fr,V,solve_report=oracle.solve(f,ub)
                q=np.r_[ub,lu_solve(factor,-dynamic[nb:,:nb]@ub)];u=basis.t@q
                fnew=(dynamic@q)[:nb];value=basis.g@q/model.cap
                rphys=(oracle.k-(2*np.pi*f)**2*oracle.m)@u+oracle.bi@solve_real_factor(oracle.di,oracle.bi.T@u)+oracle.g*value
                projected=np.asarray(basis.t.T@rphys)
                rows.append(dict(frequency_hz=f,mode=mode,
                    frozen_body_reconstruction_percent=float(100*np.linalg.norm(exact-frozen)/np.linalg.norm(frozen)),
                    voltage_error_percent=float(100*abs(value-V)/abs(V)),
                    interface_force_error_percent=float(100*np.linalg.norm(fnew-fr)/np.linalg.norm(fr)),
                    interface_force_absolute_l2_n=float(np.linalg.norm(fnew-fr)),
                    original_interface_force_l2_n=float(np.linalg.norm(fr)),
                    projected_reaction_relative_error=float(np.linalg.norm(projected[:nb]-fnew)/np.linalg.norm(fnew)),
                    full_reaction_residual_l2_n=float(np.linalg.norm(rphys[basis.i])),
                    net_charge_error_percent=float(100*abs(oracle.g@u-oracle.g@exact)/abs(oracle.g@exact)),
                    reference_voltage_v=V,candidate_voltage_v=value,
                    reference_electrical=oracle.electrical(exact,V),candidate_electrical=oracle.electrical(u,value),**solve_report))
        # An independent clamped-body actuation check. The separate compliant
        # whole-component charge study is still required and labeled as such.
        exact,fr,V,sr=oracle.solve(f,np.zeros(nb),drive=1.)
        short=basis.k-(2*np.pi*f)**2*mass.toarray()
        q=np.r_[np.zeros(nb),np.linalg.solve(short[nb:,nb:],-basis.g[nb:])];u=basis.t@q
        mr=oracle.g@exact;mc=oracle.g@u;qr=model.cap-mr;qc=model.cap-mc
        driven.append(dict(frequency_hz=f,mechanical_charge_error_percent=float(100*abs(mc-mr)/abs(mr)),
            full_charge_error_percent=float(100*abs(qc-qr)/abs(qr)),reference_charge_c=qr,candidate_charge_c=qc,
            electrical=oracle.electrical(u,1.),scope='Fine local PZT, mechanically clamped contact; not compliant aluminum actuation'))
        print(a.geometry,a.variant,f,'port volts/force',[(r['voltage_error_percent'],r['interface_force_error_percent']) for r in rows[-2:]],'drive charge',driven[-1]['full_charge_error_percent'],flush=True)
        save(out/f'ports-{a.geometry}-{a.variant}-checkpoint.json',dict(rows=rows,driven=driven,complete=False))
    save(complete,dict(rows=rows,driven_clamped=driven,mass_congruence_relative_error=mass_error,
        stiffness_congruence_relative_error=stiffness_error,interface_work_relative_error=work_error,
        basis=basis.report,total_s=time.perf_counter()-tick,complete=True,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
