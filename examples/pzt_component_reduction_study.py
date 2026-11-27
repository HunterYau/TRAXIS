"""Small CMS, voltage, reactions, transient and storage studies only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy.linalg import eigh,solve,cho_factor,cho_solve
from traxis.pzt_component_research import body,CraigBampton,LinearThickness
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material
from examples.gll_mass_temporal_remedies import analytic_trace


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--enriched-only',action='store_true')
    p.add_argument('--frequencies-khz',type=int,nargs='+',default=[50,100,150,200,250,300])
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    root=Path(__file__).resolve().parents[1];tick=time.perf_counter();c=body(root,rings=2,sides=16);body_seconds=time.perf_counter()-tick
    b,i=c.boundary,c.interior;Kff=c.Kopen[np.ix_(i,i)];Mff=c.M[np.ix_(i,i)];Kfc=c.Kopen[np.ix_(i,b)];Mfc=c.M[np.ix_(i,b)]
    lam,V=eigh(Kff,Mff);models=[]
    for modes,enrich in ([] if args.enriched_only else [(0,False),(0,True),(8,False),(8,True),(24,True),(64,True)]):
        models.append((f'cb-{modes}-port{int(enrich)}',CraigBampton(c,modes,electrical_attachment=enrich)))
    if args.enriched_only:
        for degree in (4,8):models.append((f'cb-24-port1-inertia{degree}',CraigBampton(c,24,electrical_attachment=True,inertia_degree=degree)))
        models.append(('cb-24-port1-inertia8-mass1',CraigBampton(c,24,electrical_attachment=True,inertia_degree=8,mass_attachment=True)))
    else:models.append(('q2xy-q1z',LinearThickness(c)))
    rows=[];metadata=[];baseline={}
    # Reference data once, then keep exact interface displacements for every ROM.
    frequencies=[1000*f for f in args.frequencies_khz]
    for f in frequencies:
        D=c.Kopen-(2*np.pi*f)**2*c.M;A=D[np.ix_(i,i)];Af=D[np.ix_(i,b)]
        for mode in ('S0','A0'):
            wave=fundamental_profile(f,.001,mode,Material());motion=wave.fields(np.array([.0005]))[0][:,0]
            ub=(1e-9*motion[:,None]*np.exp(1j*wave.wavenumber_rad_m*c.mesh.points_m[c.lower,0])).ravel()
            u=np.empty(3*c.n,dtype=complex);u[b]=ub;u[i]=solve(A,-Af@ub,assume_a='sym')
            times=np.linspace(0,8/f,4097);trace,_=analytic_trace(lam,V,Kfc,Mfc,ub[:,None],c.g[i],c.g[b],c.C,f,times)
            baseline[f,mode]=(ub,u,c.g@u/c.C,D[b]@u,times,trace[:,0])
    for label,model in models:
        r=model.nr;nb=model.nb;kt=model.Kopen[nb:,nb:];mt=model.M[nb:,nb:]
        lr,vr=eigh(kt,mt) if r else (np.empty(0),np.empty((0,0)))
        for f in frequencies:
            for mode in ('S0','A0'):
                ub,u0,v0,reaction0,t,trace0=baseline[f,mode];q,v,reaction=model.harmonic(f,ub);u=model.T@q
                D=c.Kopen-(2*np.pi*f)**2*c.M
                full_residual=D@u;projected=(model.T.T@full_residual)[:nb]
                work_error=abs(np.vdot(ub,projected-reaction))/max(abs(np.vdot(ub,projected)),1e-300)
                if work_error>1e-9:raise ArithmeticError((label,'reaction projection',work_error))
                if r:
                    trace,_=analytic_trace(lr,vr,model.Kopen[nb:,:nb],model.M[nb:,:nb],ub[:,None],model.g[nb:],model.g[:nb],c.C,f,t);trace=trace[:,0]
                else:
                    W=np.where(t<=5/f,np.sin(np.pi*t/(5/f))**4,0.);trace=np.real((model.g[:nb]@ub/c.C)*np.exp(2j*np.pi*f*t))*W
                rows.append(dict(model=label,frequency_hz=f,mode=mode,voltage_error_percent=float(100*abs(v-v0)/abs(v0)),
                    absolute_voltage_error_v=float(abs(v-v0)),phase_difference_deg=float(np.angle(v/v0,deg=True)),
                    interface_reaction_l2_error_percent=float(100*np.linalg.norm(reaction-reaction0)/np.linalg.norm(reaction0)),
                    reconstructed_boundary_force_error_percent=float(100*np.linalg.norm(full_residual[b]-reaction0)/np.linalg.norm(reaction0)),
                    displacement_l2_error_percent=float(100*np.linalg.norm(u-u0)/np.linalg.norm(u0)),
                    transient_raw_l2_error_percent=float(100*np.linalg.norm(trace-trace0)/np.linalg.norm(trace0)),
                    interface_work_projection_relative=float(work_error),capacitance_f=model.C))
        # Whole reduced mass is non-diagonal; only explicit full-system CFL
        # eigenvalues of this SMALL body are evaluated, not an LTS certificate.
        full_lmax=eigh(c.Kopen,c.M,eigvals_only=True,subset_by_index=[len(c.M)-1,len(c.M)-1])[0]
        red_lmax=eigh(model.Kopen,model.M,eigvals_only=True,subset_by_index=[len(model.M)-1,len(model.M)-1])[0]
        # CPU action benchmark, small dense operators only; no CUDA speed claim.
        x=np.random.default_rng(48).normal(size=len(model.M));factor=cho_factor(model.M,lower=True)
        start=time.perf_counter()
        for _ in range(100):cho_solve(factor,model.Kopen@x)
        cost=(time.perf_counter()-start)/100
        metadata.append(dict(model=label,**model.report,cpu_reduced_mass_inverted_action_us=cost*1e6,
            ordinary_dt_limit_ratio=float(np.sqrt(full_lmax/red_lmax)),fixed_interface_first_hz=None if not r else float(np.sqrt(lr[0])/(2*np.pi))))
        print('CMS',label,'DOFs',len(model.M),'worst V%',max(r['voltage_error_percent'] for r in rows if r['model']==label),
            'transient%',max(r['transient_raw_l2_error_percent'] for r in rows if r['model']==label),flush=True)
        (out/'cms.json').write_text(json.dumps(dict(body_nodes=c.n,body_assembly_seconds=body_seconds,metadata=metadata,rows=rows,
            full_plate_simulations=0,scope='isolated 2-ring/16-sided PZT with all contact DOFs retained'),indent=2))
    # Pure topology forecasts: do not allocate any nominal dense reduced matrix.
    forecasts=[]
    for rings in (6,8):
        nxy=(16*2+1)**2+4*16*rings*2**2;boundary=3*nxy;internal=2*boundary;retained=boundary+65
        forecasts.append(dict(rings=rings,full_mechanical_dofs=3*boundary,retained_boundary_dofs=boundary,
            internal_dofs=internal,example_reduced_dofs=retained,three_dense_matrices_plus_mass_factor_gib=4*retained**2*8/2**30,
            dense_body_basis_gib=(3*boundary)*retained*8/2**30,for_three_pzts_gib=3*(4*retained**2+(3*boundary)*retained)*8/2**30,
            qualification='Conventional unreduced body interface; host projection can change footprint, dense allocation not attempted'))
    (out/'cms-resource-forecast.json').write_text(json.dumps(dict(cases=forecasts),indent=2))
if __name__=='__main__':main()
