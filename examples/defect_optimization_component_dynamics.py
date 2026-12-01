"""Tiny coupon spectrum and forced-transient equivalence, not a plate run."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh,splu
from scipy.signal import hilbert
from traxis.defect_component_transfer_research import SparsePortDefectComponent,recessed_host
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_extruded_optimization import ConsistentRegionMass,SeparatedDielectric
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from traxis.local_time import split_lf2_step
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True)
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    body=mesh_from_patches(patches[:count],1,[0,.00004,.0002],half_y=True,quarter_voltage=True)
    host=mesh_from_patches(patches,1,[0,.00049375,.0015,.003175],half_y=True,quarter_voltage=True)
    states=[];reports=[]
    for depth in (0.,.00049375):
        h=recessed_host(host,depth);old=SparsePortDefectComponent(h,body,Material(),pm);new=StructuredDefectComponent(h,body,Material(),pm)
        if old.nd>1800:raise MemoryError('Transient verification bounded to <=1800 mechanical DOFs')
        positions=np.stack([np.flatnonzero(new.components==c) for c in range(3)]);ns=positions.shape[1]
        inverse=ConsistentRegionMass([(new.host_tensor,2700.,new.hmap[:new.nh,:][:,positions[0]]),
            (new.body_tensor,pm.density_kg_m3,new.t[:len(body.points_m),:][:,positions[0]])],ns)
        fm=splu(old.m.tocsc());fe=splu(old.di.tocsc());separated=SeparatedDielectric(new.body_tensor,pm.stress_charge[2])
        def mass(x):
            one=x.ndim==1
            if one:x=x[:,None]
            r=x[positions].transpose(1,0,2).reshape(ns,-1);y=inverse.solve(r).reshape(ns,3,-1).transpose(1,0,2)
            result=np.empty_like(x);result[positions]=y
            return result[:,0] if one else result
        def stiffness(model,solve,x):
            one=x.ndim==1
            if one:x=x[:,None]
            result=model.k@x+model.bi@solve(model.bi.T@x)+model.g[:,None]*(model.g@x)[None,:]/model.cap
            return result[:,0] if one else result
        kold=lambda x:stiffness(old,fe.solve,x)
        knew=lambda x:stiffness(new,separated.solve,x)
        v0=np.random.default_rng(312).normal(size=old.nd)
        def eigen(k,m_inverse):
            kop=LinearOperator((old.nd,old.nd),matvec=k,dtype=np.float64)
            mi=LinearOperator((old.nd,old.nd),matvec=m_inverse,dtype=np.float64)
            return float(eigsh(kop,k=1,M=old.m,Minv=mi,which='LA',v0=v0,tol=1e-11,return_eigenvectors=False)[0])
        old_max=eigen(kold,fm.solve);new_max=eigen(knew,mass)
        dt=3e-9;steps=384
        if dt>.7*(2/np.sqrt(max(old_max,new_max))):raise ArithmeticError('Common component clock exceeds conservative test CFL')
        traces=[];durations=[];energies=[]
        for model,action,m_inverse in ((old,lambda x:fm.solve(kold(x)),fm.solve),(new,lambda x:mass(knew(x)),mass)):
            load=m_inverse(model.g[:,None]);fine=np.ones(model.nd,bool)
            previous=np.zeros((model.nd,6));current=previous.copy();record=[]
            frequency=np.array(FREQUENCIES);duration=steps*dt
            def source(t):return np.sin(2*np.pi*frequency*t)*np.sin(np.pi*np.clip(t/duration,0,1))**2
            started=time.perf_counter()
            for i in range(steps):
                nxt=split_lf2_step(previous,current,dt,2,action,action,fine,load,source,i*dt)
                previous,current=current,nxt;record.append(model.g@current/model.cap)
            durations.append(time.perf_counter()-started);traces.append(np.asarray(record))
            velocity=(current-previous)/dt;midpoint=(current+previous)/2
            strain_action=kold if model is old else knew
            energies.append(.5*np.sum(velocity*(model.m@velocity),axis=0)+.5*np.sum(midpoint*strain_action(midpoint),axis=0))
        rows=[]
        for j,f in enumerate(FREQUENCIES):
            a,b=traces[0][:,j],traces[1][:,j]
            env_a,env_b=abs(hilbert(a)),abs(hilbert(b))
            rows.append(dict(frequency_hz=f,raw_voltage_relative_error_percent=100*error(b,a),
                envelope_relative_error_percent=100*error(env_b,env_a),pearson=float(np.corrcoef(a,b)[0,1])))
        if max(r['raw_voltage_relative_error_percent'] for r in rows)>1e-5:raise ArithmeticError('Component transient mismatch')
        np.savez_compressed(out/('recessed.npz' if depth else 'intact.npz'),reference=traces[0],optimized=traces[1],time_s=np.arange(1,steps+1)*dt)
        states.append(traces);reports.append(dict(depth_m=depth,mechanical_dofs=old.nd,reference_lambda_max_s2=old_max,
            optimized_lambda_max_s2=new_max,spectral_relative_difference=abs(old_max-new_max)/old_max,
            ordinary_cfl_s=2/np.sqrt(old_max),coarse_dt_s=dt,steps=steps,simulated_duration_s=steps*dt,
            reference_execution_s=durations[0],optimized_execution_s=durations[1],rows=rows))
        reports[-1]['physical_energy_reference_j']=energies[0].tolist();reports[-1]['physical_energy_optimized_j']=energies[1].tolist()
        reports[-1]['physical_energy_relative_difference']=error(energies[1],energies[0])
    delta_old=states[1][0]-states[0][0];delta_new=states[1][1]-states[0][1]
    delta_rows=[dict(frequency_hz=f,raw_voltage_relative_error_percent=100*error(delta_new[:,j],delta_old[:,j])) for j,f in enumerate(FREQUENCIES)]
    np.savez_compressed(out/'defect-transient.npz',reference=delta_old,optimized=delta_new,time_s=np.arange(1,385)*3e-9)
    save(out/'dynamics.json',dict(components=reports,defect_transient_comparison_performed=True,defect_voltage=delta_rows,
        energy_note='Same-clock kinetic + coupled elastic energy at interpolated half step; forced test, not an energy conservation certificate',
        scope='Small coupon, complete mass closure puts entire connected component in fine region; two substeps retained',
        physical_validation=False,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    print('component dynamics maximum percent',max(r['raw_voltage_relative_error_percent'] for c in reports for r in c['rows']),flush=True)


if __name__=='__main__':main()
