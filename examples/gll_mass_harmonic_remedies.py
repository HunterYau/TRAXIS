"""Nominal isolated receivers: directional mass choices, six frequencies/modes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.spectral_piezoelectric import disk_mesh,assemble,basis
from traxis.spectral_partial import TensorReference
from traxis.spectral_mass_remedies import family
from traxis.quadratic_piezoelectric import electrical_reduction
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material


def run(rings,out):
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    geo=DiskGeometry((.02,.02),.005,.0005,'top',1);mesh=disk_mesh(geo,radial_cells=rings,side_cells=16,layers=1)
    a=assemble(mesh,mat,quadrature_order=6,max_workspace_mib=1536);tensor=TensorReference(mesh,mat);n=len(mesh.points_m)
    d=SimpleNamespace(mesh=mesh,n=n,scalar_mass=a.mass[:n,:n],tensor=tensor)
    choices,diagnostics=family(d);B,D,lower,upper=electrical_reduction(a,mesh.points_m)
    fixed=np.concatenate([lower+c*n for c in range(3)]);free=np.setdiff1d(np.arange(3*n),fixed)
    K=a.stiffness[free][:,free];KF=a.stiffness[free][:,fixed];bf=B[free];bc=B[fixed]
    scale=float(np.sqrt(np.median(K.diagonal())/np.median(D.diagonal())))
    inside=np.setdiff1d(np.arange(n),np.r_[lower,upper]);psi=np.zeros(n);psi[upper]=1.
    psi[inside]=-splu(a.dielectric[inside][:,inside].tocsc()).solve(a.dielectric[inside]@psi)
    capacitance=float(psi@a.dielectric@psi);g=a.coupling@psi
    _,ref,_=basis(2,6);grad=tensor.inverse.reshape(-1,216,3,3)@ref
    ep=np.einsum('eqij,ej->eqi',grad,psi[mesh.hexahedra]);stress=ep@mat.stress_charge[1]
    mapping=np.array([[0,5,4],[5,1,3],[4,3,2]])
    ge=np.einsum('eqci,eqij,eq->ecj',stress[:,:,mapping],grad,tensor.weight.reshape(-1,216),optimize=True)
    rows=[]
    for name,choice in choices.items():
        mass=sparse.block_diag([choice.matrix]*3,format='csc');M=mass[free][:,free];MF=mass[free][:,fixed]
        for f in range(50000,300001,50000):
            w=2*np.pi*f;S=sparse.bmat([[K-w*w*M,bf*scale],[bf.T*scale,-D*scale**2]],format='csc');lu=splu(S,permc_spec='MMD_AT_PLUS_A')
            for mode in ('S0','A0'):
                profile=fundamental_profile(f,.001,mode,Material());motion=profile.fields(np.array([.0005]))[0][:,0]
                u0=(1e-9*motion[:,None]*np.exp(1j*profile.wavenumber_rad_m*mesh.points_m[lower,0])).ravel()
                rhs=np.r_[-(KF-w*w*MF)@u0,-bc.T@u0*scale]
                sol=lu.solve(rhs.real)+1j*lu.solve(rhs.imag);v=sol[-1]*scale
                u=np.empty(3*n,dtype=complex);u[free]=sol[:len(free)];u[fixed]=u0
                qe=np.einsum('ecj,ecj->e',ge,u.reshape(3,n)[:,mesh.hexahedra].transpose(1,0,2));qnet=g@u
                row=dict(rings=rings,variant=name,frequency_hz=f,mode=mode,voltage_real_v=float(v.real),voltage_imag_v=float(v.imag),
                    residual=float(np.linalg.norm(S@sol-rhs)/np.linalg.norm(rhs)),
                    charge_sum_relative_error=float(abs(qe.sum()-qnet)/max(abs(qnet),1e-300)),
                    charge_voltage_relative_error=float(abs(qnet-capacitance*v)/max(abs(qnet),1e-300)),
                    cancellation_percent=float(100*(1-abs(qnet)/sum(abs(qe)))))
                if name!='consistent':
                    r=next(r for r in rows if r['variant']=='consistent' and (r['frequency_hz'],r['mode'])==(f,mode))
                    vr=complex(r['voltage_real_v'],r['voltage_imag_v'])
                    row.update(voltage_error_percent=float(100*abs(v-vr)/abs(vr)),amplitude_error_percent=float(100*(abs(v)/abs(vr)-1)),
                        absolute_voltage_error_v=float(abs(v-vr)),phase_difference_deg=float(np.angle(v/vr,deg=True)),
                        cancellation_difference_percentage_points=row['cancellation_percent']-r['cancellation_percent'])
                if max(row['residual'],row['charge_sum_relative_error'],row['charge_voltage_relative_error'])>1e-9:raise ArithmeticError(row)
                rows.append(row)
            del S,lu
        print('harmonic',rings,name,max(r.get('voltage_error_percent',0.) for r in rows if r['variant']==name),flush=True)
        (out/f'harmonic-r{rings}.json').write_text(json.dumps(dict(rows=rows,diagnostics=diagnostics,full_plate_simulations=0),indent=2))
    return rows

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for rings in (6,8):run(rings,args.output)
if __name__=='__main__':main()
