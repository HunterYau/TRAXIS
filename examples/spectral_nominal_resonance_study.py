"""Nominal 6/8-ring PZT free-port and small bonded tests; no plate propagation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import splu,eigsh,LinearOperator
from traxis.spectral_piezoelectric import disk_mesh,assemble
from traxis.spectral_mass_research import gll_diagonal
from traxis.quadratic_piezoelectric import electrical_reduction
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry,_point_weights
from traxis.config import Plate,Material
from traxis.gpu_tensor import make_layout
from traxis.tensor_hex import make_grid,assemble_tensor
from traxis.lamb_profiles import fundamental_profile

ROOT=Path(__file__).resolve().parents[1];FREQ=[50000,100000,150000,200000,250000,300000]
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))
def save(path,data):path.write_text(json.dumps(data,indent=2))

def run(rings,out):
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB free for component eigensolves')
    started=time.perf_counter();material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    geom=DiskGeometry((.006,.006),.005,.0005,'top',1);mesh=disk_mesh(geom,side_cells=16,radial_cells=rings,layers=1)
    a=assemble(mesh,material,quadrature_order=6,max_workspace_mib=1536);n=len(mesh.points_m)
    B,D,lower,upper=electrical_reduction(a,mesh.points_m);dl=splu(D.tocsc(),permc_spec='MMD_AT_PLUS_A')
    gll=sparse.diags(np.tile(gll_diagonal(mesh,material.density_kg_m3),3),format='csc')
    scale=float(np.sqrt(np.median(a.stiffness.diagonal())/np.median(D.diagonal())))
    result=dict(rings=rings,nodes=n,precision='float64',free_port={},free_resonances={},bonded=[],full_plate_simulations=0)
    ref_modes=None
    for name,M in [('consistent',a.mass),('gll',gll)]:
        K=a.stiffness;count=K.shape[0];sigma=(2*np.pi*150000)**2
        S=sparse.bmat([[K-sigma*M,B*scale],[B.T*scale,-D*scale**2]],format='csc');lu=splu(S,permc_spec='MMD_AT_PLUS_A')
        op=LinearOperator(K.shape,matvec=lambda x:K@x+B@dl.solve(B.T@x),dtype=np.float64)
        inv=LinearOperator(K.shape,matvec=lambda x:lu.solve(np.r_[x,np.zeros(D.shape[0])])[:count],dtype=np.float64)
        values,vectors=eigsh(op,M=M,k=6,sigma=sigma,OPinv=inv,tol=1e-9,maxiter=150,ncv=20,v0=np.random.default_rng(13).normal(size=count))
        residuals=[rel(op@vectors[:,i],values[i]*(M@vectors[:,i])) for i in range(6)]
        if max(residuals)>1e-6:raise ArithmeticError('Component eigenpair residual too large')
        frequencies=np.sqrt(values)/(2*np.pi)
        result['free_resonances'][name]=dict(frequencies_hz=frequencies.tolist(),residuals=residuals)
        if name=='consistent':ref_modes=(frequencies,vectors,a.mass)
        else:
            f0,u0,M0=ref_modes;mac=abs(u0.T@M0@vectors)**2/np.maximum(np.einsum('ij,ij->j',vectors,M0@vectors),1e-300)[None]
            result['free_resonances']['gll']['modal_matches']=[dict(reference_hz=float(f0[i]),
                candidate_hz=float(frequencies[np.argmax(mac[i])]),mac=float(np.max(mac[i])),
                change_percent=float(100*(frequencies[np.argmax(mac[i])]/f0[i]-1))) for i in range(6)]
        del lu,S
        ports=[]
        for f in FREQ:
            S=sparse.bmat([[K-(2*np.pi*f)**2*M,B*scale],[B.T*scale,-D*scale**2]],format='csc');lu=splu(S,permc_spec='MMD_AT_PLUS_A')
            rhs=np.zeros(count+D.shape[0]);rhs[-1]=-1e-12*scale;sol=lu.solve(rhs);voltage=sol[-1]*scale
            row=dict(frequency_hz=f,voltage_v=float(voltage),residual=rel(S@sol,rhs))
            if name=='gll':
                vr=next(r['voltage_v'] for r in result['free_port']['consistent'] if r['frequency_hz']==f)
                row['voltage_error_percent']=float(100*abs(voltage-vr)/abs(vr))
            ports.append(row);del S,lu
        result['free_port'][name]=ports;save(out/f'nominal-r{rings}.json',result)
        print('ring',rings,name,'free component done',flush=True)
    # Small 12 mm patch with Q2 host; same bounded surrogate as the earlier audit.
    plate=Plate(.012,.012,.001);layout=make_layout(plate,(4,4,1),2);host=assemble_tensor(make_grid(plate,(4,4,1),2),Material())
    nh=layout.screen['scalar_dofs'];nf=n-len(lower);total=3*nh+3*nf
    freebody=np.setdiff1d(np.arange(n),lower);coo_r=[];coo_c=[];coo_v=[]
    for j,node in enumerate(lower):
        xyz=mesh.points_m[node]+np.array([.006,.006,.001]);ids,w=_point_weights(layout,tuple(xyz))
        keep=ids%3==2;ids,w=ids[keep],w[keep]
        for c in range(3):
            coo_r.extend([c*n+node]*len(ids));coo_c.extend((c*nh+ids).tolist());coo_v.extend(w.tolist())
    for c in range(3):
        coo_r.extend((c*n+freebody).tolist());coo_c.extend((3*nh+c*nf+np.arange(nf)).tolist());coo_v.extend(np.ones(nf).tolist())
    T=sparse.coo_matrix((coo_v,(coo_r,coo_c)),shape=(3*n,total)).tocsr()
    K=(sparse.block_diag((host.stiffness,sparse.csr_matrix((3*nf,3*nf))))+T.T@a.stiffness@T).tocsc();BB=T.T@B
    xyz=host.grid.points_m;rim=np.flatnonzero(np.any((abs(xyz[:,:2])<1e-14)|(abs(xyz[:,:2]-.012)<1e-14),axis=1))
    fixed=np.concatenate([rim+c*nh for c in range(3)]);free=np.setdiff1d(np.arange(total),fixed)
    for name,bodymass in [('consistent',a.mass),('gll',gll)]:
        M=(sparse.diags(np.r_[host.mass_kg,np.zeros(3*nf)])+T.T@bodymass@T).tocsc()
        for f in FREQ:
            A=K-(2*np.pi*f)**2*M;S=sparse.bmat([[A[free][:,free],BB[free]*scale],[BB[free].T*scale,-D*scale**2]],format='csc')
            lu=splu(S,permc_spec='MMD_AT_PLUS_A')
            for mode in ['S0','A0']:
                profile=fundamental_profile(f,.001,mode,Material());u=profile.fields(xyz[rim,2]-.0005)[0]
                u0=(1e-9*u*np.exp(1j*profile.wavenumber_rad_m*xyz[rim,0])[None]).ravel()
                rhs=np.r_[-A[free][:,fixed]@u0,-BB[fixed].T@u0*scale]
                sol=lu.solve(rhs.real)+1j*lu.solve(rhs.imag);v=sol[-1]*scale
                row=dict(mass=name,frequency_hz=f,mode=mode,voltage_real_v=float(v.real),voltage_imag_v=float(v.imag),residual=rel(S@sol,rhs))
                if name=='gll':
                    rr=next(r for r in result['bonded'] if r['mass']=='consistent' and r['frequency_hz']==f and r['mode']==mode)
                    vr=complex(rr['voltage_real_v'],rr['voltage_imag_v']);row.update(voltage_error_percent=float(100*abs(v-vr)/abs(vr)),phase_change_deg=float(np.angle(v/vr,deg=True)),absolute_difference_v=float(abs(v-vr)))
                result['bonded'].append(row)
            del S,lu
        save(out/f'nominal-r{rings}.json',result);print('ring',rings,name,'small bonded patch done',flush=True)
    result.update(seconds=time.perf_counter()-started,regional_dofs=total)
    save(out/f'nominal-r{rings}.json',result);return result

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--rings',nargs='+',type=int,default=[6,8]);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for rings in args.rings:
        result=run(rings,args.output)
        summary.append(dict(rings=rings,free_port_worst_error_percent=max(r.get('voltage_error_percent',0.) for r in result['free_port']['gll']),
            bonded_worst_error_percent=max(r.get('voltage_error_percent',0.) for r in result['bonded']),seconds=result['seconds']))
        gc.collect();save(args.output/'summary.json',dict(cases=summary,full_plate_simulations=0))
if __name__=='__main__':main()
