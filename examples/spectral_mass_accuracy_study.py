"""Isolated physical PZT harmonic tests and tiny bonded eigenvalue tests only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.linalg import eigh,solve
from traxis.spectral_piezoelectric import disk_mesh,assemble,basis
from traxis.spectral_partial import TensorReference,component
from traxis.spectral_mass_research import gll_diagonal,CondensedMass,constrained_gll_mass
from traxis.quadratic_piezoelectric import electrical_reduction
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Plate,Material
from traxis.gpu_tensor import make_layout,mass_diagonal
from traxis.quadratic_pzt_sparse import SparseAttachment,ConsistentMass

ROOT=Path(__file__).resolve().parents[1];FREQ=[50000,100000,150000,200000,250000,300000]
def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))
def save(path,data):path.write_text(json.dumps(data,indent=2))

def harmonic(rings,sectors,output):
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB host headroom for bounded isolated PZT assembly')
    mat=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    geo=DiskGeometry((.02,.02),.005,.0005,'top',1);mesh=disk_mesh(geo,radial_cells=rings,side_cells=sectors//4,layers=1)
    tick=time.perf_counter();a=assemble(mesh,mat,quadrature_order=6,max_workspace_mib=1536)
    n=len(mesh.points_m);BR,DR,lower,upper=electrical_reduction(a,mesh.points_m)
    fixed=np.concatenate([lower+c*n for c in range(3)]);free=np.setdiff1d(np.arange(3*n),fixed)
    K=a.stiffness[free][:,free];KF=a.stiffness[free][:,fixed];bf=BR[free];bc=BR[fixed]
    scale=float(np.sqrt(np.median(K.diagonal())/np.median(DR.diagonal())))
    diagonal=gll_diagonal(mesh,mat.density_kg_m3)
    # Independent element charge reconstruction uses the same Gauss-6 field,
    # not centroid strain or a normalization fit.
    inside=np.setdiff1d(np.arange(n),np.r_[lower,upper]);Dii=a.dielectric[inside][:,inside].tocsc()
    psi=np.zeros(n);psi[upper]=1.;psi[inside]=-splu(Dii).solve(a.dielectric[inside]@psi)
    capacitance=float(psi@a.dielectric@psi);g=a.coupling@psi
    tensor=TensorReference(mesh,mat);_,ref,_=basis(2,6)
    grad=tensor.inverse.reshape(-1,216,3,3)@ref
    ep=np.einsum('eqij,ej->eqi',grad,psi[mesh.hexahedra])
    stress=ep@mat.stress_charge[1]
    mapping=np.array([[0,5,4],[5,1,3],[4,3,2]])
    ge=np.einsum('eqci,eqij,eq->ecj',stress[:,:,mapping],grad,tensor.weight.reshape(-1,216),optimize=True)
    result=dict(rings=rings,sectors=sectors,layers=1,nodes=n,hexahedra=len(mesh.hexahedra),
        physical_geometry=dict(radius_m=.005,thickness_m=.0005),precision='float64',capacitance_f=capacitance,
        body_mass_difference=abs(diagonal.sum()/a.mass[:n,:n].sum()-1),rows=[],full_plate_simulations=0)
    for name,mass in [('consistent',a.mass),('gll',sparse.diags(np.tile(diagonal,3),format='csc'))]:
        M=mass[free][:,free];MF=mass[free][:,fixed]
        for f in FREQ:
            start=time.perf_counter();omega=2*np.pi*f
            saddle=sparse.bmat([[K-omega**2*M,bf*scale],[bf.T*scale,-DR*scale**2]],format='csc')
            lu=splu(saddle,permc_spec='MMD_AT_PLUS_A')
            for mode in ['S0','A0']:
                p=fundamental_profile(f,.001,mode,Material());motion=p.fields(np.array([.0005]))[0][:,0]
                u0=(1e-9*motion[:,None]*np.exp(1j*p.wavenumber_rad_m*mesh.points_m[lower,0])).ravel()
                rhs=np.r_[-(KF-omega**2*MF)@u0,-bc.T@u0*scale]
                answer=lu.solve(rhs.real)+1j*lu.solve(rhs.imag);v=answer[-1]*scale
                u=np.empty(3*n,dtype=complex);u[free]=answer[:len(free)];u[fixed]=u0
                qe=np.einsum('ecj,ecj->e',ge,u.reshape(3,n)[:,mesh.hexahedra].transpose(1,0,2))
                qsum=qe.sum();qnet=g@u
                row=dict(mass=name,frequency_hz=f,mode=mode,voltage_real_v=float(v.real),voltage_imag_v=float(v.imag),
                    residual=relative(saddle@answer,rhs),net_charge_real_c=float(qnet.real),net_charge_imag_c=float(qnet.imag),
                    cancellation_percent=float(100*(1-abs(qsum)/np.sum(abs(qe)))),
                    charge_sum_error=relative(qsum,qnet),charge_voltage_error=relative(qnet,capacitance*v),
                    solve_pair_seconds=time.perf_counter()-start)
                if name=='gll':
                    refrow=next(r for r in result['rows'] if r['mass']=='consistent' and r['frequency_hz']==f and r['mode']==mode)
                    vr=complex(refrow['voltage_real_v'],refrow['voltage_imag_v'])
                    row.update(voltage_error_percent=float(100*abs(v-vr)/abs(vr)),absolute_voltage_difference_v=float(abs(v-vr)),
                        phase_difference_deg=float(np.angle(v/vr,deg=True)),
                        cancellation_difference_percentage_points=row['cancellation_percent']-refrow['cancellation_percent'])
                if row['residual']>1e-9 or row['charge_sum_error']>1e-9 or row['charge_voltage_error']>1e-9:raise ArithmeticError(row)
                result['rows'].append(row)
            save(output/f'harmonic-r{rings}-s{sectors}.json',result)
            print(name,rings,f,'completed',flush=True);del lu,saddle
    result.update(seconds=time.perf_counter()-tick,peak_process_rss_mib=psutil.Process().memory_info().peak_wset/2**20 if os.name=='nt' else None)
    result['worst_voltage_error_percent']=max(r.get('voltage_error_percent',0.) for r in result['rows'])
    result['provisional_1_percent_pass']=result['worst_voltage_error_percent']<1.
    save(output/f'harmonic-r{rings}-s{sectors}.json',result);return result

def small_resonance(output):
    """Dense reference is bounded to a tiny body; never a global/plate inverse."""
    mat=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    geo=DiskGeometry((.02,.02),.005,.0005,'top',1);mesh=disk_mesh(geo,side_cells=2,radial_cells=1,layers=1)
    a=assemble(mesh,mat,quadrature_order=6,max_workspace_mib=256);n=len(mesh.points_m)
    B,D,lower,upper=electrical_reduction(a,mesh.points_m)
    K=a.stiffness.toarray()+B.toarray()@solve(D.toarray(),B.T.toarray(),assume_a='pos')
    M=a.mass.toarray();G=np.diag(np.tile(gll_diagonal(mesh,mat.density_kg_m3),3))
    report=dict(body_nodes=n,free_body={},clamped_body={})
    for name,ids in [('free_body',np.arange(3*n)),('clamped_body',np.setdiff1d(np.arange(3*n),np.concatenate([lower+c*n for c in range(3)])))]:
        kr=K[np.ix_(ids,ids)];mr=M[np.ix_(ids,ids)];mg=G[np.ix_(ids,ids)]
        lam,vec=eigh(kr,mr);lg,vg=eigh(kr,mg)
        positive=np.flatnonzero(lam>lam.max()*1e-9);sel=positive[np.argsort(abs(np.sqrt(lam[positive])/(2*np.pi)-150000))[:8]]
        # Pair by mass-weighted modal assurance to avoid treating reordered modes
        # as frequency changes; report MAC instead of silently claiming identity.
        rows=[]
        for j in sel:
            mac=abs(vec[:,j]@mr@vg)**2/np.maximum(np.einsum('ij,ij->j',vg,mr@vg),1e-300)
            k=int(np.argmax(mac));f=float(np.sqrt(max(lam[j],0))/(2*np.pi));fg=float(np.sqrt(max(lg[k],0))/(2*np.pi))
            rows.append(dict(reference_frequency_hz=f,gll_frequency_hz=fg,frequency_change_percent=100*(fg/f-1),mac=float(mac[k])))
        report[name]=dict(tracked_modes=rows,reference_dt_limit_s=float(2/np.sqrt(lam[-1])),gll_dt_limit_s=float(2/np.sqrt(lg[-1])),
            reference_negative_modes=int(np.sum(lam<-lam[-1]*1e-10)),gll_negative_modes=int(np.sum(lg<-lg[-1]*1e-10)))
    # Actual interpolation tie: exact condensation vs original consistent solve,
    # GLL constraint retained and incorrectly re-lumped diagonal contrasted.
    d=component(geo,mat,rings=1,sectors=8,layers=1)
    layout=make_layout(Plate(.04,.04,.001),(4,4,1),2);host=mass_diagonal(layout,Material())
    at=SparseAttachment(d,layout,geo,first_dof=len(host));ref=ConsistentMass(at,host);exact=CondensedMass(at,host)
    gl=constrained_gll_mass(at,host,mat.density_kg_m3);rng=np.random.default_rng(84);x=rng.normal(size=len(at.indices))
    r=ref.solve(x);report['constraint']=dict(consistent_condensation_error=relative(exact.solve(x),r),
        off_diagonal_host_norm=float(sparse.linalg.norm(gl.matrix[:at.nh,:at.nh]-sparse.diags(gl.matrix[:at.nh,:at.nh].diagonal()))),
        wrongly_diagonalized_mass_inverse_error_percent=100*relative((x[at.positions]/gl.matrix.diagonal()[:,None]).ravel(),gl.factor.solve(x[at.positions]).ravel()))
    start=time.perf_counter()
    for _ in range(100):ref.solve(x)
    direct=(time.perf_counter()-start)/100;start=time.perf_counter()
    for _ in range(100):exact.solve(x)
    condensed=(time.perf_counter()-start)/100
    report['constraint'].update(reference_mass_us=direct*1e6,condensed_mass_us=condensed*1e6,cpu_speedup=direct/condensed)
    save(output/'resonance-and-constraint.json',report);return report

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--rings',nargs='+',type=int,default=[6,8]);p.add_argument('--sectors',type=int,default=64)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--small-only',action='store_true');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    resonance=small_resonance(args.output);print('Small resonance and constraint checks saved',flush=True)
    results=[]
    if not args.small_only:
        for rings in args.rings:
            results.append(harmonic(rings,args.sectors,args.output));gc.collect()
    save(args.output/'summary.json',dict(harmonic_cases=[dict(rings=r['rings'],worst_voltage_error_percent=r['worst_voltage_error_percent'],
        provisional_1_percent_pass=r['provisional_1_percent_pass']) for r in results],small_resonance=resonance,full_plate_simulations=0))
if __name__=='__main__':main()
