"""Independent fourth-moment Chebyshev local filter; bounded research only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,solve_triangular
from examples.component_lts_accuracy import model
from examples.time_workload_component_check import pulse
from examples.gll_mass_temporal_remedies import analytic_trace
from examples.fourth_lts_component_study import metrics,green
from traxis.discrete_wave_reference import hann_discrete_trace
from traxis.fourth_lts_research import ME4Component,source_lift
from traxis.lts_configuration_research import ComponentSpectrum
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material
from scipy.signal import fftconvolve


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--extended-grid',action='store_true');p.add_argument('--boundary-only',action='store_true');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    m=model(Path(__file__).resolve().parents[1]);sp=ComponentSpectrum(m.K,m.M,m.fine);A=sp.S
    load=solve_triangular(sp.L,m.g,lower=True);probe=load/m.C;lam,V=eigh(m.K,m.M);cases=[];rows=[];boundary=[]
    candidates=[(s,nu,h) for s,nu in ((3,0.),(3,.05),(4,.05),(6,.05)) for h in (18.8,37.6,47.,56.4,65.8,75.2)]
    if args.extended_grid:candidates=[(s,.05,h) for s in (3,4,6) for h in (84.6,94.,112.8)]
    if args.boundary_only:candidates=[]
    def save():
        (out/'cheb4.json').write_text(json.dumps(dict(cases=cases,rows=rows,boundary_rows=boundary,full_plate_simulations=0,
            scope='Independent fourth-moment local filter; not claimed to inherit LF-LTS(nu) theorem; stage degree is not a physical LTS ratio'),indent=2)+'\n')
    for stages,nu,Hns in candidates:
        tick=time.perf_counter();H=Hns*1e-9;c=ME4Component(A,m.fine,H,stages,filter_family='cheb4',nu=nu);q,d=c.lifted(load)
        e,U=c.eigen,c.vectors;label=f'cheb4-s{stages}-nu{nu}-H{Hns}'
        record=dict(label=label,method='cheb4',stages=stages,nu=nu,H_ns=Hns,stable=c.stable,passes_existing_3p8_margin=c.passes_existing_3p8_margin,theoretically_stable=c.theoretically_stable,minimum=float(e[0]),maximum=float(e[-1]),
            weighted_symmetry_residual=c.symmetry_residual,full_actions=2,local_actions=stages-2)
        cases.append(record)
        if c.stable:
            weights=(probe@c.inverse_root@U)*(U.T@c.root@q);indices=np.arange(int(350e-6/H)+1);t=indices*H
            for f in range(50000,300001,50000):
                y=hann_discrete_trace(e,weights,H,f,indices)+(probe@d)*pulse(f,t,0).real
                ref,_=analytic_trace(lam,V,-m.g[:,None],np.zeros((len(A),1)),np.ones((1,1)),m.g,np.zeros(1),m.C,f,t)
                rows.append(dict(label=label,stages=stages,nu=nu,H_ns=Hns,frequency_hz=f,**metrics(y,ref[:,0],t,f)))
            record['worst_raw_error_percent']=max(r['raw_l2_error_percent'] for r in rows if r['label']==label)
        record['verification_wall_s']=time.perf_counter()-tick;save();print(label,'stable',c.stable,'worst',record.get('worst_raw_error_percent'),flush=True)
    if args.extended_grid:return
    # Same 12 boundary motions as the published-ME check. No changed contact map.
    Kfc=solve_triangular(sp.L,m.Kfc,lower=True);Mfc=solve_triangular(sp.L,m.Mfc,lower=True);shapes=[];loads=[]
    for f in range(50000,300001,50000):
        for mode in ('S0','A0'):
            wave=fundamental_profile(f,.001,mode,Material());shape=(1e-9*wave.fields(m.xyz_rim[:,2]-.0005)[0]*np.exp(1j*wave.wavenumber_rad_m*m.xyz_rim[:,0])[None]).ravel()
            shapes.append((f,mode,shape));a=-Kfc@shape;b=-Mfc@shape;loads.extend([a.real,-a.imag,b.real,-b.imag])
    loads=np.column_stack(loads)
    for stages,Hns in (((3,94.),) if args.boundary_only else ((3,37.6),(3,56.4),(4,56.4))):
        H=Hns*1e-9;c=ME4Component(A,m.fine,H,stages,filter_family='cheb4');d0,d2=c.source_vectors(loads);q,d=source_lift(c.B,d0,d2,H)
        screen,t,k=green(c.B,c.root,c.inverse_root,probe,q,H)
        if not screen['stable']:continue
        for j,(f,mode,shape) in enumerate(shapes):
            s=pulse(f,t,0);s2=pulse(f,t,2);srcs=[s.real,s.imag,s2.real,s2.imag]
            y=sum(fftconvolve(k[:,4*j+l],src)[:len(t)]+(probe@d[:,4*j+l])*src for l,src in enumerate(srcs))+np.real(m.gb@shape/m.C*s)
            ref,_=analytic_trace(lam,V,m.Kfc,m.Mfc,shape[:,None],m.g,m.gb,m.C,f,t)
            boundary.append(dict(stages=stages,H_ns=Hns,frequency_hz=f,mode=mode,**metrics(y,ref[:,0],t,f)))
        save();print('boundary',stages,Hns,'worst',max(r['raw_l2_error_percent'] for r in boundary if r['stages']==stages and r['H_ns']==Hns),flush=True)

if __name__=='__main__':main()
