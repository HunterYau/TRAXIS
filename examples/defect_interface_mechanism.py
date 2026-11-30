"""Small six-mm contact coupons; never a full or shortened plate simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import psutil
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches,ContactCoupon
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES,save

DEPTHS = {
    'uniform2':np.array([0,1.5875,3.175]),
    'graded5':np.array([0,.1,.3,.8,1.6,3.175]),
    'graded8':np.array([0,.025,.05,.1,.2,.4,.8,1.6,3.175]),
    'edge1':np.array([0,.04,.12,.4,1.2,3.175]),
    'edge2':np.array([0,.01,.04,.12,.4,1.2,3.175]),
    'edge3':np.array([0,.0025,.01,.04,.12,.4,1.2,3.175]),
    'edge4':np.array([0,.000625,.0025,.01,.04,.12,.4,1.2,3.175]),
    'edge3deep':np.array([0,.0025,.01,.04,.12,.4,1.2,2.1875,3.175]),
    'edge3deep4':np.r_[0,.0025,.01,.04,.12,.4,np.linspace(1.2,3.175,5)],
    'edge3deep8':np.r_[0,.0025,.01,.04,.12,.4,np.linspace(1.2,3.175,9)],
    'edge4deep4':np.r_[0,.000625,.0025,.01,.04,.12,.4,np.linspace(1.2,3.175,5)],
}
GRADING={
    'edge1':dict(disk=[-1,0,.5,.8,1],outside=[-1,-.96,-.8,0,1]),
    'edge2':dict(disk=[-1,0,.5,.8,.95,1],outside=[-1,-.99,-.96,-.8,0,1]),
    'edge3':dict(disk=[-1,0,.5,.8,.95,.9875,1],outside=[-1,-.9975,-.99,-.96,-.8,0,1]),
    'edge4':dict(disk=[-1,0,.5,.8,.95,.9875,.996875,1],outside=[-1,-.999375,-.9975,-.99,-.96,-.8,0,1]),
}


def make_meshes(case,patches,count):
    order=case.get('order',2);grading=GRADING.get(case.get('grading'))
    half=case.get('half_y',False)
    quarter=case.get('quarter_voltage',False)
    host=mesh_from_patches(patches,case['host_h'],np.sort(.003175-DEPTHS[case['z']]*.001),order=order,grading=grading,half_y=half,max_vector_dofs=case.get('host_dof_budget',34000),quarter_voltage=quarter)
    body=mesh_from_patches(patches[:count],case['pzt_h'],np.asarray(case.get('pzt_z_m',np.linspace(0,.0002,case['pz']+1))),order=order,grading=grading,half_y=half,quarter_voltage=quarter)
    return host,body


def schedule(group):
    shared=[dict(name=f'shared-h{h}',host_h=h,pzt_h=h,method='shared',z='graded5',pz=1) for h in (1,2,3)]
    mismatch=[dict(name=f'{method}-host{h}-pzt1',host_h=h,pzt_h=1,method=method,z='graded5',pz=1)
              for h in (2,3) for method in ('nodal','mortar','reverse')]
    thickness=[dict(name=f'shared-h2-{z}',host_h=2,pzt_h=2,method='shared',z=z,pz=1)
               for z in ('uniform2','graded8')]
    thickness += [dict(name='shared-h2-pz2',host_h=2,pzt_h=2,method='shared',z='graded5',pz=2)]
    polynomial=[dict(name=f'shared-p{p}',host_h=1,pzt_h=1,method='shared',z='graded5',pz=1,order=p,quadrature=8) for p in (3,4)]
    edge=[dict(name=f'shared-{level}',host_h=1,pzt_h=1,method='shared',z=level,pz=len(z)-1,
        grading=level,pzt_z_m=(np.asarray(z)*.001).tolist())
        for level,z in [('edge1',[0,.04,.1,.2]),('edge2',[0,.01,.04,.1,.2])]]
    confirm=[dict(name='shared-edge3',host_h=1,pzt_h=1,method='shared',z='edge3',pz=5,grading='edge3',pzt_z_m=(np.array([0,.0025,.01,.04,.1,.2])*.001).tolist()),
             dict(name='shared-edge2-angular2',host_h=2,pzt_h=2,method='shared',z='edge2',pz=4,grading='edge2',pzt_z_m=(np.array([0,.01,.04,.1,.2])*.001).tolist())]
    last=[dict(name='shared-edge4',host_h=1,pzt_h=1,method='shared',z='edge4',pz=6,grading='edge4',pzt_z_m=(np.array([0,.000625,.0025,.01,.04,.1,.2])*.001).tolist())]
    angular=[dict(name=f'half-{level}-angular{a}',host_h=a,pzt_h=a,method='shared',z=level,pz=len(z)-1,grading=level,
        pzt_z_m=(np.asarray(z)*.001).tolist(),half_y=True) for level,a,z in
        [('edge2',2,[0,.01,.04,.1,.2]),('edge2',3,[0,.01,.04,.1,.2]),('edge2',4,[0,.01,.04,.1,.2]),('edge3',3,[0,.0025,.01,.04,.1,.2])]]
    normal=[dict(name='half-edge3-angular3-deep',host_h=3,pzt_h=3,method='shared',z='edge3deep',pz=5,grading='edge3',
        pzt_z_m=(np.array([0,.0025,.01,.04,.1,.2])*.001).tolist(),half_y=True,host_dof_budget=36000)]
    quarter=[dict(name=f'quarter-edge3-angular3-deep{n}',host_h=3,pzt_h=3,method='shared',z=z,pz=5,grading='edge3',
        pzt_z_m=(np.array([0,.0025,.01,.04,.1,.2])*.001).tolist(),half_y=True,quarter_voltage=True)
        for n,z in [(2,'edge3deep'),(4,'edge3deep4')]]
    deep8=[dict(quarter[-1],name='quarter-edge3-angular3-deep8',z='edge3deep8')]
    final=[dict(quarter[-1],name='quarter-edge3-angular4-deep4',host_h=4,pzt_h=4),
           dict(quarter[-1],name='quarter-edge4-angular3-deep4',z='edge4deep4',grading='edge4',pz=6,
                pzt_z_m=(np.array([0,.000625,.0025,.01,.04,.1,.2])*.001).tolist())]
    return {'shared':shared,'mismatch':mismatch,'thickness':thickness,'polynomial':polynomial,'edge':edge,'edge-confirm':confirm,'edge-final':last,'angular-confirm':angular,'normal-confirm':normal,'quarter-normal':quarter,'deep8':deep8,'final-directional':final,'all':shared+mismatch+thickness+polynomial+edge+confirm+last+angular+normal+quarter+deep8+final}[group]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--group',choices=['shared','mismatch','thickness','polynomial','edge','edge-confirm','edge-final','angular-confirm','normal-confirm','quarter-normal','deep8','final-directional','all'],default='shared')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or (out.exists() and not args.resume):raise ValueError('New project output or explicit resume required')
    out.mkdir(parents=True,exist_ok=args.resume)
    cases=schedule(args.group);pztmat=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    patches,count,original=base_patches(pztmat);del original
    plans=[]
    for case in cases:
        order=case.get('order',2)
        host,body=make_meshes(case,patches,count)
        forecast=len(host.element_nodes)*(3*(order+1)**3)**2*24*2
        plans.append(dict(**case,host_dofs=3*len(host.points_m),pzt_dofs=3*len(body.points_m),
            elements=len(host.element_nodes)+len(body.element_nodes),assembly_forecast_bytes=forecast,
            working_memory_projection_bytes=4*forecast+512*2**20,measured=False,
            modes=['S0','A0'] if case.get('half_y') else ['S0','A0','SH0']))
    available=psutil.virtual_memory().available
    if max(c['working_memory_projection_bytes'] for c in plans)>.8*available:raise MemoryError('Coupon preflight RAM forecast exceeds available memory')
    save(out/f'schedule-{args.group}.json',dict(cases=plans,available_ram_bytes=available,frequencies_hz=FREQUENCIES,
        modes=sorted(set(m for c in plans for m in c['modes'])),scope='6 x 6 x 3.175 mm bounded coupon with prescribed exterior incident profiles; boundary reflections retained; not a propagating-wave validation'))
    for case in cases:
        folder=out/case['name'];folder.mkdir(exist_ok=args.resume)
        if args.resume and all((folder/f'{f}.json').exists() and (folder/f'{f}.npz').exists() for f in FREQUENCIES):
            print('Preserved',case['name'],flush=True);continue
        tick=time.perf_counter()
        host,body=make_meshes(case,patches,count)
        model=ContactCoupon(host,body,Material(),pztmat,patches,count,method=case['method'],
            quadrature=case.get('quadrature',6),factor_ordering='MMD_AT_PLUS_A')
        initialization=time.perf_counter()-tick
        save(folder/'configuration.json',dict(**case,model=model.report,initialization_seconds=initialization))
        np.savez_compressed(folder/'mesh.npz',host_points_m=host.points_m,body_points_m=body.points_m,
            host_elements=host.element_nodes,body_elements=body.element_nodes)
        for f in FREQUENCIES:
            if args.resume and (folder/f'{f}.json').exists() and (folder/f'{f}.npz').exists():continue
            tick=time.perf_counter();responses=model.solve(f,modes=('S0','A0') if case.get('half_y') else ('S0','A0','SH0'))
            arrays={};rows=[]
            for mode,r in responses.items():
                if r['residual']>1e-9:raise ArithmeticError('Coupon algebraic residual exceeded unchanged research criterion')
                arrays.update({f'{mode}_{k}':v for k,v in r.items() if isinstance(v,np.ndarray)})
                rows.append(dict(mode=mode,frequency_hz=f,**{k:v for k,v in r.items() if not isinstance(v,np.ndarray)}))
            np.savez_compressed(folder/f'{f}.npz',**arrays)
            save(folder/f'{f}.json',dict(configuration=case['name'],frequency_hz=f,
                solve_seconds=time.perf_counter()-tick,results=rows,
                peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)))
            print(case['name'],f//1000,'kHz completed',flush=True)
        del model,host,body;gc.collect()
    save(out/f'completed-{args.group}.json',dict(completed=True,cases=[c['name'] for c in cases],
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,production_modified=False))


if __name__=='__main__':main()
