"""Selected-element quadrature verification, without mechanical solves."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from traxis.config import Material
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_contact_coupon_research import base_patches
from traxis.defect_accuracy import tensor_basis,elastic_element
from traxis.spectral_piezoelectric import element_matrices
from examples.defect_resolution_transfer import configurations,meshes,FLOOR
from examples.defect_physics_audit import ROOT,save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,c=base_patches(pm)
    dn=tensor_basis(2,np.zeros((1,3)))[1][0];rows=[];tick=time.perf_counter()
    for name in ('defect-floor2p5um-deep16-angular4','defect-floor2p5um-deep12-angular5'):
        h,b=meshes(configurations()[name],patches,count,FLOOR)
        for kind,mesh in (('aluminum',h),('pzt',b)):
            jac=np.einsum('an,enb->eab',dn,mesh.points_m[mesh.element_nodes]);det=np.linalg.det(jac);condition=np.linalg.cond(jac)
            selected=sorted(set((0,len(det)-1,int(det.argmin()),int(det.argmax()),int(condition.argmax()))))
            for element in selected:
                operators=[]
                for q in (6,8,10):
                    if kind=='aluminum':
                        k,m,r=elastic_element(mesh,element,Material(),q);operators.append(dict(stiffness=k,mass=m))
                    else:
                        k,m,bc,d,v=element_matrices(mesh.points_m[mesh.element_nodes[element]],pm,2,q)
                        operators.append(dict(stiffness=k,mass=m,coupling=bc,dielectric=d))
                differences={}
                for ix,label in ((0,'q6_to_q8'),(1,'q8_to_q10')):
                    differences[label]={key:float(100*np.linalg.norm(operators[ix][key]-operators[ix+1][key])/np.linalg.norm(operators[ix+1][key])) for key in operators[ix]}
                rows.append(dict(configuration=name,body=kind,element=element,center_jacobian_m3=float(det[element]),
                    center_jacobian_condition=float(condition[element]),operator_differences_percent=differences))
    save(out/'element-quadrature-verification.json',dict(results=rows,seconds=time.perf_counter()-tick,
        selection='First, last, minimum/maximum center Jacobian determinant and maximum center condition; union without duplicates',
        limitation='Selected-element operator tests, not a global a posteriori quadrature error bound',mechanical_solves=0))
    print('Selected elements',len(rows),'max operator difference %',max(value for r in rows for pair in r['operator_differences_percent'].values() for value in pair.values()),flush=True)


if __name__=='__main__':main()
