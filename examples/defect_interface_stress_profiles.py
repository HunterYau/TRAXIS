"""One-sided contact-edge stress/strain samples from stored small coupons."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import json
import numpy as np
from traxis.defect_accuracy import tensor_basis
from traxis.pzt_contact_coupon_research import base_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_interface_mechanism import make_meshes
from examples.defect_physics_audit import ROOT,save


def point_fields(mesh,u,patch,uv,z,material,potential=None):
    uc,vc=mesh.patch_cuts[patch]
    i=int(np.clip(np.searchsorted(uc,uv[0],side='right')-1,0,len(uc)-2))
    j=int(np.clip(np.searchsorted(vc,uv[1],side='right')-1,0,len(vc)-2))
    k=int(np.clip(np.searchsorted(mesh.zknots,z,side='right')-1,0,len(mesh.zknots)-2))
    element=mesh.planar[patch,i,j]-(len(mesh.zknots)-2-k);ids=mesh.element_nodes[element]
    ref=np.array([[2*(uv[0]-uc[i])/(uc[i+1]-uc[i])-1,2*(uv[1]-vc[j])/(vc[j+1]-vc[j])-1,
        2*(z-mesh.zknots[k])/(mesh.zknots[k+1]-mesh.zknots[k])-1]])
    shape,dn=tensor_basis(mesh.order,ref);jac=dn[0]@mesh.points_m[ids];grad=np.linalg.solve(jac,dn[0])
    gradient=np.asarray(u).reshape(3,-1)[:,ids]@grad.T
    strain=np.array([gradient[0,0],gradient[1,1],gradient[2,2],gradient[1,2]+gradient[2,1],gradient[0,2]+gradient[2,0],gradient[0,1]+gradient[1,0]])
    if potential is None:
        lam,mu=material.lame;c=np.diag([2*mu]*3+[mu]*3);c[:3,:3]+=lam
        stress=c@strain;electric=np.zeros(3,complex)
    else:
        c,e,eps=material.stress_charge;electric=-grad@potential[ids];stress=c@strain-e.T@electric
    return dict(xyz_m=shape[0]@mesh.points_m[ids],strain_eng=strain,stress_pa=stress,electric_field_v_m=electric)


def main():
    root=ROOT/'outputs/defect-interface-mechanism/coupons-001'
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,c=base_patches(pm)
    rows=[]
    for name in ('shared-h2-uniform2','shared-h2','shared-h3','shared-edge1','shared-edge2','shared-edge3','shared-edge4'):
        folder=root/name;case=json.loads((folder/'configuration.json').read_text());host,body=make_meshes(case,patches,count)
        z=body.points_m[:,2];lower=np.flatnonzero(abs(z-z.min())<1e-14);upper=np.flatnonzero(abs(z-z.max())<1e-14)
        inside=np.setdiff1d(np.arange(len(z)),np.r_[lower,upper])
        for f in (50000,300000):
            data=np.load(folder/f'{f}.npz')
            for mode in ('S0','A0'):
                phi=np.zeros(len(z),complex);potential=data[f'{mode}_potential_v'];phi[inside]=potential[:-1];phi[upper]=potential[-1]
                for distance in (2e-6,5e-6,10e-6,20e-6,50e-6,100e-6,200e-6):
                    uv=[1-2*distance/.00044,0.]
                    h=point_fields(host,data[f'{mode}_host_displacement_m'],4,uv,.003175-1e-12,Material())
                    b=point_fields(body,data[f'{mode}_pzt_displacement_m'],4,uv,1e-12,pm,phi)
                    rows.append(dict(configuration=name,frequency_hz=f,mode=mode,nominal_edge_distance_m=distance,
                        actual_edge_distance_m=float(np.linalg.norm(patches[4,-1,1]-h['xyz_m'][:2])),
                        aluminum=h,pzt=b,traction_difference_pa=h['stress_pa'][[4,3,2]]-b['stress_pa'][[4,3,2]]))
    save(root/'contact-edge-stress-profiles.json',dict(records=rows,
        note='Fixed physical sampling positions on the shared geometric patch; nominal distance is a reference-coordinate distance. One-sided recovered stresses are diagnostics, not independently equilibrated tractions or singularity exponents. No stress correction or new solve.'))
    print('Recorded',len(rows),'edge stress/strain samples')


if __name__=='__main__':main()
