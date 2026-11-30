"""Isolate smooth Lamb-field interpolation using saved meshes; no host solve."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys
from types import SimpleNamespace
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from scipy import sparse
from traxis.defect_bond_research import curved_component
from traxis.defect_contact_research import affine_surface_batch
from traxis.defect_accuracy import incident_displacement
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import CENTERS,MAT
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def main():
    c=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json')),sectors=8)
    n=len(c.mesh.points_m);fixed=np.concatenate([c.lower+i*n for i in range(3)]);free=np.setdiff1d(np.arange(3*n),fixed)
    mass=sparse.block_diag([c.scalar_mass]*3).toarray();data=[]
    for name in ('q2-both-4','q2-both-6','q3-source-2','q3-source-4','q3-receiver-2','q3-receiver-4'):
        z=np.load(ROOT/'outputs/defect-contact-resolution/run-001'/f'{name}-defect'/'host-mapping.npz')
        xyz=z['expanded_points_m'];elements=z['element_nodes'];p=int(name[1]);faces=[]
        for e,ids in enumerate(elements):
            if np.max(abs(xyz[ids.reshape((p+1,)*3)[:,:,-1],2]-.003175))<1e-12:faces.append(('top',e,2,1))
        mesh=SimpleNamespace(order=p,geometry_order=p,points_m=xyz,element_nodes=elements,
            geometry_points_m=xyz,geometry_elements=elements,boundary_faces=faces)
        for j in (0,1):
            target=np.c_[c.mesh.points_m[c.lower,:2]+CENTERS[j],np.full(len(c.lower),.003175)]
            t=affine_surface_batch(mesh,target[:,:2]);active=np.unique(t.indices);t=t[:,active]
            for f in FREQUENCIES:
                a=c.stiffness+np.outer(c.g,c.g)/c.capacitance_f-(2*np.pi*f)**2*mass
                factor=lu_factor(a[np.ix_(free,free)])
                def voltage(bottom):
                    u=np.zeros(3*n,complex);u[fixed]=bottom
                    u[free]=lu_solve(factor,-a[np.ix_(free,fixed)]@bottom)
                    return c.g@u/c.capacitance_f
                for mode in ('S0','A0'):
                    exact=incident_displacement(target,f,.003175,mode,MAT)
                    sampled=incident_displacement(xyz[active],f,.003175,mode,MAT).reshape(3,-1)
                    interpolated=(t@sampled.T).T.ravel();v=voltage(exact);other=voltage(interpolated)
                    data.append(dict(configuration=name,port=j,frequency_hz=f,mode=mode,
                        surface_displacement_relative_percent=float(100*np.linalg.norm(interpolated-exact)/np.linalg.norm(exact)),
                        receiver_voltage_relative_percent=float(100*abs(other-v)/abs(v)) if abs(v)>1e-12 else None,
                        reference_voltage_v=v,interpolated_voltage_v=other))
    save(ROOT/'outputs/defect-interface-mechanism/smooth-incident-interpolation.json',dict(records=data,
        note='One-way exact analytical S0/A0 input versus interpolation on saved host mesh; no aluminum solve, no body backreaction, no correction applied to coupled results.'))
    print('Maximum smooth interpolation voltage difference %',max(r['receiver_voltage_relative_percent'] for r in data if r['receiver_voltage_relative_percent'] is not None))


if __name__=='__main__':main()
