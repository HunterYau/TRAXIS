"""Separate curved-Q2 PZT and resolved linear elastic adhesive references.

No spring fitting, contact penalty or altered constitutive coefficients. Bond
properties are caller-specified SI values; no salol properties are inferred.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .spectral_piezoelectric import disk_mesh,assemble,element_matrices
from .defect_piezo_research import ResearchPiezo
from .defect_accuracy import elastic_element
from .tensor_hex import line_rule
from .recess_hex import lagrange_values
from .config import Material


def curved_component(geometry,material,*,sectors=8,rings=1,layers=1,quadrature=8):
    """Same Q2 field but quadratic circle arcs instead of polygon chords."""
    if geometry.surface!='top' or geometry.poling_sign!=1 or geometry.in_plane_angle_rad!=0 or sectors%4:
        raise ValueError('Explicit top/+z unrotated Q2 geometry required')
    side_cells=sectors//4
    mesh=disk_mesh(geometry,side_cells=side_cells,radial_cells=rings,layers=layers,order=2)
    n=len(mesh.points_m)
    if n>500:raise MemoryError('Dense small component limited to 500 scalar nodes')
    points=mesh.points_m.copy();seen=np.zeros(n,bool);core=side_cells**2
    nodes=(line_rule(2)[0]+1)/2;r=geometry.radius_m;a=.45*r
    for side in range(4):
        angle=side*np.pi/2;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        for ir in range(rings):
            for j in range(side_cells):
                element=core+side*rings*side_cells+ir*side_cells+j
                u,v=np.meshgrid((ir+nodes)/rings,(j+nodes)/side_cells,indexing='ij')
                t=-1+2*v
                theta=np.pi*(-1+2*(j+nodes)/side_cells)/4
                controls=r*np.c_[np.cos(theta),np.sin(theta)]
                outer=np.einsum('vj,jc->vc',lagrange_values(2,2*nodes-1)[0],controls)
                xy=((1-u)[...,None]*np.stack([np.full_like(t,a),a*t],axis=-1)+u[...,None]*outer[None,:,:])@rotation.T
                for iz in range(layers):
                    ids=mesh.hexahedra[element*layers+iz].reshape(3,3,3)
                    new=np.broadcast_to(xy[:,:,None,:],(3,3,3,2))
                    for idx,coord in zip(ids.ravel(),new.reshape(-1,2)):
                        if seen[idx] and np.max(abs(points[idx,:2]-coord))>1e-13:
                            raise ArithmeticError('Curved PZT faces are discontinuous')
                        points[idx,:2]=coord;seen[idx]=True
    mesh=SimpleNamespace(**vars(mesh));mesh.points_m=points;mesh.geometry='quadratic circle arcs'
    return component_from_mesh(mesh,material,quadrature)


def component_from_mesh(mesh,material,quadrature=8):
    a=assemble(mesh,material,quadrature_order=quadrature,max_workspace_mib=256)
    n=len(mesh.points_m);z=mesh.points_m[:,2]
    lower=np.flatnonzero(abs(z-z.min())<1e-14);upper=np.flatnonzero(abs(z-z.max())<1e-14)
    inside=np.setdiff1d(np.arange(n),np.r_[lower,upper]);factor=splu(a.dielectric[inside][:,inside].tocsc())
    psi=np.zeros(n);psi[upper]=1.;psi[inside]=-factor.solve(a.dielectric[inside]@psi)
    bi=a.coupling[:,inside].toarray();k=a.stiffness.toarray()+bi@factor.solve(bi.T)
    cap=float(psi@a.dielectric@psi);eg=[]
    for ids in mesh.hexahedra:eg.append(element_matrices(mesh.points_m[ids],material,2,quadrature)[2]@psi[ids])
    result=ResearchPiezo(mesh,k,a.mass[:n,:n].tocsr(),np.asarray(a.coupling@psi),cap,psi,np.asarray(eg),
        lower,np.setdiff1d(np.arange(n),lower),material)
    result.report=dict(geometry=getattr(mesh,'geometry','polygon'),volume_m3=a.volume_m3,
        nodes=n,quadrature=quadrature,consistent_mass=True,capacitance_f=cap)
    result.electrical_operators=a;result.electrical_inside=inside;result.electrical_factor=factor
    return result


def resolved_bond(component,thickness_m,material,*,quadrature=8):
    """Explicit Q2 adhesive volume, displacement-continuous with PZT.

    No electrical DOFs are assigned to the adhesive. It is a mechanical bond
    under an electroded wafer, not an electrically active piezoelectric region.
    """
    if not isinstance(material,Material) or not np.isfinite(thickness_m) or thickness_m<=0:
        raise ValueError('Positive bond thickness and explicit elastic material required')
    mesh=component.mesh;n=len(mesh.points_m);bottom=component.lower
    xyz=mesh.points_m.copy();xyz[:,2]+=thickness_m
    position={int(i):j for j,i in enumerate(bottom)};nb=len(bottom)
    points=np.vstack([xyz,np.c_[xyz[bottom,:2],np.zeros(nb)],np.c_[xyz[bottom,:2],np.full(nb,thickness_m/2)]])
    if len(points)>900:raise MemoryError('Resolved component reference limited to 900 scalar nodes')
    adhesive=[]
    for ids in mesh.hexahedra:
        ids=ids.reshape(3,3,3)
        if not np.all(np.isin(ids[:,:,0],bottom)):continue
        face=ids[:,:,0];mapping=np.vectorize(position.__getitem__)(face)
        adhesive.append(np.stack([n+mapping,n+nb+mapping,face],axis=2).ravel())
    adhesive=np.asarray(adhesive)
    fake=SimpleNamespace(order=2,geometry_order=2,points_m=points,element_nodes=adhesive,
        geometry_points_m=points,geometry_elements=adhesive)
    total=len(points);k=np.zeros((3*total,3*total));scalar=sparse.lil_matrix((total,total))
    old=np.concatenate([np.arange(n)+c*total for c in range(3)])
    k[np.ix_(old,old)]=component.stiffness;scalar[:n,:n]=component.scalar_mass
    volume=0.
    for e,ids in enumerate(adhesive):
        ke,me,report=elastic_element(fake,e,material,quadrature)
        vd=np.concatenate([ids+c*total for c in range(3)]);k[np.ix_(vd,vd)]+=ke
        for row,i in enumerate(ids):scalar[i,ids]+=me[row]
        volume+=report['volume_m3']
    piezo_mesh=SimpleNamespace(**vars(mesh));piezo_mesh.points_m=points
    # Only PZT elements enter charge diagnostics; adhesive elements are separate.
    piezo_mesh.adhesive_hexahedra=adhesive
    g=np.zeros(3*total);g[old]=component.g;psi=np.r_[component.psi,np.zeros(2*nb)]
    lower=np.arange(n,n+nb)
    result=ResearchPiezo(piezo_mesh,k,scalar.tocsr(),g,component.capacitance_f,psi,component.element_g,
        lower,np.setdiff1d(np.arange(total),lower),component.material)
    result.report=dict(pzt=component.report,bond_thickness_m=thickness_m,
        bond_material=dict(young_pa=material.young_pa,poisson=material.poisson,density_kg_m3=material.density_kg_m3),
        bond_volume_m3=volume,bond_mass_kg=material.density_kg_m3*volume,
        model='resolved 3D Q2 linear elastic adhesive, full consistent mass',specimen_identified=False)
    result.piezo_reference=component
    return result
