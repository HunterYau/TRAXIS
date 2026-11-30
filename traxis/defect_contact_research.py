"""Independent L2 trace projection for small nonmatching PZT contact meshes.

Nodal tying remains the original reference. The optional mortar projection is
assembled from the SAME contact geometry and transforms both K and M by T.T/T.
It is a weak perfect tie, not an adhesive or a penalty stiffness correction.
"""
from copy import copy
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from .defect_accuracy import tensor_basis,surface_interpolation
from .defect_piezo_research import CoupledDefectReference


def affine_surface_batch(mesh,xy):
    """Exact vectorized inverse on certified affine top faces; generic fallback.

    Affineness is checked on every geometry control point, not just corners.
    This changes neither the trace basis nor quadrature or physical geometry.
    """
    from .recess_hex import evaluate_geometry
    from .tensor_hex import line_rule
    xy=np.asarray(xy);remaining=np.ones(len(xy),bool);rows=[];cols=[];values=[]
    for name,e,axis,side in mesh.boundary_faces:
        if name!='top' or axis!=2:continue
        e=int(e);z=-1. if side==0 else 1.;center,jac=evaluate_geometry(mesh,e,np.array([[0.,0.,z]]))
        g=line_rule(mesh.geometry_order)[0];a,b=np.meshgrid(g,g,indexing='ij');reference=np.c_[a.ravel(),b.ravel(),np.full(a.size,z)]
        actual=evaluate_geometry(mesh,e,reference)[0];predicted=center+(reference-[0,0,z])@jac[0].T
        if np.max(abs(actual-predicted))>1e-13:continue
        indices=np.flatnonzero(remaining)
        if not len(indices):break
        local=np.linalg.solve(jac[0,:2,:2],(xy[indices]-center[0,:2]).T).T
        keep=np.max(abs(local),axis=1)<=1+1e-11;selected=indices[keep]
        if not len(selected):continue
        shape=tensor_basis(mesh.order,np.c_[np.clip(local[keep],-1,1),np.full(len(selected),z)])[0]
        ii,jj=np.nonzero(abs(shape)>1e-15);rows.extend(selected[ii]);cols.extend(mesh.element_nodes[e][jj]);values.extend(shape[ii,jj])
        remaining[selected]=False
    if remaining.any():
        indices=np.flatnonzero(remaining);fallback=surface_interpolation(mesh,xy[indices]).tocoo()
        rows.extend(indices[fallback.row]);cols.extend(fallback.col);values.extend(fallback.data)
    return sparse.coo_matrix((values,(rows,cols)),shape=(len(xy),len(mesh.points_m))).tocsr()


def contact_integrals(host_mesh,component,center,*,quadrature=6,subdivisions=1):
    if not 3<=quadrature<=12 or subdivisions not in (1,2,4,8):
        raise ValueError('Bounded Gauss quadrature and subdivision counts required')
    n=len(component.mesh.points_m);bottom=component.lower;nb=len(bottom)
    nslave=np.zeros((n,nb));nslave[bottom,np.arange(nb)]=1.
    faces=[]
    elements=list(component.mesh.hexahedra)
    if hasattr(component.mesh,'adhesive_hexahedra'):elements+=list(component.mesh.adhesive_hexahedra)
    for ids in elements:
        face=ids.reshape(3,3,3)[:,:,0]
        if np.all(np.isin(face,bottom)):faces.append(ids)
    if len(faces)*quadrature**2*subdivisions**2>20000:
        raise MemoryError('Contact quadrature reference exceeds its 20k-point allocation budget')
    x,w=np.polynomial.legendre.leggauss(quadrature)
    matrices=[];coordinates=[];weights=[]
    for ids in faces:
        for i in range(subdivisions):
            for j in range(subdivisions):
                a=-1+(2*i+x+1)/subdivisions;b=-1+(2*j+x+1)/subdivisions
                uu,vv=np.meshgrid(a,b,indexing='ij');points=np.c_[uu.ravel(),vv.ravel(),np.full(uu.size,-1.)]
                shape,derivative=tensor_basis(2,points);xyz=shape@component.mesh.points_m[ids]
                du=derivative[:,0]@component.mesh.points_m[ids];dv=derivative[:,1]@component.mesh.points_m[ids]
                area=np.linalg.norm(np.cross(du,dv),axis=1)*np.outer(w,w).ravel()/subdivisions**2
                matrices.append(shape@nslave[ids]);coordinates.append(xyz[:,:2]+center);weights.append(area)
    if not faces:raise ValueError('No contact faces found')
    ns=np.vstack(matrices);xy=np.vstack(coordinates);weight=np.concatenate(weights)
    master=affine_surface_batch(host_mesh,xy)
    mass=ns.T@(weight[:,None]*ns);cross=ns.T@(sparse.diags(weight)@master)
    projection=solve(mass,cross,assume_a='pos')
    nodal=surface_interpolation(host_mesh,component.mesh.points_m[bottom,:2]+center)
    return dict(projection=sparse.csr_matrix(projection),nodal=nodal,slave_values=ns,
        master_values=master,weights_m2=weight,mass=mass,cross=cross,xy_m=xy,
        weak_residual_relative=float(np.linalg.norm(mass@projection-cross)/max(np.linalg.norm(cross),1e-300)),
        partition_error=float(np.max(abs(projection@np.ones(master.shape[1])-1))),area_m2=float(weight.sum()))


def displacement_gap(integrals,host_displacement,contact_map):
    u=np.asarray(host_displacement);slave=integrals['slave_values']@(contact_map@u)
    master=integrals['master_values']@u;weights=integrals['weights_m2']
    gap=slave-master;norm=float(np.sqrt(np.sum(weights[:,None]*abs(master)**2)))
    absolute=float(np.sqrt(np.sum(weights[:,None]*abs(gap)**2)))
    return dict(weighted_gap_norm_m2=absolute,weighted_master_norm_m2=norm,
        gap_relative_percent=100*absolute/norm if norm>1e-30 else None,
        weak_gap_relative=float(np.linalg.norm(integrals['slave_values'].T@(weights[:,None]*gap))/max(norm*np.sqrt(weights.sum()),1e-300)))


def mortar_reference(host,component,centers,*,quadrature=6,subdivisions=1):
    original=bounded_coupled_reference(host,component,centers);result=copy(original)
    result.nodal_reference=original;result.maps=[];result.contact_maps=[];result.contact_integrals=[]
    n=len(component.mesh.points_m);nf=len(component.free);ns=len(host.mesh.points_m);ndof=original.ndof
    k=sparse.block_diag([host.stiffness,sparse.csr_matrix((ndof-3*ns,)*2)],format='csr')
    m=sparse.block_diag([host.mass,sparse.csr_matrix((ndof-3*ns,)*2)],format='csr')
    bm=sparse.block_diag([component.scalar_mass]*3,format='csr');g=[]
    for j,center in enumerate(centers):
        integral=contact_integrals(host.mesh,component,np.asarray(center),quadrature=quadrature,subdivisions=subdivisions)
        contact=integral['projection'];rr=[];cc=[];data=[]
        coo=contact.tocoo()
        for c in range(3):
            rr.extend(component.lower[coo.row]+c*n);cc.extend(coo.col+c*ns);data.extend(coo.data)
            rr.extend(component.free+c*n);cc.extend(3*ns+j*3*nf+c*nf+np.arange(nf));data.extend(np.ones(nf))
        t=sparse.coo_matrix((data,(rr,cc)),shape=(3*n,ndof)).tocsr()
        k+=t.T@sparse.csr_matrix(component.stiffness)@t;m+=t.T@bm@t;g.append(t.T@component.g)
        result.maps.append(t);result.contact_maps.append(contact);result.contact_integrals.append(integral)
    result.k,result.m,result.g=k.tocsr(),m.tocsr(),np.stack(g,axis=1)
    result.interface_method='consistent L2 mortar projection, full K/M congruence'
    return result


def bounded_coupled_reference(host,component,centers,*,force_direct=False):
    """Assemble small references beyond the original 7000-DOF budget separately.

    Construct the ORIGINAL map formula and perform the identical global
    congruence assembly. The original class and its allocation guard remain.
    """
    import psutil
    centers=np.asarray(centers,dtype=float)
    if centers.ndim!=2 or centers.shape[1]!=2 or not len(centers) or not np.isfinite(centers).all():
        raise ValueError('Finite physical transducer centers required')
    radius=np.max(np.linalg.norm(component.mesh.points_m[:,:2],axis=1))
    for j in range(len(centers)):
        if np.any(np.linalg.norm(centers[j+1:]-centers[j],axis=1)<2*radius):
            raise ValueError('Overlapping physical transducer bodies are unsupported')
    ns=len(host.mesh.points_m);n=len(component.mesh.points_m);nf=len(component.free)
    ndof=3*ns+len(centers)*3*nf
    if ndof<=7000 and not force_direct:return CoupledDefectReference(host,component,centers)
    if ndof>12000 or psutil.virtual_memory().available<3*2**30:
        raise MemoryError('Expanded component-only reference exceeds 12k DOFs or available 3 GiB budget')
    from types import SimpleNamespace
    result=SimpleNamespace(host=host,component=component,centers=np.asarray(centers),ndof=ndof)
    result.maps=[];result.contact_maps=[];result.interface_checks=[]
    k=sparse.block_diag([host.stiffness,sparse.csr_matrix((ndof-3*ns,)*2)],format='csr')
    m=sparse.block_diag([host.mass,sparse.csr_matrix((ndof-3*ns,)*2)],format='csr')
    bm=sparse.block_diag([component.scalar_mass]*3,format='csr');g=[]
    for j,center in enumerate(centers):
        contact=surface_interpolation(host.mesh,component.mesh.points_m[component.lower,:2]+center)
        rr=[];cc=[];data=[];coo=contact.tocoo()
        for c in range(3):
            rr.extend(component.lower[coo.row]+c*n);cc.extend(coo.col+c*ns);data.extend(coo.data)
            rr.extend(component.free+c*n);cc.extend(3*ns+j*3*nf+c*nf+np.arange(nf));data.extend(np.ones(nf))
        t=sparse.coo_matrix((data,(rr,cc)),shape=(3*n,ndof)).tocsr()
        result.maps.append(t);result.contact_maps.append(contact)
        k+=t.T@sparse.csr_matrix(component.stiffness)@t;m+=t.T@bm@t;g.append(t.T@component.g)
    result.k,result.m,result.g=k.tocsr(),m.tocsr(),np.stack(g,axis=1)
    result.cap=np.full(len(centers),component.capacitance_f)
    return result
