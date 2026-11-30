"""Tractions, discrete angular content and composite small-defect hosts."""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from .config import Plate
from .defect_accuracy import tensor_basis,assemble_reference,ElasticReference
from .recess_hex import evaluate_geometry
from .tensor_hex import line_rule


def traction_residuals(mesh,displacement,material,*,quadrature=8,edge_exclusion=.1,corner_distance_m=None):
    """Strong stress-traction residual, distinct from the weak natural BC.

    Omit a declared fraction near every face edge; ideal re-entrant corner
    maxima are not convergence observables. No pointwise traction correction.
    """
    if not 0<=edge_exclusion<.5:raise ValueError('Invalid corner exclusion')
    ns=len(mesh.points_m);u=np.asarray(displacement).reshape(3,ns);lam,mu=material.lame
    if corner_distance_m is not None and (corner_distance_m<=0 or not hasattr(mesh,'recess')):
        raise ValueError('Physical corner exclusion requires one recorded recess and positive distance')
    x,w=np.polynomial.legendre.leggauss(quadrature)
    if corner_distance_m is None:x*=1-2*edge_exclusion;w*=1-2*edge_exclusion
    a,b=np.meshgrid(x,x,indexing='ij');weights=np.outer(w,w).ravel();summary={};saved=[]
    for name,e,axis,side in mesh.boundary_faces:
        if name not in ('recess_wall','recess_floor'):continue
        ref=np.empty((a.size,3));ref[:,axis]=-1 if side==0 else 1
        rest=[j for j in range(3) if j!=axis];ref[:,rest]=np.c_[a.ravel(),b.ravel()]
        xyz,jac=evaluate_geometry(mesh,int(e),ref);_,dn=tensor_basis(mesh.order,ref)
        grad=np.einsum('qri,qrn->qin',np.linalg.inv(jac),dn)
        gradient=np.einsum('cn,qjn->qcj',u[:,mesh.element_nodes[e]],grad)
        strain=(gradient+gradient.swapaxes(1,2))/2
        stress=2*mu*strain+lam*np.trace(strain,axis1=1,axis2=2)[:,None,None]*np.eye(3)
        area_vector=np.cross(jac[:,:,(axis+1)%3],jac[:,:,(axis+2)%3])*(-1 if side==0 else 1)
        measure=np.linalg.norm(area_vector,axis=1);normal=area_vector/measure[:,None]
        traction=np.einsum('qij,qj->qi',stress,normal)
        weight=weights*measure
        if corner_distance_m is not None:
            recess=mesh.recess;delta=corner_distance_m
            keep=(xyz[:,2]>delta)&(abs(xyz[:,2]-recess.depth_m)>delta) if name=='recess_wall' else (
                np.linalg.norm(xyz[:,:2]-[recess.x_m,recess.y_m],axis=1)<recess.radius_m-delta)
            weight=weight*keep
        row=summary.setdefault(name,dict(area_m2=0.,traction_squared=0.,stress_squared=0.))
        row['area_m2']+=float(weight.sum());row['traction_squared']+=float(weight@np.sum(abs(traction)**2,axis=1))
        row['stress_squared']+=float(weight@np.sum(abs(stress)**2,axis=(1,2)))
        saved.append(dict(name=name,element=int(e),xyz_m=xyz,traction_pa=traction,stress_pa=stress,weights_m2=weight))
    for row in summary.values():
        row['traction_rms_pa']=np.sqrt(row['traction_squared']/row['area_m2'])
        row['local_stress_rms_pa']=np.sqrt(row['stress_squared']/row['area_m2'])
        row['traction_to_local_stress_percent']=100*np.sqrt(row['traction_squared']/max(row['stress_squared'],1e-300))
    return dict(edge_exclusion_fraction=edge_exclusion if corner_distance_m is None else None,
        physical_corner_exclusion_m=corner_distance_m,summary=summary,faces=saved,
        warning='Strong recovered-stress residual, not the assembled weak equilibrium residual')


def angular_content(port,trace,*,orders=(-2,-1,0,1,2)):
    """Periodic diffraction harmonics, NOT isolated-hole far-field angles."""
    yz=port.cell.yz;mass=port.cell.cross_mass;n=len(yz);width=port.cell.axes[1][-1]
    u=np.asarray(trace);result=[]
    for order in orders:
        ky=2*np.pi*order/width;vectors=[]
        for c in range(3):
            for z in np.unique(yz[:,1]):
                v=np.zeros(3*n,complex);keep=abs(yz[:,1]-z)<1e-13
                v[c*n+np.flatnonzero(keep)]=np.exp(-1j*ky*yz[keep,0]);vectors.append(v)
        basis=np.stack(vectors,axis=1)
        coefficients=np.linalg.solve(basis.conj().T@mass@basis,basis.conj().T@mass@u)
        field=basis@coefficients
        result.append(dict(transverse_order=order,ky_rad_m=ky,
            projected_displacement_mass_norm=float(np.sqrt(np.vdot(field,mass@field).real)),
            projected_coefficients=coefficients))
    return result


def mechanical_reference(host):
    n=host.stiffness.shape[0]
    return SimpleNamespace(host=host,k=host.stiffness,m=host.mass,g=np.zeros((n,0)),cap=np.zeros(0),ndof=n)


def uniform_host(cell,cells_x):
    p=cell.order;axes=cell.axes;g=(line_rule(p)[0]+1)/2
    if type(cells_x) is not int or not 1<=cells_x<=16 or 3*(cells_x*p+1)*len(axes[1])*len(axes[2])>12000:
        raise MemoryError('Uniform reference is restricted to small component chains, checked before allocation')
    x=np.r_[np.concatenate([(i+g[:-1])*cell.length_m for i in range(cells_x)]),cells_x*cell.length_m]
    points=np.stack(np.meshgrid(x,axes[1],axes[2],indexing='ij'),axis=-1).reshape(-1,3)
    shape=(len(x),len(axes[1]),len(axes[2]));ny=(shape[1]-1)//p;nz=(shape[2]-1)//p;elements=[]
    for i in range(cells_x):
        for j in range(ny):
            for k in range(nz):
                ii,jj,kk=np.meshgrid(i*p+np.arange(p+1),j*p+np.arange(p+1),k*p+np.arange(p+1),indexing='ij')
                elements.append(np.ravel_multi_index((ii,jj,kk),shape).ravel())
    elements=np.asarray(elements)
    mesh=SimpleNamespace(order=p,geometry_order=p,points_m=points,element_nodes=elements,
        geometry_points_m=points,geometry_elements=elements,plate=Plate(x[-1],axes[1][-1],axes[2][-1]),boundary_faces=[])
    return assemble_reference(mesh,cell.material,8)


def join_hosts(first,second):
    """Conforming serial union; preserves both separately meshed recesses.

    Same through-thickness and transverse trace discretizations are required.
    No homogenization or linear addition of scattered signals is used.
    """
    a,b=first.mesh,second.mesh
    if a.order!=b.order or a.geometry_order!=b.geometry_order or a.plate.height_m!=b.plate.height_m or a.plate.thickness_m!=b.plate.thickness_m:
        raise ValueError('Serial component discretizations differ')
    maps=[];coordinates=[];tables={}
    for mesh,offset in ((a,0.),(b,a.plate.width_m)):
        ids=[]
        for xyz in mesh.points_m+[offset,0,0]:
            key=tuple(np.round(xyz,13))
            if key not in tables:tables[key]=len(coordinates);coordinates.append(xyz)
            ids.append(tables[key])
        maps.append(np.asarray(ids))
    n=len(coordinates);k=sparse.csr_matrix((3*n,3*n));m=k.copy()
    for host,ids in zip((first,second),maps):
        ns=len(ids);q=sparse.coo_matrix((np.ones(ns),(np.arange(ns),ids)),shape=(ns,n)).tocsr()
        q=sparse.block_diag([q]*3,format='csr');k+=q.T@host.stiffness@q;m+=q.T@host.mass@q
    geometry=[];gelements=[];elements=[];faces=[];count=0
    for mesh,ids,offset in ((a,maps[0],0.),(b,maps[1],a.plate.width_m)):
        gelements.extend(mesh.geometry_elements+len(geometry));geometry.extend(mesh.geometry_points_m+[offset,0,0])
        elements.extend(ids[mesh.element_nodes])
        faces.extend([(name,e+count,axis,side) for name,e,axis,side in mesh.boundary_faces if name in ('top','bottom','recess_wall','recess_floor')])
        count+=len(mesh.element_nodes)
    mesh=SimpleNamespace(order=a.order,geometry_order=a.geometry_order,points_m=np.asarray(coordinates),
        element_nodes=np.asarray(elements),geometry_points_m=np.asarray(geometry),geometry_elements=np.asarray(gelements),
        plate=Plate(a.plate.width_m+b.plate.width_m,a.plate.height_m,a.plate.thickness_m),boundary_faces=faces)
    return ElasticReference(mesh,k.tocsr(),m.tocsr(),dict(dofs=3*n,elements=len(elements),
        volume_m3=first.report['volume_m3']+second.report['volume_m3'],geometry='two conformingly joined recess components'))


def nested_mesh(mesh,factors):
    """Conforming uniform xy and/or z h refinement on FIXED polynomial geometry.

    xy factors must agree so differently oriented patch blocks still share
    complete traces. No hanging-node approximation is introduced.
    """
    if len(factors)!=3 or factors[0]!=factors[1] or any(v not in (1,2) for v in factors):
        raise ValueError('Use matched xy subdivision 1/2 and z subdivision 1/2')
    p,g=mesh.order,mesh.geometry_order
    lists=[]
    for degree in (p,g):
        points=[];elements=[];lookup={};nodes=line_rule(degree)[0];disagreement=0.
        for e in range(len(mesh.element_nodes)):
            for index in np.ndindex(tuple(factors)):
                axes=[-1+(2*j+nodes+1)/count for j,count in zip(index,factors)]
                reference=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
                xyz=evaluate_geometry(mesh,int(e),reference)[0];ids=[]
                for coord in xyz:
                    key=tuple(np.round(coord,13))
                    if key not in lookup:lookup[key]=len(points);points.append(coord)
                    else:disagreement=max(disagreement,float(np.max(abs(points[lookup[key]]-coord))))
                    ids.append(lookup[key])
                elements.append(ids)
        if disagreement>1e-12:raise ArithmeticError('Refined shared geometry disagrees')
        lists.append((np.asarray(points),np.asarray(elements)))
    boundary=[];children=int(np.prod(factors))
    for name,e,axis,side in mesh.boundary_faces:
        for child,index in enumerate(np.ndindex(tuple(factors))):
            if index[axis]==(0 if side==0 else factors[axis]-1):boundary.append((name,e*children+child,axis,side))
    attrs={key:getattr(mesh,key) for key in ('order','geometry_order','plate','recess','defective') if hasattr(mesh,key)}
    attrs.update(points_m=lists[0][0],element_nodes=lists[0][1],
        geometry_points_m=lists[1][0],geometry_elements=lists[1][1],boundary_faces=boundary)
    corners=lists[0][1].reshape((-1,p+1,p+1,p+1))[:,
        (0,-1,-1,0,0,-1,-1,0),(0,0,-1,-1,0,0,-1,-1),(0,0,0,0,-1,-1,-1,-1)]
    ids,inverse=np.unique(corners,return_inverse=True)
    attrs['corner_points_m']=lists[0][0][ids];attrs['corner_elements']=inverse.reshape(-1,8)
    if hasattr(mesh,'cell_faces'):attrs['cell_faces']=np.repeat(mesh.cell_faces,children)
    return SimpleNamespace(**attrs)


def fundamental_scattering(port,trace,incident_power_w):
    decomposition=port.decompose(trace);records={}
    for mode in ('S0','A0','SH0'):
        basis=port.fundamental(mode);index=basis['index'];raw=port.modes[:,index]
        factor=np.vdot(raw,basis['trace'])/np.vdot(raw,raw)
        coefficient=decomposition['coefficients'][index]/factor
        amplitude=coefficient*np.sqrt(port.power(basis['trace'])/incident_power_w)
        records[mode]=dict(power_fraction=float(abs(amplitude)**2),complex_power_normalized_amplitude=amplitude,
            phase_deg=float(np.angle(amplitude,deg=True)),overlap=basis['overlap'])
    return records
