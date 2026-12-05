"""Exact y-reflection specialization for eligible centered configurations.

u_x/u_z and potential are even; u_y is odd. SH and converted modes in this
sector remain. This is not valid for off-axis defects, sources or sensors.
Original full meshes and solvers are never changed. R reconstructs the full
physical state; R.T M_full R=2 M_half and likewise for coupled stiffness.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse

def verify_mesh_reflection(mesh,plane):
    """Check actual complete element connectivity, not just node positions."""
    points=np.round(mesh.points_m,13);other=points.copy();other[:,1]=np.round(2*plane-points[:,1],13)
    dtype=np.dtype([('x','<f8'),('y','<f8'),('z','<f8')]);a=np.ascontiguousarray(points).view(dtype).ravel();b=np.ascontiguousarray(other).view(dtype).ravel();order=np.argsort(a);at=np.searchsorted(a[order],b)
    if np.any(at==len(a)) or not np.array_equal(a[order[at]],b):raise ValueError('Reflection changes mesh nodes')
    permutation=order[at];cells=np.sort(mesh.hexahedra,axis=1);reflected=np.sort(permutation[mesh.hexahedra],axis=1)
    rowtype=np.dtype([(f'n{j}','<i8') for j in range(cells.shape[1])]);left=np.ascontiguousarray(cells,dtype=np.int64).view(rowtype).ravel();right=np.ascontiguousarray(reflected,dtype=np.int64).view(rowtype).ravel()
    if not np.array_equal(np.sort(left),np.sort(right)):raise ValueError('Reflection changes actual element connectivity')
    return dict(nodes=len(a),elements=len(cells),node_and_element_reflection_verified=True)

def half_mesh(mesh,plane=0.):
    xyz=mesh.points_m;cells=mesh.hexahedra;tol=1e-12
    lo=xyz[cells,1].min(axis=1);hi=xyz[cells,1].max(axis=1)
    if np.any((lo<plane-tol)&(hi>plane+tol)):raise ValueError('Symmetry plane cuts an element; no remeshing allowed')
    selected=cells[lo>=plane-tol];used=np.unique(selected);lookup=np.full(len(xyz),-1,int);lookup[used]=np.arange(len(used));p=xyz[used];c=lookup[selected]
    return SimpleNamespace(points_m=p,hexahedra=c,element_nodes=c,geometry_points_m=p,geometry_elements=c,order=2,geometry_order=2),used

def node_reflection(full,half,plane):
    # Structured coordinate keys avoid a quadratic nearest-node search.
    a=np.round(half,13);b=full.copy();b[:,1]=plane+abs(b[:,1]-plane);b=np.round(b,13)
    dtype=np.dtype([('x','<f8'),('y','<f8'),('z','<f8')]);ak=np.ascontiguousarray(a).view(dtype).ravel();bk=np.ascontiguousarray(b).view(dtype).ravel();order=np.argsort(ak);positions=np.searchsorted(ak[order],bk)
    if np.any(positions==len(ak)) or not np.array_equal(ak[order[positions]],bk):raise ValueError('Mesh is not reflection symmetric')
    return order[positions]

def physical_reconstruction(full_host,full_body,half,plane):
    hf=full_host.points_m;hh=half.host_mesh.points_m;bf=full_body.points_m;bh=half.body_mesh.points_m;nh=len(hf);nhh=len(hh)
    rows=[];cols=[];values=[];lookup=np.full(half.physical_dofs,-1,int);lookup[half.free]=np.arange(half.n)
    for full_xyz,half_xyz,full_offset,half_offset,pivot in [(hf,hh,0,0,plane)]+[(bf[bf[:,2]>bf[:,2].min()+1e-14],bh[bh[:,2]>bh[:,2].min()+1e-14],3*nh+j*3*np.sum(bf[:,2]>bf[:,2].min()+1e-14),3*nhh+j*3*np.sum(bh[:,2]>bh[:,2].min()+1e-14),0.) for j in range(len(half.ports))]:
        mapping=node_reflection(full_xyz,half_xyz,pivot);nf=len(full_xyz);nc=len(half_xyz)
        for axis in range(3):
            row=full_offset+axis*nf+np.arange(nf);col=lookup[half_offset+axis*nc+mapping];sign=np.where((full_xyz[:,1]<pivot-1e-12)&(axis==1),-1.,1.);keep=col>=0;rows.extend(row[keep]);cols.extend(col[keep]);values.extend(sign[keep])
    full_n=3*nh+len(half.ports)*3*np.sum(bf[:,2]>bf[:,2].min()+1e-14)
    return sparse.coo_matrix((values,(rows,cols)),shape=(full_n,half.n)).tocsr()

def symmetric_plate(full_host,full_body,host_material,pzt_material,ports,*,plane,budget_bytes=3_000_000_000):
    from .defect_complete_layout import CompleteDefectivePlate
    if any(abs(p['center_xy_m'][1]-plane)>1e-12 or p['surface']!='top' for p in ports):raise ValueError('Current exact specialization needs top bodies centered on the y-plane')
    verify_mesh_reflection(full_host,plane);verify_mesh_reflection(full_body,0.)
    # Explicit constitutive mirror test, engineering-shear convention.
    C,e,eps=pzt_material.stress_charge;v=np.array([1.,1.,1.,-1.,1.,-1.]);d=np.array([1.,-1.,1.])
    if max(np.linalg.norm(C-v[:,None]*C*v[None,:])/np.linalg.norm(C),np.linalg.norm(e-d[:,None]*e*v[None,:])/np.linalg.norm(e),np.linalg.norm(eps-d[:,None]*eps*d[None,:])/np.linalg.norm(eps))>1e-13:raise ValueError('Material does not have required reflection symmetry')
    h,_=half_mesh(full_host,plane);b,_=half_mesh(full_body,0.);nh=len(h.points_m);internal=np.flatnonzero(b.points_m[:,2]>b.points_m[:,2].min()+1e-14);fixed=[nh+int(i) for i in np.flatnonzero(abs(h.points_m[:,1]-plane)<1e-12)]
    nf=len(internal)
    for j in range(len(ports)):fixed.extend(3*nh+j*3*nf+nf+np.flatnonzero(abs(b.points_m[internal,1])<1e-12))
    p=CompleteDefectivePlate(h,b,host_material,pzt_material,ports,fixed=np.array(fixed,int),host_budget_bytes=budget_bytes);R=physical_reconstruction(full_host,full_body,p,plane)
    return p,R
