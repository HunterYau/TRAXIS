"""Independent native FEM verification of the new curved PZT geometry."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
from types import SimpleNamespace
import numpy as np
from scipy.linalg import block_diag
from examples.recess_geometry_reference import native_geometry
from examples.defect_native_reference import NoopGuard
from traxis.spectral_piezoelectric import element_matrices
from traxis.tensor_hex import line_rule


def compare_curved_piezo(component,quadrature=8):
    import ngsolve as ng
    ng.SetNumThreads(1)
    mesh=component.mesh;corner=mesh.hexahedra.reshape((-1,3,3,3))[:,
        (0,-1,-1,0,0,-1,-1,0),(0,0,-1,-1,0,0,-1,-1),(0,0,0,0,-1,-1,-1,-1)]
    unique,inverse=np.unique(corner,return_inverse=True)
    fake=SimpleNamespace(order=2,geometry_order=2,points_m=mesh.points_m,element_nodes=mesh.hexahedra,
        geometry_points_m=mesh.points_m,geometry_elements=mesh.hexahedra,
        corner_points_m=mesh.points_m[unique],corner_elements=inverse.reshape(-1,8))
    geometry,_,model=native_geometry(fake,NoopGuard(),return_model=True)
    native=model['mesh'];scalar=ng.H1(native,order=2);space=ng.FESpace([scalar]*4)
    u,v=space.TnT()
    def strain(f):
        g=[ng.grad(f[i]) for i in range(3)]
        return [g[0][0],g[1][1],g[2][2],g[1][2]+g[2][1],g[0][2]+g[2][0],g[0][1]+g[1][0]]
    su,sv=strain(u),strain(v);gu,gv=ng.grad(u[3]),ng.grad(v[3]);c,e,eps=component.material.stress_charge
    expression=sum(c[i,j]*sv[i]*su[j] for i in range(6) for j in range(6))
    expression+=sum(e[j,i]*(sv[i]*gu[j]+su[i]*gv[j]) for i in range(6) for j in range(3))
    expression-=sum(eps[i,j]*gv[i]*gu[j] for i in range(3) for j in range(3))
    x,w=np.polynomial.legendre.leggauss(quadrature)
    reference=np.stack(np.meshgrid(*[(x+1)/2]*3,indexing='ij'),axis=-1).reshape(-1,3)
    rule=ng.IntegrationRule(points=reference.tolist(),weights=(np.einsum('i,j,k->ijk',w,w,w).ravel()/8).tolist())
    integrators=[]
    for expr in (expression,component.material.density_kg_m3*sum(u[i]*v[i] for i in range(3))):
        inte=ng.SymbolicBFI(expr);inte.SetIntegrationRule(ng.ET.HEX,rule);integrators.append(inte)
    nodes=(line_rule(2)[0]+1)/2;nodal=np.stack(np.meshgrid(nodes,nodes,nodes,indexing='ij'),axis=-1).reshape(-1,3)
    rule_nodes=ng.IntegrationRule(points=nodal.tolist(),weights=[1.]*len(nodal));rows=[]
    for element in native.Elements(ng.VOL):
        idx=int(element.nr);eid=ng.ElementId(ng.VOL,idx);trafo=native.GetTrafo(eid);fe=scalar.GetFE(eid)
        ids=mesh.hexahedra[idx];nl=len(ids);basis=np.empty((nl,nl));seen=set()
        for point,ip in zip(nodal,rule_nodes):
            distances=np.linalg.norm(mesh.points_m[ids]-np.asarray(trafo(ip).point),axis=1);j=int(distances.argmin())
            if distances[j]>1e-12 or j in seen:raise ArithmeticError('Native curved-PZT nodal mapping differs')
            basis[j]=fe.CalcShape(*point);seen.add(j)
        transform=block_diag(*[np.linalg.inv(basis)]*4)
        matrices=[np.asarray(inte.CalcElementMatrix(space.GetFE(eid),trafo,heapsize=16*2**20)).copy() for inte in integrators]
        operator,mass=[transform.T@a@transform for a in matrices]
        k,m,b,d,_=element_matrices(mesh.points_m[ids],component.material,2,quadrature)
        rows.append(dict(element=idx,stiffness=float(np.linalg.norm(k-operator[:3*nl,:3*nl])/np.linalg.norm(k)),
            coupling=float(np.linalg.norm(b-operator[:3*nl,3*nl:])/np.linalg.norm(b)),
            dielectric=float(np.linalg.norm(d+operator[3*nl:,3*nl:])/np.linalg.norm(d)),
            consistent_mass=float(np.linalg.norm(np.kron(np.eye(3),m)-mass[:3*nl,:3*nl])/np.linalg.norm(m))))
    return dict(ngsolve_version=ng.__version__,geometry=geometry,elements=rows,
        maximum_relative_difference=max(v for row in rows for k,v in row.items() if k!='element'))


def compare_q4g4_elements():
    """Independent native elastic checks without a dense global transform."""
    from traxis.embedded_recess import make_embedded_recess_mesh
    from traxis.config import Plate,CircularRecess,Material
    from examples.defect_native_reference import compare
    mesh=make_embedded_recess_mesh(Plate(.016,.012,.003175),CircularRecess(.008,.006,.0012,.0012),4,
        geometry_order=4,defective=True,angular_cells=1,radial_cells=(1,1),layers=(1,1),
        patch_bounds_m=(.006,.004,.010,.008),outer_cell_size_m=.006)
    rows=[]
    for face in (0,1,5):
        e=int(np.flatnonzero(mesh.cell_faces==face)[0]);pts=mesh.points_m[mesh.element_nodes[e]];nodes=np.arange(125).reshape(5,5,5)
        corners=nodes[(0,-1,-1,0,0,-1,-1,0),(0,0,-1,-1,0,0,-1,-1),(0,0,0,0,-1,-1,-1,-1)]
        local=SimpleNamespace(order=4,geometry_order=4,points_m=pts,element_nodes=np.arange(125)[None],
            geometry_points_m=pts,geometry_elements=np.arange(125)[None],corner_points_m=pts[corners],corner_elements=np.arange(8)[None])
        rows.append(dict(parent_element=e,block_face=face,comparison=compare(local,Material(),10)))
    return rows
