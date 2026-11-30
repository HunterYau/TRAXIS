"""Independent NGSolve Gauss element reference, not an external experiment."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from examples.recess_geometry_reference import native_geometry
from traxis.defect_accuracy import elastic_element
from traxis.tensor_hex import line_rule


class NoopGuard:
    def check(self,*args,**kwargs):
        pass


def compare(mesh,material,quadrature=6):
    import ngsolve as ng
    ng.SetNumThreads(1)
    details,_,model=native_geometry(mesh,NoopGuard(),return_model=True)
    native=model['mesh']; scalar=ng.H1(native,order=mesh.order); space=ng.FESpace([scalar]*3)
    u,v=space.TnT(); du,dv=([ng.grad(f[c]) for c in range(3)] for f in (u,v))
    lam,mu=material.lame
    expression=mu/2*sum((du[i][j]+du[j][i])*(dv[i][j]+dv[j][i]) for i in range(3) for j in range(3))
    expression+=lam*sum(du[i][i] for i in range(3))*sum(dv[i][i] for i in range(3))
    x,w=leggauss(quadrature)
    ref=np.stack(np.meshgrid(*[(x+1)/2]*3,indexing='ij'),axis=-1).reshape(-1,3)
    rule=ng.IntegrationRule(points=ref.tolist(),weights=(np.einsum('i,j,k->ijk',w,w,w).ravel()/8).tolist())
    integrators=[]
    for expression_i in (expression,material.density_kg_m3*sum(u[i]*v[i] for i in range(3))):
        integ=ng.SymbolicBFI(expression_i);integ.SetIntegrationRule(ng.ET.HEX,rule);integrators.append(integ)
    nodes=(line_rule(mesh.order)[0]+1)/2
    nodal=np.stack(np.meshgrid(nodes,nodes,nodes,indexing='ij'),axis=-1).reshape(-1,3)
    node_rule=ng.IntegrationRule(points=nodal.tolist(),weights=[1.]*len(nodal))
    rows=[]
    for element in native.Elements(ng.VOL):
        e=int(element.nr);eid=ng.ElementId(ng.VOL,e);fe=scalar.GetFE(eid);trafo=native.GetTrafo(eid)
        ids=mesh.element_nodes[e];nl=len(ids);basis=np.empty((nl,nl));seen=set()
        for point,ip in zip(nodal,node_rule):
            distance=np.linalg.norm(mesh.points_m[ids]-np.asarray(trafo(ip).point),axis=1);i=int(distance.argmin())
            if distance[i]>1e-12 or i in seen:raise ArithmeticError('Native nodal transform differs')
            basis[i]=fe.CalcShape(*point);seen.add(i)
        inverse=np.linalg.inv(basis)
        transform=np.kron(np.eye(3),inverse)
        native_k,native_m=[np.asarray(integ.CalcElementMatrix(space.GetFE(eid),trafo,heapsize=16*2**20)).copy() for integ in integrators]
        native_k=transform.T@native_k@transform;native_m=transform.T@native_m@transform
        k,m,_=elastic_element(mesh,e,material,quadrature)
        m3=np.kron(np.eye(3),m)
        rows.append(dict(element=e,stiffness_relative_l2=float(np.linalg.norm(k-native_k)/np.linalg.norm(native_k)),
            mass_relative_l2=float(np.linalg.norm(m3-native_m)/np.linalg.norm(native_m))))
    return dict(ngsolve_version=ng.__version__,geometry=details,elements=rows,
        maximum_stiffness_relative_l2=max(r['stiffness_relative_l2'] for r in rows),
        maximum_mass_relative_l2=max(r['mass_relative_l2'] for r in rows),
        scope='Independent basis/assembly at identical Gauss rule and polynomial geometry; not continuum convergence')


def compare_piezo(component,quadrature=6):
    """All four electromechanical blocks against independent native weak forms."""
    from types import SimpleNamespace
    from traxis.spectral_piezoelectric import element_matrices
    import ngsolve as ng
    mesh=component.mesh;corners=mesh.hexahedra.reshape((-1,3,3,3))[:,
        (0,-1,-1,0,0,-1,-1,0),(0,0,-1,-1,0,0,-1,-1),(0,0,0,0,-1,-1,-1,-1)]
    unique,inverse=np.unique(corners,return_inverse=True);corner_elements=inverse.reshape(-1,8)
    # Tensor geometry ordering differs from the cyclic corner ordering.
    geom=corner_elements[:,[0,4,3,7,1,5,2,6]]
    fake=SimpleNamespace(order=2,geometry_order=1,points_m=mesh.points_m,element_nodes=mesh.hexahedra,
        geometry_points_m=mesh.points_m[unique],geometry_elements=geom,
        corner_points_m=mesh.points_m[unique],corner_elements=corner_elements)
    details,_,model=native_geometry(fake,NoopGuard(),return_model=True)
    native=model['mesh'];scalar=ng.H1(native,order=2);space=ng.FESpace([scalar]*4)
    u,v=space.TnT()
    def strain(f):
        g=[ng.grad(f[c]) for c in range(3)]
        return [g[0][0],g[1][1],g[2][2],g[1][2]+g[2][1],g[0][2]+g[2][0],g[0][1]+g[1][0]]
    su,sv=strain(u),strain(v);gu,gv=ng.grad(u[3]),ng.grad(v[3]);c,e,eps=component.material.stress_charge
    expression=sum(c[i,j]*sv[i]*su[j] for i in range(6) for j in range(6))
    expression+=sum(e[j,i]*(sv[i]*gu[j]+su[i]*gv[j]) for i in range(6) for j in range(3))
    expression-=sum(eps[i,j]*gv[i]*gu[j] for i in range(3) for j in range(3))
    x,w=leggauss(quadrature);ref=np.stack(np.meshgrid(*[(x+1)/2]*3,indexing='ij'),axis=-1).reshape(-1,3)
    rule=ng.IntegrationRule(points=ref.tolist(),weights=(np.einsum('i,j,k->ijk',w,w,w).ravel()/8).tolist())
    integrator=ng.SymbolicBFI(expression);integrator.SetIntegrationRule(ng.ET.HEX,rule)
    nodes=(line_rule(2)[0]+1)/2;nodal=np.stack(np.meshgrid(nodes,nodes,nodes,indexing='ij'),axis=-1).reshape(-1,3)
    node_rule=ng.IntegrationRule(points=nodal.tolist(),weights=[1.]*len(nodal));rows=[]
    for element in native.Elements(ng.VOL):
        i=int(element.nr);eid=ng.ElementId(ng.VOL,i);trafo=native.GetTrafo(eid);fe=scalar.GetFE(eid)
        ids=mesh.hexahedra[i];n=len(ids);basis=np.empty((n,n))
        for point,ip in zip(nodal,node_rule):
            distances=np.linalg.norm(mesh.points_m[ids]-np.asarray(trafo(ip).point),axis=1);j=int(distances.argmin())
            if distances[j]>1e-12:raise ArithmeticError('Native PZT mapping differs')
            basis[j]=fe.CalcShape(*point)
        transform=np.kron(np.eye(4),np.linalg.inv(basis))
        full=np.asarray(integrator.CalcElementMatrix(space.GetFE(eid),trafo,heapsize=16*2**20)).copy()
        full=transform.T@full@transform
        k,_,b,d,_=element_matrices(mesh.points_m[ids],component.material,2,quadrature)
        rows.append(dict(element=i,stiffness_relative_l2=float(np.linalg.norm(k-full[:3*n,:3*n])/np.linalg.norm(k)),
            coupling_relative_l2=float(np.linalg.norm(b-full[:3*n,3*n:])/np.linalg.norm(b)),
            dielectric_relative_l2=float(np.linalg.norm(d+full[3*n:,3*n:])/np.linalg.norm(d))))
    return dict(geometry=details,elements=rows,
        maximum_relative_error=max(v for row in rows for k,v in row.items() if k!='element'))
