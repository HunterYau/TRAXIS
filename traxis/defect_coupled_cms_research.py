"""Bounded component CMS experiments; no production solver imports this module.

Retain every allowed physical contact coordinate. Condense the original
electrical equations exactly before constructing a mechanical Galerkin basis.
The host and reduced PZT masses are assembled BEFORE taking their inverse.
No mass cross term, interface inertia, or electrode term is discarded.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, solve_triangular, svd
from scipy.sparse.linalg import splu
from .defect_component_optimized import isotropic_tensor
from .defect_extruded_optimization import solve_real_factor
from .defect_mass_leaf_research import LeafCondensedMass


class ExactCouponOperator:
    """Current exact 3d753a1 optimizations on the same free coupon space.

    Retains separated electrical solves and scalar structured mass inverses
    with the existing leaf elimination. Used for fair incremental timings.
    """
    def __init__(self,model):
        from .defect_extruded_optimization import ConsistentRegionMass,SeparatedDielectric,ExtrudedRegion
        from .defect_mass_leaf_research import LeafCondensedMass
        tick=time.perf_counter();self.model=model
        self.free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);self.n=len(self.free)
        self.k=model.k[self.free][:,self.free].tocsr();self.bi=model.bi[self.free].tocsr();self.g=model.g[self.free]
        self.cap=model.cap;self.mass=[];self.columns=[]
        for axis in range(3):
            cols=np.flatnonzero(model.components[self.free]==axis);joint=self.free[cols];inputs=[]
            for op,rho,mapping in ((model.host_tensor,model.host_material.density_kg_m3,model.hmap),
                                   (model.body_tensor,model.pzt_material.density_kg_m3,model.t)):
                mapping=mapping[axis*op.n:(axis+1)*op.n][:,joint].tocsr();regions=[]
                for r in op.regions:
                    valid=np.asarray(abs(mapping).sum(axis=1)).ravel()[r.grid]>1e-14
                    if np.any(valid.any(axis=1)!=valid.all(axis=1)):raise ValueError('Column-aligned homogeneous conditions required')
                    keep=valid.all(axis=1)
                    if keep.any():regions.append(ExtrudedRegion(r.grid[keep],tuple(tuple(p[keep][:,keep] for p in row) for row in r.planar),r.line))
                inputs.append((SimpleNamespace(n=op.n,regions=regions),rho,mapping))
            self.columns.append(cols);self.mass.append(LeafCondensedMass(ConsistentRegionMass(inputs,len(cols))))
        self.electrical=SeparatedDielectric(model.body_tensor,model.pzt_material.stress_charge[2])
        self.report=dict(setup_s=time.perf_counter()-tick,reference_commit='3d753a1',exact_leaf_mass=True,separated_electrical=True)

    def stiffness(self,x):
        return self.k@x+self.bi@self.electrical.solve(self.bi.T@x)+self.g*(self.g@x)/self.cap

    def action(self,x):
        f=self.stiffness(x);out=np.empty_like(f)
        for cols,mass in zip(self.columns,self.mass):out[cols]=mass.solve(f[cols])
        return out


def mass_orthogonalize(v, mass, previous=None, tolerance=1e-11):
    """Rank-revealing M-orthogonal residual vectors, with two projections."""
    v=np.asarray(v, float).copy()
    if v.ndim==1:v=v[:,None]
    l=cholesky(mass,lower=True)
    norms=np.linalg.norm(l.T@v,axis=0);keep=norms>0
    v=v[:,keep]/norms[keep]
    if previous is not None and previous.shape[1]:
        for _ in range(2):v-=previous@(previous.T@mass@v)
    if not v.size:return v
    u,s,_=svd(l.T@v,full_matrices=False)
    rank=int(np.sum(s>max(s[0],1.)*tolerance)) if len(s) else 0
    return solve_triangular(l.T,u[:,:rank],lower=False)


class LocalBasis:
    """Fixed-interface CMS plus response-dependent residual vectors.

    Shifted vectors are generated from local operators and analytic polynomial
    contact patterns, not fitted voltages or full-system training simulations.
    All shifts contribute real vectors to one frequency-independent basis.
    """
    def __init__(self,component,*,modes=8,degree=4,shifts=(),mass_attachment=True,interface_mass_closure=False,mass_decouple=False):
        tick=time.perf_counter();c=component;b,i=c.boundary,c.interior
        k,m=c.k,c.m;ki=k[np.ix_(i,i)];mi=m[np.ix_(i,i)]
        self.constraint=-cho_solve(cho_factor(ki),k[np.ix_(i,b)])
        if type(modes) is not int or not 0<=modes<=len(i):raise ValueError('Bounded internal mode count')
        if type(degree) is not int or not 0<=degree<=6:raise ValueError('Bounded contact polynomial degree')
        basis=eigh(ki,mi,subset_by_index=[0,modes-1])[1] if modes else np.empty((len(i),0))
        xy=c.xyz[b,:2];scale=max(np.linalg.norm(xy,axis=1).max(),1e-30)
        px=np.polynomial.legendre.legvander(xy[:,0]/scale,degree)
        py=np.polynomial.legendre.legvander(xy[:,1]/scale,degree)
        patterns=np.column_stack([px[:,j]*py[:,l]*(c.cartesian[b]==axis)
            for axis in range(3) for j in range(degree+1) for l in range(degree+1-j)])
        inertia=m[np.ix_(i,b)]+mi@self.constraint
        initial=[cho_solve(cho_factor(ki),c.g[i])[:,None],cho_solve(cho_factor(ki),inertia@patterns)]
        for f in shifts:
            if not 0<f<=600000:raise ValueError('Component shift outside investigated band')
            # Dynamic constraint correction: Psi(w)-Psi(0) =
            # w^2 (Kii-w^2 Mii)^-1 (Mib+Mii Psi).
            a=ki-(2*np.pi*f)**2*mi
            initial.append(np.linalg.solve(a,np.c_[inertia@patterns,c.g[i]]))
        residual=mass_orthogonalize(np.column_stack(initial),mi,basis)
        basis=np.c_[basis,residual]
        if mass_attachment:
            acc=cho_solve(cho_factor(m),c.g)
            v=acc[i]-self.constraint@acc[b]
            basis=np.c_[basis,mass_orthogonalize(v,mi,basis)]
        if interface_mass_closure:
            # This range makes the interface Schur complement of the MASS
            # exact, including high-frequency/initial-acceleration transfer.
            v=cho_solve(cho_factor(mi),inertia)
            basis=np.c_[basis,mass_orthogonalize(v,mi,basis)]
        t=np.zeros((len(m),len(b)+basis.shape[1]));t[b,:len(b)]=np.eye(len(b))
        t[i,:len(b)]=self.constraint;t[i,len(b):]=basis
        self.t=t;self.k=t.T@k@t;self.m=t.T@m@t;self.g=t.T@c.g;self.cap=c.cap
        self.open_k=self.k+np.outer(self.g,self.g)/self.cap
        self.nb=len(b);self.nr=basis.shape[1]
        original_s=m[np.ix_(b,b)]-m[np.ix_(b,i)]@cho_solve(cho_factor(mi),m[np.ix_(i,b)])
        reduced_s=self.m[:len(b),:len(b)]-self.m[:len(b),len(b):]@cho_solve(cho_factor(self.m[len(b):,len(b):]),self.m[len(b):,:len(b)])
        schur_error=float(np.linalg.norm(reduced_s-original_s)/np.linalg.norm(original_s))
        if mass_decouple:
            if not interface_mass_closure or schur_error>5e-10:raise ValueError('Exact inertial closure required for scalar mass reuse')
            # Invertible congruence within the SAME Galerkin subspace. The
            # lower-left block cancels cross inertia, not physical coupling.
            nb=len(b);mr=self.m[nb:,nb:];l=cholesky(mr,lower=True)
            change=np.eye(len(self.m));change[nb:,:nb]=-cho_solve((l,True),self.m[nb:,:nb])
            change[nb:,nb:]=solve_triangular(l.T,np.eye(self.nr),lower=False)
            self.t=self.t@change;self.k=change.T@self.k@change;self.g=change.T@self.g
            self.m=change.T@self.m@change;self.open_k=self.k+np.outer(self.g,self.g)/self.cap
            self.surface_mass=original_s
        self.report=dict(original_dofs=len(m),contact_dofs=len(b),internal_modes=modes,
            residual_internal_dofs=self.nr-modes,reduced_dofs=t.shape[1],degree=degree,
            shifts_hz=list(shifts),setup_s=time.perf_counter()-tick,basis_bytes=t.nbytes,
            interface_mass_closure=interface_mass_closure,
            interface_inertial_schur_relative_error=schur_error,mass_decoupled=mass_decouple,
            internal_mass_orthogonality=float(np.linalg.norm(basis.T@mi@basis-np.eye(self.nr))),
            physical_contact_coordinates_preserved=True,precision='FP64',approximation=True)


class CoupledCMS:
    """Host-master, mirror-even small coupon adapter, with exact boundary lift.

    Host coordinates are unrestricted free nodal coordinates. PZT interior
    coordinates are reduced. Mirror conditions are imposed before reduction,
    so a basis cannot accidentally violate symmetry or lose all its columns.
    """
    def __init__(self,model,**options):
        tick=time.perf_counter();self.original=model;nh=model.nh;body=model.body;nb=len(body.points_m)
        if 3*nb>3000:raise MemoryError('Dense local basis experiment limited to 3000 body DOFs')
        if sparse.linalg.norm(model.hmap[:,:3*nh]-sparse.eye(3*nh))>1e-12:
            raise ValueError('Verified host-master trace required')
        fixed=model.boundary_indices()[-1];hostfree=np.setdiff1d(np.arange(3*nh),fixed[fixed<3*nh])
        lower=np.flatnonzero(abs(body.points_m[:,2]-body.points_m[:,2].min())<1e-14)
        boundary=np.concatenate([lower+c*nb for c in range(3)])
        # A physical body row is constrained iff it maps only to fixed joint DOFs.
        freejoint=np.setdiff1d(np.arange(model.nd),fixed)
        allowed=np.flatnonzero(np.asarray(abs(model.t[:,freejoint]).sum(axis=1)).ravel()>1e-14)
        lookup=np.full(3*nb,-1,int);lookup[allowed]=np.arange(len(allowed))
        b=lookup[np.intersect1d(allowed,boundary)];i=np.setdiff1d(np.arange(len(allowed)),b)
        c,e,eps=model.pzt_material.stress_charge
        a=model.body_tensor.assemble(c,e,eps,model.pzt_material.density_kg_m3)
        lu=splu(model.di);bi=a.coupling[allowed][:,model.inside].toarray()
        k=a.stiffness[allowed][:,allowed].toarray()+bi@lu.solve(bi.T)
        k=(k+k.T)/2;m=a.mass[allowed][:,allowed].toarray();g=np.asarray(a.coupling@model.psi)[allowed]
        component=SimpleNamespace(k=k,m=m,g=g,cap=model.cap,boundary=b,interior=i,
            xyz=body.points_m[allowed%nb],cartesian=allowed//nb)
        self.component=component
        self.basis=LocalBasis(component,**options);self.hostfree=hostfree;self.allowed=allowed
        self.contact=model.t[allowed[b]][:,hostfree].tocsr()
        self.host_dofs=len(hostfree);self.n=self.host_dofs+self.basis.nr
        self.j=sparse.bmat([[self.contact,sparse.csr_matrix((self.basis.nb,self.basis.nr))],
            [sparse.csr_matrix((self.basis.nr,self.host_dofs)),sparse.eye(self.basis.nr)]],format='csr')
        # Map reduced body interior back to the existing joint numbering.
        body_free=np.setdiff1d(np.arange(nb),lower);oldrows=[];newrows=[]
        for axis in range(3):
            for pos,node in enumerate(body_free):
                row=lookup[node+axis*nb]
                if row>=0:oldrows.append(3*nh+axis*len(body_free)+pos);newrows.append(row)
        hostmap=sparse.coo_matrix((np.ones(len(hostfree)),(hostfree,np.arange(len(hostfree)))),shape=(model.nd,self.n)).tocsr()
        insert=sparse.coo_matrix((np.ones(len(oldrows)),(oldrows,np.arange(len(oldrows)))),shape=(model.nd,len(oldrows))).tocsr()
        self.r=(hostmap+insert@(sparse.csr_matrix(self.basis.t[newrows])@self.j)).tocsr()
        if self.r[fixed].nnz:raise ArithmeticError('Reduced coordinates violate original essential conditions')
        h=model.host_tensor.assemble(isotropic_tensor(model.host_material),np.zeros((3,6)),np.zeros((3,3)),model.host_material.density_kg_m3)
        self.hk=h.stiffness[hostfree][:,hostfree].tocsr()
        self.mass=(DecoupledCMSMass(model,self.hostfree,self.contact,self.basis.surface_mass,self.basis.nr)
            if options.get('mass_decouple') else CoupledRegionMass(model,self.hostfree,self.contact,self.basis.m))
        self.report=dict(**self.basis.report,coupled_original_free_dofs=len(freejoint),coupled_reduced_dofs=self.n,
            preprocessing_s=time.perf_counter()-tick,fully_coupled_mass=True,electrical_condensation='full original interior Schur before projection',
            mass=self.mass.report,production_default_changed=False)

    def stiffness(self,x):
        out=np.asarray(self.j.T@(self.basis.open_k@(self.j@x)))
        out[:self.host_dofs]+=self.hk@x[:self.host_dofs]
        return out

    def action(self,x):return self.mass.solve(self.stiffness(x))


class ProtectedLeafMass(LeafCondensedMass):
    """Exact existing leaf algebra, excluding endpoint planes with surface mass."""
    def __init__(self,reference,protected):
        self.reference=reference;self.n=reference.n;uses=np.zeros(len(reference.retained),int)
        for p in reference.parts:
            b=p.boundary.copy();b.eliminate_zeros();np.add.at(uses,b.indices,1)
        uses[np.asarray(protected,int)]+=1;leaves=[]
        for j,p in enumerate(reference.parts):
            for end in range(2):
                e=p.boundary[end::2].tocsr()
                if np.all(np.diff(e.indptr)==1) and np.all(e.data==1.) and len(np.unique(e.indices))==e.shape[0] and np.all(uses[e.indices]==1):
                    leaves.append(SimpleNamespace(part=j,end=end,ids=e.indices.copy(),other=p.boundary[1-end::2].tocsr(),diagonal=p.beta[end,end],cross=p.beta[end,1-end]));break
        removed=np.concatenate([p.ids for p in leaves]) if leaves else np.array([],int)
        self.core=np.setdiff1d(np.arange(len(reference.retained)),removed);self.leaves=leaves;self.by_part={p.part:p for p in leaves}
        matrix=reference.schur[self.core][:,self.core].tocsc()
        for leaf in leaves:
            if leaf.other[:,removed].nnz:raise ArithmeticError('Overlapping eliminated leaf endpoints')
            leaf.other=leaf.other[:,self.core].tocsr();matrix-=leaf.cross**2/leaf.diagonal*(leaf.other.T@reference.parts[leaf.part].a@leaf.other)
        self.matrix=matrix.tocsc();self.factor=splu(self.matrix,permc_spec='MMD_AT_PLUS_A')
        self.report=dict(core_schur_dofs=len(self.core),leaf_planes=len(leaves),approximation=False,protected_surface_mass=True)

class DecoupledCMSMass:
    """Exact scalar host+surface inverses and identity internal modal mass.

    Eligibility follows from the preserved range Mii^-1(Mib+Mii Psi).
    A scalar consistent body has no Cartesian mass coupling, so its exact
    interface mass Schur remains scalar after the coordinate congruence.
    """
    def __init__(self,model,hostfree,contact,surface,nmodal):
        from .defect_extruded_optimization import ConsistentRegionMass,ExtrudedRegion
        tick=time.perf_counter();nh=model.nh;self.n=len(hostfree)+nmodal;self.nh=len(hostfree);self.parts=[];self.columns=[]
        self.modal=np.arange(self.nh,self.n);lookup=model.host.points_m
        boundary_axes=[];nb=len(model.body.points_m)
        # Contact rows inherit the component-major body boundary ordering.
        touched=[set(contact.getrow(j).indices.tolist()) for j in range(contact.shape[0])]
        for axis in range(3):
            cols=np.flatnonzero(hostfree//nh==axis);joint=hostfree[cols]-axis*nh
            mapping=sparse.coo_matrix((np.ones(len(cols)),(joint,np.arange(len(cols)))),shape=(nh,len(cols))).tocsr()
            regions=[]
            for r in model.host_tensor.regions:
                valid=np.isin(r.grid,joint);keep=valid.all(axis=1)
                if np.any(valid.any(axis=1)!=keep):raise ValueError('Column-aligned host conditions required')
                if keep.any():regions.append(ExtrudedRegion(r.grid[keep],tuple(tuple(p[keep][:,keep] for p in row) for row in r.planar),r.line))
            ref=ConsistentRegionMass([(SimpleNamespace(n=nh,regions=regions),model.host_material.density_kg_m3,mapping)],len(cols))
            rowids=np.array([j for j,s in enumerate(touched) if s and s.issubset(set(cols))],int);boundary_axes.append(rowids)
            trace=contact[rowids][:,cols].tocsr()
            eliminated=np.setdiff1d(np.arange(len(cols)),ref.retained)
            if trace[:,eliminated].nnz:raise ValueError('Surface trace must stay on host endpoints')
            pc=trace[:,ref.retained];local=surface[np.ix_(rowids,rowids)]
            ref.schur=(ref.schur+pc.T@sparse.csr_matrix(local)@pc).tocsc()
            protected=np.unique(pc.indices);mass=ProtectedLeafMass(ref,protected)
            self.parts.append(mass);self.columns.append(cols)
        assigned=np.concatenate(boundary_axes)
        if len(assigned)!=len(surface) or len(np.unique(assigned))!=len(surface):raise ValueError('Contact mixes Cartesian components')
        off=surface.copy()
        for ids in boundary_axes:off[np.ix_(ids,ids)]=0.
        if np.linalg.norm(off)>2e-12*np.linalg.norm(surface):raise ArithmeticError('Body mass Schur is not Cartesian-separable')
        self.report=dict(setup_s=time.perf_counter()-tick,modal_identity=True,exact_interface_mass_schur=True,
            all_boundary_internal_mass_cross_terms_preserved_by_congruence=True,scalar_cores=[p.report for p in self.parts])

    def solve(self,rhs):
        rhs=np.asarray(rhs);out=np.empty_like(rhs)
        for cols,mass in zip(self.columns,self.parts):out[cols]=mass.solve(rhs[cols])
        out[self.modal]=rhs[self.modal]
        return out


class CoupledRegionMass:
    """Exact consistent host-thickness elimination + *coupled* modal core.

    Host z-interiors are eliminated with existing exact Axy/Z factors. The
    entire projected PZT mass, including M_bi and M_bb, is added to the common
    Cartesian/interface core. Its inverse is never approximated as separate
    host and PZT inverses. Local fill stays local; no full spatial inverse.
    """
    def __init__(self,model,hostfree,contact,bodymass):
        tick=time.perf_counter();nh=model.nh;self.nh=len(hostfree);nr=len(bodymass)-contact.shape[0]
        self.n=self.nh+nr;lookup=np.full(3*nh,-1,int);lookup[hostfree]=np.arange(self.nh)
        self.parts=[];eliminated=[];rho=model.host_material.density_kg_m3
        for axis in range(3):
            for region in model.host_tensor.regions:
                grid=lookup[region.grid+axis*nh];valid=grid>=0
                if np.any(np.any(valid,axis=1)!=np.all(valid,axis=1)):
                    raise ValueError('Host constraints must be column-aligned for exact tensor elimination')
                keep=np.all(valid,axis=1);ids=grid[keep];nz=ids.shape[1]
                if not len(ids):continue
                free=np.arange(1,nz-1);ends=np.array([0,nz-1]);z=region.line[0]
                cf=cho_factor(z[np.ix_(free,free)]);zi=cho_solve(cf,np.eye(len(free)))
                w=cho_solve(cf,z[np.ix_(free,ends)]);beta=z[np.ix_(ends,ends)]-z[np.ix_(ends,free)]@w
                a=(rho*region.planar[2][2][keep][:,keep]).tocsc()
                self.parts.append(SimpleNamespace(ids=ids[:,free],ends=ids[:,ends],a=a,factor=splu(a),zi=zi,w=w,beta=beta))
                eliminated.extend(ids[:,free].ravel())
        if len(set(eliminated))!=len(eliminated):raise ValueError('Overlapping host interiors')
        self.retained=np.setdiff1d(np.arange(self.n),eliminated);index=np.full(self.n,-1,int);index[self.retained]=np.arange(len(self.retained))
        core=sparse.csr_matrix((len(self.retained),len(self.retained)))
        for p in self.parts:
            p.boundary=index[p.ends].ravel()
            if np.any(p.boundary<0):raise ArithmeticError('Host interface touches an eliminated interior')
            gather=sparse.coo_matrix((np.ones(p.ends.size),(np.arange(p.ends.size),p.boundary)),shape=(p.ends.size,len(self.retained))).tocsr()
            core+=gather.T@sparse.kron(p.a,p.beta,format='csr')@gather
        modal=sparse.bmat([[contact,sparse.csr_matrix((contact.shape[0],nr))],
            [sparse.csr_matrix((nr,self.nh)),sparse.eye(nr)]],format='csr')
        if modal[:,eliminated].nnz:raise ValueError('Physical contact must occur on retained host endpoint planes')
        modal=modal[:,self.retained]
        core+=modal.T@sparse.csr_matrix(bodymass)@modal
        self.core=core.tocsc();self.factor=splu(self.core,permc_spec='MMD_AT_PLUS_A')
        self.report=dict(retained_core_dofs=len(self.retained),host_interior_dofs=len(eliminated),modal_internal_dofs=nr,
            core_nnz=core.nnz,factor_nnz=self.factor.nnz,setup_s=time.perf_counter()-tick,
            all_boundary_internal_mass_cross_terms_preserved=True,diagonal_lumping=False,
            full_spatial_dense_inverse=False)

    def solve(self,rhs):
        rhs=np.asarray(rhs);one=rhs.ndim==1
        if one:rhs=rhs[:,None]
        if rhs.shape[0]!=self.n or rhs.dtype not in (np.dtype('float64'),np.dtype('complex128')):raise ValueError('FP64 coupled mass RHS required')
        b=rhs[self.retained].copy();nrhs=rhs.shape[1]
        for p in self.parts:
            correction=np.einsum('izk,zj->ijk',rhs[p.ids],p.w,optimize=False).reshape(-1,nrhs)
            np.add.at(b,p.boundary,-correction)
        h=solve_real_factor(self.factor,b);out=np.empty_like(rhs);out[self.retained]=h
        for p in self.parts:
            nx,nz=p.ids.shape;v=solve_real_factor(p.factor,rhs[p.ids].reshape(nx,nz*nrhs)).reshape(nx,nz,nrhs)
            out[p.ids]=np.einsum('ab,ibj->iaj',p.zi,v,optimize=False)-np.einsum('ijk,zj->izk',h[p.boundary].reshape(nx,2,nrhs),p.w,optimize=False)
        return out[:,0] if one else out
