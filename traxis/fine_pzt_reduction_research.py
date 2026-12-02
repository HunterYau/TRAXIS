"""Separate sparse, response-dependent PZT reduction for frozen components.

Uses a mass-orthogonal nodal interface lift, keeping EVERY physical port DOF.
This avoids requiring hundreds of inertial-closure modes for a static lift.
Response vectors then approximate interior dynamics, not interface geometry.
Only bounded component models are eligible; no production runner imports this.
"""
from types import SimpleNamespace
import hashlib,json,time,inspect
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky,cho_factor,cho_solve,solve_triangular,svd,qr
from scipy.sparse.linalg import splu,eigsh,LinearOperator
from .defect_extruded_optimization import SeparatedDielectric,ConsistentRegionMass,solve_real_factor
from .defect_mass_leaf_research import LeafCondensedMass
from .defect_coupled_cms_research import DecoupledCMSMass,ProtectedLeafMass
from .defect_component_optimized import isotropic_tensor
from .defect_workload_research import ThicknessSubspace


def basis_cache_key(model,allowed,options):
    h=hashlib.sha256(inspect.getsource(SparseMassLiftBasis).encode());h.update(inspect.getsource(basis_cache_key).encode())
    for name in ('defect_extruded_optimization.py','recess_hex.py','piezoelectric.py'):h.update(Path(__file__).with_name(name).read_bytes())
    for array in (model.body.points_m,model.body.hexahedra,allowed,*model.pzt_material.stress_charge,
                  np.array([model.pzt_material.density_kg_m3,model.cap,model.body_tensor.quadrature]),model.psi,model.inside):
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(json.dumps(options,sort_keys=True).encode());return h.hexdigest()


class SparseMassLiftBasis:
    def __init__(self,model,*,degree=4,modes=8,shifts=(0.,100000.,250000.),tolerance=1e-9,full_static=False,cache=None):
        tick=time.perf_counter();nb=len(model.body.points_m);self.cap=model.cap
        if nb>4000:raise MemoryError('Frozen-component body limit: 4000 scalar PZT nodes')
        fixed=model.boundary_indices()[-1];free=np.setdiff1d(np.arange(model.nd),fixed)
        self.allowed=np.flatnonzero(np.asarray(abs(model.t[:,free]).sum(axis=1)).ravel()>1e-14)
        lower=np.flatnonzero(abs(model.body.points_m[:,2]-model.body.points_m[:,2].min())<1e-14)
        lower=np.concatenate([lower+c*nb for c in range(3)])
        lookup=np.full(3*nb,-1,int);lookup[self.allowed]=np.arange(len(self.allowed))
        self.b=lookup[np.intersect1d(self.allowed,lower)];self.i=np.setdiff1d(np.arange(len(self.allowed)),self.b)
        options=dict(degree=degree,modes=modes,shifts=list(shifts),tolerance=tolerance,full_static=full_static)
        self.fingerprint=basis_cache_key(model,self.allowed,options)
        if cache is not None:
            cache=Path(cache)
            if cache.with_suffix('.json').exists():
                meta=json.loads(cache.with_suffix('.json').read_bytes())
                if meta['fingerprint']==self.fingerprint:
                    data=cache.with_suffix('.npz')
                    if hashlib.sha256(data.read_bytes()).hexdigest()!=meta['npz_sha256']:raise ValueError('Basis cache checksum mismatch')
                    with np.load(data,allow_pickle=False) as z:
                        self.t=sparse.csr_matrix((z['tdata'],z['tindices'],z['tindptr']),shape=tuple(z['tshape']))
                        self.k=z['k'];self.g=z['g'];self.surface_mass=z['surface'];self.nb=int(z['nb']);self.nr=int(z['nr']);self.parity=z['parity']
                    self.open_k=self.k+np.outer(self.g,self.g)/self.cap
                    self.report=dict(meta['report'],cache_reused=True,load_s=time.perf_counter()-tick);return
        if degree not in (2,3,4,5,6) or not 0<=modes<=32:raise ValueError('Bounded local response space required')
        c,e,eps=model.pzt_material.stress_charge
        a=model.body_tensor.assemble(c,e,eps,model.pzt_material.density_kg_m3)
        k=a.stiffness[self.allowed][:,self.allowed].tocsc();mass=a.mass[self.allowed][:,self.allowed].tocsc()
        bi=a.coupling[self.allowed][:,model.inside].tocsc();di=model.di;electric=SeparatedDielectric(model.body_tensor,eps)
        g=np.asarray(a.coupling@model.psi)[self.allowed];self.nb=len(self.b)
        if len(model.body_tensor.regions)!=1:raise ValueError('Single extruded PZT required')
        region=model.body_tensor.regions[0];index=np.full(len(self.allowed),-1,int);index[self.i]=np.arange(len(self.i))
        self.whiten_parts=[];rows=[];cols=[];values=[]
        blookup={int(r):j for j,r in enumerate(self.b)}
        z=region.line[0];zff=z[1:,1:];lift=-np.linalg.solve(zff,z[1:,0])
        for axis in range(3):
            grid=lookup[region.grid+axis*nb];valid=grid>=0
            if np.any(valid.any(axis=1)!=valid.all(axis=1)):raise ValueError('Body mirror constraints must be column aligned')
            keep=valid.all(axis=1);ids=grid[keep];ii=index[ids[:,1:]]
            aa=(model.pzt_material.density_kg_m3*region.planar[2][2][keep][:,keep]).toarray()
            self.whiten_parts.append((ii,cholesky(aa,lower=True),cholesky(zff,lower=True)))
            for col,column in zip(ids[:,0],ids):
                rows.append(int(col));cols.append(blookup[int(col)]);values.append(1.)
                rows.extend(column[1:]);cols.extend([blookup[int(col)]]*len(lift));values.extend(lift)
        base=sparse.coo_matrix((values,(rows,cols)),shape=(len(self.allowed),self.nb)).tocsr()
        mii=mass[self.i][:,self.i].tocsc();mib=mass[self.i][:,self.b]
        mass_lift_error=float(sparse.linalg.norm(mii@base[self.i]+mib)/sparse.linalg.norm(mib))
        surface=(mass[self.b][:,self.b]+mass[self.b][:,self.i]@base[self.i]).toarray()
        ki=k[self.i][:,self.i];bii=bi[self.i];scale=model.scale_i
        def stiffness(x):return k@x+bi@electric.solve(bi.T@x)
        def factor(f):
            return splu(sparse.bmat([[ki-(2*np.pi*f)**2*mii,bii*scale],[bii.T*scale,-di*scale*scale]],format='csc'),permc_spec='MMD_AT_PLUS_A')
        factor0=factor(0.);factor_times=[]
        def solve(fac,rhs):
            one=rhs.ndim==1
            if one:rhs=rhs[:,None]
            result=[]
            for start in range(0,rhs.shape[1],32):
                v=rhs[:,start:start+32];sol=fac.solve(np.vstack([v,np.zeros((len(model.inside),v.shape[1]))]))
                result.append(sol[:len(self.i)])
            answer=np.column_stack(result);return answer[:,0] if one else answer
        vectors=[]
        if modes:
            kop=LinearOperator(ki.shape,matvec=lambda x:ki@x+bii@electric.solve(bii.T@x),dtype=float)
            inverse=LinearOperator(ki.shape,matvec=lambda x:solve(factor0,x),dtype=float)
            vals,phi=eigsh(kop,k=modes,M=mii,sigma=0.,OPinv=inverse,which='LM',tol=1e-10)
            if vals.min()<=0:raise ArithmeticError('Fixed-interface PZT stiffness must be positive')
            vectors.append(phi)
        xy=model.body.points_m[self.allowed[self.b]%nb,:2];radius=max(np.linalg.norm(xy,axis=1).max(),1e-30)
        px=np.polynomial.legendre.legvander(xy[:,0]/radius,degree);py=np.polynomial.legendre.legvander(xy[:,1]/radius,degree)
        axes=self.allowed[self.b]//nb
        patterns=np.column_stack([px[:,j]*py[:,l]*(axes==axis) for axis in range(3) for j in range(degree+1) for l in range(degree+1-j)])
        force=np.c_[-stiffness(base@patterns)[self.i],g[self.i]]
        for f in shifts:
            mark=time.perf_counter();fac=factor0 if f==0 else factor(f)
            vectors.append(solve(fac,force));factor_times.append(dict(frequency_hz=f,solve_and_factor_s=time.perf_counter()-mark,factor_nnz=fac.nnz))
            if f:del fac
        if full_static:
            # Preserve the complete static contact response, while compressing
            # only its interior coordinates. No physical interface is truncated.
            vectors.append(solve(factor0,-stiffness(base.toarray())[self.i]))
        vectors.append(splu(mii).solve(g[self.i])[:,None])
        snapshots=np.column_stack(vectors)
        xyz=model.body.points_m[self.allowed[self.i]%nb];cart=self.allowed[self.i]//nb
        lookup_i={(int(a),*np.round(p,14)):j for j,(a,p) in enumerate(zip(cart,xyz))}
        permutation=np.array([lookup_i[((1,0,2)[a],*np.round(p[[1,0,2]],14))] for a,p in zip(cart,xyz)])
        original_norm=np.linalg.norm(self.whiten(snapshots),axis=0);phi_parts=[];singular=[];parities=[]
        for sign in (1,-1):
            projected=.5*(snapshots+sign*snapshots[permutation]);white=self.whiten(projected)
            norms=np.linalg.norm(white,axis=0);keep=norms>1e-10*original_norm
            white=white[:,keep]/norms[keep]
            u,s,_=svd(white,full_matrices=False);rank=int(np.sum(s>tolerance*s[0])) if len(s) else 0
            physical=self.unwhiten(u[:,:rank]);physical=.5*(physical+sign*physical[permutation])
            clean,_=qr(self.whiten(physical),mode='economic')
            phi_parts.append(self.unwhiten(clean));singular.extend(s.tolist());parities.extend([sign]*rank)
        phi=np.column_stack(phi_parts);rank=phi.shape[1];s=np.array(singular);self.parity=np.array(parities)
        self.nr=rank;fullphi=np.zeros((len(self.allowed),rank));fullphi[self.i]=phi
        self.t=sparse.hstack([base,sparse.csr_matrix(fullphi)],format='csr')
        kb=stiffness(base.toarray());kp=stiffness(fullphi)
        cross=np.asarray(base.T@kp);self.k=np.block([[np.asarray(base.T@kb),cross],[cross.T,phi.T@kp[self.i]]])
        self.k=(self.k+self.k.T)/2;self.g=np.asarray(self.t.T@g);self.surface_mass=surface
        self.open_k=self.k+np.outer(self.g,self.g)/self.cap
        orth=float(np.linalg.norm(phi.T@(mii@phi)-np.eye(rank)))
        crossmass=float(np.linalg.norm(phi.T@(mass[self.i][:,self.b]+mii@base[self.i])))
        if mass_lift_error>2e-11 or orth>2e-10 or crossmass>2e-10:raise ArithmeticError(('Exact mass lift/whitening identity failed',mass_lift_error,orth,crossmass))
        self.report=dict(options,original_active_dofs=len(self.allowed),contact_dofs=self.nb,reduced_internal_dofs=rank,
            reduced_dofs=self.nb+rank,setup_s=time.perf_counter()-tick,cache_reused=False,physical_contact_reduced=False,
            mass_lift_relative_error=mass_lift_error,mass_orthogonality=orth,mass_cross_absolute=crossmass,
            factorization=factor_times,snapshot_singular_values=s.tolist(),local_dense_bytes=self.k.nbytes,even_modal_dofs=int(np.sum(self.parity==1)),
            method='mass-orthogonal physical port lift + response-dependent interior Galerkin basis',precision='FP64')
        if cache is not None:
            cache.parent.mkdir(parents=True,exist_ok=True);path=cache.with_suffix('.npz')
            np.savez_compressed(path,tdata=self.t.data,tindices=self.t.indices,tindptr=self.t.indptr,tshape=self.t.shape,
                k=self.k,g=self.g,surface=surface,nb=self.nb,nr=rank,parity=self.parity)
            cache.with_suffix('.json').write_bytes((json.dumps(dict(fingerprint=self.fingerprint,npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),report=self.report),indent=2)+'\n').encode())

    def whiten(self,x):
        out=np.empty_like(x)
        for ids,a,z in self.whiten_parts:
            nx,nz=ids.shape;v=x[ids];v=(a.T@v.reshape(nx,-1)).reshape(nx,nz,-1)
            out[ids]=np.einsum('izk,zj->ijk',v,z,optimize=True)
        return out

    def unwhiten(self,x):
        out=np.empty_like(x)
        for ids,a,z in self.whiten_parts:
            nx,nz=ids.shape;v=x[ids];v=solve_triangular(a.T,v.reshape(nx,-1),lower=False).reshape(nx,nz,-1)
            out[ids]=solve_triangular(z.T,v.transpose(1,0,2).reshape(nz,-1),lower=False).reshape(nz,nx,-1).transpose(1,0,2)
        return out


def abstract_axis_inputs(space,columns,host_only=False):
    """Existing exact thickness-region representation, with free-axis maps."""
    lookup={int(col):j for j,col in enumerate(columns)};axis=space.labels[int(columns[0])][1]
    result=[]
    all_inputs=space.projected_mass_inputs()
    for op,rho,mapping in all_inputs[:1] if host_only else all_inputs:
        coo=mapping.tocoo();rr=[];cc=[];vv=[]
        for r,c,v in zip(coo.row,coo.col,coo.data):
            label=space.labels[space.scalar_columns[c]];key=(label[0],axis,*label[2:]);col=space.by_label[key]
            if col in lookup:rr.append(r);cc.append(lookup[col]);vv.append(v)
        m=sparse.coo_matrix((vv,(rr,cc)),shape=(op.n,len(columns))).tocsr();regions=[]
        valid=np.asarray(abs(m).sum(axis=1)).ravel()>0
        for r in op.regions:
            keep=valid[r.grid].all(axis=1)
            if np.any(valid[r.grid].any(axis=1)!=keep):raise ValueError('Projected constraints are not column aligned')
            if keep.any():regions.append(SimpleNamespace(grid=r.grid[keep],nx=int(keep.sum()),line=r.line,
                planar=tuple(tuple(p[keep][:,keep] for p in row) for row in r.planar)))
        result.append((SimpleNamespace(n=op.n,regions=regions),rho,m))
    return result


class ProjectedSurfaceMass(DecoupledCMSMass):
    def __init__(self,space,host_columns,contact,surface,boundary_axes,nmodal):
        tick=time.perf_counter();self.nh=len(host_columns);self.n=self.nh+nmodal;self.modal=np.arange(self.nh,self.n)
        self.columns=[];self.parts=[]
        for axis in range(3):
            cols=np.array([j for j,c in enumerate(host_columns) if space.labels[c][1]==axis],int)
            inputs=abstract_axis_inputs(space,host_columns[cols],host_only=True)
            ref=ConsistentRegionMass(inputs,len(cols));rows=np.flatnonzero(boundary_axes==axis);trace=contact[rows][:,cols]
            pc=trace[:,ref.retained]
            if trace.nnz!=pc.nnz:raise ValueError('Surface mapped to eliminated host interior')
            ref.schur=(ref.schur+pc.T@sparse.csr_matrix(surface[np.ix_(rows,rows)])@pc).tocsc()
            self.columns.append(cols);self.parts.append(ProtectedLeafMass(ref,np.unique(pc.indices)))
        self.report=dict(setup_s=time.perf_counter()-tick,exact_surface_mass=True,modal_identity=True,scalar_cores=[p.report for p in self.parts])


class FineCoupledCMS:
    def __init__(self,model,*,degree=4,host_degree=None,host_hi=.001975,full_static=False,cache=None):
        tick=time.perf_counter();self.original=model
        self.basis=SparseMassLiftBasis(model,degree=degree,full_static=full_static,cache=cache)
        basis=self.basis;nb=len(model.body.points_m);nh=model.nh
        slabs=[] if host_degree is None else [dict(lo=.000740625,hi=host_hi,degree=host_degree)]
        self.host_space=ThicknessSubspace(model,slabs);hp=self.host_space;_,keep=hp.homogeneous()
        self.host_columns=np.array([c for c in keep if hp.labels[c][0]=='host'],int)
        hs=hp.r[:3*nh][:,self.host_columns].tocsr();self.host_projection=hs;self.host_dofs=hs.shape[1];self.n=self.host_dofs+basis.nr
        self.contact=(model.t[basis.allowed[basis.b]][:,:3*nh]@hs).tocsr()
        self.j=sparse.bmat([[self.contact,sparse.csr_matrix((basis.nb,basis.nr))],
            [sparse.csr_matrix((basis.nr,self.host_dofs)),sparse.eye(basis.nr)]],format='csr')
        lookup=np.full(3*nb,-1,int);lookup[basis.allowed]=np.arange(len(basis.allowed))
        lower=np.flatnonzero(abs(model.body.points_m[:,2]-model.body.points_m[:,2].min())<1e-14);free=np.setdiff1d(np.arange(nb),lower)
        oldrows=[];newrows=[]
        for axis in range(3):
            for pos,node in enumerate(free):
                row=lookup[node+axis*nb]
                if row>=0:oldrows.append(3*nh+axis*len(free)+pos);newrows.append(row)
        hostmap=sparse.hstack([model.hmap.T@hs,sparse.csr_matrix((model.nd,basis.nr))],format='csr')
        insert=sparse.coo_matrix((np.ones(len(oldrows)),(oldrows,np.arange(len(oldrows)))),shape=(model.nd,len(oldrows))).tocsr()
        self.r=(hostmap+insert@(basis.t[newrows]@self.j)).tocsr()
        if self.r[model.boundary_indices()[-1]].nnz:raise ArithmeticError('Fine CMS boundary identity failed')
        h=model.host_tensor.assemble(isotropic_tensor(model.host_material),np.zeros((3,6)),np.zeros((3,3)),model.host_material.density_kg_m3)
        self.hk=(hs.T@h.stiffness@hs).tocsr();self.hm=(hs.T@h.mass@hs).tocsr()
        self.mass=ProjectedSurfaceMass(hp,self.host_columns,self.contact,basis.surface_mass,basis.allowed[basis.b]//nb,basis.nr)
        self.report=dict(local=basis.report,host_degree=host_degree,host_hi=host_hi,host_free_dofs=self.host_dofs,reduced_free_dofs=self.n,
            preprocessing_s=time.perf_counter()-tick,mass=self.mass.report,production_default_changed=False)

    def stiffness(self,x):
        out=np.asarray(self.j.T@(self.basis.open_k@(self.j@x)));out[:self.host_dofs]+=self.hk@x[:self.host_dofs];return out

    def action(self,x):return self.mass.solve(self.stiffness(x))

    def matrices(self):
        k=sparse.block_diag([self.hk,sparse.csr_matrix((self.basis.nr,self.basis.nr))])+self.j.T@sparse.csr_matrix(self.basis.open_k)@self.j
        bc=self.j[:self.basis.nb];m=sparse.block_diag([self.hm,sparse.eye(self.basis.nr)])+bc.T@sparse.csr_matrix(self.basis.surface_mass)@bc
        return k.tocsc(),m.tocsc()

    def voltage_sector(self,k,m):
        """Existing exact observable symmetry, verified in new coordinates."""
        hp=self.host_space;labels=[hp.labels[c] for c in self.host_columns];lookup={label:j for j,label in enumerate(labels)}
        perm=[]
        for label in labels:
            domain,axis,xy,*z=label;key=(domain,(1,0,2)[axis],(xy[1],xy[0]),*z)
            if key not in lookup:raise ValueError('Host basis lacks exact diagonal symmetry')
            perm.append(lookup[key])
        perm=np.r_[perm,self.host_dofs+np.arange(self.basis.nr)];sign=np.r_[np.ones(self.host_dofs),self.basis.parity]
        defects={}
        for name,a in (('stiffness',k),('mass',m)):
            scale=1/np.sqrt(abs(a.diagonal()));scaled=sparse.diags(scale)@a@sparse.diags(scale)
            reflected=sparse.diags(sign)@scaled[perm][:,perm]@sparse.diags(sign)
            defects[name]=float(sparse.linalg.norm(scaled-reflected)/sparse.linalg.norm(scaled))
        g=np.asarray(self.j.T@self.basis.g);defects['voltage']=float(np.linalg.norm(g-g[perm]*sign)/np.linalg.norm(g))
        if max(defects.values())>1e-10:raise ValueError(('Reduced subspace is not symmetry invariant',defects))
        rows=[];cols=[];values=[];done=set();col=0
        for i,j in enumerate(perm):
            if i in done:continue
            if i>=self.host_dofs and sign[i]<0:done.add(i);continue
            ids=[i] if i==j else [i,int(j)];rows.extend(ids);cols.extend([col]*len(ids));values.extend([1/np.sqrt(len(ids))]*len(ids));done.update(ids);col+=1
        q=sparse.coo_matrix((values,(rows,cols)),shape=(self.n,col)).tocsr()
        return q,dict(symmetry_residuals=defects,voltage_only=True,full_fields_preserved=False,restricted_dofs=col)


class ProjectedExactComponent:
    def __init__(self,model,host_degree=None):
        tick=time.perf_counter();slabs=[] if host_degree is None else [dict(lo=.000740625,hi=.001975,degree=host_degree)]
        space=ThicknessSubspace(model,slabs);self.r,keep=space.homogeneous();self.n=self.r.shape[1]
        self.k=(self.r.T@model.k@self.r).tocsr();self.bi=(self.r.T@model.bi).tocsr();self.g=np.asarray(self.r.T@model.g);self.cap=model.cap
        self.columns=[];self.mass=[]
        for axis in range(3):
            cols=np.array([j for j,c in enumerate(keep) if space.labels[c][1]==axis],int)
            self.columns.append(cols);self.mass.append(LeafCondensedMass(ConsistentRegionMass(abstract_axis_inputs(space,keep[cols]),len(cols))))
        self.electrical=SeparatedDielectric(model.body_tensor,model.pzt_material.stress_charge[2])
        self.report=dict(setup_s=time.perf_counter()-tick,host_degree=host_degree,reference_commit='3d753a1',exact_leaf_mass=True,separated_electrical=True)

    from .defect_coupled_cms_research import ExactCouponOperator as _Exact
    stiffness=_Exact.stiffness
    action=_Exact.action
