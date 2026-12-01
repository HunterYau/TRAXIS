"""Opt-in exact tensor operators for bounded extruded defect components.

Reference quadrature, FP64, full consistent mass, and contact congruences are
preserved. No production builder or time integrator imports this module.
Only straight, affine-thickness Q2 extrusions are eligible; stepped recesses
are decomposed at changes of planar footprint. Ineligible geometry must use
the retained general 3-D implementation, never an approximate replacement.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.sparse.linalg import splu
from .recess_hex import lagrange_values


def sparse_bytes(a):
    return a.data.nbytes + a.indices.nbytes + a.indptr.nbytes


def solve_real_factor(factor, rhs):
    """FP64 factors, with independent real/imaginary solves for phasors."""
    return factor.solve(rhs.real) + 1j*factor.solve(rhs.imag) if np.iscomplexobj(rhs) else factor.solve(rhs)


def _rhs(value):
    x=np.asarray(value)
    if x.dtype not in (np.dtype('float64'),np.dtype('complex128')) or x.ndim not in (1,2):
        raise TypeError('FP64/complex128 vector or independent RHS columns required')
    return x


def _line_forms(z, quadrature):
    x, w = np.polynomial.legendre.leggauss(quadrature)
    n, d = lagrange_values(2, x)
    out = [np.zeros((len(z), len(z))) for _ in range(4)]
    for i in range(0, len(z)-2, 2):
        ids = np.arange(i, i+3); h = (z[i+2]-z[i])/2
        if h <= 0 or abs(z[i+1]-(z[i]+z[i+2])/2) > 1e-12*h:
            raise ValueError('Affine, increasing Q2 thickness coordinates required')
        for a, b, target in ((n,n,0),(n,d/h,1),(d/h,n,2),(d/h,d/h,3)):
            out[target][np.ix_(ids,ids)] += a.T @ ((w*h)[:,None]*b)
    return tuple(out)


def _planar_forms(xy, cells, quadrature):
    x,w = np.polynomial.legendre.leggauss(quadrature)
    n,d = lagrange_values(2,x)
    shape = np.einsum('ai,bj->abij',n,n).reshape(-1,9)
    ref = np.stack([np.einsum('ai,bj->abij',d,n).reshape(-1,9),
                    np.einsum('ai,bj->abij',n,d).reshape(-1,9)],axis=1)
    weights = np.outer(w,w).ravel(); rows=[];cols=[];values=[[[] for _ in range(3)] for _ in range(3)]
    for ids in cells:
        jac = ref @ xy[ids]; det=np.linalg.det(jac)
        if np.any(det<=0) or np.max(np.linalg.cond(jac))>1e6:
            raise ValueError('Invalid extruded planar geometry')
        grad = np.linalg.inv(jac) @ ref
        terms = (grad[:,0],grad[:,1],shape)
        rows.append(np.repeat(ids,9));cols.append(np.tile(ids,9))
        for a in range(3):
            for b in range(a,3):values[a][b].append(terms[a].T @ ((weights*det)[:,None]*terms[b]))
    rows=np.concatenate(rows);cols=np.concatenate(cols);out=[[None]*3 for _ in range(3)]
    for a in range(3):
        for b in range(a,3):
            out[a][b]=sparse.coo_matrix((np.concatenate([v.ravel() for v in values[a][b]]),(rows,cols)),shape=(len(xy),len(xy))).tocsr()
            out[b][a]=out[a][b].T.tocsr() if a!=b else out[a][b]
    return out


@dataclass
class ExtrudedRegion:
    grid: np.ndarray
    planar: list
    line: tuple

    @property
    def nx(self): return self.grid.shape[0]

    def scalar_mass(self, density):
        return sparse.kron(self.planar[2][2]*density,self.line[0],format='csr')

    def constitutive_blocks(self,c,e,eps):
        """Four planar matrices times (Zmass,Zcross,Zcross.T,Zstiff).

        Engineering shear convention is identical to the independent 3-D
        strain-matrix reference. No mechanical/electrical term is dropped.
        """
        voigt=np.array([[0,5,4],[5,1,3],[4,3,2]])
        ks=[];bs=[];ds=[]
        for group_a,group_b in (((0,1),(0,1)),((0,1),(2,)),((2,),(0,1)),((2,),(2,))):
            def form(coeff):
                result=sparse.csr_matrix((self.nx,self.nx))
                for a in group_a:
                    for b in group_b:
                        coefficient=coeff(a,b)
                        if coefficient:result=result+coefficient*self.planar[a if a<2 else 2][b if b<2 else 2]
                return result
            ks.append(sparse.bmat([[form(lambda a,b:c[voigt[i,a],voigt[j,b]]) for j in range(3)] for i in range(3)],format='csr'))
            bs.append(sparse.vstack([form(lambda a,b:e[b,voigt[i,a]]) for i in range(3)],format='csr'))
            ds.append(form(lambda a,b:eps[a,b]))
        return dict(stiffness=tuple(ks),coupling=tuple(bs),dielectric=tuple(ds))


class ExtrudedOperators:
    """Discover exact tensor regions, retaining the original node numbering."""
    def __init__(self,mesh,*,quadrature=6):
        tick=time.perf_counter()
        if mesh.order!=2 or getattr(mesh,'geometry_order',2)!=2 or not 3<=quadrature<=12:
            raise ValueError('Separate Q2 Gauss-3..12 extrusion adapter only')
        points=np.asarray(mesh.points_m);cells=np.asarray(mesh.hexahedra)
        if points.dtype!=np.float64 or not np.isfinite(points).all() or cells.ndim!=2 or cells.shape[1]!=27:
            raise ValueError('Finite FP64 Q2 coordinates/connectivity required')
        if len(points)>40000 or len(cells)>4000:raise MemoryError('Bounded component adapter only')
        self.mesh=mesh;self.n=len(points);self.quadrature=quadrature
        scale=float(np.ptp(points,axis=0).max())
        if scale<=0:raise ValueError('Nonzero geometry required')
        if hasattr(mesh,'geometry_elements'):
            actual=np.asarray(mesh.geometry_points_m)[mesh.geometry_elements]
            if actual.shape!=points[cells].shape or np.max(abs(actual-points[cells]))>scale*2e-12:
                raise ValueError('Field/geometry maps must be identical Q2 extrusions')
        _,plane=np.unique(np.round(points[:,:2]/scale,12),axis=0,return_inverse=True)
        _,level=np.unique(np.round(points[:,2]/scale,12),return_inverse=True)
        xy=np.array([points[np.flatnonzero(plane==i)[0],:2] for i in range(plane.max()+1)])
        z=np.array([points[np.flatnonzero(level==i)[0],2] for i in range(level.max()+1)])
        if np.max(abs(xy[plane]-points[:,:2]))>scale*2e-12 or np.max(abs(z[level]-points[:,2]))>scale*2e-12:
            raise ValueError('Ambiguous coordinate topology')
        import psutil
        if len(xy)*len(z)*8>min(128*2**20,.1*psutil.virtual_memory().available):
            raise MemoryError('Extrusion-discovery topology workspace exceeds component budget')
        grid=np.full((len(xy),len(z)),-1,int)
        if len(np.unique(np.c_[plane,level],axis=0))!=self.n:raise ValueError('Duplicate nodal coordinates')
        grid[plane,level]=np.arange(self.n);layers={}
        for ids in cells:
            cube=ids.reshape(9,3);pp=plane[cube];zz=level[cube]
            if not np.all(pp==pp[:,:1]) or not np.all(zz==zz[:1]):raise ValueError('Geometry is not a straight extrusion')
            l=zz[0];key=tuple(l.tolist())
            if l[0]%2 or not np.array_equal(l,np.arange(l[0],l[0]+3)):raise ValueError('Nonconforming thickness layers')
            layers.setdefault(key,[]).append(tuple(pp[:,0].tolist()))
        groups=[]
        for key,footprint in sorted(layers.items()):
            footprint=tuple(sorted(footprint))
            if groups and groups[-1][1][-1]==key[0] and groups[-1][0]==footprint:
                groups[-1][1].extend(key[1:])
            else:groups.append((footprint,list(key)))
        self.regions=[];cache={}
        for footprint,zids in groups:
            original=np.asarray(footprint);support=np.unique(original);lookup=np.full(len(xy),-1,int);lookup[support]=np.arange(len(support))
            g=grid[np.ix_(support,zids)]
            if np.any(g<0):raise ValueError('Incomplete extrusion grid')
            if footprint not in cache:cache[footprint]=_planar_forms(xy[support],lookup[original],quadrature)
            self.regions.append(ExtrudedRegion(g,cache[footprint],_line_forms(z[zids],quadrature)))
        if not self.regions:raise ValueError('Empty component')
        self.volume_m3=sum(float(r.planar[2][2].sum()*r.line[0].sum()) for r in self.regions)
        self.report=dict(regions=len(self.regions),nodes=self.n,elements=len(cells),quadrature=[quadrature]*3,
            precision='FP64',full_consistent_mass=True,preprocessing_s=time.perf_counter()-tick,
            tensor_factor_bytes=sum(sparse_bytes(p) for r in self.regions for row in r.planar for p in row)+sum(z.nbytes for r in self.regions for z in r.line),
            planar_cells_integrated=sum(len(k) for k in cache),original_3d_cells=len(cells))

    def forms(self,c,e,eps):
        return [r.constitutive_blocks(c,e,eps) for r in self.regions]

    def assemble(self,c,e,eps,density):
        """Sparse reference-compatible matrices, without element-sized 3-D COO."""
        if not np.isfinite(density) or density<=0:raise ValueError('Positive finite density required')
        if any(np.shape(a)!=shape or np.iscomplexobj(a) or not np.isfinite(a).all() for a,shape in ((c,(6,6)),(e,(3,6)),(eps,(3,3)))):
            raise ValueError('Finite real constitutive tensors required')
        ops=self.forms(c,e,eps);n=self.n
        output={k:sparse.csr_matrix(shape) for k,shape in dict(stiffness=(3*n,3*n),mass=(n,n),coupling=(3*n,n),dielectric=(n,n)).items()}
        for r,blocks in zip(self.regions,ops):
            scalar=r.grid.ravel();vector=np.concatenate([scalar+i*n for i in range(3)])
            for name in output:
                local=r.scalar_mass(density) if name=='mass' else sum((sparse.kron(p,z,format='csr') for p,z in zip(blocks[name],r.line)),sparse.csr_matrix((len(vector) if name in ('stiffness','coupling') else len(scalar),len(vector) if name=='stiffness' else len(scalar))))
                rr=vector if name in ('stiffness','coupling') else scalar;cc=vector if name=='stiffness' else scalar
                coo=local.tocoo();output[name]=output[name]+sparse.coo_matrix((coo.data,(rr[coo.row],cc[coo.col])),shape=output[name].shape).tocsr()
        output['scalar_mass']=output['mass'];output['mass']=sparse.block_diag([output['mass']]*3,format='csr')
        return SimpleNamespace(**output,volume_m3=self.volume_m3)

    def action(self,forms,x,name,*,transpose=False):
        """Matrix-free in thickness; planar sparse forms, independent RHS batched."""
        if name not in ('stiffness','coupling','dielectric'):raise ValueError('Unknown operator')
        x=_rhs(x);one=x.ndim==1
        if one:x=x[:,None]
        nout=3 if name in ('stiffness','coupling') else 1;nin=3 if name=='stiffness' else 1
        if transpose:nin,nout=nout,nin
        if x.shape[0]!=nin*self.n:raise ValueError('Incorrect operator input')
        y=np.zeros((nout*self.n,x.shape[1]),dtype=x.dtype)
        for r,blocks in zip(self.regions,forms):
            nz=r.grid.shape[1];input_ids=np.concatenate([r.grid+i*self.n for i in range(nin)])
            local=x[input_ids].reshape(nin*r.nx,nz*x.shape[1]);answer=np.zeros((nout*r.nx,nz,x.shape[1]),dtype=x.dtype)
            for p,z in zip(blocks[name],r.line):
                if transpose:p,z=p.T,z.T
                value=(p@local).reshape(nout*r.nx,nz,x.shape[1])
                answer+=np.einsum('ab,ibj->iaj',z,value,optimize=True)
            output_ids=np.concatenate([r.grid+i*self.n for i in range(nout)])
            np.add.at(y,output_ids.ravel(),answer.reshape(-1,x.shape[1]))
        return y[:,0] if one else y


class SeparatedDielectric:
    """Exact generalized-eigenvector separation of an extruded dielectric.

    Full potential is NOT assumed linear in thickness. Only homogeneous,
    block-diagonal-in-z permittivity and complete upper/lower electrodes are
    eligible. All interior electric DOFs are retained; no modal truncation.
    """
    def __init__(self,operators,eps):
        if len(operators.regions)!=1 or np.iscomplexobj(eps) or np.any(eps[:2,2]) or np.any(eps[2,:2]):
            raise ValueError('Single extrusion with real block-diagonal permittivity required')
        r=operators.regions[0];self.grid=r.grid[:,1:-1];self.n=operators.n
        if self.grid.shape[1]<1:raise ValueError('No interior electrical DOFs')
        z=r.line[0][1:-1,1:-1];d=r.line[3][1:-1,1:-1]
        values,self.v=eigh(d,z);a=r.planar[2][2]
        k=sum((eps[i,j]*r.planar[i][j] for i in range(2) for j in range(2)),sparse.csr_matrix(a.shape))
        self.factors=[splu((k+eps[2,2]*value*a).tocsc(),permc_spec='MMD_AT_PLUS_A') for value in values]
        self.inside=np.sort(self.grid.ravel());self.lookup=np.searchsorted(self.inside,self.grid)
        self.report=dict(interior_dofs=len(self.inside),separated_planar_systems=len(values),
            retained_all_electrical_modes=True,factor_nnz=sum(f.nnz for f in self.factors),
            eigenbasis_residual=float(np.linalg.norm(d@self.v-(z@self.v)*values)/np.linalg.norm(d@self.v)))

    def solve(self,rhs):
        rhs=_rhs(rhs);one=rhs.ndim==1
        if one:rhs=rhs[:,None]
        if rhs.shape[0]!=len(self.inside):raise ValueError('Interior RHS has incorrect size')
        b=np.einsum('izk,zj->ijk',rhs[self.lookup],self.v,optimize=True)
        y=np.stack([solve_real_factor(f,b[:,j]) for j,f in enumerate(self.factors)],axis=1)
        result=np.empty_like(rhs);result[self.lookup]=np.einsum('ijk,zj->izk',y,self.v,optimize=True)
        return result[:,0] if one else result


class ConsistentRegionMass:
    """Exact mass inverse for constrained piecewise-extruded host + PZT.

    Eliminate interior thickness planes with small 1-D factors; factor only
    the retained planar-interface Schur matrix. Full consistent Al mass is
    retained, including across the recess floor. No diagonal host assumption.
    Maps must have independent interior nodes; arbitrary contact interpolation
    is retained on the endpoint planes via a complete R.T M R congruence.
    """
    def __init__(self,regions_and_maps,n):
        tick=time.perf_counter();self.n=n;self.parts=[];eliminated=[]
        for operators,density,mapping in regions_and_maps:
            if not np.isfinite(density) or density<=0:raise ValueError('Positive finite density required')
            if mapping.shape!=(operators.n,n):raise ValueError('Incorrect scalar contact map')
            for r in operators.regions:
                nz=r.grid.shape[1];free=np.arange(1,nz-1);ends=np.array([0,nz-1])
                mi=mapping[r.grid[:,free].ravel()].tocsr()
                if np.any(np.diff(mi.indptr)!=1) or np.any(abs(mi.data-1)>1e-12):
                    raise ValueError('Constrained interior planes cannot be eliminated independently')
                ids=mi.indices.reshape(r.nx,len(free));eliminated.extend(ids.ravel())
                z=r.line[0];zf=z[np.ix_(free,free)];cf=cho_factor(zf);zi=cho_solve(cf,np.eye(len(free)))
                w=cho_solve(cf,z[np.ix_(free,ends)])
                beta=z[np.ix_(ends,ends)]-z[np.ix_(ends,free)]@w
                a=(density*r.planar[2][2]).tocsc();af=splu(a,permc_spec='MMD_AT_PLUS_A')
                boundary=mapping[r.grid[:,ends].ravel()].tocsr()
                self.parts.append(SimpleNamespace(ids=ids,a=a,factor=af,zi=zi,w=w,beta=beta,boundary=boundary))
        if len(set(eliminated))!=len(eliminated):raise ValueError('Overlapping interior region supports')
        self.retained=np.setdiff1d(np.arange(n),eliminated);schur=sparse.csr_matrix((len(self.retained),len(self.retained)))
        for p in self.parts:
            if p.boundary[:,eliminated].nnz:raise ValueError('Region boundary depends on eliminated DOFs')
            p.boundary=p.boundary[:,self.retained].tocsr()
            schur=schur+p.boundary.T@sparse.kron(p.a,p.beta,format='csr')@p.boundary
        self.schur=schur.tocsc();self.factor=splu(self.schur,permc_spec='MMD_AT_PLUS_A')
        self.report=dict(scalar_dofs=n,retained_schur_dofs=len(self.retained),regions=len(self.parts),
            eliminated_dofs=len(eliminated),factor_nnz=self.factor.nnz+sum(p.factor.nnz for p in self.parts),
            preprocessing_s=time.perf_counter()-tick,full_consistent_mass=True,dense_spatial_inverse=False)

    def solve(self,rhs):
        rhs=_rhs(rhs);one=rhs.ndim==1
        if one:rhs=rhs[:,None]
        if rhs.shape[0]!=self.n:raise ValueError('Incorrect constrained mass RHS')
        b=rhs[self.retained].copy()
        for p in self.parts:
            correction=np.einsum('izk,zj->ijk',rhs[p.ids],p.w,optimize=True)
            b-=p.boundary.T@correction.reshape(-1,rhs.shape[1])
        h=solve_real_factor(self.factor,b);out=np.empty_like(rhs);out[self.retained]=h
        for p in self.parts:
            f=rhs[p.ids];nx,nz,nrhs=f.shape
            v=solve_real_factor(p.factor,f.reshape(nx,nz*nrhs)).reshape(nx,nz,nrhs)
            value=np.einsum('ab,ibj->iaj',p.zi,v,optimize=True)
            value-=np.einsum('ijk,zj->izk',(p.boundary@h).reshape(nx,2,nrhs),p.w,optimize=True)
            out[p.ids]=value
        return out[:,0] if one else out
