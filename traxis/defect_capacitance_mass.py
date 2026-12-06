"""Exact tensor background plus bounded port correction for consistent M.

The Cartesian rectangle is an algebraic auxiliary grid, not a different
physical plate. Every curved/recess/PZT patch is retained by its exact mass
Schur complement; every interior coordinate is reconstructed. No modes,
quadrature terms or physical mass entries are removed.
"""
import time
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve,solve
from scipy.sparse.linalg import splu
from .defect_extruded_optimization import _line_forms

def background_axes(cfg,resolution):
    """Same auxiliary Cartesian axes as existing atlas; no mesh changes."""
    g=cfg['geometry'];n=resolution['subdivisions'];w=g['patch_halfwidth_m'];centers=np.unique(np.array([p['center_xy_m'] for p in cfg['ports']]+[g['defect_center_xy_m']]),axis=0);axes=[]
    for axis,length in enumerate(g['dimensions_m']):
        bounds=np.unique(np.r_[0.,length,centers[:,axis]-w,centers[:,axis]+w]);edges=[]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            inside=any(lo>=c-w-1e-13 and hi<=c+w+1e-13 for c in centers[:,axis]);count=1 if inside else max(1,int(np.ceil((hi-lo)/g['bulk_parent_spacing_m'])));edges.extend(np.linspace(lo,hi,count+1)[:-1])
        edges=np.r_[edges,length];axes.append(np.r_[np.concatenate([lo+(hi-lo)*np.arange(4*n)/(4*n) for lo,hi in zip(edges[:-1],edges[1:])]),edges[-1]])
    knots=resolution['host_z_m'];axes.append(np.r_[np.concatenate([[a,(a+b)/2] for a,b in zip(knots[:-1],knots[1:])]),knots[-1]])
    return axes,centers

def grid_indices(points,axes):
    ids=[]
    for j,a in enumerate(axes):
        at=np.searchsorted(np.round(a,13),np.round(points[:,j],13))
        if np.any(at==len(a)) or np.max(abs(a[at]-points[:,j]),initial=0)>2e-12:raise ValueError('Retained exterior is not the actual structured background')
        ids.append(at)
    return np.column_stack(ids)

class TensorReference:
    def __init__(self,axes,density=1.,quadrature=6):
        self.axes=axes;self.shape=tuple(len(a) for a in axes);self.n=int(np.prod(self.shape));self.density=density;self.mass=[_line_forms(a,quadrature)[0] for a in axes];self.factors=[cho_factor(a,lower=True) for a in self.mass];self.inverses=[cho_solve(f,np.eye(len(a))) for f,a in zip(self.factors,axes)]
    def solve(self,b):
        x=np.asarray(b).reshape(*self.shape,-1)/self.density
        for axis,factor in enumerate(self.factors):
            moved=np.moveaxis(x,axis,0);result=cho_solve(factor,moved.reshape(moved.shape[0],-1));x=np.moveaxis(result.reshape(moved.shape),0,axis)
        return x.reshape(self.n,-1)
    def entries(self,rows,cols,inverse=False):
        r=np.array(np.unravel_index(rows,self.shape)).T;c=np.array(np.unravel_index(cols,self.shape)).T;out=np.ones((len(rows),len(cols)))*(1/self.density if inverse else self.density)
        for j,a in enumerate(self.inverses if inverse else self.mass):out*=a[np.ix_(r[:,j],c[:,j])]
        return out

class CapacitanceReference:
    def __init__(self,A,xyz,host_nodes,cfg,resolution,*,quadrature=6,max_port=4096,max_setup_bytes=None,array_cache=None):
        import psutil
        tick=time.perf_counter();A=A.tocsr(copy=True);A.eliminate_zeros();self.A=A;self.n=A.shape[0];self.parts=[];self.host_nodes=host_nodes
        axes,centers=background_axes(cfg,resolution);self.background=TensorReference(axes,cfg['host_material']['density_kg_m3'],quadrature);w=cfg['geometry']['patch_halfwidth_m'];label=np.full(self.n,-1,int)
        for j,c in enumerate(centers):
            inside=np.all(abs(xyz[:,:2]-c)<w-1e-12,axis=1)
            if np.any(label[inside]>=0):raise ValueError('Overlapping patch interior')
            label[inside]=j
        self.exterior=np.flatnonzero(label<0)
        if np.any(self.exterior>=host_nodes):raise ValueError('Every actual body must lie inside one retained patch')
        self.exterior_background=np.ravel_multi_index(grid_indices(xyz[self.exterior],axes).T,self.background.shape);self.lookup=np.full(self.n,-1,int);self.lookup[self.exterior]=np.arange(len(self.exterior));all_boundary=[];deltas=[];dense_bytes=0
        # Confirm the actual exterior operator differs from the rectangle ONLY
        # on bounded patch boundary rows, using exact sparse support later.
        for j,c in enumerate(centers):
            inside=np.flatnonzero(label==j);near=np.all(abs(xyz[:host_nodes,:2]-c)<=w+1e-12,axis=1);edge=np.any(abs(abs(xyz[:host_nodes,:2]-c)-w)<1e-12,axis=1);boundary=np.flatnonzero(near&edge)
            if not len(inside) or not len(boundary):raise ValueError('Complete nonempty physical patch and trace required')
            b0=np.ravel_multi_index(grid_indices(xyz[boundary],axes).T,self.background.shape)
            nx=np.flatnonzero((axes[0]>c[0]-w+1e-12)&(axes[0]<c[0]+w-1e-12));ny=np.flatnonzero((axes[1]>c[1]-w+1e-12)&(axes[1]<c[1]+w-1e-12));nz=np.arange(len(axes[2]));i0=np.ravel_multi_index(np.stack(np.meshgrid(nx,ny,nz,indexing='ij'),axis=0).reshape(3,-1),self.background.shape)
            # No dense inverse of a physical patch is ever constructed.
            ii=A[inside][:,inside].tocsc();ib=A[inside][:,boundary].tocsr();outside=np.setdiff1d(self.exterior,boundary)
            if A[inside][:,outside].nnz or A[inside][:,np.flatnonzero((label>=0)&(label!=j))].nnz:raise ValueError('Patch elimination would omit an actual mass coupling')
            budget=min(.35*psutil.virtual_memory().available,max_setup_bytes or float('inf'));forecast=len(inside)*len(boundary)*8*3
            if forecast>budget:raise MemoryError('Exact local lift exceeds actual component setup headroom')
            factor=splu(ii,permc_spec='MMD_AT_PLUS_A')
            def lift():
                value=np.empty((len(inside),len(boundary)))
                for start in range(0,len(boundary),32):value[:,start:start+32]=factor.solve(ib[:,start:start+32].toarray())
                return value
            T=lift() if array_cache is None else array_cache.array('consistent-mass-lift',[ii,ib],lift)
            local=TensorReference([a[k] for a,k in zip(axes,(nx,ny,nz))],cfg['host_material']['density_kg_m3'],quadrature)
            # Restricted 1-D forms must include endpoint contributions of the
            # original cells, not re-integrate a new shortened interval.
            local.mass=[m[np.ix_(k,k)] for m,k in zip(self.background.mass,(nx,ny,nz))];local.factors=[cho_factor(m,lower=True) for m in local.mass];local.inverses=[cho_solve(f,np.eye(len(m))) for f,m in zip(local.factors,local.mass)]
            base_ib=self.background.entries(i0,b0);T0=local.solve(base_ib);delta=A[boundary][:,boundary].toarray()-self.background.entries(b0,b0)-ib.T@T+base_ib.T@T0;delta=(delta+delta.T)*.5
            residual=float(np.linalg.norm(ii@T-ib.toarray())/max(np.linalg.norm(ib.data),1e-300));dense_bytes+=T.nbytes
            self.parts.append(SimpleNamespace(inside=inside,boundary=boundary,factor=factor,T=T,ib=ib,matrix=ii,delta=delta,baseline_inside=i0,lift_residual=residual,center=c.copy(),coordinates=xyz[inside].copy()));all_boundary.extend(boundary);deltas.append(delta)
        self.boundary=np.asarray(all_boundary,int)
        if len(np.unique(self.boundary))!=len(self.boundary) or len(self.boundary)>max_port:raise MemoryError('Exact port size outside bounded dense-correction contract')
        self.boundary_background=np.ravel_multi_index(grid_indices(xyz[self.boundary],axes).T,self.background.shape);self.boundary_exterior=self.lookup[self.boundary];delta=sparse.block_diag(deltas).toarray();r=len(self.boundary)
        if dense_bytes+8*r*r*10>min(.45*psutil.virtual_memory().available,max_setup_bytes or float('inf')):raise MemoryError('Bounded port setup exceeds actual host headroom')
        G=self.background.entries(self.boundary_background,self.boundary_background,inverse=True);W=np.eye(r)+delta@G;H=solve(W,delta) if array_cache is None else array_cache.array('consistent-mass-port',[W,delta],lambda:solve(W,delta));asym=float(np.linalg.norm(H-H.T)/max(np.linalg.norm(H),1e-300));self.H=(H+H.T)*.5
        residual=float(np.linalg.norm(W@self.H-delta)/max(np.linalg.norm(delta),1e-300))
        if max(residual,asym,max(p.lift_residual for p in self.parts))>2e-10:raise ArithmeticError('Exact capacitance correction failed independent algebraic residual')
        self.report=dict(n=self.n,background_n=self.background.n,background_shape=self.background.shape,port_size=r,patch_interior_dofs=[len(p.inside) for p in self.parts],dense_local_lift_bytes=dense_bytes,dense_port_bytes=self.H.nbytes,port_equation_residual=residual,port_symmetry_residual=asym,local_lift_residuals=[p.lift_residual for p in self.parts],preprocessing_s=time.perf_counter()-tick,FP64=True,physical_mass_unchanged=True,retains_all_local_DOFs=True,approximation=False)
    def solve(self,rhs):
        b=np.asarray(rhs);one=b.ndim==1
        if one:b=b[:,None]
        e=b[self.exterior].copy()
        for p in self.parts:e[self.lookup[p.boundary]]-=p.T.T@b[p.inside]
        padded=np.zeros((self.background.n,b.shape[1]));padded[self.exterior_background]=e;first=self.background.solve(padded);correction=self.H@first[self.boundary_background];padded[self.boundary_background]-=correction;u=self.background.solve(padded);out=np.empty_like(b);out[self.exterior]=u[self.exterior_background]
        for p in self.parts:out[p.inside]=p.factor.solve(b[p.inside])-p.T@out[p.boundary]
        return out[:,0] if one else out

def from_plate(plate,cfg,resolution,**kwargs):
    if 'array_cache' not in kwargs and hasattr(plate,'setup_cache'):kwargs['array_cache']=plate.setup_cache
    from .defect_substructured_mass import scalar_coordinates
    from .defect_extruded_optimization import ConsistentRegionMass
    from .defect_mass_leaf_research import LeafCondensedMass
    if len({len(c) for c in plate.columns})!=1:raise ValueError('Unconstrained matching scalar Cartesian masses required')
    cols=plate.columns[0];A=plate.scalar_mass if hasattr(plate,'scalar_mass') else plate.m[cols][:,cols];result=CapacitanceReference(A,scalar_coordinates(plate),len(plate.host_mesh.points_m),cfg,resolution,quadrature=plate.host_tensor.quadrature,**kwargs)
    inputs=[(plate.host_tensor,plate.host_material.density_kg_m3,plate.hmap[:plate.host_tensor.n][:,cols])]
    inputs.extend((plate.body_tensor,plate.pzt_material.density_kg_m3,t[:plate.body_tensor.n][:,cols]) for t in plate.maps)
    for part in result.parts:
        merge_bound=0.;merged_count=0
        filtered=[]
        for op,rho,mapping in inputs:
            local=mapping[:,part.inside];valid=np.asarray(abs(local).sum(axis=1)).ravel()>1e-14;regions=[]
            for region in op.regions:
                keep=valid[region.grid].all(axis=1)
                if np.any(valid[region.grid].any(axis=1)!=keep):raise ValueError('Local exact mass needs column-aligned patch boundaries')
                if keep.any():regions.append(SimpleNamespace(grid=region.grid[keep],nx=int(keep.sum()),line=region.line,planar=(None,None,(None,None,region.planar[2][2][keep][:,keep]))))
            # A global recess splits the whole host at its floor. In a local
            # PZT patch these footprints can become IDENTICAL. Remove that
            # redundant algebraic interface only after exact sparse equality.
            merged=[]
            for region in regions:
                eligible=bool(merged and merged[-1].grid.shape[0]==region.grid.shape[0] and np.array_equal(merged[-1].grid[:,-1],region.grid[:,0]));same=False;local_error=0.
                if eligible:
                    first=merged[-1].planar[2][2];second=region.planar[2][2];difference=(first-second).tocsr();difference.eliminate_zeros();same=difference.nnz==0
                    if not same and len(first.diagonal())<=4096 and sparse.linalg.norm(difference)<2e-13*sparse.linalg.norm(first):
                        d=1/np.sqrt(first.diagonal());S=(sparse.diags(d)@first@sparse.diags(d)).toarray();R=sparse.diags(d)@difference@sparse.diags(d);inv=cho_solve(cho_factor(S,lower=True),np.eye(len(S)));local_error=float(np.max(np.sum(abs(inv),axis=1))*np.max(np.asarray(abs(R).sum(axis=1))))*(1+1e-10)+1e-13;same=local_error<1e-11
                if eligible and same:
                    previous=merged.pop();nz=previous.grid.shape[1]+region.grid.shape[1]-1;forms=[]
                    for left,right in zip(previous.line,region.line):
                        value=np.zeros((nz,nz));value[:len(left),:len(left)]+=left;start=len(left)-1;value[start:,start:]+=right;forms.append(value)
                    merged.append(SimpleNamespace(grid=np.c_[previous.grid,region.grid[:,1:]],nx=region.nx,line=tuple(forms),planar=previous.planar));merge_bound=max(merge_bound,local_error);merged_count+=1
                else:merged.append(region)
            regions=merged
            if regions:filtered.append((SimpleNamespace(n=op.n,regions=regions),rho,local))
        part.regional=LeafCondensedMass(ConsistentRegionMass(filtered,len(part.inside)))
        b=np.random.default_rng(61).normal(size=(len(part.inside),2));one=part.regional.solve(b);two=part.factor.solve(b);error=float(np.linalg.norm(one-two)/np.linalg.norm(two))
        if error>2e-11:raise ArithmeticError('Local regional mass differs from independent 3-D principal factor')
        part.regional_error=error
        part.region_merge_bound=merge_bound;part.merged_region_count=merged_count
    result.report['local_regional_reference_errors']=[p.regional_error for p in result.parts]
    result.report['roundoff_region_merge_bounds']=[p.region_merge_bound for p in result.parts];result.report['merged_local_interfaces']=[p.merged_region_count for p in result.parts]
    return result
