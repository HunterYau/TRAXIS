"""Separate bounded workload-reduction research on the frozen 3-D operators.

Sparse, trace-preserving thickness subspaces, not changes to element physics.
No production runner imports this module. Approximate candidates require raw
coupled-voltage verification; a smaller coordinate count is not acceptance.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.linalg import qr
from scipy.sparse.linalg import splu
from .defect_accuracy import research_lamb_profile


def line_restriction(z,slabs):
    """Endpoint lifts + hierarchical bubbles in selected, disjoint intervals.

    Values are sampled at the ORIGINAL Q2 nodes, so the new basis is a
    conforming subspace of the original discrete space, not a re-mesh.
    The whole basis is retained outside each interval. Boundary traces are
    physical nodal values; no source/Dirichlet profile is polynomial-fitted.
    """
    z=np.asarray(z);removed=set();pieces=[]
    for number,spec in enumerate(slabs):
        lo,hi,degree=spec['lo'],spec['hi'],spec['degree']
        if not 1<=degree<=16 or not lo<hi:raise ValueError('Bounded degree 1..16 and increasing slab required')
        selected=np.flatnonzero((z>=lo-1e-13)&(z<=hi+1e-13))
        if not len(selected):continue
        if abs(z[selected[0]]-lo)>1e-13 or abs(z[selected[-1]]-hi)>1e-13:
            raise ValueError('Slab boundaries must be existing planes, or absent from this column')
        if degree>=len(selected)-1:continue
        inside=selected[1:-1]
        if any(i in removed for i in selected):raise ValueError('Overlapping thickness intervals')
        s=2*(z[inside]-lo)/(hi-lo)-1
        bubbles=(1-s*s)[:,None]*np.polynomial.legendre.legvander(s,degree-2) if degree>1 else np.empty((len(inside),0))
        if bubbles.shape[1]:
            bubbles,upper=qr(bubbles,mode='economic')
            if np.min(abs(np.diag(upper)))<1e-12*np.max(abs(upper)):raise ValueError('Dependent thickness bubbles')
        pieces.append((number,selected,s,bubbles));removed.update(inside.tolist())
    keep=np.setdiff1d(np.arange(len(z)),list(removed));labels=[('node',int(i)) for i in keep]
    lookup={i:j for j,i in enumerate(keep)};rows=list(keep);cols=list(range(len(keep)));values=[1.]*len(keep)
    for number,ids,s,bubbles in pieces:
        for row,left,right in zip(ids[1:-1],(1-s)/2,(1+s)/2):
            rows.extend([row,row]);cols.extend([lookup[ids[0]],lookup[ids[-1]]]);values.extend([left,right])
        for j in range(bubbles.shape[1]):
            col=len(labels);labels.append(('bubble',number,j));rows.extend(ids[1:-1]);cols.extend([col]*len(s));values.extend(bubbles[:,j])
    r=sparse.coo_matrix((values,(rows,cols)),shape=(len(z),len(labels))).tocsr()
    return r,labels


class ThicknessSubspace:
    """Column-local anisotropic p/h restriction, with exact interface traces.

    Domain 'host'/'pzt' disambiguates the PZT's local z coordinate. Currently
    requires the retained host-master contact numbering of the frozen model.
    All displacement components and every in-plane DOF remain present.
    """
    def __init__(self,model,host_slabs=(),pzt_slabs=()):
        tick=time.perf_counter();self.model=model;self.specs={'host':list(host_slabs),'pzt':list(pzt_slabs)}
        if not model.host.half_y or not model.host.quarter_voltage:raise ValueError('This separate audit uses the frozen mirror-symmetric coupon only')
        nh=model.nh
        if model.hmap.shape[1]!=model.nd or model.hmap[:,:3*nh].shape!=(3*nh,3*nh) or sparse.linalg.norm(model.hmap[:,:3*nh]-sparse.eye(3*nh))>1e-12:
            raise ValueError('Separate restriction currently requires frozen host-master contact numbering')
        rows=[];cols=[];values=[];labels=[];groups=[]
        for domain,ids in (('host',np.arange(3*nh)),('pzt',np.arange(3*nh,model.nd))):
            for component in range(3):
                candidates=ids[model.components[ids]==component]
                xy,which=np.unique(np.round(model.xyz[candidates,:2],14),axis=0,return_inverse=True)
                for j,position in enumerate(xy):
                    column=candidates[which==j];column=column[np.argsort(model.xyz[column,2])]
                    r,line_labels=line_restriction(model.xyz[column,2],self.specs[domain]);coo=r.tocoo();offset=len(labels)
                    rows.extend(column[coo.row]);cols.extend(offset+coo.col);values.extend(coo.data)
                    labels.extend((domain,component,tuple(position),*v) for v in line_labels)
                    groups.append((domain,component,tuple(position),column,r,line_labels,offset))
        self.r=sparse.coo_matrix((values,(rows,cols)),shape=(model.nd,len(labels))).tocsr()
        self.labels=labels;self.groups=groups
        self.components=np.array([label[1] for label in labels]);self.scalar_columns=np.flatnonzero(self.components==0)
        self.scalar_rows=np.flatnonzero(model.components==0);self.scalar_r=self.r[self.scalar_rows][:,self.scalar_columns].tocsr()
        self.scalar_lookup={int(col):i for i,col in enumerate(self.scalar_columns)}
        self.by_label={label:i for i,label in enumerate(labels)}
        self.by_original_node={int(column[k]):offset+j for _,_,_,column,_,line_labels,offset in groups for j,label in enumerate(line_labels) if label[0]=='node' for k in [label[1]]}
        self.report=dict(original_mechanical_dofs=model.nd,reduced_mechanical_dofs=self.r.shape[1],
            retained_fraction=self.r.shape[1]/model.nd,projection_nnz=self.r.nnz,
            preprocessing_s=time.perf_counter()-tick,host_slabs=list(host_slabs),pzt_slabs=list(pzt_slabs),
            geometry_changed=False,quadrature_changed=False,electrical_dofs_reduced=False,approximation=self.r.shape[1]<model.nd)

    def homogeneous(self,parity='even'):
        fixed=self.model.boundary_indices(parity)[-1]
        drop=np.unique(self.r[fixed].indices);keep=np.setdiff1d(np.arange(self.r.shape[1]),drop)
        p=self.r[:,keep].tocsc()
        if p[fixed].nnz:raise ArithmeticError('Homogeneous subspace violates original constraints')
        return p,keep

    def projected_mass_inputs(self):
        """Re-express Axy tensor (Rz' Z Rz), retaining da2a85c mass inversion.

        Region grids below index generalized thickness coordinates, not new
        physical nodes. Their contact maps are inherited at retained planes.
        This adapter is only valid because restriction is uniform along each
        extrusion and all original material/interface endpoints remain nodal.
        """
        model=self.model;inputs=[];nnew=len(self.scalar_columns)
        for domain,op,mapping,density in (('host',model.host_tensor,model.hmap[:model.nh,:],model.host_material.density_kg_m3),
                                         ('pzt',model.body_tensor,model.t[:len(model.body.points_m),:],model.pzt_material.density_kg_m3)):
            regions=[];rr=[];cc=[];vv=[];count=0;composed_all=(mapping@self.r).tocsr()
            for region in op.regions:
                points=op.mesh.points_m;z=points[region.grid[0],2]
                rz,labels=line_restriction(z,self.specs[domain]);nx=region.nx;nz=len(labels)
                ends=[labels.index(('node',0)),labels.index(('node',len(z)-1))]
                order=[ends[0]]+[j for j in range(nz) if j not in ends]+[ends[1]]
                rz=rz[:,order];labels=[labels[j] for j in order]
                grid=np.arange(count,count+nx*nz).reshape(nx,nz)
                for x in range(nx):
                    xy=tuple(np.round(points[region.grid[x,0],:2],14))
                    for j,label in enumerate(labels):
                        row=grid[x,j]
                        if label[0]=='node':
                            physical=region.grid[x,label[1]];composed=composed_all[physical]
                            coo=composed.tocoo()
                            if any(int(c) not in self.scalar_lookup for c in coo.col):raise ArithmeticError('Scalar contact mixes Cartesian components')
                            rr.extend([row]*len(coo.data));cc.extend(self.scalar_lookup[int(c)] for c in coo.col);vv.extend(coo.data)
                        else:
                            key=(domain,0,xy,*label)
                            if key not in self.by_label:raise ValueError('A slab crosses a topology/interface transition')
                            rr.append(row);cc.append(self.scalar_lookup[self.by_label[key]]);vv.append(1.)
                regions.append(SimpleNamespace(grid=grid,nx=nx,planar=region.planar,line=(np.asarray(rz.T@region.line[0]@rz),)))
                count+=nx*nz
            abstract=SimpleNamespace(regions=regions,n=count)
            rmap=sparse.coo_matrix((vv,(rr,cc)),shape=(count,nnew)).tocsr()
            inputs.append((abstract,density,rmap))
        return inputs


def prescribed_profile(model,frequency,mode):
    """Exact original exterior nodal data, not projected into reduced basis."""
    edge,exterior,additional,fixed=model.boundary_indices('even')
    xyz=model.host.points_m[edge];p=research_lamb_profile(frequency,model.host.zknots[-1],mode,model.host_material)
    field=p.fields(xyz[:,2]-model.host.zknots[-1]/2)[0];phase=p.wavenumber_rad_m*xyz[:,0]
    field=field.copy();field[0]*=1j*np.sin(phase);field[2]*=np.cos(phase);field[1]=0.
    u=np.zeros(model.nd,complex);u[exterior]=(1e-9*field).ravel()
    return u


class RestrictedHarmonic:
    """Full coupled Galerkin solve with unchanged electrical fields/ports."""
    def __init__(self,model,subspace):
        tick=time.perf_counter();self.model=model;self.subspace=subspace
        self.p,self.keep=subspace.homogeneous();p=self.p
        self.k=(p.T@model.k@p).tocsc();self.m=(p.T@model.m@p).tocsc()
        self.bi=(p.T@model.bi).tocsc();self.g=np.asarray(p.T@model.g);self.nd=p.shape[1]
        median=float(np.median(self.k.diagonal()[self.k.diagonal()>0]))
        self.s=np.sqrt(median/model.cap);self.t=np.sqrt(median/np.median(model.di.diagonal()))
        self.report=dict(subspace.report,free_reduced_mechanical_dofs=self.nd,preprocessing_s=time.perf_counter()-tick,
            projected_k_nnz=self.k.nnz,projected_m_nnz=self.m.nnz,unchanged_electrical_inside_dofs=len(model.inside))

    def solve(self,frequency,modes=('S0','A0')):
        if frequency<=0:raise ValueError('Positive frequency required')
        m=self.model;w=2*np.pi*frequency;s,t=self.s,self.t;ni=len(m.inside)
        matrix=sparse.bmat([[self.k-w*w*self.m,sparse.csc_matrix(self.g[:,None]*s),self.bi*t],
            [sparse.csc_matrix(self.g[None,:]*s),sparse.csc_matrix([[-m.cap*s*s]]),sparse.csc_matrix((1,ni))],
            [self.bi.T*t,sparse.csc_matrix((ni,1)),-m.di*t*t]],format='csc')
        tick=time.perf_counter();factor=splu(matrix,permc_spec='MMD_AT_PLUS_A');factor_s=time.perf_counter()-tick
        rhs=[];lifts=[]
        for mode in modes:
            if mode not in ('S0','A0'):raise ValueError('Two reference Lamb profiles only')
            lift=prescribed_profile(m,frequency,mode);lifts.append(lift)
            rhs.append(np.r_[-self.p.T@((m.k-w*w*m.m)@lift),-s*(m.g@lift),-t*(m.bi.T@lift)])
        rhs=np.column_stack(rhs);tick=time.perf_counter();x=factor.solve(rhs.real)+1j*factor.solve(rhs.imag);solve_s=time.perf_counter()-tick
        residual=float(np.linalg.norm(matrix@x-rhs)/max(np.linalg.norm(rhs),1e-300))
        if not np.isfinite(residual) or residual>1e-9:raise ArithmeticError('Original algebraic residual criterion failed')
        results={}
        for j,mode in enumerate(modes):
            u=lifts[j]+self.p@x[:self.nd,j];v=x[self.nd,j]*s;eta=x[self.nd+1:,j]*t
            phi=m.psi.astype(complex)*v;phi[m.inside]+=eta
            results[mode]=dict(voltage_v=complex(v),mechanical_displacement_m=u,full_potential_v=phi,
                field_scope='Voltage-equivalent symmetry sector; complete local fields are not preserved' if self.subspace.report.get('complete_local_fields_preserved') is False else 'Reconstructed Galerkin fields; spatial approximation requires validation',
                projected_residual=residual,factorization_s=factor_s,rhs_solve_s=solve_s,
                factor_storage_estimate_bytes=int(factor.nnz*20+2*(len(matrix.indptr))*4))
        return results
