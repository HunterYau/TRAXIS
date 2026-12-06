"""Resource-budgeted exact Q2 extrusion assembly; prior bounded builders remain.

No full XY-by-Z discovery grid, quadratic coordinate searches, element-sized
3-D COO storage, or dense spatial inverse. Original quadrature/forms are reused.
"""
import time
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from .defect_extruded_optimization import (ExtrudedOperators,ExtrudedRegion,
    _line_forms,_planar_forms,sparse_bytes)


def planar_forms(xy,cells,quadrature,batch=256):
    result=[[sparse.csr_matrix((len(xy),len(xy))) for _ in range(3)] for _ in range(3)]
    for start in range(0,len(cells),batch):
        part=_planar_forms(xy,cells[start:start+batch],quadrature)
        for a in range(3):
            for b in range(a,3):result[a][b]+=part[a][b]
    for a in range(3):
        for b in range(a+1,3):result[b][a]=result[a][b].T.tocsr()
    return result


class ScalableExtrudedOperators(ExtrudedOperators):
    """Same Q2 geometry and forms; mesh size governed by an explicit budget."""
    def __init__(self,mesh,*,quadrature=6,host_budget_bytes=None,batch=256,planar_builder=None):
        import psutil
        tick=time.perf_counter();points=np.asarray(mesh.points_m);cells=np.asarray(mesh.hexahedra)
        if mesh.order!=2 or getattr(mesh,'geometry_order',2)!=2 or not 3<=quadrature<=12:
            raise ValueError('Exact Q2, Gauss-3..12 extrusions required')
        if points.dtype!=np.float64 or points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Finite FP64 points required')
        if cells.ndim!=2 or cells.shape[1]!=27 or cells.dtype.kind not in 'iu' or not len(cells) or cells.min()<0 or cells.max()>=len(points):raise ValueError('Valid Q2 connectivity required')
        available=psutil.virtual_memory().available
        budget=int(min(.65*available,host_budget_bytes if host_budget_bytes is not None else .65*available))
        # Assembly-only staging forecast. Actual LU fill is checked separately.
        forecast=int(3*len(points)*125*3*16*3+len(cells)*27*16+batch*81*6*24)
        if forecast>budget:raise MemoryError(f'Exact sparse assembly forecast {forecast} exceeds available budget {budget}')
        scale=float(np.ptp(points,axis=0).max())
        if scale<=0:raise ValueError('Nonzero geometry required')
        if hasattr(mesh,'geometry_elements'):
            for first in range(0,len(cells),batch):
                actual=np.asarray(mesh.geometry_points_m)[mesh.geometry_elements[first:first+batch]]
                if actual.shape!=points[cells[first:first+batch]].shape or np.max(abs(actual-points[cells[first:first+batch]]))>scale*2e-12:
                    raise ValueError('Field and geometry must use the same Q2 map')
        _,first,plane=np.unique(np.round(points[:,:2]/scale,12),axis=0,return_index=True,return_inverse=True)
        _,firstz,level=np.unique(np.round(points[:,2]/scale,12),return_index=True,return_inverse=True)
        xy=points[first,:2];z=points[firstz,2];nz=len(z)
        if np.max(abs(xy[plane]-points[:,:2]))>scale*2e-12 or np.max(abs(z[level]-points[:,2]))>scale*2e-12:raise ValueError('Ambiguous topology')
        keys=plane.astype(np.int64)*nz+level;ordering=np.argsort(keys);sortedkeys=keys[ordering]
        if np.any(np.diff(sortedkeys)==0):raise ValueError('Duplicate physical nodes')
        cube=cells.reshape(-1,9,3);pp=plane[cube];zz=level[cube]
        if not np.all(pp==pp[:,:,:1]) or not np.all(zz==zz[:,:1,:]):raise ValueError('Straight extrusion required')
        layers={}
        for ids,l in zip(pp[:,:,0],zz[:,0,:]):
            key=tuple(map(int,l))
            if not np.array_equal(l,np.arange(l[0],l[0]+3)):raise ValueError('Nonconforming Q2 thickness')
            layers.setdefault(key,[]).append(tuple(map(int,ids)))
        groups=[]
        for key,footprint in sorted(layers.items()):
            footprint=tuple(sorted(footprint))
            if len(set(footprint))!=len(footprint):raise ValueError('Overlapping duplicate elements')
            if groups and groups[-1][1][-1]==key[0] and groups[-1][0]==footprint:groups[-1][1].extend(key[1:])
            else:groups.append((footprint,list(key)))
        self.mesh=mesh;self.n=len(points);self.quadrature=quadrature;self.regions=[];cache={}
        for footprint,zids in groups:
            original=np.asarray(footprint);support=np.unique(original);lookup=np.full(len(xy),-1,int);lookup[support]=np.arange(len(support))
            query=support[:,None]*nz+np.asarray(zids)[None,:];where=np.searchsorted(sortedkeys,query)
            if np.any(where>=len(sortedkeys)) or np.any(sortedkeys[where]!=query):raise ValueError('Incomplete extrusion')
            grid=ordering[where]
            if footprint not in cache:cache[footprint]=(planar_builder or planar_forms)(xy[support],lookup[original],quadrature,batch)
            self.regions.append(ExtrudedRegion(grid,cache[footprint],_line_forms(z[zids],quadrature)))
        self.volume_m3=sum(float(r.planar[2][2].sum()*r.line[0].sum()) for r in self.regions)
        self.report=dict(regions=len(self.regions),nodes=self.n,elements=len(cells),quadrature=[quadrature]*3,
            precision='FP64',full_consistent_mass=True,preprocessing_s=time.perf_counter()-tick,
            tensor_factor_bytes=sum(sparse_bytes(p) for r in self.regions for row in r.planar for p in row)+sum(a.nbytes for r in self.regions for a in r.line),
            assembly_forecast_bytes=forecast,assembly_budget_bytes=budget,topology_workspace_bytes=keys.nbytes+ordering.nbytes+pp.nbytes+zz.nbytes,
            discovery='Sorted sparse (XY,Z) keys; no Cartesian-product topology allocation',planar_batch_elements=batch)


def restricted_leaf_mass(plate,columns):
    """Exact principal host/PZT consistent inverse, for whole vertical columns."""
    from .defect_extruded_optimization import ConsistentRegionMass
    from .defect_mass_leaf_research import LeafCondensedMass
    from .grouped_component_mass_research import group_leaf_inverses
    columns=np.asarray(columns,dtype=int);inverses=[];supports=[]
    for axis in range(3):
        selected=columns[plate.components[columns]==axis]
        if not len(selected):continue
        inputs=[(plate.host_tensor,plate.host_material.density_kg_m3,plate.hmap[axis*plate.host_tensor.n:(axis+1)*plate.host_tensor.n][:,selected])]
        nb=plate.body_tensor.n
        inputs.extend((plate.body_tensor,plate.pzt_material.density_kg_m3,t[axis*nb:(axis+1)*nb][:,selected]) for t in plate.maps)
        filtered=[]
        for op,rho,mapping in inputs:
            valid=np.asarray(abs(mapping).sum(axis=1)).ravel()>1e-14;regions=[]
            for region in op.regions:
                keep=valid[region.grid].all(axis=1)
                if np.any(valid[region.grid].any(axis=1)!=keep):raise ValueError('Coarse complement must contain whole vertical columns')
                if keep.any():regions.append(SimpleNamespace(grid=region.grid[keep],nx=int(keep.sum()),line=region.line,
                    planar=tuple(tuple(a[keep][:,keep] for a in row) for row in region.planar)))
            if regions:filtered.append((SimpleNamespace(n=op.n,regions=regions),rho,mapping))
        inverses.append(LeafCondensedMass(ConsistentRegionMass(filtered,len(selected))))
        supports.append(np.searchsorted(columns,selected))
    return group_leaf_inverses(inverses,supports,len(columns))
