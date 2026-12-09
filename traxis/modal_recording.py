"""Optional linear mechanical observations only; no physical update changes."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .defect_accuracy import tensor_basis
from .recess_hex import evaluate_geometry
from .defect_component_optimized import isotropic_tensor


def append_modal_observations(plate,base,metadata,settings):
    """Append genuine matched surfaces, actual thickness nodes and FEM stress.

    The existing top-surface/charge columns never move. New columns are appended,
    so sparse voltage readout still addresses exactly the original charge rows.
    Requested samples are explicitly mapped or rejected; no invented locations.
    """
    if not settings.get('enabled',False):return base,metadata
    h=plate.host_mesh;xyz=np.asarray(h.points_m);nh=len(xyz);top=float(xyz[:,2].max());bottom=float(xyz[:,2].min());tolerance=float(settings.get('maximum_xy_error_m',1e-5))
    if not 0<=tolerance<=.001:raise ValueError('Declare allowable nearest-column distance, at most 1 mm')
    low=np.flatnonzero(abs(xyz[:,2]-bottom)<1e-13);high=np.flatnonzero(abs(xyz[:,2]-top)<1e-13);tree=cKDTree(xyz[low,:2]);dist,match=tree.query(xyz[high,:2]);paired=high[dist<1e-12];lower=low[match[dist<1e-12]]
    if not len(paired) and settings.get('surface_xy_m'):raise ValueError('No matching physical top/bottom columns')
    rows=[];cols=[];data=[];descriptors=[];pair_records=[];through_records=[];stress_records=[];cache={};offset=base.shape[0]
    def nodal(node,component):
        key=('node',int(node),component)
        if key in cache:return cache[key]
        j=len(descriptors);rows.append(j);cols.append(int(node)+component*nh);data.append(1.)
        descriptors.append(dict(quantity='displacement',units='m',component=component,host_node_id=int(node),coordinate_m=xyz[node].tolist(),interpolation='Actual existing node'))
        cache[key]=offset+j;return offset+j
    for request in settings.get('surface_xy_m',[]):
        q=np.asarray(request,float)
        if q.shape!=(2,) or not np.isfinite(q).all():raise ValueError('Finite requested XY pair required')
        d,j=cKDTree(xyz[paired,:2]).query(q)
        if d>tolerance:raise ValueError(f'Matched surface request {q.tolist()} exceeds declared distance; no silent omission')
        upper,under=int(paired[j]),int(lower[j]);pair_records.append(dict(requested_xy_m=q.tolist(),actual_xy_m=xyz[upper,:2].tolist(),distance_m=float(d),
            top_columns=[nodal(upper,c) for c in range(3)],bottom_columns=[nodal(under,c) for c in range(3)],z_top_m=top,z_bottom_m=bottom,
            duplicate_pair_of=next((i for i,p in enumerate(pair_records) if p['actual_xy_m']==xyz[upper,:2].tolist()),None)))
    allxy,first,inverse=np.unique(np.round(xyz[:,:2],12),axis=0,return_index=True,return_inverse=True);column_tree=cKDTree(xyz[first,:2])
    for request in settings.get('through_xy_m',[]):
        q=np.asarray(request,float)
        if q.shape!=(2,) or not np.isfinite(q).all():raise ValueError('Finite requested thickness column required')
        d,j=column_tree.query(q)
        if d>tolerance:raise ValueError('Thickness request misses actual column; no silent omission')
        ids=np.flatnonzero(inverse==j);ids=ids[np.argsort(xyz[ids,2])]
        through_records.append(dict(requested_xy_m=q.tolist(),actual_xy_m=xyz[first[j],:2].tolist(),distance_m=float(d),
            actual_z_m=xyz[ids,2].tolist(),displacement_columns=[[nodal(int(i),c) for c in range(3)] for i in ids],
            warning='Only actual host nodes, including a recess floor if present; not assumed full-thickness samples'))
    samples=list(settings.get('stress_samples',[]));automatic_columns=[]
    if settings.get('through_stress',False):
        # Choose ONE actual planar cell stack per requested column, and record
        # collocated displacement/stress at Gauss points. No nodal-stress
        # averaging and no pretending these are at the original target XY.
        n=h.order+1;cube=h.element_nodes.reshape(-1,n,n,n);corner=cube[:,[0,0,-1,-1],[0,-1,0,-1],0];centers=xyz[corner,:2].mean(axis=1)
        unique,first,labels=np.unique(np.round(centers,12),axis=0,return_index=True,return_inverse=True);tree=cKDTree(centers[first]);g,w=np.polynomial.legendre.leggauss(h.order+2)
        for record in through_records:
            d,j=tree.query(record['actual_xy_m'])
            if d>float(settings.get('stress_column_maximum_xy_error_m',.003)):raise ValueError('No permitted actual stress column near through-thickness request')
            elements=np.flatnonzero(labels==j);automatic_columns.append(dict(requested_xy_m=record['requested_xy_m'],actual_center_xy_m=centers[first[j]].tolist(),distance_m=float(d),elements=elements.tolist(),gauss_points_per_element=h.order+2))
            for e in elements:
                for z,weight in zip(g,w):samples.append(dict(element=int(e),reference=[0.,0.,float(z)],line_quadrature_weight_reference=float(weight)))
    C=isotropic_tensor(plate.host_material)
    for sample in samples:
        e=int(sample['element']);q=np.asarray(sample.get('reference',[0.,0.,0.]),float)
        if e<0 or e>=len(h.element_nodes) or q.shape!=(3,) or not np.isfinite(q).all() or np.max(abs(q))>1:raise ValueError('Valid actual element/reference point required')
        point,J=evaluate_geometry(h,e,q[None]);N,dN=tensor_basis(h.order,q[None]);gradient=np.linalg.inv(J[0]).T@dN[0];nl=len(h.element_nodes[e]);B=np.zeros((6,3*nl))
        for c in range(3):B[c,c*nl:(c+1)*nl]=gradient[c]
        for v,(i,j) in enumerate(((1,2),(0,2),(0,1)),3):B[v,i*nl:(i+1)*nl]=gradient[j];B[v,j*nl:(j+1)*nl]=gradient[i]
        ids=np.concatenate([h.element_nodes[e]+c*nh for c in range(3)]);numbers=[];displacement_columns=[]
        if sample.get('record_displacement',True):
            for component in range(3):
                key=('point',e,tuple(q),component)
                if key not in cache:
                    index=len(descriptors);keep=np.flatnonzero(abs(N[0])>1e-15);rows.extend([index]*len(keep));cols.extend(h.element_nodes[e][keep]+component*nh);data.extend(N[0,keep]);cache[key]=offset+index
                    descriptors.append(dict(quantity='displacement',units='m',component=component,coordinate_m=point[0].tolist(),element=e,reference=q.tolist(),interpolation='Actual FEM shape-function evaluation, collocated with recorded stress'))
                displacement_columns.append(cache[key])
        for component,row in enumerate(C@B):
            key=('stress',e,tuple(q),component)
            if key not in cache:
                index=len(descriptors);keep=np.flatnonzero(row);rows.extend([index]*len(keep));cols.extend(ids[keep]);data.extend(row[keep]);cache[key]=offset+index
                descriptors.append(dict(quantity='stress',units='Pa',component=component,voigt=['xx','yy','zz','yz','xz','xy'][component],coordinate_m=point[0].tolist(),element=e,reference=q.tolist(),
                    definition='C times engineering strain from actual FEM shape derivatives; host aluminum only'))
            numbers.append(cache[key])
        stress_records.append(dict(element=e,reference=q.tolist(),coordinate_m=point[0].tolist(),columns=numbers,displacement_columns=displacement_columns,
            through_line_quadrature_weight_m=None if 'line_quadrature_weight_reference' not in sample else float(sample['line_quadrature_weight_reference']*np.linalg.norm(J[0,:,2]))))
    if len(descriptors)>int(settings.get('maximum_extra_columns',2048)):raise MemoryError('Requested optional scientific recording exceeds explicit column budget')
    selector=sparse.coo_matrix((data,(rows,cols)),shape=(len(descriptors),3*nh)).tocsr();extra=selector@plate.hmap;R=sparse.vstack([base,extra],format='csr')
    meta=dict(metadata);meta['units']=list(meta['units'])+[d['units'] for d in descriptors];meta['modal_histories']=dict(enabled=True,additional_column_range=[offset,R.shape[0]],descriptors=descriptors,
        matched_surfaces=pair_records,through_thickness=through_records,stress_samples=stress_records,automatic_stress_columns=automatic_columns,spatial_interpolation='Actual nodal columns; collocated FEM displacement/stress evaluations and actual coordinates are explicitly recorded',
        symmetry_warning='Parity of matched actual fields is available; loaded/defective regions need not be pure free-plate S0/A0 eigenmodes',
        added_bytes_per_time_sample=8*len(descriptors),extra_observer_nonzeros=extra.nnz,requests_are_not_silently_dropped=True)
    return R,meta
