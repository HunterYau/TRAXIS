"""Exact scalar-voltage symmetry restriction, not an approximate Fourier cut.

For a diagonally mirror-invariant centered coupon, the connected electrode
voltage is invariant under (x,y,ux,uy)->(y,x,uy,ux). The antisymmetric sector
is unobservable and decoupled. It may be omitted for THIS voltage observable,
not for complete local displacement/stress fields or asymmetric experiments.
Every eligible operator/constraint/port is checked before constructing R.
"""
import time
import numpy as np
from scipy import sparse


class DiagonalVoltageSubspace:
    def __init__(self,model,tolerance=1e-10):
        started=time.perf_counter();self.model=model
        domain=np.arange(model.nd)>=3*model.nh
        lookup={(int(d),int(c),*np.round(x,14)):i for i,(d,c,x) in enumerate(zip(domain,model.components,model.xyz))}
        perm=[]
        for d,c,xyz in zip(domain,model.components,model.xyz):
            other=(int(d),int((1,0,2)[c]),*np.round(xyz[[1,0,2]],14))
            if other not in lookup:raise ValueError('Mesh/DOF layout does not have exact diagonal reflection topology')
            perm.append(lookup[other])
        perm=np.asarray(perm)
        if not np.array_equal(perm[perm],np.arange(model.nd)):raise ArithmeticError('Reflection must be an involution')
        xyz=model.body.points_m[model.inside];electric_lookup={tuple(np.round(x,14)):j for j,x in enumerate(xyz)}
        try:ep=np.array([electric_lookup[tuple(np.round(x[[1,0,2]],14))] for x in xyz])
        except KeyError as exc:raise ValueError('Electric discretization is not reflection compatible') from exc
        def relative(a,b):return float(sparse.linalg.norm(a-b)/max(sparse.linalg.norm(b),1e-300))
        defects=dict(k=relative(model.k[perm][:,perm],model.k),mass=relative(model.m[perm][:,perm],model.m),
            piezoelectric=relative(model.bi[perm][:,ep],model.bi),dielectric=relative(model.di[ep][:,ep],model.di),
            observation=float(np.linalg.norm(model.g[perm]-model.g)/max(np.linalg.norm(model.g),1e-300)))
        fixed=model.boundary_indices()[-1]
        if not np.array_equal(np.sort(perm[fixed]),np.sort(fixed)) or max(defects.values())>tolerance:
            raise ValueError(f'Broken operator/boundary/voltage symmetry: {defects}')
        rows=[];cols=[];values=[];done=np.zeros(model.nd,bool);column=0
        for i,j in enumerate(perm):
            if done[i]:continue
            ids=[i] if i==j else [i,j];weight=1. if i==j else 1/np.sqrt(2.)
            rows.extend(ids);cols.extend([column]*len(ids));values.extend([weight]*len(ids));done[ids]=True;column+=1
        self.r=sparse.coo_matrix((values,(rows,cols)),shape=(model.nd,column)).tocsr()
        self.report=dict(original_mechanical_dofs=model.nd,reduced_mechanical_dofs=column,projection_nnz=self.r.nnz,
            approximation=False,preprocessing_s=time.perf_counter()-started,operator_symmetry_residuals=defects,
            observable='Connected electrode voltage and its intact-defect difference',
            complete_local_fields_preserved=False,eligibility='Centered diagonally symmetric component only')

    def homogeneous(self,parity='even'):
        if parity!='even':raise ValueError('Only the verified voltage-producing quarter sector is supported')
        fixed=self.model.boundary_indices()[-1];drop=np.unique(self.r[fixed].indices)
        keep=np.setdiff1d(np.arange(self.r.shape[1]),drop)
        return self.r[:,keep].tocsc(),keep
