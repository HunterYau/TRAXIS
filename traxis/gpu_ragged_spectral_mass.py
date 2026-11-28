"""Separate exact mass inverse with useful RHS counts and shared XY factor.

Host/interface blocks use three columns. Identical extruded PZT XY factors
are stored once and receive all free-plane/Cartesian/body RHS. Original
consistent-mass condensation, interface maps and FP64 solves are unchanged.
"""
import numpy as np
from traxis.spectral_mass_research import CondensedMass
from traxis.gpu_local_aluminum_batched import combine_factors
from traxis.gpu_condensed_spectral_mass import KERNEL as PACK_KERNEL
from traxis.gpu_spectral_mass_remedies import KERNEL as WARP_KERNEL
from traxis.gpu_spectral_matrixfree import csr_arrays

KERNEL=r'''
extern "C" __global__ void xy_pack(const long long* ids,const double* x,double* rhs,int nxy,int nz,int batch){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nxy*nz){int i=t/(3*nz),c=t%3,z=(t/3)%nz;
 rhs[(batch*3*nz+3*z+c)*nxy+i]=x[ids[t]];}}
extern "C" __global__ void free_scatter_ragged(const int* ptr,const int* col,const double* w,const long long* ids,
 const double* zi,const double* k,const double* host,const double* xy,double* x,int nxy,int nz,int rows,int hs,int batch){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nxy*nz){int i=t/(3*nz),c=t%3,z=(t/3)%nz;double a=0.,h=0.;
 for(int j=0;j<nz;++j)a+=zi[z*nz+j]*xy[(batch*3*nz+3*j+c)*nxy+i];
 for(int j=ptr[i];j<ptr[i+1];++j)h+=w[j]*host[c*rows+hs+col[j]];x[ids[t]]=a-k[z]*h;}}
'''


class RaggedCondensedMass:
    def __init__(self,system,mesh,attachments):
        import cupy as cp
        from traxis.gpu_cached_lu import CachedLU
        from traxis.gpu_native_cusparse import NativeCachedLU,NativeLibrary
        if not attachments or len({id(a.data) for a in attachments})!=1:raise ValueError('Shared identical component data required; retain warp fallback for mixed PZTs')
        self.cp=cp;self.diagonal=system.stiffness.storage.diagonal
        self.boundaries=[];self.bodies=[];self.factors=[];factors=[];offset=0
        for block in mesh.mass_blocks:
            q=len(block.ids);ids=cp.asarray(np.column_stack([block.ids+c*mesh.n for c in range(3)]).ravel(),dtype=cp.int64)
            self.boundaries.append((ids,q,offset));factors.append(block.factor);offset+=q
        host=np.tile(mesh.diagonal,3);first=None;supports=[]
        for a in attachments:
            mass=CondensedMass(a,host);nxy,nz=mass.free.shape
            if first is None:first=mass;self.nxy=nxy;self.nz=nz
            elif mass.A.shape!=first.A.shape or (mass.A!=first.A).nnz or nz!=self.nz:
                raise ValueError('XY mass factors differ; no approximate sharing allowed')
            hs=offset;factors.append(mass.S_lu);offset+=mass.S.shape[0]
            self.bodies.append(dict(P=csr_arrays(mass.P),PT=csr_arrays(mass.P.T),nh=a.nh,hs=hs,
                host=cp.asarray(a.indices[a.positions[:a.nh]].ravel(),dtype=cp.int64),
                free=cp.asarray(a.indices[a.positions[a.nh+mass.free.ravel()]].ravel(),dtype=cp.int64),
                zi=cp.asarray(mass.Zinv,order='C'),k=cp.asarray(mass.k),weighted=cp.empty(3*nxy)))
            supports.append(a.indices)
        support=np.r_[*[np.concatenate([b.ids+c*mesh.n for c in range(3)]) for b in mesh.mass_blocks],*supports]
        if len(np.unique(support))!=len(support):raise ValueError('Overlapping mass supports')
        estimate=4*sum(f.L.data.nbytes+f.U.data.nbytes for f in [*factors,first.A_lu])+offset*3*8*8+self.nxy*self.nz*3*len(attachments)*8*8
        if estimate>.35*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Ragged exact factors exceed component GPU budget')
        try:
            lib=NativeLibrary();self.rows=offset
            self.host_factor=NativeCachedLU(CachedLU(combine_factors(factors),3),lib);self.factors.append(self.host_factor)
            self.xy_factor=NativeCachedLU(CachedLU(first.A_lu,3*self.nz*len(attachments)),lib);self.factors.append(self.xy_factor)
            modules=[cp.RawModule(code=code,options=('--std=c++11','--fmad=false')) for code in (PACK_KERNEL,WARP_KERNEL,KERNEL)]
            names=[['boundary_pack','boundary_scatter','divide_mass'],['free_weighted','host_pack_warp'],['xy_pack','free_scatter_ragged']]
            self.ops={name:module.get_function(name) for module,group in zip(modules,names) for name in group}
            self.report=dict(approximation=False,mass='unchanged full consistent mass',host_rhs_columns=3,
                xy_rhs_columns=3*self.nz*len(attachments),shared_xy_factor_count=1,
                original_duplicated_xy_factor_count=len(attachments),host_scalar_rows=self.rows,xy_scalar_rows=self.nxy,
                factor_bytes=sum(f.bytes() for f in self.factors),triangular_solves_per_action=4,
                qualification='Two sequential native solve groups; reduced padding and factor duplication, not an approximate inverse')
        except BaseException:
            self.close();raise
    def launch(self,name,n,args):self.ops[name](((n+255)//256,),(256,),args)
    def apply(self,x):
        if x.dtype!=np.dtype('float64') or not x.flags.c_contiguous or x.size!=self.diagonal.size:
            raise TypeError('Matching contiguous FP64 mass state required')
        rhs=self.host_factor.rhs;rows=np.int32(self.rows);nxy=np.int32(self.nxy);nz=np.int32(self.nz)
        for ids,q,offset in self.boundaries:
            self.launch('boundary_pack',3*q,(ids,x,rhs,np.int32(q),rows,np.int32(offset)))
        for batch,b in enumerate(self.bodies):
            nh=np.int32(b['nh'])
            self.launch('free_weighted',3*self.nxy,(b['free'],b['k'],x,b['weighted'],nxy,nz))
            self.ops['host_pack_warp'](((3*b['nh']+7)//8,),(256,),(*b['PT'],b['host'],b['weighted'],x,rhs,nh,rows,np.int32(b['hs'])))
            self.launch('xy_pack',3*self.nxy*self.nz,(b['free'],x,self.xy_factor.rhs,nxy,nz,np.int32(batch)))
        self.launch('divide_mass',len(x),(x,self.diagonal,np.int64(len(x))))
        host=self.host_factor.solve();xy=self.xy_factor.solve()
        for ids,q,offset in self.boundaries:
            self.launch('boundary_scatter',3*q,(ids,host,x,np.int32(q),rows,np.int32(offset)))
        for batch,b in enumerate(self.bodies):
            self.launch('boundary_scatter',3*b['nh'],(b['host'],host,x,np.int32(b['nh']),rows,np.int32(b['hs'])))
            self.launch('free_scatter_ragged',3*self.nxy*self.nz,(*b['P'],b['free'],b['zi'],b['k'],host,xy,x,nxy,nz,rows,np.int32(b['hs']),np.int32(batch)))
    def close(self):
        for f in getattr(self,'factors',[]):f.close()
