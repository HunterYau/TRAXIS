"""Exact node-centered derivative-jump factorization; reference retained."""
import numpy as np
from traxis.gpu_structured_elastic import NodeElasticity,KERNEL
from traxis.structured_elastic_research import StructuredElasticity


def source():
    first=KERNEL[:KERNEL.index('extern "C" __global__ void second')]
    first=first.replace('double lam,double mu){','double lam,double mu,const int* fp,const int* fc,const double* fv,double* jumps,int nfx,int nfy,int nfz){')
    first=first.replace('if(node>=total)return;','if(node<total){')
    end='div[node]=d;combo[node]=(lam+mu)*d-lam*r;\n}'
    jump=r'''
div[node]=d;combo[node]=(lam+mu)*d-lam*r;}
 long long n0=(long long)nfx*ny*nz,n1=(long long)nfy*nx*nz,n2=(long long)nfz*nx*ny;
 if(node<n0+n1+n2){int axis,face,row;long long base,stride;
  if(node<n0){axis=0;face=node/(ny*nz);base=node%(ny*nz);stride=(long long)ny*nz;row=face;}
  else if(node<n0+n1){long long r=node-n0;axis=1;face=r/(nx*nz);long long rest=r%(nx*nz);base=(rest/nz)*(long long)ny*nz+rest%nz;stride=nz;row=nfx+face;}
  else{long long r=node-n0-n1;axis=2;face=r/(nx*ny);base=(r%(nx*ny))*nz;stride=1;row=nfx+nfy+face;}
  double value=0.;for(int j=fp[row];j<fp[row+1];++j)value+=fv[j]*read_u(x,map,base+(long long)fc[j]*stride,axis,ns);
  jumps[node]=value;}
}
'''
    if end not in first:raise RuntimeError('Research kernel changed')
    first=first.replace(end,jump)
    second=r'''
extern "C" __global__ void jump_second(const double* x,const int* map,const double* div,const double* combo,const double* jumps,double* out,
 const int* dp,const int* dc,const double* dv,const int* lp,const int* lc,const double* lv,
 const int* pp,const int* pc,const double* pv,const double* boundary,const double* mass,
 int nx,int ny,int nz,long long ns,double lam,double mu,int nfx,int nfy){
 long long node=(long long)blockIdx.x*blockDim.x+threadIdx.x,total=(long long)nx*ny*nz;if(node>=total)return;
 int mapped=map[node];if(mapped<0)return;int pos[3]={(int)(node/(ny*nz)),(int)((node/nz)%ny),(int)(node%nz)};
 int bases[3]={0,nx,nx+ny};long long stride[3]={(long long)ny*nz,nz,1};
 long long jumpbase[3]={0,(long long)nfx*ny*nz,(long long)nfx*ny*nz+(long long)nfy*nx*nz};
 long long plane[3]={(long long)ny*nz,(long long)nx*nz,(long long)nx*ny};
 long long other[3]={(long long)pos[1]*nz+pos[2],(long long)pos[0]*nz+pos[2],(long long)pos[0]*ny+pos[1]};
 double weight=mass[pos[0]]*mass[nx+pos[1]]*mass[nx+ny+pos[2]];
 for(int c=0;c<3;++c){double value=0.;
  for(int a=0;a<3;++a){int row=bases[a]+pos[a];double s=0.;
   for(int j=lp[row];j<lp[row+1];++j)s+=lv[j]*read_u(x,map,node+((long long)lc[j]-pos[a])*stride[a],c,ns);value+=mu*s;}
  int row=bases[c]+pos[c];double e=0.,d=0.,dr=0.,du=0.,R=boundary[row];
  for(int j=pp[row];j<pp[row+1];++j)e+=pv[j]*jumps[jumpbase[c]+(long long)pc[j]*plane[c]+other[c]];
  for(int j=dp[row];j<dp[row+1];++j){long long neighbor=node+((long long)dc[j]-pos[c])*stride[c];
   d+=dv[j]*combo[neighbor];double rn=boundary[bases[c]+dc[j]];
   if(rn!=0.)dr+=dv[j]*rn*read_u(x,map,neighbor,c,ns);
   if(R!=0.)du+=dv[j]*read_u(x,map,neighbor,c,ns);}
  out[(long long)c*ns+mapped]+=weight*(value+(lam+mu)*e+mu*dr-mu*R*du-d+mu*R*div[node]);}
}
'''
    return first+second


class JumpElasticity(NodeElasticity):
    def __init__(self,layout,material,**kwargs):
        super().__init__(layout,material,**kwargs);cp=self.cp;cpu=StructuredElasticity(layout,material)
        for name in ('P','F'):
            matrices=[line[name] for line in cpu.lines];starts=np.r_[0,np.cumsum([m.nnz for m in matrices])]
            ptr=np.r_[*[m.indptr[:-1]+s for m,s in zip(matrices,starts)],starts[-1]]
            self.ops[name]=(cp.asarray(ptr,dtype=cp.int32),cp.asarray(np.concatenate([m.indices for m in matrices]),dtype=cp.int32),cp.asarray(np.concatenate([m.data for m in matrices])))
        self.faces=tuple(c-1 for c in layout.cells);nx,ny,nz=self.shape;fx,fy,fz=self.faces
        self.jump_count=fx*ny*nz+fy*nx*nz+fz*nx*ny;self.jumps=cp.empty(max(1,self.jump_count))
        self.jump_module=cp.RawModule(code=source(),options=('--std=c++11','--fmad=false'))
        self.first=self.jump_module.get_function('first');self.second=self.jump_module.get_function('jump_second')
        self.report=dict(self.report,method='exact rank-one interface derivative covariance',jump_scratch_bytes=self.jumps.nbytes,
            jump_relative_errors=[line['jump_relative_error'] for line in cpu.lines])
    def apply(self,x,out):
        if x.dtype!=np.dtype('float64') or out.dtype!=x.dtype or x.size!=3*self.ns or out.size!=x.size or not x.flags.c_contiguous or not out.flags.c_contiguous:
            raise ValueError('Matching contiguous FP64 buffers required')
        if max(x.data.ptr,out.data.ptr)<min(x.data.ptr+x.nbytes,out.data.ptr+out.nbytes):raise ValueError('Distinct input/output required')
        out.fill(0.);dims=tuple(np.int32(v) for v in self.shape);faces=tuple(np.int32(v) for v in self.faces)
        self.first(((max(self.n,self.jump_count)+127)//128,),(128,),(x,self.map,self.div,self.combo,*self.ops['D'],self.boundary,*dims,
            np.int64(self.ns),np.float64(self.lam),np.float64(self.mu),*self.ops['F'],self.jumps,*faces))
        self.second(((self.n+127)//128,),(128,),(x,self.map,self.div,self.combo,self.jumps,out,*self.ops['D'],*self.ops['L'],*self.ops['P'],
            self.boundary,self.mass,*dims,np.int64(self.ns),np.float64(self.lam),np.float64(self.mu),*faces[:2]))
