"""Persistent FP64 ONE-STEP component benchmark adapter, not a simulation runner.

No production executor changes. Calls the existing physical full/local actions.
Bounded snapshots only; caller must not use this as a validated time scheduler.
"""
import numpy as np
from traxis.fourth_lts_research import me4_coefficients,cheb4_coefficients
from traxis.lts_configuration_research import recurrence_constants


class SnapshotSteps:
    def __init__(self,actions,fine,current,previous,H):
        import cupy as cp
        if current.dtype!=cp.float64 or current.size>150000:raise ValueError('Bounded FP64 component snapshots only')
        self.cp=cp;self.actions=actions;self.fine=cp.asarray(fine);self.u=current;self.old=previous;self.H=H
        self.r=cp.empty_like(current);self.base=cp.empty_like(current);self.proj=cp.empty_like(current)
        self.local=cp.empty_like(current);self.au=cp.empty_like(current);self.out=cp.empty_like(current)
        self.work=[cp.empty_like(current) for _ in range(3)]
        self.axpy=cp.ElementwiseKernel('float64 a,float64 b,float64 x,float64 y','float64 z','z=a*x+b*y;','research_axpy64')
        self.finish=cp.ElementwiseKernel('float64 u,float64 old,float64 r,float64 v,float64 h2,float64 h4','float64 z',
            'z=2*u-old+h2*r+h4*v;','research_finish64')
        self.cheb=cp.ElementwiseKernel('float64 v,float64 old,float64 r,float64 local,float64 beta,float64 scale','float64 z',
            'z=(1+beta)*v-beta*old+scale*(r-local);','research_cheb64')
        self.bytes=sum(a.nbytes for a in [self.fine,self.r,self.base,self.proj,self.local,self.au,self.out,*self.work])

    def local_into(self,x,out):
        self.cp.multiply(x,self.fine,out=self.proj);self.actions.local_into(self.proj,out)

    def me4(self,p):
        self.polynomial(me4_coefficients(p),(self.H/p)**2)

    def cheb4(self,stages,nu=.05):
        self.polynomial(cheb4_coefficients(stages,nu),self.H**2)

    def polynomial(self,coeff,scale):
        cp=self.cp;H=self.H;self.actions.full_into(self.u,self.au);cp.negative(self.au,out=self.r)
        self.actions.full_into(self.r,self.au);cp.negative(self.au,out=self.base)
        v=self.work[0];cp.multiply(self.base,coeff[-1],out=v)
        for c in coeff[-2::-1]:
            self.local_into(v,self.local);self.axpy(scale,c,self.local,self.base,v)
        self.finish(self.u,self.old,self.r,v,H*H,H**4,self.out)

    def lf2(self,p,nu=0.):
        cp=self.cp;H=self.H;self.actions.full_into(self.u,self.au);cp.negative(self.au,out=self.r)
        if p==1:
            self.work[0].fill(0.);self.finish(self.u,self.old,self.r,self.work[0],H*H,0.,self.out);return
        delta,omega,betas,halves=recurrence_constants(p,nu)
        older,v,newer=self.work;older.fill(0.);cp.multiply(self.r,H*H/(omega*delta),out=v)
        for j in range(1,p):
            self.local_into(v,self.local);self.cheb(v,older,self.r,self.local,betas[j-1],2*H*H/omega*halves[j-1],newer)
            older,v,newer=v,newer,older
        # r argument is ignored with zero h2; output has the same second-order recurrence.
        self.finish(self.u,self.old,self.r,v,0.,2.,self.out)
