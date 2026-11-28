"""Exact structured GLL elasticity factorization; original operators retained.

Diagonal affine geometry and constant isotropic material only. Natural exterior
tractions and inter-element derivative-jump corrections are retained. This is
not the naive strong-form Navier stencil, which would change the discretization.
"""
import numpy as np
from scipy import sparse
from traxis.tensor_hex import line_rule


def line_operators(cells,length,order,lam,mu):
    if type(cells) is not int or not 1<=cells<=512 or not np.isfinite(length) or length<=0:
        raise ValueError('Bounded positive line required')
    _,w,d=line_rule(order)[:3];q=order+1;n=cells*order+1;h=length/cells
    mass=np.zeros(n);rr=[];cc=[];cross=[];stiff=[]
    c=d.T*w[None,:];s=d.T@(w[:,None]*d)*(2/h)
    for e in range(cells):
        ids=e*order+np.arange(q);mass[ids]+=h/2*w
        rr.extend(np.repeat(ids,q));cc.extend(np.tile(ids,q));cross.extend(c.ravel());stiff.extend(s.ravel())
    C=sparse.coo_matrix((cross,(rr,cc)),shape=(n,n)).tocsr();S=sparse.coo_matrix((stiff,(rr,cc)),shape=(n,n)).tocsr()
    boundary=np.zeros(n);boundary[0]=-1.;boundary[-1]=1.
    error=float(sparse.linalg.norm(C+C.T-sparse.diags(boundary))/max(sparse.linalg.norm(C),1e-300))
    if error>2e-12:raise ArithmeticError('GLL summation-by-parts identity failed')
    inv=sparse.diags(1/mass);D=inv@C;L=inv@S;R=sparse.diags(boundary/mass)
    E=(lam+mu)*(L+D@D)-lam*(D@R)-mu*(R@D)
    # Exact low-rank interface covariance of the element derivative traces.
    fr=[];fc=[];fv=[]
    for face in range(1,cells):
        for local in range(q):
            fr.extend([face-1,face-1]);fc.extend([(face-1)*order+local,face*order+local])
            fv.extend([2/h*d[-1,local],-2/h*d[0,local]])
    F=sparse.coo_matrix((fv,(fr,fc)),shape=(cells-1,n)).tocsr()
    P=(inv@F.T)*(h*w[0]/4)
    jump_error=float(sparse.linalg.norm(E-((lam+mu)*(P@F)+mu*(D@R-R@D)))/max(sparse.linalg.norm(E),1e-300))
    if jump_error>2e-11:raise ArithmeticError('Exact derivative-jump factorization failed')
    for A in (D,L,E):A.sum_duplicates();A.sort_indices();A.eliminate_zeros()
    return dict(D=D.tocsr(),L=L.tocsr(),E=E.tocsr(),F=F,P=P.tocsr(),mass=mass,boundary=boundary/mass,
        sbp_relative_error=error,jump_relative_error=jump_error)


class StructuredElasticity:
    def __init__(self,layout,material):
        J=layout.jacobian
        if not np.allclose(J,np.diag(np.diag(J)),rtol=0,atol=1e-14*np.max(abs(J))) or np.any(np.diag(J)<=0):
            raise ValueError('Positive aligned affine geometry required; use retained tensor operator otherwise')
        self.layout=layout;self.material=material;self.lam,self.mu=material.lame
        lengths=2*np.diag(J)*np.array(layout.cells)
        self.lines=[line_operators(c,L,layout.order,self.lam,self.mu) for c,L in zip(layout.cells,lengths)]
        self.shape=tuple(c*layout.order+1 for c in layout.cells);self.n=int(np.prod(self.shape))
        self._mass=None
    @property
    def mass(self):
        if self._mass is None:self._mass=self.lines[0]['mass'][:,None,None]*self.lines[1]['mass'][None,:,None]*self.lines[2]['mass'][None,None,:]
        return self._mass
    def axis(self,x,A,axis):
        y=np.moveaxis(x,axis,0);out=A@y.reshape(y.shape[0],-1)
        return np.moveaxis(out.reshape(y.shape),0,axis)
    def apply(self,x):
        x=np.asarray(x)
        if x.shape!=(3*self.n,) or x.dtype!=np.dtype('float64') or not np.isfinite(x).all():raise ValueError('Matching finite FP64 vector required')
        u=x.reshape(3,*self.shape);div=np.zeros(self.shape);rim=np.zeros_like(div)
        for a,line in enumerate(self.lines):
            div+=self.axis(u[a],line['D'],a)
            shape=[1,1,1];shape[a]=self.shape[a];rim+=line['boundary'].reshape(shape)*u[a]
        coupled=(self.lam+self.mu)*div-self.lam*rim;out=np.empty_like(u)
        for c,line in enumerate(self.lines):
            value=sum(self.mu*self.axis(u[c],other['L'],a) for a,other in enumerate(self.lines))
            shape=[1,1,1];shape[c]=self.shape[c]
            value+=self.axis(u[c],line['E'],c)-self.axis(coupled,line['D'],c)+self.mu*line['boundary'].reshape(shape)*div
            out[c]=self.mass*value
        return out.ravel()
