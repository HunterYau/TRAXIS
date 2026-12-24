# one class: asymptotic new / reference against direct quadrature of the same truncated run integrals (smooth taper at ends that are not order switches)
import numpy as np, sys, copy
from examples import dsm_holdout4_cmp as hc, dsm_plate_fast as pf
from traxis import dsm_pencil as pen, dsm_walls3 as dw3, dsm_walls_fast as wf
z=np.load(hc.COLS); q=500; f=float(z['f'][q]); pos=hc.POS['S1']; w,Nt=pf.mask(z['k'],.02,z['nT_S1']); Nt=Nt[q]; N=int(Nt.max()); S,_=hc.setup_f(f); k=S['k']; rb=copy.copy(S['rb']); rb.zones=[]
T=hc.table_full('S1')[q][:N+1]; b=(z['S1_S1'][q]*w[q][:,None,:])[None,:N+1]; tab=wf.build_edge_table(rb,k); wp=dw3.WallPaths3(pos,pos,.5,.5,2.2,N,split_switches=True,corner_parts=('ray',)); co=wf.Corners(pos,pos,.5,.5,2.2); cv=wf.Converting(co,.5,.5,[k],415e-6); Cn=cv.coarse(k,tab,Nt,Nt)
def sig(C,i,j):
    e=wf.to_exp(b[:,:,:,i],i,N)[:,N-Nt[i]:N+Nt[i]+1]; r=np.zeros((1,2*N+1),complex); r[:,N-Nt[j]:N+Nt[j]+1]=e@C.T; a=np.zeros((1,N+1,2,3),complex); a[...,j]=wf.from_exp(r,j,N); return np.einsum('nij,nfj->nfi',T,a[0]*w[q][:N+1,None,:])
for p,ty in ((6,'2220'),(22,'200220'),(20,'200220'),(4,'2220'),(15,'00200'),(16,'20020'),(9,'20000')):
    D,xw,yw,gap=co.paths[p]; i,j,n=int(ty[0]),int(ty[-1]),len(ty)-1; g=cv.ch.groups[n]; idx=np.flatnonzero((g['T'][:,0]==i)&(g['T'][:,-1]==j)); on=[r for r,zz in enumerate(idx) if g['path'][zz]==p and ''.join(map(str,g['T'][zz]))==ty]
    new=Cn[(i,j,n)][on].sum(0); gz=wf._sub(g,idx[on]); iv=wf.live_ends(gz,wf.intervals(gz,k)); ref=0; mu,nu=np.arange(-Nt[j],Nt[j]+1),np.arange(-Nt[i],Nt[i]+1)
    for ch in pen.chains(wp,xw,yw,k,rb,i,pen.grid(wp,xw,yw,k,nmin=5000)):
        t=''.join(map(str,ch['types'])); t=t if len(t)==n+1 else str(i)+t
        if t==ty: ref=ref+pen.pencil_exp_fast(ch,N,mu_max=Nt[j],nu_max=Nt[i])[0][N-Nt[j]:N+Nt[j]+1,N-Nt[i]:N+Nt[i]+1]
    ex=0
    for r in np.flatnonzero(iv['ok']):
        A,B=iv['a'][r],iv['b'][r]; M=60001; xg,wg=np.polynomial.legendre.leggauss(24); ed=np.linspace(A,B,2500); h=np.diff(ed)/2; x=(ed[:-1]+h)[:,None]+h[:,None]*xg; W=(h[:,None]*wg).ravel(); x=x.ravel(); gs=wf._rows(gz,np.array([r])); o=wf.walk(gs,k,x[None,:],1); am=np.array([wf.amplitude(gs,tab,[y[0][v:v+4000] for y in o['kts']],np.zeros(len(x[v:v+4000]),int)) for v in range(0,len(x),4000)],dtype=object); am=np.concatenate(list(am)).astype(complex)
        d=min(.03,.15*(B-A)); tp=np.ones(len(x)); s=lambda y: np.sin(np.pi/2*np.clip(y,0,1))**2
        if not iv['swa'][r]: tp*=s((x-A)/d)
        if not iv['swb'][r]: tp*=s((B-x)/d)
        al=np.arctan2(gs['sy'][0]*np.sin(x),gs['sx'][0]*np.cos(x)); be=np.arctan2(gs['fy'][0]*np.sin(o['b'][0]),gs['fx'][0]*np.cos(o['b'][0])); G=am*np.exp(1j*o['th'][0])*tp*W
        ex=ex+(np.exp(-1j*np.outer(mu,be))*G)@np.exp(1j*np.outer(nu,al)).T
    ex=ex*(((-1j)**mu)[:,None]*(1j**nu)[None,:]/np.pi); y=[np.linalg.norm(sig(c,i,j)) for c in (ex,ref,new)]; e=lambda c: np.linalg.norm(sig(c-ex,i,j)); print(p,ty,'size exact/ref/new %.3g %.3g %.3g'%tuple(y),'error ref %.3f new %.3f (of exact)'%(e(ref)/y[0],e(new)/y[0]),'live ends',int(iv['swa'].sum()+iv['swb'].sum()),flush=True)
