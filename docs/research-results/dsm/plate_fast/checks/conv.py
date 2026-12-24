import numpy as np, sys, time
src=open('outputs/logs/exact.py').read(); src=src[:src.index("for p,ty in")].replace("q=500",f"q={int(sys.argv[1])}"); exec(src)
nm=int(sys.argv[2]); tot=new=0; keys=set()
for (i,j,n),c in Cn.items():
    g=cv.ch.groups[n]; new=new+sig(c.sum(0),i,j)
    for zz in np.flatnonzero((g['T'][:,0]==i)&(g['T'][:,-1]==j)): keys.add((int(g['path'][zz]),''.join(map(str,g['T'][zz]))))
A={}
for p,(D,xw,yw,gap) in enumerate(co.paths):
    if D>2.2: continue
    for i in (0,2):
        for ch in pen.chains(wp,xw,yw,k,rb,i,pen.grid(wp,xw,yw,k,nmin=nm)):
            t=''.join(map(str,ch['types'])); t=t if len(t)==len(xw)+len(yw)+1 else str(i)+t
            if ch['conv'] and (p,t) in keys:
                j=ch['tj']; A[(i,j)]=A.get((i,j),0)+pen.pencil_exp_fast(ch,N,nbr=nm//2,mu_max=Nt[j],nu_max=Nt[i])[0][N-Nt[j]:N+Nt[j]+1,N-Nt[i]:N+Nt[i]+1]
tot=sum(sig(c,i,j) for (i,j),c in A.items()); np.savez(f'outputs/logs/conv_{q}_{nm}.npz',tot=tot,new=new); print(q,round(f/1e3,1),'grid',nm,'|new-ref|/|ref|',round(float(np.linalg.norm(new-tot)/np.linalg.norm(tot)),5),flush=True)
