import numpy as np, glob
from examples import dsm_plate_fast as pf
c=pf.case_inputs('S1'); D={}
for s in (2,0):
    L=glob.glob(f'outputs/dsm/plate_fast/direct_S1_{s}_*of*.npz')
    if len(L) in (3,6):
        a=np.zeros_like(c['b0'])
        for p in L: z=np.load(p); a[z['sel']]=z['a']
        D['direct, reference grid ends' if s else 'direct']=a
for f in ('var_S1_160_415','var_S1_160_415_0.001_1','var_S1_80_415_0.001_1'): D[f]=np.load(f'outputs/dsm/plate_fast/{f}.npz')['a']
def show(n,a,ref):
    cc=dict(c,ref=ref); v=pf.compare(cc,a,c['inp']['dt']); print(n,'worst',round(max(v.values()),5),'median',round(float(np.median(list(v.values()))),5),'at',max(v,key=v.get))
for n,a in D.items(): show(n+' v reference',a,c['ref'])
if 'direct' in D:
    for n,a in D.items(): show(n+' v direct',a,D['direct'])
