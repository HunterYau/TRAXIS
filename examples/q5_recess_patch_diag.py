"""Step 1 follow-up diagnostics (arrival flips, causality/pre-recess leakage vs mesh, patch-vs-plain). python -m examples.q5_recess_patch_diag <out>"""
import warnings; warnings.filterwarnings('ignore')
import json, collections, numpy as np
from pathlib import Path
from scipy.signal import find_peaks
import examples.q5_recess_patch as Q
from traxis.mesh_pass_metrics import band_limit
import sys; out=Path(sys.argv[1] if len(sys.argv) > 1 else 'outputs/q5-recess'); d=json.load(open('docs/research-results/q5-recess-patch/results.json'))
pp=collections.defaultdict(lambda:[0,0])
for r in d['patch_vs_plain']:
    k=(r['incident'],r['channel']); pp[k][0]=max(pp[k][0],r['over_defect_signal_here']) if r['frequency_hz']>=100e3 else pp[k][0]; pp[k][1]=max(pp[k][1],r['over_ring_max_defect_signal']) if r['frequency_hz']>=100e3 else pp[k][1]
for k,v in pp.items(): print('PP 100-300k', k, 'max over defect here %.2e  over ring max %.2e'%tuple(v))
R={}
for name in ('Q5-2.5','Q5-2.0','Q4-2.0'):
    for pl in ('healthy','defect'):
        for m in ('S0','A0'): R[name,pl,m]=Q.load(out,f'{name}_{pl}_{m}')
rec,dt,lab=R['Q5-2.0','healthy','S0']; n=len(rec); t=np.arange(n)*dt; cL=Q.bulk_speeds()[0]
# mesh dependence of pre-bulk-P causality leakage at ring 180 / 90
for a in (180,90,0):
    xr=Q.C[0]+Q.RING_R*np.cos(np.radians(a)); tL=(xr-Q.XS)/cL
    for fc in (100e3,300e3):
        vals=[]
        for name in ('Q5-2.5','Q5-2.0','Q4-2.0'):
            h=R[name,'healthy','S0'][0]; ids=[lab.index(f'ring{a}-top'),lab.index(f'ring{a}-bot')]; Hb=Q.conv(h[:,:,ids].reshape(n,-1),dt,fc)
            vals.append(abs(Hb[t<tL]).max()/abs(Hb).max())
        print('CAUS before bulk-P, S0 inc, ring',a,int(fc/1e3),'kHz:', ['%.2e'%v for v in vals])
# pre-recess d-h before bulk-P bound and before t_first, per mesh
for x in (.065,.08):
    ids=[lab.index(f'pre{x*1e3:.0f}-top'),lab.index(f'pre{x*1e3:.0f}-bot')]
    for inc in ('S0','A0'):
        for fc in (100e3,300e3):
            tP=(Q.C[0]-Q.R-Q.XS)/cL+(Q.C[0]-Q.R-x)/cL; vals=[]
            for name in ('Q5-2.5','Q5-2.0','Q4-2.0'):
                D=(R[name,'defect',inc][0]-R[name,'healthy',inc][0])[:,:,ids].reshape(n,-1); H=R[name,'healthy',inc][0][:,:,ids].reshape(n,-1)
                Db=Q.conv(D,dt,fc); Hb=Q.conv(H,dt,fc); vals.append(abs(Db[t<tP]).max()/abs(Hb).max())
            print('PRE d-h before bulk-P', x, inc, int(fc/1e3), ['%.2e'%v for v in vals])
# arrival outliers: top envelope peaks
from scipy.signal import hilbert
def peaks(y,fc):
    e=np.abs(hilbert(band_limit(t,y,fc))); p,_=find_peaks(e); p=p[np.argsort(e[p])[::-1][:3]]; return [(round(t[i]*1e6,1), round(e[i]/e.max(),3)) for i in p]
for name_c,inc,fc,ch,a in (('Q5-2.5','S0',50e3,'SH0',135),('Q4-2.0','S0',250e3,'A0',120)):
    for name in (name_c,'Q5-2.0'):
        dd=Q.ring_channels(R[name,'defect',inc][0],lab)[a,ch]-Q.ring_channels(R[name,'healthy',inc][0],lab)[a,ch]
        print('ARR', name, inc, int(fc/1e3), ch, a, 'top peaks (us, rel):', peaks(Q.conv(dd,dt,fc),fc))
