"""Tables (markdown) and graphs of the finished final test. morning.py RESULTS.json OUTDIR. Only reads finished results."""
import json,sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
R=json.load(open(sys.argv[1])); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True); A,B=R['test_plates'],R['unseen_sizes']
NONE,S,M,X='no extra difference','all small','all medium','all strong'; N={NONE:'none',S:'small',M:'medium',X:'strong'}
INK,SOFT='#191919','#666666'; ME='existing adaptive AI'
ST={ME:('#257de0','-','D','adaptive AI'),'old fixed list':('#b0489e',(0,(3,1.5)),'v','old fixed list'),'new fixed list':('#00b894',(0,(6,2)),'s','new fixed list'),'uncertainty rule':('#f47230',(0,(6,2,1,2)),'^','uncertainty rule'),'planned pattern':('#8a6d00',(0,(4,1,1,1,1,1)),'P','your pattern'),'random':('#666666',(0,(1,1.2)),'o','random')}
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8a8a','text.color':INK,'axes.labelcolor':INK,'xtick.color':SOFT,'ytick.color':SOFT})
T=[]; f=lambda v,d=1:'-' if v is None or v!=v else f'{v:.{d}f}'
def table(title,head,rows): T.append(f'\n**{title}**\n\n| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows))
def line(v): g=v['strict']; return [f(v.get('found')),f(v.get('false_per_100')),f(v.get('position'),2),f(v.get('width'),2),f(v.get('depth'),3),f(g['all plates']['all targets'])]
H=['found %','false per 100','position mm','width mm','depth mm','all strict targets %']
for name,q in ((f"{A['plates']} test plates",A),(f"{B['plates']} plates with unseen sizes",B)):
    table(f'{name}, reconstruction AI, random order',['differences','recordings',*H],[[N[c],n,*line(v)] for c in (NONE,S,M,X) for n,v in q['reconstruction'][c]['recordings']['all plates'].items()])
    table(f'{name}, small differences, more recordings',['recordings',*H],[[n,*line(v)] for n,v in sorted(q['all_recordings']['recordings']['all plates'].items(),key=lambda z:int(z[0]))])
    table(f'{name}, small and medium differences, one and two holes',['differences','plates','recordings',*H],[[N[c],k,n,*line(v)] for c in (S,M) for k in ('one hole','two holes') if k in q['reconstruction'][c]['recordings'] for n,v in q['reconstruction'][c]['recordings'][k].items() if n in ('35','70')])
    table(f'{name}, every hole size, small differences',['width x depth mm','holes x 2 scans','found % at 10','at 35','at 70','position mm at 35','at 70','width mm at 35','at 70','depth mm at 70'],[[s,v['35']['holes'],*(f(v[n]['found'],0) for n in ('10','35','70')),*(f(v[n]['position'],1) for n in ('35','70')),*(f(v[n]['width'],1) for n in ('35','70')),f(v['70']['depth'],2)] for s,v in q['reconstruction'][S]['hole_sizes'].items()])
    table(f'{name}, DAS without AI',['differences','recordings',*H],[[N[c],n,*line(v)] for c in (NONE,S,M,X) for n,v in q['das']['plates'][c]['all plates'].items()])
    for k,v in q['adaptive'].items():
        c,m=k.split(', senders '); a=v.get('adaptive_AI_against',{}); st=next(iter(v['strict_targets'].values()))
        def goal(x):
            b=v.get('benchmarks',{}).get('groups',{}).get('all plates',{}).get('methods',{}); z=b.get({ME:'adaptive AI','old fixed list':'fixed list','new fixed list':'second fixed list'}.get(x,x)); return (z['recordings_until_80_percent_reached_goal_1'],z['recordings_until_50_percent_reached_goal_2'],f(100*z['reached_after_30']['goal_1'],0),f(100*z['reached_after_30']['goal_2'],0)) if z else ('-',)*4
        last=max(next(iter(st.values())),key=int)
        table(f'{name}, choosing the recordings, {N[c]} differences, senders {m}',['method','average map score','adaptive AI is better by (95% interval)','goal 1: 80% after','goal 2: 50% after','goal 1 after 30 %','goal 2 after 30 %',f'strict after {last} %'],[[ST[x][3],f(s,3),'' if x==ME or x not in a or 'all plates' not in a[x] else '{difference:+.3f} ({low:+.3f} to {high:+.3f})'.format(**a[x]['all plates']),*goal(x),f(st[x][last]['all plates']['all targets'])] for x,s in sorted(v['average'].items(),key=lambda z:-z[1])])
        if 'benchmarks' in v: T.append(f"\nVerdict against the old fixed list: **{v['benchmarks'].get('verdict')}**"+(' (this is the main verdict)' if q is A and k=='all small, senders all' else ' (not the main verdict)'))
h=A['healthy']; table('Healthy scans: false holes per 100',['differences','scans','35 recordings','70 recordings'],[[N[c],v['scans'],f(v['35']),f(v['70'])] for c,v in h['false_per_100'].items()])
table('Healthy scans as planned before (50 scans): share with a false hole, %',['differences','case','recordings','AI'],[[N[c],r['case'],r['count'],f(100*r['share'])] for c,v in h['planned'].items() for r in v if r['case']=='real life']); table('Healthy scans, DAS: false holes per 100 (50 scans)',['differences','10','35','70'],[[N[c],*(f(v[n]) for n in ('10','35','70'))] for c,v in h['das_false_per_100'].items()])
table('10% rule: fewest recordings from which on the error is at most 10% above that with 280 (239 plates, small differences)',['error','enough','smallest at'],[[k,v,A['all_recordings']['smallest_at'][k]] for k,v in A['all_recordings']['enough'].items()])
(O/'tables.md').write_text('\n'.join(T).strip()+'\n')
def done(g,name): [g.savefig(O/f'{name}.{e}',dpi=160,facecolor='white',bbox_inches='tight') for e in ('png','pdf')]; plt.close(g)
def curves(q,name,title):                                             # 1. score against the number of recordings
    v=q['adaptive']['all small, senders all']; g,ax=plt.subplots(figsize=(9.5,5.8)); ends=[]
    for m in sorted(v['curves'],key=lambda m:-v['average'][m]):
        y=v['curves'][m]
        if y is None: continue
        c,s,k,l=ST[m]; x=np.arange(1,len(y)+1); ax.plot(x,y,color=c,ls=s,lw=2.4 if m!=ME else 3,marker=k,ms=7,mec='white',mew=1,markevery=[0,*range(4,len(y),5)],label=f"{l} ({v['average'][m]:.3f})",zorder=5 if m==ME else 3)
    ax.set(xlabel='number of recordings',ylabel='map score (1 = perfect)',ylim=(0,1)); ax.grid(axis='y',color='#e6e4de',lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False,loc='lower right',title='average over 1-30 recordings',alignment='left'); ax.set_title(title,loc='left',fontweight='bold',fontsize=14,pad=24); ax.text(0,1.02,f"{q['plates']} plates, small differences between tested and healthy plate, 5 random draws",transform=ax.transAxes,color=SOFT); done(g,name)
curves(A,'1_methods_239','Which method needs the fewest recordings?'); curves(B,'2_methods_unseen_sizes','The same on plates with unseen hole sizes')
g,ax=plt.subplots(2,3,figsize=(14,8)); ax=ax.ravel()                # 2. errors against the number of recordings
for i,(k,l) in enumerate((('found','holes found, %'),('false_per_100','false holes per 100 scans'),('strict','all strict targets met, %'),('position','position error, mm'),('width','width error, mm'),('depth','depth error, mm'))):
    get=lambda v:v['strict']['all plates']['all targets'] if k=='strict' else v.get(k)
    for q,c,s,l2 in ((A['all_recordings']['recordings']['all plates'],'#257de0','-','AI, 239 plates'),(B['all_recordings']['recordings']['all plates'],'#b0489e',(0,(4,2)),'AI, 39 unseen sizes'),(A['das']['plates'][S]['all plates'],'#666666',(0,(1,1.2)),'DAS without AI, 239 plates')):
        Z=sorted((int(n),get(v)) for n,v in q.items() if get(v) is not None and int(n)>=10); ax[i].plot([a for a,_ in Z],[b for _,b in Z],color=c,ls=s,marker='o',ms=6,mec='white',mew=1,lw=2.2,label=l2)
    ax[i].set_xscale('log'); ax[i].set_xticks([10,35,70,160,280],['10','35','70','160','280']); ax[i].minorticks_off(); ax[i].set_ylim(bottom=0); ax[i].set_title(l,loc='left',fontsize=13); ax[i].grid(axis='y',color='#e6e4de',lw=.8); ax[i].set_axisbelow(True)
[a.set_xlabel('number of recordings') for a in ax[3:]]; h_,l_=ax[0].get_legend_handles_labels(); g.legend(h_,l_,loc='upper left',ncol=3,frameon=False,bbox_to_anchor=(.05,.965)); g.suptitle('Final test: errors and number of recordings (small differences, random order)',x=.06,ha='left',fontweight='bold',fontsize=15,y=1.0); g.tight_layout(rect=(0,0,1,.93)); done(g,'3_errors')
E_=[(s,v,q is B) for q in (A,B) for s,v in q['reconstruction'][S]['hole_sizes'].items()]; E_.sort(key=lambda z:[float(x) for x in z[0].split(' x ')]); g,ax=plt.subplots(1,3,figsize=(14,.36*len(E_)+2),sharey=True); y=np.arange(len(E_))[::-1]          # 3. every hole size
for a,(k,l) in zip(ax,(('found','holes found, %'),('position','position error, mm'),('width','width error, mm'))):
    for n,c,o in (('35','#8fbcf0',.0),('70','#1b5fb0',.0)):
        for j,(s,v,u) in zip(y,E_):
            if v[n][k] is not None: a.plot(v[n][k],j,marker='D' if u else 'o',color=c,ms=9,mec='white',mew=1,ls='',zorder=3)
    a.set_title(l,loc='left',fontsize=13); a.grid(axis='x',color='#e6e4de',lw=.8); a.set_axisbelow(True); a.set_xlim(left=0); a.set_xlim(right=103 if k=='found' else None)
ax[0].set_yticks(y,[s.replace(' x ',' × ')+' mm'+(' (unseen)' if u else '') for s,_,u in E_]); D=[plt.Line2D([],[],marker='o',color=c,ls='',ms=9,label=f'{n} recordings') for n,c in (('35','#8fbcf0'),('70','#1b5fb0'))]+[plt.Line2D([],[],marker='D',color=SOFT,ls='',ms=8,label='size never seen in training')]; g.legend(handles=D,loc='upper left',ncol=3,frameon=False,bbox_to_anchor=(.05,.985)); g.suptitle('Every hole size (width × depth), small differences',x=.06,ha='left',fontweight='bold',fontsize=15,y=1.02); g.tight_layout(rect=(0,0,1,.95)); done(g,'4_hole_sizes')
if 'adaptive_AI_against' in A['adaptive']['all small, senders all']:      # 4. advantage with intervals
    g,ax=plt.subplots(figsize=(9.5,5)); ms=[m for m in ST if m!=ME]
    for q,c,o,l in ((A,'#257de0',.13,'239 plates'),(B,'#b0489e',-.13,'39 unseen sizes')):
        for j,m in enumerate(ms):
            d=q['adaptive']['all small, senders all'].get('adaptive_AI_against',{}).get(m,{}).get('all plates')
            if d: ax.plot([d['low'],d['high']],[-j+o]*2,color=c,lw=2.4); ax.plot(d['difference'],-j+o,'o',color=c,ms=9,mec='white',label=l if j==0 else None)
    ax.axvline(0,color=INK,lw=1.2); ax.set_yticks([-j for j in range(len(ms))],[ST[m][3] for m in ms]); ax.set_xlabel('adaptive AI minus method, average map score over 30 recordings (95% interval)'); ax.legend(frameon=False,loc='best'); ax.grid(axis='x',color='#e6e4de',lw=.8); ax.set_axisbelow(True); ax.set_title('How much better is the adaptive AI?',loc='left',fontweight='bold',fontsize=14); done(g,'5_advantage')
print('written',sorted(p.name for p in O.iterdir()))
