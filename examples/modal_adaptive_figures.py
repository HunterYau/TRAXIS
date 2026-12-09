"""Scientific figures for the adaptive S0/A0 analysis (reads saved products only).

Palette: reference categorical slots in fixed order (blue, orange, aqua);
identity is always doubled by marker/line style. Diverging maps use two hues
around a neutral gray midpoint. Every plotted value is an archived simulation
measurement or an explicitly labelled synthetic benchmark.
"""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from traxis.modal_adaptive import analytic_envelope
from traxis.dispersion import wavenumber_rad_m

BLUE,ORANGE,AQUA,GRAY,INK,INK2='#257de0','#f47230','#00b894','#9a9a9a','#191919','#666666'
MODE={'S0':BLUE,'A0':ORANGE};MESH={'fine':dict(marker='o',ls='-',fill=True),'coarse':dict(marker='s',ls='--',fill=False)}
DIVERGE=LinearSegmentedColormap.from_list('bgo',['#1757ac','#f2f2f2','#b84a12'])
plt.rcParams.update({'font.size':8.5,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'lines.linewidth':1.6,'savefig.dpi':170})
PRIMARY={'upstream':'source-defect','downstream':'defect-receiver'}


def product(out,mesh,fc,region,model=None,n=None,window='independent',band=(.6,1.4)):
    model=model or PRIMARY[region];return np.load(Path(out)/'products'/f'{mesh}-{fc}-{region}-{model}-n{n}-{window}-{band[0]}-{band[1]}.npz')


def save(fig,out,name):
    for ext in ('png','svg'):fig.savefig(Path(out)/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)


def arrivals_of(R):return {(a['mesh'],a['frequency_hz'],a['region'],a['mode']):a for a in R['arrivals'] if 'mesh' in a}


def fig_spacetime(R,src,out,fc=200000,mesh='fine'):
    A=arrivals_of(R);margins={(m['fc'],m['region']):m['multiple'] for m in R['margins']}
    fig,axes=plt.subplots(3,2,figsize=(9.2,7.6),constrained_layout=True)
    for col,region in enumerate(('upstream','downstream')):
        P=product(src,mesh,fc,region,n=margins[fc,region]);t=P['t']*1e6;x=P['x']*1e3;cache=np.load(Path(src)/'cache'/f'{mesh}-{fc}.npz');keep=np.isin(np.round(cache['x'],12),np.round(P['x'],12))
        raw=cache['u'][:,keep,2];panels=[('Recorded $u_z$ (all waves)',raw),('Separated S0 ($u_x$, point-retaining)',P['S0_points']),('Separated A0 ($u_z$, point-retaining)',P['A0_points'])]
        end=A[mesh,fc,region,'S0']['window_end_s'] or A[mesh,fc,region,'A0']['window_end_s'];tmax=min(end*1e6+5,t[-1])
        for row,(title,data) in enumerate(panels):
            ax=axes[row,col];sel=t<=tmax;v=np.percentile(abs(data[sel]),99.5) or 1
            ax.pcolormesh(t[sel],x,data[sel].T*1e9,cmap=DIVERGE,vmin=-v*1e9,vmax=v*1e9,shading='nearest',rasterized=True)  # actual nonuniform coordinates, no regridding
            ax.axvline(end*1e6,color=INK2,lw=.8,ls=':');ax.set_title(f'{region}: {title}',fontsize=8.5,loc='left',color=INK);ax.grid(False)
            for mode,c in MODE.items():
                a=A[mesh,fc,region,mode]
                if a['arrival_s'] is not None and (row==0 or (row==1 and mode=='S0') or (row==2 and mode=='A0')):
                    ax.plot(a['arrival_s']*1e6,(.20 if region=='upstream' else .30)*1e3,marker='o',ms=8,mfc=c,mec='white',mew=1.5,ls='none',label=f'{mode} arrival at reference ({a["reliability"]})')
            if row==2:ax.set_xlabel('time from drive start [µs]')
            if col==0:ax.set_ylabel('x along y = 250 mm [mm]')
            ax.set_ylim(x[0],x[-1])
            if row==0:ax.legend(loc='lower right',fontsize=7,framealpha=.85,frameon=True)
    fig.suptitle(f'{mesh} mesh, {fc//1000} kHz: mode separation on the actual nonuniform line (dotted: analysis-window end)',x=.01,ha='left',fontsize=9.5,color=INK)
    save(fig,out,f'separation-spacetime-{mesh}-{fc//1000}khz')


def fig_dispersion(R,src,out):
    margins={(m['fc'],m['region']):m['multiple'] for m in R['margins']};fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    for ax,mode in zip(axes,('S0','A0')):
        for mesh,st in MESH.items():
            for region,face in (('upstream',True),('downstream',False)):
                F=[];D=[]
                for fc in sorted({m['fc'] for m in R['margins']}):
                    try:P=product(src,mesh,fc,region,n=margins[fc,region])
                    except FileNotFoundError:continue
                    f=P['frequency_hz'];k=P[f'{mode}_k'];ok=P[f'{mode}_valid']&np.isfinite(k)&(f<4.8e5)
                    for ff,kk in zip(f[ok],k[ok]):F.append(ff/1e3);D.append(100*(kk/wavenumber_rad_m(ff,.003175,mode)-1))
                c=BLUE if mesh=='fine' else ORANGE
                ax.plot(F,D,ls='none',marker=st['marker'],ms=3.2,mfc=c if face else 'none',mec=c,mew=.8,label=f'{mesh}, {region}')
        ax.axhline(0,color=GRAY,lw=1,ls='--');ax.set_title(f'{mode}: measured numerical branch vs analytical (dashed = 0)',loc='left',fontsize=9)
        ax.set_xlabel('frequency [kHz]');ax.set_ylabel('(k_numerical / k_analytical − 1) [%]')
    axes[0].legend(fontsize=7,ncol=2)
    fig.suptitle('Qualified bins only; k was a free unknown (analytical k never enters fit, bounds or starts)',x=.01,ha='left',fontsize=8.5,color=INK2)
    save(fig,out,'numerical-dispersion')


def fig_arrivals(R,out):
    A=arrivals_of(R);fs=sorted({a[1] for a in A});fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    style={'qualified':dict(fill=True),'conditional':dict(fill=True,alpha=.45),'tentative':dict(fill=False)}
    for ax,region in zip(axes[:2],('upstream','downstream')):
        for mode,c in MODE.items():
            for mesh,st in MESH.items():
                off=-3 if mesh=='coarse' else 3
                for fc in fs:
                    a=A.get((mesh,fc,region,mode))
                    if not a or a['arrival_s'] is None:
                        ax.plot(fc/1e3+off,np.nan);continue
                    s=style[a['reliability']];ax.errorbar(fc/1e3+off,a['arrival_s']*1e6,yerr=a['uncertainty_halfwidth_s']*1e6,color=c,ls='none',marker=st['marker'],ms=6,mfc=c if s['fill'] else 'white',mec=c,alpha=s.get('alpha',1),capsize=2)
        ax.set_title(f'{region} mechanical arrival at x = {200 if region=="upstream" else 300} mm',loc='left',fontsize=9);ax.set_xlabel('carrier [kHz]');ax.set_ylabel('band-limited envelope peak [µs]')
    for v in R['voltage']:
        for mode,c in MODE.items():
            q=v['first_mode_timed'][mode]
            if q:axes[2].plot(v['frequency_hz']/1e3+(-3 if v['mesh']=='coarse' else 3),q['time_s']*1e6,marker=MESH[v['mesh']]['marker'],ms=6,color=c,ls='none')
    axes[2].set_title('receiver voltage packets timed to S0/A0 (x = 350 mm)',loc='left',fontsize=9);axes[2].set_xlabel('carrier [kHz]');axes[2].set_ylabel('voltage envelope peak [µs]')
    from matplotlib.lines import Line2D
    h=[Line2D([],[],color=BLUE,marker='o',ls='none',label='S0'),Line2D([],[],color=ORANGE,marker='o',ls='none',label='A0'),Line2D([],[],color=INK2,marker='o',ls='none',label='fine mesh (circle)'),Line2D([],[],color=INK2,marker='s',ls='none',label='coarse mesh (square)'),
       Line2D([],[],color=INK2,marker='o',ls='none',label='qualified = solid'),Line2D([],[],color=INK2,marker='o',alpha=.45,ls='none',label='conditional = faded'),Line2D([],[],color=INK2,marker='o',mfc='white',ls='none',label='tentative = hollow')]
    axes[0].legend(handles=h,fontsize=7);fig.suptitle('Error bars: half-width = max(ground-truth-calibrated floor, window/band/margin/model sensitivities); held-out coverage 94%, not a guaranteed CI. Unresolved cases are omitted, not forced.',x=.01,ha='left',fontsize=8.5,color=INK2)
    save(fig,out,'arrivals-summary')


def fig_margins(R,out):
    fs=sorted({m['fc'] for m in R['margins']});fig,axes=plt.subplots(2,2,figsize=(10,6),constrained_layout=True,sharex=True)
    tasks=[a for a in R.get('margin_sweep',[]) if a.get('status')=='complete']
    cmap=plt.get_cmap('Blues')
    for col,region in enumerate(('upstream','downstream')):
        for i,fc in enumerate(fs):
            c=cmap(.35+.65*i/max(len(fs)-1,1))
            for mesh,st in MESH.items():
                rows=sorted([q for q in tasks if q['fc']==fc and q['region']==region and q['mesh']==mesh],key=lambda q:q['margin_n'])
                if not rows:continue
                n=[q['margin_n'] for q in rows];axes[0,col].plot(n,[q['median_residual'] for q in rows],color=c,ls=st['ls'],marker=st['marker'],mfc=c if st['fill'] else 'white',ms=4,label=f'{fc//1000} kHz' if mesh=='fine' else None)
                base=next((q['modes']['A0']['E1_envelope_peak_s'] for q in rows if q['margin_n']==next(m['multiple'] for m in R['margins'] if m['fc']==fc and m['region']==region)),None)
                if base is not None:
                    axes[1,col].plot(n,[None if q['modes']['A0']['E1_envelope_peak_s'] is None else (q['modes']['A0']['E1_envelope_peak_s']-base)*fc for q in rows],color=c,ls=st['ls'],marker=st['marker'],mfc=c if st['fill'] else 'white',ms=4)
        axes[0,col].set_title(f'{region}: median fit residual vs near-field margin',loc='left',fontsize=9);axes[1,col].set_title(f'{region}: A0 arrival shift vs selected margin [carrier periods]',loc='left',fontsize=9)
        axes[1,col].set_xlabel('margin from scatterer edge [multiples of slowest evanescent decay length L]');axes[1,col].axhspan(-.05,.05,color='#eeeeee',zorder=0)
    axes[0,0].legend(fontsize=7,ncol=2);axes[0,0].set_ylabel('relative residual');axes[1,0].set_ylabel('Δt × fc')
    fig.suptitle('Solid = fine, dashed/hollow = coarse. Gray band: ±0.05 period plateau tolerance.',x=.01,ha='left',fontsize=8.5,color=INK2)
    save(fig,out,'nearfield-margin-sensitivity')


def fig_windows(R,src,out):
    fs=sorted({m['fc'] for m in R['margins']});W={(w['mesh'],w['fc'],w['region']):w for w in R['windows']}
    fig,axes=plt.subplots(2,len(fs),figsize=(2.3*len(fs),4.6),constrained_layout=True,sharey=True)
    for row,region in enumerate(('upstream','downstream')):
        for col,fc in enumerate(fs):
            ax=axes[row,col];E=np.load(Path(src)/'products'/f'energy-{fc}-{region}.npz');t=E['t']*1e6
            for mesh,st in MESH.items():
                c=BLUE if mesh=='fine' else ORANGE;ax.semilogy(t,np.maximum(E[mesh],1e-7),color=c,ls=st['ls'],lw=1.1,label=mesh)
                e=W[mesh,fc,region]['independent']['end_s']
                if e:ax.axvline(e*1e6,color=c,lw=.9,ls=st['ls'])
            e=W['fine',fc,region]['common']['end_s']
            if e:ax.axvline(e*1e6,color=INK,lw=1.4,ls=':')
            ax.set_ylim(1e-6,1.5);ax.set_xlim(0,250);ax.set_title(f'{region} {fc//1000} kHz',fontsize=8,loc='left')
            if row==1:ax.set_xlabel('time [µs]')
    axes[0,0].set_ylabel('aperture energy (normalized)');axes[1,0].set_ylabel('aperture energy (normalized)');axes[0,0].legend(fontsize=7)
    fig.suptitle('Window ends: colored = independent per mesh, black dotted = common (both meshes quiet). Chosen from data, no analytical arrival.',x=.01,ha='left',fontsize=8.5,color=INK2)
    save(fig,out,'analysis-windows')


def fig_models(R,out):
    fig,ax=plt.subplots(figsize=(6.4,4.2),constrained_layout=True);marks={'plane':'x','source-receiver':'^','mixed':'D','source-planeback':'v'}
    for a in R['arrivals']:
        if 'mesh' not in a or a['region']!='downstream' or a['mode']!='S0':continue
        for model,v in a['model_comparison'].items():
            if v['mac'] is not None and v['median_residual'] is not None:ax.plot(v['median_residual'],v['mac'],marker=marks.get(model,'o'),color=ORANGE,ls='none',ms=6,mfc='white' if model!='plane' else ORANGE)
        if a['median_polarization_mac'] is not None:ax.plot(a['median_residual'],a['median_polarization_mac'],marker='o',color=BLUE,ls='none',ms=6)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([],[],color=BLUE,marker='o',ls='none',label='primary: defect → receiver cylindrical')]+[Line2D([],[],color=ORANGE,marker=m,mfc='white',ls='none',label=k) for k,m in marks.items() if k!='source-planeback'],fontsize=7,loc='lower left')
    ax.axhline(.9,color=GRAY,ls='--',lw=1);ax.set_xlabel('median relative residual (lower = better fit)');ax.set_ylabel('median S0 polarization MAC (identification)')
    ax.set_title('Downstream S0: a lower residual is only accepted when identification holds',loc='left',fontsize=9)
    save(fig,out,'spreading-model-identification')


def fig_voltage(R,run,out,mesh='fine'):
    fs=sorted({v['frequency_hz'] for v in R['voltage']});fig,axes=plt.subplots(len(fs),1,figsize=(9,1.45*len(fs)+.6),constrained_layout=True,sharex=True)
    for ax,fc in zip(axes,fs):
        v=next(q for q in R['voltage'] if q['frequency_hz']==fc and q['mesh']==mesh)
        with np.load(Path(run)/'runs'/mesh/f'{fc//1000}khz/waveforms.npz',allow_pickle=False) as z:t=z['time_s']*1e6;y=z['voltage_v'][:,1]
        e=analytic_envelope(y);ax.plot(t,y/e.max(),color='#c9c9c9',lw=.6);ax.plot(t,e/e.max(),color=INK,lw=1.1)
        for p in v['packets']:
            c=MODE.get(p['mode'],GRAY);ax.plot(p['time_s']*1e6,p['relative_amplitude'],marker='o' if p['status']=='mode_timed' else 'x',color=c,ms=6,ls='none')
            if p['status']=='mode_timed':ax.annotate(p['mode'],(p['time_s']*1e6,p['relative_amplitude']),xytext=(3,3),textcoords='offset points',fontsize=7,color=INK)
        for p in v['packets']:
            for cnd in p['candidates']:ax.axvline(cnd['predicted_s']*1e6,color=MODE['S0' if cnd['label'].rstrip().split(' ')[0].endswith('S0') or cnd['label'].split('->')[-1].startswith('S0') else 'A0'],lw=.6,alpha=.5)
        ax.set_title(f'{fc//1000} kHz',fontsize=8,loc='left');ax.set_xlim(0,250);ax.set_ylim(-1.05,1.15)
    axes[-1].set_xlabel('time [µs]');fig.suptitle(f'{mesh} receiver voltage (gray), envelope (black); dots = packets uniquely timed to mechanical S0/A0, x = not attributable; thin lines = predictions',x=.01,ha='left',fontsize=8.5,color=INK2)
    save(fig,out,f'voltage-attribution-{mesh}')


def fig_benchmark(B,out):
    cases=[c for c in B['cases'] if 'modes' in c];fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    for ax,key,title in ((axes[0],'separation_only_error_s','E1 separation-only error (vs identically band-limited truth)'),(axes[1],'errors_s','Estimator total error vs unbanded direct truth')):
        if key=='separation_only_error_s':
            for mode,c in MODE.items():
                v=[x['modes'][mode][key]*1e9 for x in cases if x['modes'][mode]['identified'] and x['modes'][mode][key] is not None and x['scenario']!='converted_S0_to_A0']
                ax.hist(v,bins=40,color=c,alpha=.7,label=f'{mode} (n={len(v)})')
            ax.set_xlabel('error [ns]')
        else:
            names=['E1_envelope_peak_s','E2_group_delay_peak_s','E3_track_s','E4_point_peak_s'];data=[]
            for nm in names:data.append([abs(x['modes'][m]['errors_s'][nm])*x['frequency_hz'] for x in cases for m in ('S0','A0') if x['modes'][m]['identified'] and x['modes'][m]['errors_s'][nm] is not None])
            ax.boxplot(data,showfliers=False);ax.set_xticks([1,2,3,4],['E1 envelope','E2 group delay','E3 track','E4 point']);ax.set_yscale('log');ax.set_ylabel('|error| × fc [carrier periods]')
        ax.set_title(title,loc='left',fontsize=9)
    axes[0].legend(fontsize=7);fig.suptitle('Synthetic ground truth (labelled simulated): archived drive bursts, non-analytical k, spreading, reflections, noise, conversion',x=.01,ha='left',fontsize=8.5,color=INK2)
    save(fig,out,'benchmark-timing')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--benchmark',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);R=json.loads((a.analysis/'results.json').read_bytes());R['margin_sweep']=json.loads((a.analysis/'state.json').read_bytes())['A']
    fig_windows(R,a.analysis,a.output);fig_margins(R,a.output);fig_dispersion(R,a.analysis,a.output);fig_models(R,a.output);fig_arrivals(R,a.output)
    for fc in (100000,200000,300000):fig_spacetime(R,a.analysis,a.output,fc=fc)
    fig_voltage(R,a.run,a.output)
    if a.benchmark:fig_benchmark(json.loads((a.benchmark/'benchmark.json').read_bytes()),a.output)
    print('FIGURES WRITTEN',flush=True)

if __name__=='__main__':main()
