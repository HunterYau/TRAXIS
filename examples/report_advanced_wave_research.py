"""Summarize saved small-component evidence; no wave simulations."""
import argparse,csv,hashlib,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();src=args.input;out=args.output;out.mkdir(parents=True,exist_ok=True)
    def read(name):return json.loads((src/name).read_text())
    def save(name,data):(out/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8',newline='\n')
    def table(name,rows):
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
    names=['exact-component.json','directional-safe.json','activation.json','gpu/gpu-tensors.json',
        'gpu-sparse/gpu-sparse.json','gpu-ragged/gpu-mass.json','gpu-ragged-8/gpu-mass.json',
        'final-checks/gpu-regional.json','final-checks/fallback.json','final-checks/tests.json']
    manifest=[]
    for name in names:
        dest=out/name.replace('/','-');original=(src/name).read_bytes();dest.write_bytes(original.replace(b'\r\n',b'\n'))
        manifest.append(dict(source=name,file=dest.name,source_sha256=hashlib.sha256(original).hexdigest(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),text_storage='LF'))
    save('manifest.json',manifest)
    exact=read('exact-component.json');safe=read('directional-safe.json')['rows'];regional=read('final-checks/gpu-regional.json')['cases']
    table('exact-frequency-mode.csv',exact['rows']);table('directional-frequency-mode.csv',safe)
    sparse_rows=[]
    for case in read('gpu-sparse/gpu-sparse.json')['cases']:
        for row in case['rows']:
            sparse_rows.append(dict(rings=case['rings'],batches=row['batches'],mode=row['mode'],relative_error=row['maximum_relative_error'],
                reference_ms=row['reference']['median_ms'],sparse_ms=row['optimized']['median_ms'],speedup=row['speedup'],
                device_core_bytes=row['device_core_bytes'],cpu_assembly_seconds=case['assembly_seconds']))
    table('sparse-gpu-actions.csv',sparse_rows)
    table('regional-timings.csv',[dict(variant=r['variant'],action_pair_ms=r['action_pair_ms'],
        maximum_relative_error=max(r['full_local_relative_errors']),gpu_pool_used_bytes=r['gpu_pool_used_bytes'],
        cumulative_vs_original_batched=next(x['action_pair_ms'] for x in regional if x['variant']=='original_batched')/r['action_pair_ms']) for r in regional])
    table('regional-frequency-mode.csv',[dict(variant=c['variant'],**r) for c in regional for r in c['fields']])
    math=[]
    for f in range(50000,300001,50000):
        for H in (9.4e-9,18.8e-9,37.6e-9,75.2e-9):
            x=2*np.pi*f*H
            for method,ratio in [('leapfrog',2*np.arcsin(x/2)/x),('trapezoidal_newmark',2*np.arctan(x/2)/x)]:
                math.append(dict(frequency_hz=f,H_ns=H*1e9,method=method,frequency_error_percent=100*(ratio-1),
                    phase_drift_deg_over_350us=360*f*350e-6*(ratio-1),scope='Analytical isolated oscillator only'))
    table('analytical-integrator-phase.csv',math)
    budgets=[dict(tile_xy_cells=b,thickness_nodes=6,minimum_displacement_state_bytes=(5*b+1)**2*6*3*3*8,
        notes='Three FP64 vector states only; excludes halos, fluxes, PZT factors and solver workspace') for b in (1,2,4,8)]
    save('temporal-tile-budgets.json',budgets)
    speed=[]
    for rings in (6,8):
        rows=[r for r in sparse_rows if r['rings']==rings and r['batches']==3 and r['mode'] in (0,3)]
        s=sum(r['reference_ms'] for r in rows)/sum(r['sparse_ms'] for r in rows)
        for fraction in (.2,.4,.6):
            remaining=1-fraction+fraction/s
            speed.append(dict(rings=rings,measured_eligible_kernel_speedup=s,assumed_original_runtime_fraction=fraction,
                projected_full_speedup=1/remaining,projected_runtime_reduction_percent=100*(1-remaining),
                qualification='Amdahl scenario, not measured plate profile or H100 prediction; initialization excluded'))
    save('conditional-speedup-projections.json',speed)
    save('initialization-events.json',dict(eight_ring_mass_initial_attempt='Rejected by existing factor forecast at a 512 MiB per-factor budget',
        retry='Component-only retry at 1024 MiB budget, with about 6.3 GiB RAM available and original available-memory guards retained; succeeded',
        ragged_mass_acceptance='Numerically equivalent, slower than warp fallback; remains explicit optional research implementation',
        full_plate_simulations=0,runpod_operations=0))
    os.environ['MPLCONFIGDIR']=str((src/'matplotlib-cache').resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    labels=['Original batched','Previous exact','New tensor','New sparse','Ragged mass\n(slower)']
    wanted=['original_batched','prior_exact_warp','new_extruded_warp','new_sparse_warp','new_sparse_ragged']
    axes[0].barh(labels,[next(r['action_pair_ms'] for r in regional if r['variant']==v) for v in wanted],color=['.6','.5','#4089c8','#269164','#c98060'])
    axes[0].invert_yaxis();axes[0].set(xlabel='GPU full + local action pair (ms)',title='Small regional component; RTX 3060 Ti')
    for order in (2,3,4,5):
        rows=[r for r in safe if r['order_z']==order and r['mode']=='A0']
        axes[1].semilogy([r['frequency_hz']/1000 for r in rows],[abs(r['phase_drift_deg_over_350us']) for r in rows],'o-',label=f'Pz={order}')
    axes[1].axhline(.573,color='black',ls='--',label='About 1% unit-phasor difference')
    axes[1].set(xlabel='Frequency (kHz)',ylabel='Absolute phase drift over 350 us (degrees)',title='Uniform aluminum SAFE; no PZT or defect')
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2);fig.savefig(out/'performance-and-dispersion.png',dpi=160);plt.close(fig)
    waves=np.load(src/'exact-waveforms.npz')
    fig,axes=plt.subplots(2,1,figsize=(8,5),layout='constrained')
    key='A0_150000';t=waves[key+'_t']*1e6;a=waves[key+'_reference'];b=waves[key+'_optimized']
    axes[0].plot(t,a,label='Original Gauss-6');axes[0].plot(t,b,'--',label='Exact 6x6x3');axes[0].set(ylabel='Voltage (V)',title='Small standalone PZT, A0 150 kHz; no alignment or scaling');axes[0].legend()
    axes[1].plot(t,b-a);axes[1].set(xlabel='Time (us)',ylabel='Voltage difference (V)')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(out/'exact-pulse-comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
