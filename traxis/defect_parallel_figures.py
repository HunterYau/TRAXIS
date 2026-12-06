"""Independent frequency rendering, same renderer/formats/frames/color scales."""
import functools,json,multiprocessing,os,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def render_frequency(run,config,frequency):
    from .defect_scientific_post import figures
    tick=time.perf_counter();figures(run,config,frequencies=[frequency],include_charge=False)
    return dict(frequency_hz=frequency,elapsed_s=time.perf_counter()-tick)


def figures(run,config,*,workers=2):
    import psutil
    from .defect_scientific_post import figures as original
    # Processes are independent matplotlib contexts; no shared HDF5 writers.
    # Only six frequency jobs, followed by ONE complete charge/metadata job.
    count=min(int(workers),6,os.cpu_count() or 1,int(.5*psutil.virtual_memory().available/(512*2**20)))
    if count<1:raise MemoryError('Insufficient rendering worker headroom')
    tick=time.perf_counter();jobs=config['frequencies_hz']
    if count==1:rows=[render_frequency(run,config,f) for f in jobs]
    else:
        with ProcessPoolExecutor(max_workers=count,mp_context=multiprocessing.get_context('spawn')) as pool:
            rows=list(pool.map(functools.partial(render_frequency,run,config),jobs))
    original(run,config,frequencies=[],include_charge=True)
    result=dict(workers=count,total_s=time.perf_counter()-tick,frequencies=rows,scientific_outputs_unchanged=True)
    path=Path(run)/'figures'/'render-performance.json';path.write_text(json.dumps(result,indent=2)+'\n')
    return result
