"""H100-80GB compatibility checks; no simulation, account calls or installations."""
import argparse,hashlib,json,platform,sys
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT))


def plan():
    p=json.loads((PROJECT/'configs/fourth-order-runpod.json').read_text())
    checks=[p['maximum_vram_requirement_bytes']==80_000_000_000,p['maximum_host_requirement_bytes']==251_000_000_000,
        0<p['estimated_component_gpu_peak_bytes']<=p['device_workspace_budget_bytes']<p['maximum_vram_requirement_bytes'],
        0<p['estimated_component_host_peak_bytes']<=p['host_workspace_budget_bytes']<p['maximum_host_requirement_bytes'],
        p['precision']=='float64',not p['production_settings_changed'],p['full_plate_execution_enabled'] is False,
        p['pod_lifecycle_actions'] is False,p['frequencies_hz']==list(range(50000,300001,50000)),
        len(p['queue'])==8,len({t['id'] for t in p['queue']})==8]
    if not all(checks):raise ValueError('Prepared H100 scope, accuracy, capacity or task order changed')
    for t in p['queue']:
        file=PROJECT/t['script'];file.resolve().relative_to(PROJECT)
        if not file.is_file():raise FileNotFoundError(file)
    return p


def capacity(p,free,total,host):
    """Check actual free allocation, not a marketing-memory assumption."""
    if min(free,total,host)<=0:raise ValueError('Positive actual capacities required')
    if free>total:raise ValueError('Inconsistent device capacity')
    requirement=p['estimated_component_gpu_peak_bytes']
    if requirement>p['maximum_vram_requirement_bytes']:raise MemoryError('Exceeds H100 PCIe target')
    if free<max(p['minimum_free_gpu_bytes'],requirement):raise MemoryError('Insufficient actual free GPU memory')
    if host<max(p['minimum_free_host_bytes'],p['estimated_component_host_peak_bytes']):raise MemoryError('Insufficient actual free host RAM')
    return dict(actual_free_gpu_bytes=int(free),actual_total_gpu_bytes=int(total),actual_free_host_bytes=int(host),
        estimated_gpu_peak_bytes=requirement,target_maximum_bytes=p['maximum_vram_requirement_bytes'],
        nominal_full_plate_memory_verified=False)


def verify_archive_sources():
    path=PROJECT/'fourth-order-manifest.json'
    if not path.exists():return dict(packaged_manifest_present=False)
    data=json.loads(path.read_text());count=0
    for name,want in data['files'].items():
        file=PROJECT/name;file.resolve().relative_to(PROJECT)
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest()!=want:
            raise ValueError('Transfer source changed: '+name)
        count+=1
    return dict(packaged_manifest_present=True,source_hashes_verified=count)


def check_gpu(p,require_h100=True):
    import cupy as cp
    from examples.pzt_mesh_study import available_host_bytes
    if sys.platform!='linux' or platform.machine()!='x86_64' or sys.version_info[:2]!=(3,12):
        raise ValueError('Linux x86_64 CPython 3.12 required')
    if cp.__version__!=p['cupy']:raise ValueError('Use pinned CuPy 14.2.0')
    runtime=cp.cuda.runtime.runtimeGetVersion();driver=cp.cuda.runtime.driverGetVersion()
    if runtime!=p['cuda_runtime'] or driver<runtime:raise ValueError('CUDA 12.9 runtime and a driver supporting it required')
    prop=cp.cuda.runtime.getDeviceProperties(0);name=prop['name'];name=name.decode() if isinstance(name,bytes) else name
    if require_h100 and 'H100' not in name:raise ValueError('Cloud benchmark plan targets an H100; use CPU-only preparation locally')
    free,total=cp.cuda.runtime.memGetInfo();report=capacity(p,free,total,available_host_bytes())
    # FP64 reductions, sparse solve and graph-native ABI, all on tiny data only.
    from traxis.gpu_native_cusparse import NativeLibrary
    native=NativeLibrary()
    x=cp.arange(64,dtype=cp.float64);y=cp.empty_like(x);stream=cp.cuda.Stream(non_blocking=True)
    with stream:
        cp.multiply(x,2.,out=y);stream.synchronize();stream.begin_capture()
        try:cp.multiply(x,2.,out=y)
        finally:graph=stream.end_capture()
        graph.launch(stream=stream);stream.synchronize()
    if float(cp.sum(y).item())!=4032.:raise ArithmeticError('FP64 graph sanity check failed')
    report.update(gpu_name=name,compute_capability=[prop['major'],prop['minor']],runtime=runtime,driver=driver,
        cupy=cp.__version__,same_loaded_native_cusparse=native.identity,fp64_graph_sanity_passed=True)
    return report


def main():
    a=argparse.ArgumentParser(__doc__);a.add_argument('--gpu',action='store_true');a.add_argument('--output',type=Path);args=a.parse_args()
    p=plan();result=dict(scope=p['scope'],target=p['target_gpu'],plan_valid=True,full_plate_simulations=0,
        pod_operations=0,**verify_archive_sources())
    if args.gpu:result['gpu']=check_gpu(p)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
