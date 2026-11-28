"""Platform-only adapter for the unchanged Windows-tested benchmark drivers."""
import argparse,os,runpy,sys
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT))


def linux_cuda_paths(root,out):
    """Use setup.sh's pinned Linux libraries instead of Windows DLL paths."""
    if not sys.platform.startswith('linux'):raise RuntimeError('Linux adapter only')
    import cupy as cp
    if cp.cuda.runtime.runtimeGetVersion()!=12090:raise RuntimeError('Pinned CUDA 12.9 required')
    from traxis.gpu_native_cusparse import NativeLibrary
    native=NativeLibrary()
    os.environ['CUPY_CACHE_DIR']=str(Path(os.environ.get('CUPY_CACHE_DIR','/tmp/traxis-fourth-order-cupy')))
    return (native,)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('script');p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args()
    allowed={row['script'] for row in __import__('json').loads((PROJECT/'configs/fourth-order-runpod.json').read_text())['queue']}
    if a.script not in allowed:raise ValueError('Only scheduled bounded research drivers are allowed')
    target=PROJECT/a.script;target.resolve().relative_to(PROJECT)
    if sys.platform.startswith('linux') and a.script=='examples/fourth_lts_gpu_cost.py':
        # Only DLL-path discovery is replaced. Original function/source retained;
        # physics, kernels, matrices and stepping code are untouched.
        import examples.quadratic_pzt_sparse_check as windows_paths
        windows_paths.cuda_paths=linux_cuda_paths
    sys.argv=[str(target),*a.arguments];runpy.run_path(str(target),run_name='__main__')

if __name__=='__main__':main()
