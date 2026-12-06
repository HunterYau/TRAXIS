"""Explicit platform split for local Windows versus manual Linux checks."""
import os,sys
from pathlib import Path


def cuda_paths(root,out):
    if sys.platform=='win32':
        from examples.quadratic_pzt_sparse_check import cuda_paths as windows_paths
        return windows_paths(root,out)
    if sys.platform!='linux':raise RuntimeError('Qualified platform is Windows local or Linux destination')
    # Linux dependencies/LD_LIBRARY_PATH are configured by the manual offline
    # environment instructions. Do not inject Windows DLL paths or install.
    out=Path(out);out.mkdir(parents=True,exist_ok=True);os.environ['CUPY_CACHE_DIR']=str((out/'cupy-cache').resolve())
    return []
