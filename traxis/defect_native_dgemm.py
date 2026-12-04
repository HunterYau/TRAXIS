"""Narrow persistent cuBLAS Dgemm bridge; no CuPy capture-time stream setter.

Uses only the already-loaded CUDA-12 library, verified against CuPy. NVIDIA
cublasDgemm_v2 has 14 arguments. Handles/host scalars persist through graphs.
No dependencies installed, no reduced precision or global dense inverse.
"""
import ctypes as ct,os,sys
from pathlib import Path
import numpy as np
P=ct.c_void_p
I=ct.c_int


class NativeDgemm:
    def __init__(self,A,B,C):
        import cupy as cp
        from cupy_backends.cuda.libs import cublas
        if any(a.dtype!=np.dtype('float64') or not a.flags.f_contiguous for a in (A,B,C)):raise TypeError('FP64 Fortran matrices required')
        if A.shape[1]!=B.shape[0] or C.shape!=(A.shape[0],B.shape[1]):raise ValueError('Dgemm dimensions differ')
        if cp.cuda.runtime.runtimeGetVersion()//1000!=12:raise RuntimeError('Verified CUDA-12 ABI required')
        expected=cublas.getVersion(cp.cuda.device.get_cublas_handle())
        if sys.platform=='win32':
            kernel=ct.WinDLL('kernel32',use_last_error=True);kernel.GetModuleHandleW.argtypes=[ct.c_wchar_p];kernel.GetModuleHandleW.restype=P
            handle=kernel.GetModuleHandleW('cublas64_12.dll')
            if not handle:raise RuntimeError('CUDA-12 cuBLAS not loaded')
            kernel.GetModuleFileNameW.argtypes=[P,ct.c_wchar_p,ct.c_uint];name=ct.create_unicode_buffer(32768)
            if not kernel.GetModuleFileNameW(handle,name,len(name)):raise OSError('Cannot resolve loaded cuBLAS')
            self.dll=ct.WinDLL(name.value)
            if self.dll._handle!=handle:raise RuntimeError('cuBLAS instance differs')
            path=name.value
        else:
            paths={line.split(maxsplit=5)[5] for line in Path('/proc/self/maps').read_text().splitlines() if len(line.split(maxsplit=5))==6 and 'libcublas.so.12' in line.split(maxsplit=5)[5]}
            if len(paths)!=1:raise RuntimeError('Expected one loaded CUDA-12 cuBLAS library')
            path=paths.pop();self.dll=ct.CDLL(path,mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
        def fn(name,args):
            f=getattr(self.dll,name);f.argtypes=list(args);f.restype=I;return f
        self.create=fn('cublasCreate_v2',(ct.POINTER(P),));self.destroy=fn('cublasDestroy_v2',(P,));self.set_stream=fn('cublasSetStream_v2',(P,P))
        self.set_pointer=fn('cublasSetPointerMode_v2',(P,I));self.get_version=fn('cublasGetVersion_v2',(P,ct.POINTER(I)))
        self.gemm=fn('cublasDgemm_v2',(P,I,I,I,I,I,P,P,I,P,I,P,P,I))
        self.handle=P();self.check(self.create(ct.byref(self.handle)));self.closed=False;self.cp=cp
        self.check(self.set_pointer(self.handle,0));version=I();self.check(self.get_version(self.handle,ct.byref(version)))
        if version.value!=expected:self.close();raise RuntimeError('Native and CuPy cuBLAS versions differ')
        self.A=A;self.B=B;self.C=C;self.alpha=np.array(1.,dtype=np.float64);self.beta=np.array(0.,dtype=np.float64)
        self.args=(self.handle,0,0,A.shape[0],B.shape[1],A.shape[1],self.alpha.ctypes.data,A.data.ptr,A.shape[0],B.data.ptr,B.shape[0],self.beta.ctypes.data,C.data.ptr,C.shape[0])
        self.identity=dict(path=str(path),version=version.value,argument_count=14,fp64=True);self.stream=None;self.bind_stream(cp.cuda.get_current_stream())
    @staticmethod
    def check(status):
        if status:raise RuntimeError('Native cuBLAS status '+str(status))
    def bind_stream(self,s):
        if self.cp.cuda.runtime.streamIsCapturing(s.ptr):raise RuntimeError('Bind cuBLAS before graph capture')
        if self.stream is not None and s.ptr!=self.stream.ptr:self.stream.synchronize()
        self.check(self.set_stream(self.handle,s.ptr));self.stream=s
    def solve(self):
        if self.closed or self.cp.cuda.get_current_stream().ptr!=self.stream.ptr:raise RuntimeError('Closed or wrong-stream Dgemm')
        self.check(self.gemm(*self.args))
    def close(self):
        if not getattr(self,'closed',True):
            if getattr(self,'stream',None) is not None:self.stream.synchronize()
            self.check(self.destroy(self.handle));self.closed=True
    def __del__(self):
        try:self.close()
        except Exception:pass
