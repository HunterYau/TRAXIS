# Source manually AFTER activating the intended Python 3.12 virtual environment.
# No network access, dependency installation, or simulation launch occurs here.
traxis_cuda_libs="$(python -c 'import site,pathlib; print(":".join(str(p) for s in site.getsitepackages() for p in pathlib.Path(s).glob("nvidia/*/lib")))')"
export LD_LIBRARY_PATH="${traxis_cuda_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export CUDA_PATH="$(python -c 'import site,pathlib; print(next(str(pathlib.Path(s)/"nvidia/cuda_runtime") for s in site.getsitepackages() if (pathlib.Path(s)/"nvidia/cuda_runtime").exists()))')"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
