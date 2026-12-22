"""Explicit AI-process precision/determinism policy; never starts cloud compute."""
import os
import torch


class PlannedLimit(Exception):
    """A declared budget was reached while the process is still healthy.

    Only these allow saving the last completed update. A genuine allocation
    failure (MemoryError, torch.OutOfMemoryError) is never converted to one.
    """


class PlannedTimeLimit(TimeoutError,PlannedLimit):
    reason="planned_time_limit"


class PlannedMemoryLimit(MemoryError,PlannedLimit):
    reason="planned_memory_limit"


def configure_runtime(config,model_config):
    if config.device=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA requested but this AI environment has no usable CUDA device")
        if config.amp and config.amp_dtype=="bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requested but the selected CUDA allocation does not support it")
        if config.determinism=="strict" and (model_config.architecture=="accuracy" or config.stage!="ssl"):
            raise ValueError("strict CUDA training is unsupported for either map model: pooling/grid_sample/interpolation/attention backward can be nondeterministic; choose recorded determinism=warn or off, or strict CPU")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=config.determinism!="off"
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        free,total=torch.cuda.mem_get_info()
        if free/1024**2<config.min_free_cuda_mib:raise MemoryError("insufficient free CUDA memory for the AI pilot")
    torch.use_deterministic_algorithms(config.determinism!="off",warn_only=config.determinism=="warn")
    return {"precision":config.amp_dtype if config.amp else "float32","determinism":config.determinism,
            "exact_cuda_replay_claim":False,"accumulation_steps":config.accumulation_steps,
            "checkpoint_boundary":"completed optimizer update; no partial accumulated gradient is published"}


def autocast_context(config):
    dtype=torch.bfloat16 if config.amp_dtype=="bfloat16" else torch.float16
    return torch.autocast(device_type=config.device,dtype=dtype,enabled=config.amp)


def require_tensor(condition,message):
    """Asynchronous CUDA validation; CPU keeps ordinary ValueError semantics."""
    if condition.is_cuda:torch._assert_async(condition,message)
    elif not bool(condition):raise ValueError(message)
