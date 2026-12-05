"""Bounded actual-record encoder profile; no fabricated geometry or baseline."""
from pathlib import Path
import time

import numpy as np
import psutil
import torch

from .audit import ROOT,sha
from .model import ModelConfig,WaveEncoder


def profile_actual(source=None):
    source=Path(source) if source else ROOT.parent.parent/"outputs/runpod-results/lts-six-frequency-20261124T211750130998Z/lts-005/normal-broadband/100khz/waveforms.npz"
    free=psutil.virtual_memory().available/1024**2
    # Two channels, 65k samples and width 16: input ~1 MiB, first temporal
    # activation ~2 MiB. Reserve 128 MiB incremental plus interpreter/library
    # overhead; this is a conservative planning estimate, not a measured peak.
    if free<768: return {"executed":False,"reason":"less than 768 MiB currently available RAM","available_mib":free}
    if not source.exists():return {"executed":False,"reason":"recorded source is unavailable"}
    before=sha(source)
    import zipfile
    with zipfile.ZipFile(source) as z:
        if sum(e.file_size for e in z.infolist())>8*1024**2: raise MemoryError("profile source exceeds bounded 8 MiB input cap")
    with np.load(source,allow_pickle=False) as f:
        time_s=np.asarray(f["time_s"],float)
        voltage=np.asarray(f["voltage_v"],float)
    if voltage.shape!=(len(time_s),2) or len(time_s)>100000 or not np.isfinite(voltage).all():
        raise ValueError("expected two finite recorded voltage channels")
    if not np.allclose(np.diff(time_s),time_s[1]-time_s[0],rtol=1e-6,atol=1e-15):raise ValueError("nonuniform profile time grid")
    rms=float(np.sqrt(np.mean(voltage**2))) or 1.
    waves=np.stack([voltage.T/rms,np.zeros_like(voltage.T)],axis=1).astype(np.float32)
    torch.set_num_threads(1);torch.manual_seed(2026)
    encoder=WaveEncoder(ModelConfig())
    tensor=torch.tensor(waves)
    process=psutil.Process();base=process.memory_info().rss/1024**2
    begin=time.perf_counter();out=encoder(tensor);forward=time.perf_counter()-begin
    rss_forward=process.memory_info().rss/1024**2
    begin=time.perf_counter();out.square().mean().backward();backward=time.perf_counter()-begin
    gradients=all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)
    if sha(source)!=before:raise RuntimeError("recorded source changed")
    return {"executed":True,"scope":"encoder only on archived numerical voltage output; missing geometry and matched healthy baseline prevent physical reconstruction/physics-map validation",
            "source":str(source),"source_sha256":before,"source_unchanged":True,"observable":"voltage_v",
            "records":2,"samples_per_record":len(time_s),"dt_s":float(time_s[1]-time_s[0]),
            "normalization":"profile-only RMS, not a training statistic","baseline":"unavailable; zero residual placeholder for encoder throughput only",
            "output_shape":list(out.shape),"finite_gradients":gradients,"optimizer_updates":0,
            "forward_s":forward,"backward_s":backward,"rss_before_mib":base,"rss_after_forward_mib":rss_forward,
            "rss_after_backward_mib":process.memory_info().rss/1024**2,"available_ram_before_mib":free,
            "planning_incremental_memory_mib":128,"gpu_used":False,"accuracy_claim":"none"}
