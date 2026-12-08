"""Bounded measurements on this process; never simulations or accuracy claims."""
from contextlib import contextmanager
import copy
from dataclasses import replace
import json
import threading
import time
import numpy as np
import psutil
import torch

from .audit import ROOT,sha
from .adapters import put_array
from .data import Dataset
from .fixtures import make_fixture
from .model import ModelConfig,build_model
from .pipeline import InputPipeline
from .train import TrainConfig


@contextmanager
def sampled_ram():
    process=psutil.Process();stop=threading.Event();state={"before_mib":process.memory_info().rss/1024**2,"peak_sampled_mib":0.}
    def poll():
        while not stop.is_set():
            state["peak_sampled_mib"]=max(state["peak_sampled_mib"],process.memory_info().rss/1024**2);stop.wait(.005)
    worker=threading.Thread(target=poll,daemon=True);worker.start()
    try:yield state
    finally:
        state["after_mib"]=process.memory_info().rss/1024**2;stop.set();worker.join()
        state["peak_sampled_mib"]=max(state["before_mib"],state["peak_sampled_mib"],state["after_mib"])


def dataflow_profile(output):
    source=ROOT.parent.parent/"outputs/runpod-results/lts-six-frequency-20261124T211750130998Z/lts-005/normal-broadband/100khz/waveforms.npz"
    if not source.exists():return {"executed":False,"reason":"archived local waveform unavailable"}
    before=sha(source)
    with np.load(source,allow_pickle=False) as f:voltage=np.array(f["voltage_v"],copy=True);times=np.array(f["time_s"],copy=True)
    if len(times)>100000:raise MemoryError("archived dataflow probe exceeds sample bound")
    manifest=make_fixture(output/"profile-fixture",size=32);spec=json.loads(manifest.read_text())
    for i,s in enumerate(spec["samples"][:2]):
        s.update(n_time=len(times),dt_s=float(times[1]-times[0]),t0_s=float(times[0]),domain_type="fixture",
                 source="timing-only copy of archived numerical channel; NO physical correspondence to fixture labels",
                 compatibility={"reviewed":True,"group":"timing fixture","source":"software only"})
        s["records"]=s["records"][:2]
        for j,r in enumerate(s["records"]):
            r["waveform"]=put_array(manifest.parent,f"archived-{i}-{j}",voltage[:,j%voltage.shape[1]])
            r.pop("baseline",None)
    manifest.write_text(json.dumps(spec))
    scales=Dataset(manifest).fit_scales()  # profile-only frozen scale
    cfg=ModelConfig(architecture="accuracy",accuracy_version=2,output_size=32,accuracy_width=8,accuracy_embedding=32,heads=2,roi_count=0)
    tc=TrainConfig(max_steps=1,specimen_batch_size=1,data_workers=2,host_cache_mib=32,target_cache_mib=4,prefetch_mib=64)
    data=Dataset(manifest,cache_mib=tc.host_cache_mib);pipeline=InputPipeline(data,scales,cfg,tc)
    plans=[[{"sample":s,"indices":[0,1],"transform":"r0"}] for s in data.samples[:2]]
    measurements=[];outputs=[]
    with sampled_ram() as ram:
        for name in ("process-cache-cold","process-cache-warm"):
            start=time.perf_counter();batches=list(pipeline.batches(plans));elapsed=time.perf_counter()-start
            measurements.append({"phase":name,"elapsed_s":elapsed,"fixture_cases_per_second":2/elapsed,"cache":pipeline.stats()})
            outputs.append([b["buckets"][0]["observation"]["signals"] for b in batches])
    difference=max(float((a-b).abs().max()) for a,b in zip(*outputs))
    if sha(source)!=before:raise RuntimeError("source waveform changed")
    return {"executed":True,"time_samples":len(times),"records_per_case":2,"measurements":measurements,"max_signal_abs_difference":difference,
            "ram":ram,"source_unchanged":True,"source_sha256":before,
            "scope":"two duplicate archival-channel plumbing cases, not independent physical specimens; host preparation only; OS disk caches uncontrolled"}


def numeric_profile():
    torch.manual_seed(305);torch.set_num_threads(1)
    cfg=ModelConfig(architecture="accuracy",accuracy_version=2,output_size=32,accuracy_width=8,accuracy_embedding=32,heads=2,roi_count=0,dropout=0.)
    model=build_model(cfg).eval()
    from .accuracy_context import attach_accuracy_context
    obs={"signals":torch.randn(1,2,2,1024),"context":torch.tensor([[[0,0,1,1,.1,1.,0.,.5,.5,3.,0.],[1,1,0,0,.1,1.,0.,.5,.5,3.,0.]]]),
         "observed":torch.ones(1,2,dtype=torch.bool),"thickness_mm":torch.tensor([3.])}
    obs=attach_accuracy_context(obs,{"domain_type":"fixture","observable":"arbitrary","material":"fixture"},cfg)
    with torch.no_grad():
        a=model(obs)
        with torch.autocast(device_type="cpu",dtype=torch.bfloat16):b=model(obs)
    return {"executed":True,"reference":"CPU FP32","comparison":"CPU BF16 autocast, FP32 FFT/physical outputs",
            "max_depth_abs_difference_mm":float((a["depth_mm"]-b["depth_mm"]).abs().max()),
            "depth_difference_rmse_mm":float((a["depth_mm"]-b["depth_mm"]).square().mean().sqrt()),
            "scope":"random fixture numerical comparison, not depth accuracy or CUDA compatibility"}


def gpu_profile(records=5,samples=65537,specimens=1,iterations=2):
    """Explicit future GPU probe. This function never starts/provisions a GPU."""
    if not torch.cuda.is_available():return {"executed":False,"reason":"CUDA unavailable","peak_allocated_mib":None,"peak_reserved_mib":None}
    if not torch.cuda.is_bf16_supported():return {"executed":False,"reason":"selected device lacks BF16"}
    if not 1<=records<=100 or not 64<=samples<=100000 or not 1<=specimens<=4 or not 1<=iterations<=3:raise ValueError("bounded GPU probe dimensions required")
    free,total=torch.cuda.mem_get_info()
    if free<10*1024**3:raise MemoryError("at least 10 GiB currently free VRAM required before this unverified GPU probe")
    if psutil.virtual_memory().available<4*1024**3:raise MemoryError("at least 4 GiB free host RAM required")
    old=torch.are_deterministic_algorithms_enabled();warn=torch.is_deterministic_algorithms_warn_only_enabled()
    from .accuracy_context import attach_accuracy_context
    cfg=ModelConfig(architecture="accuracy",accuracy_version=2,output_size=256,accuracy_record_chunk=8,accuracy_checkpoint_min_samples=4096,attention_query_chunk=128)
    torch.manual_seed(2026);model=build_model(cfg).cuda()
    obs={"signals":torch.randn(specimens,records,2,samples,device="cuda"),"context":torch.tensor([0,0,1,1,.1,1.,0.,.5,.5,3.,0.],device="cuda")[None,None].repeat(specimens,records,1),
         "observed":torch.ones(specimens,records,device="cuda",dtype=torch.bool),"thickness_mm":torch.full((specimens,),3.,device="cuda"),
         "physical_context":torch.tensor([0,0,0,0,0,0,0,0,0,0,1,0,0,0,1.],device="cuda")[None].repeat(specimens,1),
         "group_velocity_m_s":torch.zeros(specimens,records,device="cuda"),"phase_velocity_m_s":torch.zeros(specimens,records,device="cuda"),
         "packet_delay_s":torch.zeros(specimens,records,device="cuda"),"velocity_valid":torch.zeros(specimens,records,device="cuda",dtype=torch.bool)}
    try:
        torch.use_deterministic_algorithms(True,warn_only=True);torch.cuda.reset_peak_memory_stats();times=[]
        with sampled_ram() as ram:
            for _ in range(iterations):
                model.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):out=model(obs)
                out["depth_mm"].square().mean().backward();torch.cuda.synchronize();times.append(time.perf_counter()-start)
                if sum(times)>300:break
        return {"executed":True,"device_name":torch.cuda.get_device_name(),"free_vram_before_mib":free/1024**2,"total_vram_mib":total/1024**2,
                "records":records,"samples":samples,"specimens":specimens,"iterations":len(times),"forward_backward_s":times,
                "fixture_cases_per_second":specimens*len(times)/sum(times),"peak_allocated_mib":torch.cuda.max_memory_allocated()/1024**2,
                "peak_reserved_mib":torch.cuda.max_memory_reserved()/1024**2,"ram":ram,"optimizer_updates":0,"attention_backend_request":cfg.attention_backend,
                "scope":"random fixture cost only; repeated geometry is not independent measurements; actual dispatched SDPA kernel not asserted"}
    finally:torch.use_deterministic_algorithms(old,warn_only=warn)
