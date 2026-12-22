"""Time and memory of one forward/backward pass on random signals. Cost only.

Never updates weights. Refuses to start, and stops between cases, when another
compute program is using the GPU or when RAM/VRAM limits are reached.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import torch

from .adapters import centers,put_array
from .data import Dataset
from .model import ModelConfig,build_model
from .performance import sampled_ram
from .pipeline import InputPipeline,forward_loss
from .train import TrainConfig,ai_output,save_json

MIB=1024**2
# Desktop programs always hold a little GPU time; anything else counts as busy.
DESKTOP={"dwm.exe","explorer.exe","csrss.exe","shellhost.exe","searchhost.exe","startmenuexperiencehost.exe","shellexperiencehost.exe","textinputhost.exe",
         "msedgewebview2.exe","chrome.exe","windowsterminal.exe","parsecd.exe","phoneexperiencehost.exe","nvidia share.exe","logioptionsplus_agent.exe",
         "crossdeviceresume.exe","pad.console.host.exe","chatgpt.exe","claude.exe","taskhostw.exe","system"}


def other_gpu_programs(load_percent=2.):
    """Non-desktop programs that hold GPU memory or show GPU load.

    Holding memory is enough: compute jobs often use the GPU in short bursts
    that a brief load reading misses.
    """
    command=("Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 1 -MaxSamples 2 -ErrorAction SilentlyContinue | "
             "ForEach-Object { $_.CounterSamples } | Where-Object CookedValue -gt 0 | ForEach-Object { $(if($_.Path -like '*dedicated*'){'mem'}else{'load'}) + ' ' + $_.InstanceName + ' ' + $_.CookedValue.ToString([cultureinfo]::InvariantCulture) }")
    result=subprocess.run(["powershell","-NoProfile","-Command",command],capture_output=True,text=True,timeout=60)
    lines=[line.split() for line in result.stdout.splitlines() if line.count(" ")==2]
    # The desktop always holds memory, so an empty reading means the check failed.
    if not any(kind=="mem" for kind,_,_ in lines):raise RuntimeError("cannot read GPU use of other programs; refusing to assume it is free")
    me=psutil.Process();mine={me.pid}|{p.pid for p in me.children(recursive=True)}|{p.pid for p in me.parents()};found={}
    for kind,name,value in lines:
        pid=int(name.split("_")[1]);value=float(value)
        if pid in mine or (kind=="mem" and value<MIB) or (kind=="load" and value<load_percent):continue
        try:label=psutil.Process(pid).name()
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        if label.lower() in DESKTOP:continue
        entry=found.setdefault(pid,{"name":label,"vram_mib":0.,"load_percent":0.});key="vram_mib" if kind=="mem" else "load_percent"
        entry[key]=max(entry[key],value/MIB if kind=="mem" else value)
    return found


def random_plate(folder,samples=1750,grid=256,records=280,identity="cost-only",seed=5):
    """One made-up 500 mm plate: random signals, one drawn 30 mm disc."""
    folder.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed);pixel=500/grid;y,x=np.mgrid[:grid,:grid]*pixel
    mask=((y-200)**2+(x-300)**2<=15**2).astype(np.float32);valid=put_array(folder,"valid",np.ones_like(mask,bool))
    labels={k:{"value":put_array(folder,k,v.astype(np.float32)),"valid":valid} for k,v in (("depth_mm",1.5*mask),("footprint",mask),("center",centers(mask)))}
    ring=[[.25+.2*np.cos(a),.25+.2*np.sin(a)] for a in np.arange(8)*np.pi/4];rows=[]
    layout=[(t,r,f) for f in (1e5,1.5e5,2e5,2.5e5,3e5) for t in range(8) for r in range(8) if t!=r][:records]
    for i,(t,r,f) in enumerate(layout):
        wave,base=[put_array(folder,f"{k}-{i}",rng.normal(0,.1,samples).astype(np.float32)) for k in ("wave","base")]
        rows.append({"tx":t,"rx":r,"frequency_hz":f,"valid":True,"waveform":wave,"baseline":base})
    sample={"id":identity,"group_id":identity,"geometry_id":identity,"split":"train","domain":"cost-only","observable":"arbitrary","damage_kind":"material_loss",
            "material":"none: random signals","license":"project test fixture","source":"random arrays; no physical meaning","validation_status":"plumbing_only",
            "plate_m":[.5,.5,.003175],"sensors_xy_m":ring,"dt_s":2e-7,"t0_s":0.,"n_time":samples,"records":rows,"labels":labels,
            "domain_type":"fixture","compatibility":{"reviewed":True,"group":"cost-only","source":"random signals"}}
    save_json(folder/"manifest.json",{"schema_version":2,"samples":[sample]});return folder/"manifest.json"


def measure(name,spec,counts,output,*,precision="float32",samples=1750,repeats=3,min_free_vram_mib=1024.,max_ram_mib=None,min_free_ram_mib=3072.,model_overrides=None):
    """Cost for growing record counts; stops before memory becomes tight."""
    if not torch.cuda.is_available():raise RuntimeError("this probe needs the separate CUDA environment")
    busy=other_gpu_programs()
    if busy:raise RuntimeError(f"another program is using the GPU: {busy}")
    max_ram_mib=max_ram_mib or .15*psutil.virtual_memory().total/MIB;torch.set_num_threads(1);torch.manual_seed(1)
    out=ai_output(output);out.mkdir(parents=True,exist_ok=False);cfg=ModelConfig(**{**spec["model"],**(model_overrides or {})})
    # Both models see the same 256-pixel labels a real plate would have.
    data=Dataset(random_plate(out/"plate",samples,records=max(counts)),cache_mib=64);scales=data.fit_scales()
    tc=TrainConfig(mode="research",device="cuda",determinism="warn",amp=precision!="float32",amp_dtype=precision if precision!="float32" else "float16",
                   center_loss="gaussian_focal",separation_training=False,footprint_loss=spec["training"].get("footprint_loss","balanced"),target_cache_mib=16,host_cache_mib=64)
    torch.backends.cudnn.benchmark=False;free,total=torch.cuda.mem_get_info()
    # Our own allocator fails instead of taking the last reserved gigabyte.
    torch.cuda.set_per_process_memory_fraction(max(.01,(free-min_free_vram_mib*MIB)/total))
    model=build_model(cfg).cuda().train();pipeline=InputPipeline(data,scales,cfg,tc);rows=[];stopped=None
    for count in counts:
        ram=psutil.Process().memory_info();free,_=torch.cuda.mem_get_info()
        if ram.rss/MIB>max_ram_mib or psutil.virtual_memory().available/MIB<min_free_ram_mib:stopped="RAM limit";break
        if len(rows)>1:
            a,b=rows[-2:];slope=(b["peak_vram_reserved_mib"]-a["peak_vram_reserved_mib"])/(b["records"]-a["records"])
            need=b["peak_vram_reserved_mib"]+slope*(count-b["records"])
            if need-torch.cuda.memory_reserved()/MIB>free/MIB-min_free_vram_mib:stopped=f"next case is predicted to need {need:.0f} MiB of VRAM";break
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();load=[];passes=[];lowest_ram=lowest_vram=float("inf")
        try:
            with sampled_ram() as host:
                for _ in range(repeats+1):
                    start=time.perf_counter()
                    batch=next(iter(pipeline.batches([[{"sample":data.samples[0],"indices":list(range(count)),"transform":"r0"}]])));torch.cuda.synchronize()
                    ready=time.perf_counter();loss,_,_=forward_loss(batch,model,None,tc,torch.Generator());loss.backward();torch.cuda.synchronize()
                    done=time.perf_counter();load.append(ready-start);passes.append(done-ready);finite=bool(torch.isfinite(loss))
                    lowest_vram=min(lowest_vram,torch.cuda.mem_get_info()[0]/MIB);lowest_ram=min(lowest_ram,psutil.virtual_memory().available/MIB)
                    model.zero_grad(set_to_none=True);del batch,loss
        except torch.OutOfMemoryError:
            stopped=f"{count} records do not fit in the allowed VRAM";break
        rows.append({"records":count,"first_pass_s":passes[0],"forward_backward_s":float(np.median(passes[1:])),"loading_s":float(np.median(load[1:])),"finite":finite,
                     "peak_vram_allocated_mib":torch.cuda.max_memory_allocated()/MIB,"peak_vram_reserved_mib":torch.cuda.max_memory_reserved()/MIB,"lowest_free_vram_mib":lowest_vram,
                     "peak_process_ram_mib":host["peak_sampled_mib"],"process_commit_mib":getattr(psutil.Process().memory_info(),"private",0)/MIB,"lowest_free_ram_mib":lowest_ram})
        print(name,precision,json.dumps(rows[-1]),flush=True)
        busy=other_gpu_programs()
        if busy:stopped=f"another program started using the GPU: {busy}";break
        if lowest_vram<min_free_vram_mib or lowest_ram<min_free_ram_mib or host["peak_sampled_mib"]>max_ram_mib:stopped="memory became tight";break
    result={"scope":"random signals; cost only; no weight updates; not accuracy","model":name,"precision":precision,"samples":samples,"device":torch.cuda.get_device_name(),
            "torch":torch.__version__,"parameters":sum(p.numel() for p in model.parameters()),"model_config":spec["model"],"model_overrides":model_overrides or {},"rows":rows,"stopped":stopped}
    save_json(out/"costs.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True,type=Path);p.add_argument("--output",required=True,type=Path);p.add_argument("--records",type=int,nargs="+",default=[10,50,100,280])
    p.add_argument("--precision",choices=["float32","bfloat16"],default="float32");p.add_argument("--samples",type=int,default=1750);p.add_argument("--overrides",type=json.loads,default={})
    a=p.parse_args();r=measure(a.config.stem,json.loads(a.config.read_text()),a.records,a.output,precision=a.precision,samples=a.samples,model_overrides=a.overrides)
    print("stopped:",r["stopped"])
