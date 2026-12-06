"""Bounded redesign verification; no full training, simulators or GPU jobs."""
import argparse
import io
import json
from pathlib import Path
import time
import unittest

import numpy as np
import psutil
import torch

from .accuracy_context import attach_accuracy_context
from .audit import ROOT,check,git,sha
from .model import ModelConfig,build_model
from .train import save_json,source_hashes


def profile(config=None):
    free=psutil.virtual_memory().available/1024**2
    if free<2048:return {"executed":False,"reason":"less than 2 GiB currently available RAM","available_ram_mib":free}
    torch.set_num_threads(1);torch.manual_seed(2026)
    cfg=config or ModelConfig(architecture="accuracy",output_size=256,accuracy_checkpoint=True)
    model=build_model(cfg);count=sum(p.numel() for p in model.parameters())
    # Bound planning: model/Adam/grad ~16 bytes/parameter (<80 MiB),
    # high-resolution decoder/ROI tensors and CPU libraries need additional
    # workspace. Reserve 1 GiB incremental for this two-short-record probe;
    # this is not a production 100-record/65k-sample memory certificate.
    obs={"signals":torch.randn(1,2,2,512),"context":torch.tensor([[[0,0,1,1,.1,1.,0.,.5,.5,3.,0.],[1,1,0,0,.1,1.,0.,.5,.5,3.,0.]]]),
         "observed":torch.ones(1,2,dtype=torch.bool),"thickness_mm":torch.tensor([3.])}
    sample={"domain_type":"fixture","observable":"arbitrary","material":"random fixture","material_properties":{}}
    obs=attach_accuracy_context(obs,sample,cfg)
    process=psutil.Process();before=process.memory_info().rss/1024**2
    begin=time.perf_counter();out=model(obs);forward=time.perf_counter()-begin
    middle=process.memory_info().rss/1024**2
    begin=time.perf_counter();(out["depth_mm"].square().mean()+out["conditional_depth_mm"].mean()).backward();backward=time.perf_counter()-begin
    finite=all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    result={"executed":True,"parameters":count,"accuracy_version":cfg.accuracy_version,"output_shape":list(out["depth_mm"].shape),"records":2,"time_samples":512,
            "forward_s":forward,"backward_s":backward,"sampled_rss_before_mib":before,"sampled_rss_forward_mib":middle,
            "sampled_rss_backward_mib":process.memory_info().rss/1024**2,"available_ram_before_mib":free,
            "finite_gradients":finite,"optimizer_updates":0,"scope":"full intended 256-grid model on random inputs, not reconstruction accuracy"}
    model.zero_grad(set_to_none=True);del out,obs
    source=ROOT.parent.parent/"outputs/runpod-results/lts-six-frequency-20261124T211750130998Z/lts-005/normal-broadband/100khz/waveforms.npz"
    if source.exists() and psutil.virtual_memory().available/1024**2>1536:
        before_sha=sha(source)
        with np.load(source,allow_pickle=False) as f:
            voltage=np.asarray(f["voltage_v"][:,0],float)
        if len(voltage)>100000:raise MemoryError("recorded encoder profile exceeds declared sample bound")
        rms=float(np.sqrt(np.mean(voltage**2))) or 1.
        wave=torch.tensor(np.stack([voltage/rms,np.zeros_like(voltage)]).astype(np.float32))[None]
        begin=time.perf_counter();global_tokens,local_tokens=model.encoder(wave);a=time.perf_counter()-begin
        begin=time.perf_counter();global_tokens.square().mean().backward();b=time.perf_counter()-begin
        if sha(source)!=before_sha:raise RuntimeError("recorded waveform source changed")
        result["actual_length_encoder"]={"samples":len(voltage),"global_tokens":global_tokens.shape[1],"local_tokens":local_tokens.shape[1],
                                           "forward_s":a,"backward_s":b,"sampled_rss_mib":process.memory_info().rss/1024**2,
                                           "source_sha256":before_sha,"source_unchanged":True,
                                           "scope":"one archived numerical voltage channel; absent healthy baseline gives zero residual placeholder for timing only"}
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--tag",default="accuracy-final");parser.add_argument("--profile-only",action="store_true");a=parser.parse_args()
    if not a.tag or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in a.tag):raise ValueError("simple fresh evidence tag required")
    root=ROOT/"reconstruction_ai";out=root/"evidence"/a.tag
    if out.exists():raise FileExistsError("preserve prior evidence")
    if a.profile_only:
        out.mkdir();result=profile();save_json(out/"profile.json",result);print(json.dumps(result,indent=2));return
    previous={str(p.relative_to(root)):sha(p) for p in (root/"evidence").rglob("*") if p.is_file()}
    out.mkdir();stream=io.StringIO();start=time.perf_counter()
    suite=unittest.defaultTestLoader.discover(str(root/"tests"))
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/"tests.txt").write_text(stream.getvalue())
    measured=profile() if result.wasSuccessful() else {"executed":False,"reason":"tests failed; no larger probe"}
    protected=check(json.loads((root/"evidence/protected-before.json").read_text()))
    changed=[p for p,digest in previous.items() if sha(root/p)!=digest]
    sources=json.loads((root/"evidence/local-data-inventory.json").read_text())["sources"]
    changed_data=[item["path"] for item in sources if sha(item["path"])!=item["sha256"]]
    report={"base":"000007c","branch":git("branch","--show-current").decode().strip(),"tests":result.testsRun,
            "failures":len(result.failures),"errors":len(result.errors),"skipped":[str(x[0]) for x in result.skipped],
            "profile":measured,"elapsed_s":time.perf_counter()-start,"protected":protected,"changed_previous_evidence":changed,
            "inventoried_source_files":len(sources),"changed_inventoried_data":changed_data,
            "source_sha256":source_hashes(),"full_training":False,"simulation_invoked":False,"gpu_used":False,
            "passed":result.wasSuccessful() and protected["passed"] and not changed and not changed_data}
    save_json(out/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="source_sha256"},indent=2))
    if not report["passed"]:print(stream.getvalue());raise SystemExit(1)


if __name__=="__main__":main()
