"""Streaming, explicitly bounded AI training; no simulation or adaptive policy."""
from dataclasses import asdict, dataclass
import contextlib
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import time

import numpy as np
import psutil
import torch

from .audit import BASE, sha
from .data import Dataset, get_scale
from .model import MaskedWavePretrainer, ModelConfig, Reconstructor, build_model, masked_loss
from .physics import attach_physics
from .augmentation import sensor_permutation,transform_sample,transform_labels
from .fidelity import group_strata,validate_domains
from .grids import project_prediction
from .accuracy_context import validate_accuracy_samples,attach_accuracy_context,compatibility_signature
from .runtime import configure_runtime,autocast_context,PlannedLimit,PlannedTimeLimit,PlannedMemoryLimit
from .pipeline import InputPipeline,forward_loss,scalarize
from .objectives import LossOptions,initialize_center_bias


@dataclass(frozen=True)
class TrainConfig:
    mode: str = "debug"
    stage: str = "target"
    max_steps: int = 2
    seed: int = 2026
    lr: float = .001
    weight_decay: float = .0001
    min_measurements: int = 5
    max_measurements: int = 100
    validation_budget: int = 5
    validation_interval: int = 1
    patience: int = 10
    max_seconds: float = 60.
    max_rss_mib: float = 1536.
    min_free_ram_mib: float = 1024.
    device: str = "cpu"
    target_groups: int | None = None
    domains: tuple = ()
    balance_domains: bool = False
    symmetry: tuple = ()
    freeze_encoder_steps: int = 0
    lr_step_size: int = 0
    lr_gamma: float = .5
    amp: bool = False
    amp_dtype: str = "float16"
    determinism: str = "strict"
    accumulation_steps: int = 1
    cpu_threads: int = 1
    max_cuda_allocated_mib: float = 6000.
    min_free_cuda_mib: float = 1024.
    gradient_diagnostics: bool = False
    pretrain_kinds: tuple = ("surrogate",)
    validation_budgets: tuple = ()
    specimen_batch_size: int = 1
    data_workers: int = 0
    prefetch_batches: int = 2
    prefetch_mib: float = 1024.
    host_cache_mib: float = 0.
    physics_cache_mib: float = 0.
    target_cache_mib: float = 0.
    async_prefetch: bool = False
    checkpoint_interval: int = 0
    max_cuda_reserved_mib: float = 0.
    center_loss: str = "balanced"
    center_sigma_mm: float = 4.
    footprint_loss: str = "balanced"
    separation_training: bool = True
    memorize_samples: tuple = ()
    signal_scales: str = "single"  # or "per_frequency": separate fixed scales for full signal and change

    def loss_options(self):
        return LossOptions(self.center_loss,self.center_sigma_mm,self.footprint_loss,self.separation_training)

    def __post_init__(self):
        if self.mode not in ("debug", "research", "memorization") or self.stage not in ("target", "ssl", "surrogate"):
            raise ValueError("unknown training mode or stage")
        if self.max_steps < 1 or (self.mode == "debug" and self.max_steps > 8):
            raise ValueError("debug training is capped at eight updates")
        if not 1 <= self.min_measurements <= self.max_measurements or self.validation_budget < 1:
            raise ValueError("invalid measurement budgets")
        if min(self.validation_interval, self.patience, self.max_seconds, self.max_rss_mib,
               self.min_free_ram_mib, self.lr) <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer, stopping or resource limits")
        if self.device not in ("cpu", "cuda") or (self.mode == "debug" and self.device != "cpu"):
            raise ValueError("debug checks are CPU only; select CUDA explicitly for future research")
        if self.target_groups is not None and self.target_groups < 1:
            raise ValueError("positive independent training-group budget required")
        if self.freeze_encoder_steps<0 or self.lr_step_size<0 or not 0<self.lr_gamma<=1:
            raise ValueError("invalid freeze or learning-rate schedule")
        if self.amp and self.device!="cuda": raise ValueError("AMP requires explicit CUDA research mode")
        if self.amp_dtype not in ("float16","bfloat16") or self.determinism not in ("strict","warn","off"):
            raise ValueError("invalid AMP dtype or determinism policy")
        if type(self.accumulation_steps) is not int or self.accumulation_steps<1 or type(self.cpu_threads) is not int or not 1<=self.cpu_threads<=32:
            raise ValueError("positive accumulation steps and 1-32 CPU threads required")
        if self.specimen_batch_size<1 or type(self.specimen_batch_size) is not int or type(self.data_workers) is not int or not 0<=self.data_workers<=16 or type(self.prefetch_batches) is not int or self.prefetch_batches<1:
            raise ValueError("invalid specimen batch or bounded worker/prefetch count")
        if not np.isfinite([self.host_cache_mib,self.physics_cache_mib,self.target_cache_mib,self.prefetch_mib]).all() or min(self.host_cache_mib,self.physics_cache_mib,self.target_cache_mib)<0 or self.prefetch_mib<=0 or type(self.checkpoint_interval) is not int or self.checkpoint_interval<0 or self.max_cuda_reserved_mib<0:
            raise ValueError("invalid cache/staging/checkpoint bounds")
        if self.async_prefetch and (self.device!="cuda" or self.data_workers==0):raise ValueError("asynchronous CUDA prefetch requires CUDA plus CPU loading workers")
        if self.mode=="debug" and self.max_steps*self.accumulation_steps*self.specimen_batch_size>8:raise ValueError("debug runs are capped at eight total specimen exposures")
        if self.max_cuda_allocated_mib<=0 or self.min_free_cuda_mib<=0:raise ValueError("positive CUDA memory bounds required")
        for name in ("domains","symmetry","pretrain_kinds"):
            values=getattr(self,name)
            if not isinstance(values,(tuple,list)) or any(not isinstance(x,str) or not x for x in values) or len(set(values))!=len(values):
                raise ValueError(f"{name} must be a list of distinct nonempty names")
        if not isinstance(self.validation_budgets,(tuple,list)) or any(x!="full" and (type(x) is not int or x<1) for x in self.validation_budgets):
            raise ValueError("validation_budgets must contain positive counts or full")
        self.loss_options()
        if self.signal_scales not in ("single","per_frequency"):raise ValueError("unknown signal scale mode")
        ids=self.memorize_samples
        if self.mode=="memorization":
            if not isinstance(ids,(tuple,list)) or len(ids)!=2 or len(set(ids))!=2 or any(not isinstance(x,str) or not x for x in ids):
                raise ValueError("memorization needs exactly two distinct training plate ids in memorize_samples")
            if (self.stage!="target" or self.symmetry or self.domains or self.balance_domains or self.target_groups is not None
                    or self.accumulation_steps!=1 or self.specimen_batch_size!=1 or tuple(self.validation_budgets) not in ((),("full",))):
                raise ValueError("memorization always uses both plates with every record; sampling, symmetry, batching and budget options do not apply")
        elif ids:raise ValueError("memorize_samples belongs only to the labeled memorization diagnostic")


def save_json(path, value):
    with ai_output(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def ai_output(path):
    """All authored artifacts stay inside the reconstruction-only allowlist."""
    destination = Path(path).resolve()
    if not destination.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("write outputs only inside this worktree's reconstruction_ai directory")
    return destination


def source_hashes():
    root = Path(__file__).parent
    return {p.name: sha(p) for p in sorted(root.glob("*.py"))}


def seed_all(seed,determinism="strict"):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(determinism!="off",warn_only=determinism=="warn")


def checkpoint(path, model, optimizer, config, scales, provenance, step, generator, history, *, runtime=None):
    payload = {"model_config": asdict(model.config), "model": model.state_dict(),
               "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "train_config": asdict(config), "scales": scales, "provenance": provenance,
               "step": step, "torch_rng": torch.get_rng_state(), "subset_rng": generator.bit_generator.state,
               "history": history}
    if runtime is not None: payload["runtime_v2"]=runtime
    # Publish only a completed checkpoint. Interrupted writes leave no corrupt
    # final-name file and never replace a prior checkpoint.
    path=ai_output(path)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".checkpoint-",suffix=".tmp",delete=False) as f:
            temporary=Path(f.name)
            torch.save(payload,f);f.flush();os.fsync(f.fileno())
        os.link(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def load_checkpoint(path, device="cpu",*,allow_diagnostic=False):
    # Optimizer/RNG/provenance stay on CPU for inference and transfer; only the
    # model is moved. Optimizer.load_state_dict handles device placement on resume.
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["model_config"].get("arrival_lookup"):
        raise ValueError("this model uses the arrival-time lookup: train, check and use it with python -m reconstruction_ai.large (see reconstruction_ai/large/GUIDE.md)")
    if obj.get("provenance",{}).get("diagnostic") and not allow_diagnostic:
        raise ValueError("diagnostic memorization checkpoint: trained and checked on the same plates, so it cannot be evaluated, transferred or used as a normal model")
    model = build_model(ModelConfig(**obj["model_config"])).to(device)
    model.load_state_dict(obj["model"], strict=True)
    model.eval()
    return model, obj


def compatible(sample, stage, pretrain_kinds=("surrogate",)):
    if stage == "target":
        return sample["damage_kind"] == "material_loss" and bool(set(sample.get("labels", {})) & {"depth_mm", "footprint", "center"})
    if stage == "surrogate":
        return sample["damage_kind"] in pretrain_kinds and "surrogate_center" in sample.get("labels", {})
    return sample["damage_kind"] in pretrain_kinds


def train(manifest, output, model_config=ModelConfig(), config=TrainConfig(), init_encoder=None, *, init_model=None,resume=None,stop_after=None):
    """One independently sampled group/subset per update keeps memory bounded.

    Group and task strata are sampled equally, followed by a recording within
    the group. Source pretraining is a separate stage. Target fine-tuning never
    mixes abundant magnet examples into the scarce depth updates.
    """
    if model_config.arrival_lookup:
        raise ValueError("arrival-lookup models are trained with python -m reconstruction_ai.large (see reconstruction_ai/large/GUIDE.md); this command has no lining up and no arrival times")
    start = time.perf_counter()
    dataset = Dataset(manifest,cache_mib=config.host_cache_mib)
    train_samples = [s for s in dataset.select("train") if compatible(s, config.stage,config.pretrain_kinds)]
    validation = [s for s in dataset.select("validation") if compatible(s, config.stage,config.pretrain_kinds)]
    memorizing=config.mode=="memorization"
    if memorizing:
        # Dataset splits are untouched: both plates must already be training
        # plates, and no held-out plate is read. The repeat check below uses the
        # SAME plates on purpose and is labeled as a diagnostic everywhere.
        if init_encoder is not None or init_model is not None:raise ValueError("memorization starts from random weights or its own exact resume")
        chosen={s["id"]:s for s in train_samples}
        if not set(config.memorize_samples)<=set(chosen):raise ValueError("memorization plates must be compatible specimens already in the training split")
        train_samples=[chosen[k] for k in config.memorize_samples]
        if any({"depth_mm","footprint"}-set(s.get("labels",{})) for s in train_samples):raise ValueError("memorization plates need depth and footprint labels")
        validation=list(train_samples)
    if config.domains:
        train_samples=[s for s in train_samples if s["domain"] in config.domains]
        validation=[s for s in validation if s["domain"] in config.domains]
    if config.stage=="target" and (config.balance_domains or config.domains):
        validate_domains(train_samples+validation,config.domains or sorted({s["domain"] for s in train_samples}))
    elif config.balance_domains and len({s["observable"] for s in train_samples+validation})>1:
        raise ValueError("joint waveform pretraining must use one observable; use explicit sequential encoder transfer for other observables")
    if sum(x is not None for x in (init_encoder,init_model,resume))>1:
        raise ValueError("choose encoder transfer, full-model transfer, or exact resume")
    if stop_after is not None and not 1<=stop_after<=config.max_steps: raise ValueError("invalid cooperative stop step")
    for s in train_samples:
        for transform in config.symmetry: sensor_permutation(s,transform)
    if not train_samples or not validation:
        raise ValueError("need compatible independent training AND validation groups")
    if model_config.architecture=="accuracy" or config.mode!="debug":validate_accuracy_samples(train_samples+validation,config.stage)
    if model_config.architecture=="accuracy" and model_config.accuracy_version>=2:
        rate=(train_samples+validation)[0]["dt_s"]
        if any(not np.isclose(s["dt_s"],rate,rtol=1e-9,atol=0.) for s in train_samples+validation):
            raise ValueError("one version-2 stage requires a common physical sampling interval so STFT bins share Hz; use reviewed separate stages for other sampling rates, never implicit resampling")
    if config.mode == "research" and any(s["validation_status"] == "plumbing_only" for s in train_samples+validation):
        raise ValueError("research runs refuse plumbing fixtures")
    runtime_policy=configure_runtime(config,model_config)
    seed_all(config.seed,config.determinism)
    torch.set_num_threads(config.cpu_threads)
    rng = np.random.default_rng(config.seed)
    if config.target_groups is not None:
        groups = sorted({s["group_id"] for s in train_samples})
        if config.target_groups > len(groups):
            raise ValueError("training-size budget exceeds independent groups")
        chosen = set(np.random.default_rng(config.seed).permutation(groups)[:config.target_groups])
        train_samples = [s for s in train_samples if s["group_id"] in chosen]
    # No normalization information from unused specimens in size ablations,
    # validation sets, or other stages of the transfer experiment.
    original = dataset.samples
    dataset.samples = train_samples
    try:
        scales = dataset.fit_scales(config.signal_scales)
    finally:
        dataset.samples = original
    if psutil.virtual_memory().available/1024**2 < config.min_free_ram_mib:
        raise MemoryError("insufficient currently available RAM for the AI run")
    model = build_model(model_config).to(config.device)
    # Loaded weights (full transfer/resume) replace this; encoder transfer keeps it.
    if config.center_loss=="gaussian_focal":initialize_center_bias(model)
    rng_after_target_init = torch.get_rng_state()
    init_sha = None
    if init_encoder is not None:
        if config.stage != "target":
            raise ValueError("pretrained encoder initialization is for target fine-tuning")
        initial, init_meta = load_checkpoint(init_encoder)
        used_groups = (set(init_meta["provenance"]["training_groups"]) | set(init_meta["provenance"]["validation_groups"])
                       | set(init_meta["provenance"].get("pretraining_groups", [])))
        holdouts = {s["group_id"] for s in dataset.samples if s["split"] != "train" and s["damage_kind"] == "material_loss"}
        if used_groups & holdouts:
            raise ValueError("pretraining used a held-out target specimen")
        used_geometry = (set(init_meta["provenance"]["training_geometry_ids"]) | set(init_meta["provenance"]["validation_geometry_ids"])
                         | set(init_meta["provenance"].get("pretraining_geometry_ids", [])))
        if used_geometry & {s["geometry_id"] for s in dataset.samples if s["split"] != "train" and s["damage_kind"] == "material_loss"}:
            raise ValueError("pretraining used a held-out target geometry")
        model.encoder.load_state_dict(initial.encoder.state_dict(), strict=True)
        init_sha = sha(init_encoder)
        # Loading constructs a temporary model; restore the same dropout stream
        # used by scratch runs after initialization for controlled comparisons.
        torch.set_rng_state(rng_after_target_init)
    if init_model is not None:
        initial,init_meta=load_checkpoint(init_model)
        if asdict(initial.config)!=asdict(model_config): raise ValueError("full-model transfer needs identical architecture")
        if model_config.architecture=="accuracy" and init_meta["provenance"].get("physical_compatibility")!=compatibility_signature(train_samples+validation):
            raise ValueError("full accuracy-model transfer has incompatible reviewed physical dataset semantics")
        if model_config.accuracy_version>=2 and not np.isclose(init_meta["provenance"].get("spectral_dt_s",0.),train_samples[0]["dt_s"],rtol=1e-9,atol=0.):
            raise ValueError("full-model transfer changed physical STFT sampling; use explicit encoder-only adaptation with fresh quantitative heads")
        validate_domains(train_samples+validation,sorted({s["domain"] for s in train_samples}))
        profiles=init_meta["provenance"].get("domain_profiles",[])
        wanted={(s["observable"],s["fidelity"]["compatibility_group"]) for s in train_samples+validation}
        if not profiles or {(p["observable"],p["compatibility_group"]) for p in profiles}!=wanted:
            raise ValueError("full-model transfer has incompatible observable or audited fidelity group")
        used_groups=set().union(*(set(init_meta["provenance"].get(k,[])) for k in ("training_groups","validation_groups","pretraining_groups")))
        used_geometry=set().union(*(set(init_meta["provenance"].get(k,[])) for k in ("training_geometry_ids","validation_geometry_ids","pretraining_geometry_ids")))
        target_domains={s["domain"] for s in train_samples+validation}
        if used_groups & {s["group_id"] for s in dataset.samples if s["split"]!="train" and s["domain"] in target_domains} or used_geometry & {s["geometry_id"] for s in dataset.samples if s["split"]!="train" and s["domain"] in target_domains}:
            raise ValueError("full-model pretraining used target holdouts")
        model.load_state_dict(initial.state_dict(),strict=True)
        init_sha=sha(init_model);torch.set_rng_state(rng_after_target_init)
    optimized = model
    pretrainer = None
    if config.stage == "ssl":
        times = {s["n_time"] for s in train_samples+validation}
        if len(times) != 1 and model_config.architecture!="accuracy":
            raise ValueError("SSL run requires one time-length bucket")
        if model_config.architecture=="accuracy":
            from .accuracy import PatchPretrainer
            pretrainer=PatchPretrainer(model.encoder,model_config).to(config.device)
        else:pretrainer = MaskedWavePretrainer(model.encoder, model_config.embedding, next(iter(times))).to(config.device)
        optimized = pretrainer
    optimizer = torch.optim.AdamW(optimized.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,config.lr_step_size,config.lr_gamma) if config.lr_step_size else None
    scaler=torch.amp.GradScaler("cuda",enabled=config.amp and config.amp_dtype=="float16")
    groups=group_strata(train_samples,config.balance_domains)
    shapes = (model_config.output_size, model_config.output_size)
    output = ai_output(output)
    if output.exists():
        raise FileExistsError("use a fresh run directory; previous results are preserved")
    output.mkdir(parents=True)
    provenance = {"manifest_sha256": sha(manifest), "base_simulator_commit": BASE,
                  "source_sha256": source_hashes(), "training_groups": sorted({s["group_id"] for s in train_samples}),
                  "validation_groups": sorted({s["group_id"] for s in validation}),
                  "training_geometry_ids": sorted({s["geometry_id"] for s in train_samples}),
                  "validation_geometry_ids": sorted({s["geometry_id"] for s in validation}),
                  "initial_encoder_sha256": init_sha, "fixture_only": config.mode == "debug" or (memorizing and any(s["validation_status"]=="plumbing_only" for s in train_samples)),
                  "pretraining_groups": sorted(used_groups) if init_sha is not None else [],
                  "pretraining_geometry_ids": sorted(used_geometry) if init_sha is not None else [],
                  "domain_profiles":[{"domain":s["domain"],"observable":s["observable"],
                                      "compatibility_group":s.get("fidelity",{}).get("compatibility_group"),
                                      "level":s.get("fidelity",{}).get("level")} for s in train_samples],
                  "methods":{"physics":model_config.physics_mode,"symmetry":list(config.symmetry),"balanced_domains":config.balance_domains,
                             "stage":config.stage,"masked_multitask":True,"objectives":asdict(config.loss_options()),"ssl_decoder":"patch" if model_config.architecture=="accuracy" else "dense",
                             "travel_prior":model_config.architecture=="accuracy" and model_config.physics_mode!="none" and model_config.accuracy_travel_time},
                  "architecture":model_config.architecture,"validation_budgets":list(config.validation_budgets),
                  "spectral_dt_s":train_samples[0]["dt_s"] if model_config.architecture=="accuracy" and model_config.accuracy_version>=2 else None,
                  "physical_compatibility":compatibility_signature(train_samples+validation) if model_config.architecture=="accuracy" or config.mode!="debug" else None,
                  "runtime_policy":runtime_policy,
                  "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                               "numpy": np.__version__, "device": config.device}}
    if memorizing:
        provenance.update(diagnostic="memorization",memorized_sample_ids=list(config.memorize_samples),validation_budgets=["full"],
                          validation_meaning="the SAME plates with every record; this is not validation evidence")
    best, stale, history, peak_rss, stop_reason = float("inf"), 0, [], 0., "max_steps"
    updates_per_step=len(train_samples) if memorizing else config.accumulation_steps
    pending=None
    gen = torch.Generator().manual_seed(config.seed)
    start_step=0
    if resume is not None:
        _,restored=load_checkpoint(resume,config.device,allow_diagnostic=memorizing)
        runtime=restored.get("runtime_v2")
        if runtime is None: raise ValueError("legacy checkpoint has no exact-resume state; use explicit transfer instead")
        old=dict(restored["train_config"]);new=asdict(config)
        for key in ("max_seconds","max_rss_mib","min_free_ram_mib","max_cuda_allocated_mib","min_free_cuda_mib","max_cuda_reserved_mib","prefetch_mib"):
            old.pop(key,None);new.pop(key,None)
        # JSON list/tuple normalization preserves configuration semantics.
        if json.dumps(old,sort_keys=True)!=json.dumps(new,sort_keys=True) or restored["model_config"]!=asdict(model_config):
            raise ValueError("exact resume requires the same model, schedule and training configuration")
        if restored["provenance"]["manifest_sha256"]!=sha(manifest) or restored["provenance"]["source_sha256"]!=source_hashes():
            raise ValueError("resume dataset/source changed")
        if runtime["training_ids"]!=[s["id"] for s in train_samples] or restored["scales"]!=scales:
            raise ValueError("resume sampler/normalization changed")
        model.load_state_dict(restored["model"],strict=True)
        if pretrainer is not None: pretrainer.load_state_dict(runtime["optimized"],strict=True)
        optimizer.load_state_dict(restored["optimizer"])
        if scheduler is not None: scheduler.load_state_dict(runtime["scheduler"])
        scaler.load_state_dict(runtime["scaler"])
        rng.bit_generator.state=restored["subset_rng"]
        gen.set_state(runtime["mask_rng"].cpu())
        torch.set_rng_state(restored["torch_rng"].cpu())
        if runtime["cuda_rng"] is not None: torch.cuda.set_rng_state_all([s.cpu() for s in runtime["cuda_rng"]])
        random.setstate(runtime["python_rng"])
        npstate=runtime["numpy_rng"]
        np.random.set_state((npstate[0],np.array(npstate[1],dtype=np.uint32),npstate[2],npstate[3],npstate[4]))
        best,stale=runtime["best"],runtime["stale"]
        start_step=restored["step"];history=list(restored["history"])
        provenance=restored["provenance"]
        pending=runtime.get("pending_row")
        if pending is None and (start_step>=config.max_steps or stale>=config.patience): raise ValueError("checkpoint is already complete/early-stopped")
    save_json(output / "config.json", {"model": asdict(model_config), "training": asdict(config), "provenance": provenance,
                                        "resume_checkpoint_sha256":sha(resume) if resume is not None else None})

    def runtime_state():
        state=np.random.get_state()
        return {"best":best,"stale":stale,"mask_rng":gen.get_state(),"python_rng":random.getstate(),
                "numpy_rng":[state[0],state[1].tolist(),state[2],state[3],state[4]],
                "cuda_rng":torch.cuda.get_rng_state_all() if config.device=="cuda" else None,
                "scheduler":scheduler.state_dict() if scheduler is not None else None,"scaler":scaler.state_dict(),
                "optimized":pretrainer.state_dict() if pretrainer is not None else None,
                "training_ids":[s["id"] for s in train_samples]}

    def boundary(step,pending=None):
        """Everything besides weights/optimizer that defines a completed update."""
        return {"step":step,"torch":torch.get_rng_state(),"subset":rng.bit_generator.state,
                "runtime":{**runtime_state(),**({"pending_row":pending} if pending is not None else {})}}

    def guard():
        nonlocal peak_rss
        rss = psutil.Process().memory_info().rss / 1024**2
        peak_rss = max(rss, peak_rss)
        if rss > config.max_rss_mib or psutil.virtual_memory().available / 1024**2 < config.min_free_ram_mib:
            raise PlannedMemoryLimit("AI resource bound exceeded; no simulation process is touched")
        if config.device=="cuda":
            free,_=torch.cuda.mem_get_info()
            if free/1024**2<config.min_free_cuda_mib or torch.cuda.max_memory_allocated()/1024**2>config.max_cuda_allocated_mib:
                raise PlannedMemoryLimit("AI CUDA memory bound exceeded; no other process or pod is changed")
            if config.max_cuda_reserved_mib and torch.cuda.max_memory_reserved()/1024**2>config.max_cuda_reserved_mib:raise PlannedMemoryLimit("AI reserved CUDA memory bound exceeded")
        if time.perf_counter()-start > config.max_seconds:
            raise PlannedTimeLimit("AI wall-time bound exceeded")

    use_pipeline=memorizing or model_config.accuracy_version>=2 or config.specimen_batch_size>1 or config.data_workers>0 or bool(config.host_cache_mib or config.physics_cache_mib or config.target_cache_mib) or config.loss_options()!=LossOptions()
    input_pipeline=InputPipeline(dataset,scales,model_config,config) if use_pipeline else None
    last_input={}
    def loss_for(s, indices, training=False, local_gen=None):
        if input_pipeline is not None:
            transform=str(rng.choice(("r0",*config.symmetry))) if training and config.symmetry else "r0"
            batch=next(iter(input_pipeline.batches([[{"sample":s,"indices":list(indices),"transform":transform}]])))
            value,parts,records=forward_loss(batch,model,pretrainer,config,local_gen or gen,validation=not training)
            last_input.update(transform=transform,physics=records[0]["physics"],native_grid=list(shapes),reference_grid=records[0]["reference_grid"])
            return value,parts
        transform="r0"
        public=s
        if training and config.symmetry:
            transform=str(rng.choice(("r0",*config.symmetry)))
            public,inverse,_=transform_sample(s,transform)
            indices=[int(inverse[i]) for i in indices]
        observation=dataset.observe(public,indices,get_scale(scales,s))
        if pretrainer is None:
            observation,status=attach_physics(observation,public,model_config)
            observation=attach_accuracy_context(observation,public,model_config)
        else:status={"enabled":False,"reason":"waveform-only SSL; physics inputs are not fabricated or used"}
        observation={k:v.to(config.device) for k,v in observation.items()}
        last_input.update(transform=transform,physics=status)
        if pretrainer is not None:
            with autocast_context(config):loss = pretrainer(observation["signals"][0], local_gen or gen)
            return loss, {"masked_waveform_mse": loss}
        labels=transform_labels(dataset.labels(s),transform)
        labels = {k: tuple(v.to(config.device) for v in values) for k, values in labels.items()}
        reference=next(iter(labels.values()))[0].shape[-2:] if labels else shapes
        last_input["native_grid"]=list(shapes);last_input["reference_grid"]=list(reference)
        with autocast_context(config):predicted=project_prediction(model(observation),reference)
        # Keep probability, Beta likelihood, boundary and depth losses FP32.
        predicted={k:v.float() for k,v in predicted.items()}
        if model_config.architecture=="accuracy":
            from .accuracy_loss import accuracy_loss
            return accuracy_loss(predicted,labels,observation["thickness_mm"])
        return masked_loss(predicted, labels, observation["thickness_mm"])

    def finish(step,row,log):
        """Validation, best/periodic checkpoints and logging for one completed update.

        Weights are not changed here, so an interrupted check can be repeated
        exactly after resume from the saved pending row.
        """
        nonlocal best,stale
        if step % config.validation_interval == 0 or step == config.max_steps:
            optimized.eval()
            vals = {}
            budget_vals={}
            with torch.no_grad():
                budgets=("full",) if memorizing else config.validation_budgets or (config.validation_budget,)
                if input_pipeline is not None:
                    cases=[]
                    for s in validation:
                        for budget in budgets:
                            if budget!="full" and budget>sum(r["valid"] for r in s["records"]):raise ValueError("declared validation budget exceeds available measurements")
                            cases.append({"sample":s,"indices":dataset.indices(s,budget,7919).tolist(),"transform":"r0","budget":str(budget)})
                    batches=[cases[i:i+config.specimen_batch_size] for i in range(0,len(cases),config.specimen_batch_size)]
                    # Closing stops loader threads before any interrupted-state save.
                    with contextlib.closing(input_pipeline.batches(batches)) as stream:
                        for prepared in stream:
                            guard();val,_,records=forward_loss(prepared,model,pretrainer,config,gen,validation=True)
                            if not torch.isfinite(val):raise ValueError("nonfinite validation loss")
                            for record in scalarize(records):
                                value=record["training_loss"];gid=record["group_id"]
                                vals.setdefault(gid,[]).append(value)
                                budget_vals.setdefault(record["budget"],{}).setdefault(gid,[]).append(value)
                else:
                    for s in validation:
                        guard()
                        for budget in budgets:
                            if budget!="full" and budget>sum(r["valid"] for r in s["records"]):
                                raise ValueError("declared validation budget exceeds available measurements; configure representative supported budgets")
                            indices = dataset.indices(s, budget, 7919)
                            val, _ = loss_for(s, indices, local_gen=torch.Generator().manual_seed(7919))
                            if not torch.isfinite(val):raise ValueError("nonfinite validation loss")
                            vals.setdefault(s["group_id"], []).append(float(val))
                            budget_vals.setdefault(str(budget),{}).setdefault(s["group_id"],[]).append(float(val))
            score = float(np.mean([np.mean(v) for v in vals.values()]))
            row["validation_loss"] = score
            row["validation_group_losses"] = {k: float(np.mean(v)) for k,v in vals.items()}
            row["validation_budget_losses"]={k:float(np.mean([np.mean(v) for v in groups.values()])) for k,groups in budget_vals.items()}
            if score < best:
                best, stale = score, 0
                # Versioned files retain unfavorable outcomes and prior bests.
                checkpoint(output / f"best-{step:06d}.pt", model, optimizer, config, scales, provenance, step, rng, history+[row],runtime=runtime_state())
            else:
                stale += 1
        row["rss_mib"] = psutil.Process().memory_info().rss / 1024**2
        log.write(json.dumps(row, allow_nan=False)+"\n")
        log.flush()
        history.append(row)
        if config.checkpoint_interval and step%config.checkpoint_interval==0:
            checkpoint(output/f"step-{step:06d}.pt",model,optimizer,config,scales,provenance,step,rng,history,runtime=runtime_state())

    with (output / "history.jsonl").open("x", encoding="utf-8") as log:
        for old_row in history: log.write(json.dumps(old_row,allow_nan=False)+"\n")
        try:
            step=start_step;completed=boundary(step);prepared_batches=None;limit_message=None
            if pending is not None:
                finish(step,pending,log);completed=boundary(step)
                if stale>=config.patience:stop_reason="early_stopping"
            for step in range(start_step+1, (start_step if stop_reason=="early_stopping" else config.max_steps)+1):
                guard()
                optimized.train()
                if config.stage!="ssl":
                    for p in model.encoder.parameters(): p.requires_grad_(step>config.freeze_encoder_steps)
                optimizer.zero_grad(set_to_none=True)
                microbatches=[];mean_loss=0.;mean_terms={};term_counts={};diagnostics={}
                prepared_batches=None
                if input_pipeline is not None:
                    plans=[]
                    if memorizing:plans=[[{"sample":s,"indices":[i for i,r in enumerate(s["records"]) if r["valid"]],"transform":"r0"}] for s in train_samples]
                    for _ in range(0 if memorizing else updates_per_step):
                        group_plans=[]
                        for _ in range(config.specimen_batch_size):
                            strata=sorted(groups)
                            if config.balance_domains:
                                domain=str(rng.choice(sorted({s["domain"] for s in train_samples})))
                                strata=[k for k in strata if k.rsplit(":",1)[0]==domain]
                            grouped=groups[rng.choice(strata)];members=grouped[rng.choice(sorted(grouped))]
                            sample=members[int(rng.integers(len(members)))];available=sum(r["valid"] for r in sample["records"])
                            if available<config.min_measurements:raise ValueError("specimen has fewer than declared minimum measurements")
                            count=int(rng.integers(config.min_measurements,min(config.max_measurements,available)+1))
                            indices=dataset.indices(sample,count,int(rng.integers(2**31)))
                            transform=str(rng.choice(("r0",*config.symmetry))) if config.symmetry else "r0"
                            group_plans.append({"sample":sample,"indices":indices.tolist(),"transform":transform})
                        plans.append(group_plans)
                    prepared_batches=iter(input_pipeline.batches(plans))
                for micro in range(updates_per_step):
                    guard()
                    if prepared_batches is not None:
                        loss,terms,records=forward_loss(next(prepared_batches),model,pretrainer,config,gen)
                        last=records[-1];sample={"id":last["sample_id"],"domain":last["domain"],"group_id":last["group_id"]}
                        count=last["measurements"];indices=np.array(last["indices"])
                        last_input.update(transform=last["augmentation"],physics=last["physics"],native_grid=last["native_grid"],reference_grid=last["reference_grid"])
                    else:
                        available_strata=sorted(groups)
                        if config.balance_domains:
                            domain=str(rng.choice(sorted({s["domain"] for s in train_samples})))
                            available_strata=[k for k in available_strata if k.rsplit(":",1)[0]==domain]
                        stratum = rng.choice(available_strata);grouped = groups[stratum]
                        group = rng.choice(sorted(grouped));sample = grouped[group][int(rng.integers(len(grouped[group])))]
                        available = sum(r["valid"] for r in sample["records"])
                        if available < config.min_measurements:raise ValueError("specimen has fewer than declared minimum measurements")
                        count = int(rng.integers(config.min_measurements, min(config.max_measurements, available)+1))
                        indices = dataset.indices(sample, count, int(rng.integers(2**31)))
                        loss, terms = loss_for(sample, indices, True)
                    if not torch.isfinite(loss) or not loss.requires_grad or not terms:raise ValueError("nonfinite loss or no valid supervision")
                    if config.gradient_diagnostics and config.stage!="ssl":
                        params=[p for p in model.encoder.parameters() if p.requires_grad]
                        vectors={k:torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p,g in zip(params,torch.autograd.grad(v,params,retain_graph=True,allow_unused=True))])
                                 for k,v in terms.items()} if params else {}
                        for a,va in vectors.items():
                            for b,vb in vectors.items():
                                if a<b and va.numel()==vb.numel():diagnostics[f"micro{micro}:"+a+":"+b]=float(torch.nn.functional.cosine_similarity(va,vb,dim=0).detach())
                    scaler.scale(loss/updates_per_step).backward()
                    mean_loss+=loss.detach().double()/updates_per_step
                    for name,value in terms.items():
                        mean_terms[name]=mean_terms.get(name,0.)+value.detach().double()/updates_per_step
                        term_counts[name]=term_counts.get(name,0)+1
                    microbatches.append({"sample_id":sample["id"],"group_id":sample["group_id"],"domain":sample["domain"],"measurements":count,
                                         "indices":indices.tolist(),"training_loss":loss.detach(),"augmentation":last_input["transform"],"physics":last_input["physics"],
                                         **({"specimens":records} if prepared_batches is not None else {})})
                if prepared_batches is not None:
                    # Exhaust copy/worker iterators before snapshotting RNG/state.
                    try:next(prepared_batches);raise RuntimeError("unexpected prefetched microbatch")
                    except StopIteration:pass
                scaler.unscale_(optimizer)
                grads = [p.grad for p in optimized.parameters() if p.grad is not None]
                if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                    raise ValueError("missing or nonfinite gradients")
                torch.nn.utils.clip_grad_norm_(optimized.parameters(), 1.)
                scaler.step(optimizer);scaler.update()
                if scheduler is not None: scheduler.step()
                row = {"step": step, "training_loss": mean_loss, "terms":mean_terms,"term_microbatch_counts":term_counts,
                       "sample_id": sample["id"],"domain":sample["domain"], "measurements": count, "indices": indices.tolist(), "elapsed_s": time.perf_counter()-start,
                       "augmentation":last_input["transform"],"physics":last_input["physics"],"learning_rate":optimizer.param_groups[0]["lr"],"gradient_cosines":diagnostics}
                row["microbatches"]=microbatches;row["effective_specimens_per_update"]=updates_per_step*config.specimen_batch_size
                row["unique_groups_this_update"]=len({record["group_id"] for microbatch in microbatches for record in microbatch.get("specimens",[microbatch])})
                if input_pipeline is not None:
                    counts={}
                    for microbatch in microbatches:
                        for record in microbatch["specimens"]:
                            for name in record["term_names"]:counts[name]=counts.get(name,0)+1
                    row["term_specimen_counts"]=counts
                row=scalarize(row)
                if config.stage!="ssl":row["grid"]={"native":last_input["native_grid"],"reference":last_input["reference_grid"]}
                # From here on this update is complete and safe to save.
                completed=boundary(step,row)
                finish(step,row,log)
                completed=boundary(step)
                if stale >= config.patience:
                    stop_reason = "early_stopping"
                    break
                if stop_after is not None and step>=stop_after:
                    stop_reason="cooperative_interruption";break
        except PlannedLimit as limit:
            # Nothing new completed: keep the original failure and the older file.
            if completed["step"]==start_step:raise
            stop_reason,limit_message=limit.reason,str(limit)
            step=completed["step"]
            if prepared_batches is not None:prepared_batches.close()
            optimizer.zero_grad(set_to_none=True)
            # Discard random draws made by the unfinished update.
            torch.set_rng_state(completed["torch"]);rng.bit_generator.state=completed["subset"]
        checkpoint(output / "last.pt", model, optimizer, config, scales, provenance, step, rng, history,runtime=completed["runtime"])
    if pretrainer is not None:
        with (output / "ssl-decoder.pt").open("xb") as f:
            torch.save(pretrainer.state_dict(), f)
    summary = {"updates": step,"updates_this_segment":step-start_step, "stop_reason": stop_reason, "limit_message":limit_message, "pending_check":"pending_row" in completed["runtime"], "elapsed_s": time.perf_counter()-start,
               "specimen_exposures_this_segment":(step-start_step)*updates_per_step*config.specimen_batch_size,
               "specimens_per_second":(step-start_step)*updates_per_step*config.specimen_batch_size/(time.perf_counter()-start),
               "peak_sampled_rss_mib": peak_rss, "best_validation_loss": best if np.isfinite(best) else None,
               "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2 if config.device == "cuda" else 0.,
               "cuda_peak_reserved_mib":torch.cuda.max_memory_reserved()/1024**2 if config.device=="cuda" else None,
               "pipeline":input_pipeline.stats() if input_pipeline is not None else None,
               "accuracy_claim": "none; memorization diagnostic: training and checking use the same plates" if memorizing else "none; debug checks are plumbing only" if config.mode == "debug" else "requires held-out evaluation"}
    save_json(output / "summary.json", summary)
    return model, summary
