"""Bounded ordered CPU workers, true specimen batches and optional CUDA prefetch.

The parent plans complete optimizer updates. Workers never sample or touch GPU
models. No future-update RNG is consumed by prefetch/checkpoint publication.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
import torch

from .augmentation import transform_sample,transform_labels
from .data import collate,get_scale
from .physics import attach_physics,attach_cached_physics
from .accuracy_context import attach_accuracy_context
from .storage import BoundedCache,payload_bytes
from .runtime import PlannedMemoryLimit
from .targets import prepare_targets


def tree_map(value,function,keep_host=False):
    if isinstance(value,torch.Tensor):return value if keep_host else function(value)
    if isinstance(value,dict):return {k:tree_map(v,function,keep_host or k.endswith("_cpu")) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(tree_map(v,function,keep_host) for v in value)
    if isinstance(value,list):return [tree_map(v,function,keep_host) for v in value]
    return value


def ordered_map(function,items,workers,prefetch):
    if workers==0:
        for item in items:yield function(item)
        return
    iterator=iter(items)
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="traxis-ai-load") as executor:
        pending=deque()
        def submit():
            try:pending.append(executor.submit(function,next(iterator)))
            except StopIteration:pass
        for _ in range(prefetch):submit()
        while pending:
            future=pending.popleft();value=future.result();submit();yield value


class InputPipeline:
    def __init__(self,dataset,scales,model_config,training_config):
        self.dataset=dataset;self.scales=scales;self.model_config=model_config;self.config=training_config
        self.physics=BoundedCache(training_config.physics_cache_mib)
        self.targets=BoundedCache(training_config.target_cache_mib)

    def prepare(self,plan):
        original=plan["sample"];sample=original;indices=plan["indices"];transform=plan["transform"]
        if transform!="r0":
            sample,inverse,_=transform_sample(original,transform);indices=[int(inverse[i]) for i in indices]
        # Conservative signal-stack/normalization scratch estimate before any
        # waveform allocation; never truncate the recording to fit staging.
        if 3*len(indices)*2*sample["n_time"]*4>self.config.prefetch_mib*1024**2:
            raise PlannedMemoryLimit("planned full waveforms exceed the staging scratch estimate; reduce specimen batch/record count deliberately or raise the reviewed memory bound")
        observation=self.dataset.observe(sample,indices,get_scale(self.scales,original))
        metadata={"sample_id":original["id"],"group_id":original["group_id"],"domain":original["domain"],
                  "measurements":len(indices),"indices":indices,"augmentation":transform,"planned_indices":plan["indices"],"budget":plan.get("budget")}
        if self.config.stage=="ssl":
            labels={};aux={};status={"enabled":False,"reason":"waveform-only SSL"};reference=None
        else:
            if self.config.physics_cache_mib:
                observation,status=attach_cached_physics(observation,sample,[sample["records"][i] for i in indices],self.model_config,self.physics)
            else:observation,status=attach_physics(observation,sample,self.model_config)
            observation=attach_accuracy_context(observation,sample,self.model_config)
            labels=transform_labels(self.dataset.labels(original),transform)
            reference=next(iter(labels.values()))[0].shape[-2:] if labels else (self.model_config.output_size,)*2
            key=json.dumps({"labels":original.get("labels",{}),"transform":transform,"plate":original["plate_m"],"reference":list(reference)},sort_keys=True)
            aux=self.targets.compute(key,lambda:prepare_targets(labels,original["plate_m"],self.config.center_sigma_mm if self.config.center_loss=="gaussian_focal" else None))
            observation["plate_xy_cpu"]=torch.tensor([sample["plate_m"][:2]],dtype=torch.float64)
        metadata.update(physics=status,reference_grid=list(reference) if reference else None,native_grid=[self.model_config.output_size]*2)
        value={"observation":observation,"labels":labels,"aux":aux,"metadata":metadata,"reference":reference}
        size=payload_bytes(value)
        if size>self.config.prefetch_mib*1024**2:raise PlannedMemoryLimit("one prepared specimen exceeds the configured prefetch payload bound")
        return value

    @staticmethod
    def pack(items):
        # Keep heterogeneous traces/reference grids in distinct exact buckets;
        # never pad time, resample waveforms, coarsen truth or drop a specimen.
        buckets={}
        for item in items:
            key=(item["observation"]["signals"].shape[-1],tuple(item["reference"] or ()))
            buckets.setdefault(key,[]).append(item)
        return {"buckets":[{"observation":collate([i["observation"] for i in members]),
                            "items":[{k:v for k,v in item.items() if k!="observation"} for item in members],"reference":members[0]["reference"]}
                           for members in buckets.values()],"metadata":[i["metadata"] for i in items],"specimens":len(items)}

    def prepare_micro(self,plans):
        value=self.pack([self.prepare(plan) for plan in plans])
        if payload_bytes(value)>self.config.prefetch_mib*1024**2:raise PlannedMemoryLimit("prepared microbatch exceeds configured staging payload bound")
        if self.config.device=="cuda" and self.config.async_prefetch:
            # Pin in the CPU worker after collation, including the actual
            # padded batch allocation. No duplicate waveform H2D copy.
            value=tree_map(value,lambda t:t.pin_memory() if t.device.type=="cpu" else t)
        return value

    def batches(self,plans):
        batches=ordered_map(self.prepare_micro,plans,self.config.data_workers,self.config.prefetch_batches)
        if self.config.device=="cuda" and self.config.async_prefetch:
            batches=CUDAPrefetch(batches,self.config.prefetch_mib)
        else:
            batches=(tree_map(batch,lambda t:t.to(self.config.device)) for batch in batches)
        try:yield from batches
        finally:
            if isinstance(batches,CUDAPrefetch):batches.close()

    def stats(self):
        return {"arrays":self.dataset.arrays.cache.stats(),"array_hash_checks":self.dataset.arrays.hash_checks,
                "physics":self.physics.stats(),"targets":self.targets.stats()}


class CUDAPrefetch:
    """One-batch copy stream, with pinned-source lifetime and allocator tracking."""
    def __init__(self,batches,limit_mib):
        if not torch.cuda.is_available():raise RuntimeError("CUDA prefetch needs an actual CUDA environment")
        self.iterator=iter(batches);self.stream=torch.cuda.Stream();self.retained=deque();self.limit=limit_mib*1024**2
        self.next=None
        try:self.preload()
        except BaseException:
            self.close();raise

    def preload(self):
        self.retained=deque((event,source) for event,source in self.retained if not event.query())
        try:host=next(self.iterator)
        except StopIteration:self.next=None;return
        if payload_bytes(host)>self.limit:raise PlannedMemoryLimit("prefetch batch exceeds configured host/device payload bound")
        with torch.cuda.stream(self.stream):
            self.next=tree_map(host,lambda t:t.to("cuda",non_blocking=True))
            event=torch.cuda.Event();event.record(self.stream)
        self.retained.append((event,host))

    def __iter__(self):return self

    def close(self):
        # Includes interrupted consumers: retain pinned source storage until
        # our own copy stream is complete; never synchronize another process.
        if self.stream is not None:
            self.stream.synchronize();self.retained.clear();self.next=None;self.stream=None

    def __next__(self):
        if self.next is None:
            # Do not release a pinned source until its final H2D copy finished.
            self.close();raise StopIteration
        torch.cuda.current_stream().wait_stream(self.stream)
        current=self.next
        tree_map(current,lambda t:(t.record_stream(torch.cuda.current_stream()) or t) if t.is_cuda else t)
        self.preload();return current


def forward_loss(batch,model,pretrainer,config,generator,validation=False):
    from .runtime import autocast_context
    from .grids import project_prediction
    from .accuracy_loss import accuracy_loss
    from .model import masked_loss
    total=0.;terms={};records=[];den=batch["specimens"];options=config.loss_options()
    for bucket in batch["buckets"]:
        obs=bucket["observation"]
        if pretrainer is None:
            with autocast_context(config):prediction=project_prediction(model(obs),bucket["reference"])
            prediction={k:v.float() for k,v in prediction.items()}
        for i,item in enumerate(bucket["items"]):
            if pretrainer is not None:
                gen=torch.Generator().manual_seed(7919) if validation else generator
                with autocast_context(config):loss=pretrainer(obs["signals"][i,:item["metadata"]["measurements"]],gen)
                components={"masked_waveform_mse":loss}
            else:
                one={k:v[i:i+1] for k,v in prediction.items()}
                if model.config.architecture=="accuracy":loss,components=accuracy_loss(one,item["labels"],obs["thickness_mm"][i:i+1],item["aux"],options)
                else:loss,components=masked_loss(one,item["labels"],obs["thickness_mm"][i:i+1],support=item["aux"]["support"],options=options,prepared=item["aux"])
            total=total+loss/den
            for name,value in components.items():terms[name]=terms.get(name,0.)+value/den
            records.append({**item["metadata"],"training_loss":loss.detach(),"term_names":sorted(components),
                            "supervised_tasks":sorted(name for name in item["labels"] if item["aux"]["support"].get(name))})
    return total,terms,records


def scalarize(tree):
    """One device-to-host scalar vector for update-level reporting."""
    leaves=[]
    def find(value):
        if isinstance(value,torch.Tensor):
            if value.numel()!=1:raise ValueError("scalar reporting only")
            leaves.append(value.detach().reshape(()));return None
        if isinstance(value,dict):return {k:find(v) for k,v in value.items()}
        if isinstance(value,list):return [find(v) for v in value]
        return value
    find(tree)
    if not leaves:return tree
    values=iter(torch.stack(leaves).double().cpu().tolist())
    def replace(value):
        if isinstance(value,torch.Tensor):return next(values)
        if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
        if isinstance(value,list):return [replace(v) for v in value]
        return value
    return replace(tree)
