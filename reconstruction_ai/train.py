"""Streaming, explicitly bounded AI training; no simulation or adaptive policy."""
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import psutil
import torch

from .audit import BASE, sha
from .data import Dataset, get_scale
from .model import MaskedWavePretrainer, ModelConfig, Reconstructor, masked_loss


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

    def __post_init__(self):
        if self.mode not in ("debug", "research") or self.stage not in ("target", "ssl", "surrogate"):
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


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def checkpoint(path, model, optimizer, config, scales, provenance, step, generator, history):
    payload = {"model_config": asdict(model.config), "model": model.state_dict(),
               "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "train_config": asdict(config), "scales": scales, "provenance": provenance,
               "step": step, "torch_rng": torch.get_rng_state(), "subset_rng": generator.bit_generator.state,
               "history": history}
    # New run directories and exclusive files prevent replacing earlier results.
    with Path(path).open("xb") as f:
        torch.save(payload, f)


def load_checkpoint(path, device="cpu"):
    obj = torch.load(path, map_location=device, weights_only=True)
    model = Reconstructor(ModelConfig(**obj["model_config"])).to(device)
    model.load_state_dict(obj["model"], strict=True)
    model.eval()
    return model, obj


def compatible(sample, stage):
    if stage == "target":
        return sample["damage_kind"] == "material_loss" and bool(set(sample.get("labels", {})) & {"depth_mm", "footprint", "center"})
    if stage == "surrogate":
        return sample["damage_kind"] == "surrogate" and "surrogate_center" in sample.get("labels", {})
    return sample["damage_kind"] == "surrogate"


def train(manifest, output, model_config=ModelConfig(), config=TrainConfig(), init_encoder=None):
    """One independently sampled group/subset per update keeps memory bounded.

    Group and task strata are sampled equally, followed by a recording within
    the group. Source pretraining is a separate stage. Target fine-tuning never
    mixes abundant magnet examples into the scarce depth updates.
    """
    start = time.perf_counter()
    dataset = Dataset(manifest)
    train_samples = [s for s in dataset.select("train") if compatible(s, config.stage)]
    validation = [s for s in dataset.select("validation") if compatible(s, config.stage)]
    if not train_samples or not validation:
        raise ValueError("need compatible independent training AND validation groups")
    if config.mode == "research" and any(s["validation_status"] == "plumbing_only" for s in train_samples+validation):
        raise ValueError("research runs refuse plumbing fixtures")
    seed_all(config.seed)
    torch.set_num_threads(1)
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
        scales = dataset.fit_scales()
    finally:
        dataset.samples = original
    if psutil.virtual_memory().available/1024**2 < config.min_free_ram_mib:
        raise MemoryError("insufficient currently available RAM for the AI run")
    model = Reconstructor(model_config).to(config.device)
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
    optimized = model
    pretrainer = None
    if config.stage == "ssl":
        times = {s["n_time"] for s in train_samples+validation}
        if len(times) != 1:
            raise ValueError("SSL run requires one time-length bucket")
        pretrainer = MaskedWavePretrainer(model.encoder, model_config.embedding, next(iter(times))).to(config.device)
        optimized = pretrainer
    optimizer = torch.optim.AdamW(optimized.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    groups = {}
    for s in train_samples:
        # Equal task strata prevent dense localization labels overwhelming depth.
        stratum = "depth" if "depth_mm" in s.get("labels", {}) else "footprint" if "footprint" in s.get("labels", {}) else "location"
        groups.setdefault(stratum, {}).setdefault(s["group_id"], []).append(s)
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
                  "initial_encoder_sha256": init_sha, "fixture_only": config.mode == "debug",
                  "pretraining_groups": sorted(used_groups) if init_encoder is not None else [],
                  "pretraining_geometry_ids": sorted(used_geometry) if init_encoder is not None else [],
                  "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                               "numpy": np.__version__, "device": config.device}}
    save_json(output / "config.json", {"model": asdict(model_config), "training": asdict(config), "provenance": provenance})
    best, stale, history, peak_rss, stop_reason = float("inf"), 0, [], 0., "max_steps"
    gen = torch.Generator().manual_seed(config.seed)

    def guard():
        nonlocal peak_rss
        rss = psutil.Process().memory_info().rss / 1024**2
        peak_rss = max(rss, peak_rss)
        if rss > config.max_rss_mib or psutil.virtual_memory().available / 1024**2 < config.min_free_ram_mib:
            raise MemoryError("AI resource bound exceeded; no simulation process is touched")
        if time.perf_counter()-start > config.max_seconds:
            raise TimeoutError("AI wall-time bound exceeded")

    def loss_for(s, indices, training=False, local_gen=None):
        observation = {k: v.to(config.device) for k, v in dataset.observe(s, indices, get_scale(scales, s)).items()}
        if pretrainer is not None:
            loss = pretrainer(observation["signals"][0], local_gen or gen)
            return loss, {"masked_waveform_mse": loss}
        labels = {k: tuple(v.to(config.device) for v in values) for k, values in dataset.labels(s, shapes).items()}
        return masked_loss(model(observation), labels, observation["thickness_mm"])

    with (output / "history.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, config.max_steps+1):
            guard()
            stratum = rng.choice(sorted(groups))
            grouped = groups[stratum]
            group = rng.choice(sorted(grouped))
            sample = grouped[group][int(rng.integers(len(grouped[group])))]
            available = sum(r["valid"] for r in sample["records"])
            if available < config.min_measurements:
                raise ValueError("specimen has fewer than declared minimum measurements")
            count = int(rng.integers(config.min_measurements, min(config.max_measurements, available)+1))
            indices = dataset.indices(sample, count, int(rng.integers(2**31)))
            optimized.train()
            optimizer.zero_grad(set_to_none=True)
            loss, terms = loss_for(sample, indices, True)
            if not torch.isfinite(loss) or not loss.requires_grad or not terms:
                raise ValueError("nonfinite loss or no valid supervision")
            loss.backward()
            grads = [p.grad for p in optimized.parameters() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):
                raise ValueError("missing or nonfinite gradients")
            torch.nn.utils.clip_grad_norm_(optimized.parameters(), 1.)
            optimizer.step()
            row = {"step": step, "training_loss": float(loss.detach()), "terms": {k: float(v.detach()) for k,v in terms.items()},
                   "sample_id": sample["id"], "measurements": count, "indices": indices.tolist(), "elapsed_s": time.perf_counter()-start}
            if step % config.validation_interval == 0 or step == config.max_steps:
                optimized.eval()
                vals = {}
                with torch.no_grad():
                    for s in validation:
                        guard()
                        indices = dataset.indices(s, config.validation_budget, 7919)
                        val, _ = loss_for(s, indices, local_gen=torch.Generator().manual_seed(7919))
                        if not torch.isfinite(val):
                            raise ValueError("nonfinite validation loss")
                        vals.setdefault(s["group_id"], []).append(float(val))
                score = float(np.mean([np.mean(v) for v in vals.values()]))
                row["validation_loss"] = score
                row["validation_group_losses"] = {k: float(np.mean(v)) for k,v in vals.items()}
                if score < best:
                    best, stale = score, 0
                    # Versioned files retain unfavorable outcomes and prior bests.
                    checkpoint(output / f"best-{step:06d}.pt", model, optimizer, config, scales, provenance, step, rng, history+[row])
                else:
                    stale += 1
            guard()
            row["rss_mib"] = psutil.Process().memory_info().rss / 1024**2
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            history.append(row)
            if stale >= config.patience:
                stop_reason = "early_stopping"
                break
        checkpoint(output / "last.pt", model, optimizer, config, scales, provenance, step, rng, history)
    if pretrainer is not None:
        with (output / "ssl-decoder.pt").open("xb") as f:
            torch.save(pretrainer.state_dict(), f)
    summary = {"updates": step, "stop_reason": stop_reason, "elapsed_s": time.perf_counter()-start,
               "peak_sampled_rss_mib": peak_rss, "best_validation_loss": best,
               "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2 if config.device == "cuda" else 0.,
               "accuracy_claim": "none; debug checks are plumbing only" if config.mode == "debug" else "requires held-out evaluation"}
    save_json(output / "summary.json", summary)
    return model, summary
