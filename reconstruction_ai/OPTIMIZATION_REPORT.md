# Reconstruction correctness and H100 preparation

This work continues `4584815354660370fa79ad7a8f033cfd70e74470` on `research/ai-reconstruction-v2`, exclusively in its existing `.worktrees/ai-reconstruction-v2/reconstruction_ai/` directory. The original baseline, overall accuracy architecture and all seven training methods remain. No other worktree, simulator, adaptive selector, shared dependency, source dataset or historical evidence was modified. No full training, new simulation, cloud operation or expensive GPU workload was executed.

The target is the user's stated H100 with 81 GB VRAM and 251 GB host RAM. That allocation was **not accessed or verified**. This AI environment has CPU-only PyTorch; GPU compatibility, dispatched kernels, actual H100 utilization/fit and speed remain unmeasured. Configurations and explicit bounded GPU commands are prepared below. No reconstruction-accuracy improvement is claimed.

## Correctness findings and fixes

The inference model remains **4,770,897 parameters**. `accuracy_version: 2` selects corrected framing/pooling execution while retaining the waveform/complex-STFT, 8/16/32 attention, ResUNet and global/local quantitative design. Versions 0/1 remain checkpoint compatibility modes, and `architecture: baseline` remains the original independent network. Older checkpoint prediction regressions pass. Version changes are not silently applied to old checkpoints or presented as exact continuation across changed code.

| Finding | Implemented correction |
| --- | --- |
| Travel windows depended on the largest time range in a batch, including other records/null tokens | Each ordered token carries its actual per-record patch support width. Bandwidth uses that token's duration and excitation, independently of other records, offsets or padding. |
| Partial last patches and arbitrary temporal resizing shifted physical arrivals | Patch clocks use real sample centers and valid sample counts, including a one-sample tail. Learned token centroids remain inside their own bins. |
| Projected STFT frames were resized by array length | Spectral features are sampled at actual patch centers using frame centers `j × hop`. Only explicit zero extension at the recording boundary supplies the final STFT window; no recording is cropped, resampled or replaced. |
| Float32 absolute time origins could lose nanosecond-scale differences | Dataset observations now carry float64 `clock_s` and version-2 packet delays. Attention works in record-relative time, subtracting delay/origin in float64 before combining with travel offsets. DAS uses the precise clock and subtracts the origin before adding path time. |
| Different sample intervals give different physical Hz meanings to the same FFT bin | A version-2 training stage requires a common sample interval, within a tight representation tolerance. Different durations are supported; different rates need reviewed separate stages/explicit encoder adaptation. Evaluation, full-model transfer and active-pool scoring check the trained rate. There is no implicit waveform resampling. |
| Patch SSL bypassed the learned attentive pooling | Both global/local pooled memories now receive small hidden-sample statistic reconstruction objectives through a shared six-output SSL-only decoder. Tests confirm nonzero gradients on pooling scores and projection for sufficiently long recordings. |
| Unknown instance IDs could feed NaNs into target morphology | Invalid IDs are masked before neighborhood reductions; unknown neighborhoods remain unsupervised. |
| Repeats/subsets could unevenly weight temperature fitting across budgets | Temperature NLL is now averaged hierarchically by independent group, budget, recording/subset and known pixel. Repeating an identical subset within one budget does not change its relative budget weight. |

The STFT time convention follows [PyTorch's documented frame centers](https://docs.pytorch.org/docs/2.15/generated/torch.stft.html). A common physical sampling interval makes fixed FFT-bin indices interpretable in Hz within a stage; arbitrary materials, observables, sampling rates or damage mechanisms are still not interchangeable. Frequency context, reviewed material/domain conditioning and compatibility groups remain mandatory. Manual observations lacking `clock_s` fall back to their explicit context clock and therefore inherit that context's precision; production `Dataset.observe` preserves the source precision.

SSL still masks raw samples **before** convolution, FFT and amplitude summaries. The pooled targets use only hidden real samples: signed mean, RMS and signed extreme, with explicit validity. The main masked ordered-patch waveform decoder remains. The extra pooling decoder is length-independent and is discarded at inference. Short one-patch-per-token fixtures cannot identify attention-score weights; the nonzero-gradient test deliberately uses 4,096 samples. Source pretraining remains a controlled representation-transfer experiment, not a claim that magnet scattering supplies thinning depth.

## Bounded data and preprocessing reuse

`VerifiedArrays` caches immutable NPY values under declared SHA-256, resolved path and file identity (device/inode/size/mtime/ctime). On a stable file, a successful verification is reused rather than rehashing every epoch. File-identity changes invalidate the entry and trigger verification; changes during hash/load raise. Cached arrays are read-only. This is an **immutable-dataset session contract**, not protection against an adversary preserving all filesystem identity metadata. Resume still binds the manifest, code, group IDs and frozen scales; source files must remain immutable.

Array, physics and derived-target caches have explicit payload-byte and item limits. Verification metadata and lock stripes are bounded. Cache eviction only causes recomputation; it cannot change the selected input subset or label validity. Counters record hits, misses, payload bytes and hash checks. Limits describe cached payloads; Python metadata, temporary normalization/FFT buffers, pinned queues, model tensors and libraries require additional RAM, captured by the separate process-RSS guard. A cache ceiling does not mean that amount is reserved or fully utilized.

Physics reuse is **per acquired measurement**, keyed by waveform/baseline references, frozen amplitude scale, actual action/geometry/clock, physical assumptions and model/map settings. Float64 DAS/RAPID contributions are combined using the current acquired subset's per-pixel/global coverage denominators. A full-scan map is never reused for a sparse subset. Tests compare direct and cached results within `atol=1e-7, rtol=1e-6`, including poisoned unavailable channels. The original algorithms, baseline requirements and missing-metadata policy remain. Caching is used in training/validation and optional evaluation/calibration.

Boundary masks, known-neighborhood/coarse validity and signed-distance targets are prepared on CPU and reused by label references, symmetry transform, physical plate dimensions and reference grid. Distance targets now use actual rectangular plate spacing, normalized by its diagonal. Only complete binary mixed foreground/background footprints supply them; partial, soft or missing labels do not become healthy zero targets. Prepared supervision flags remove repeated GPU-to-CPU validity decisions without removing mask-aware losses or input validation. Targets remain separate from reconstruction inputs.

`InputPipeline` plans all specimen IDs, acquired subsets and supported symmetry transforms for **one optimizer update** in the parent. CPU workers do no sampling, model computation or augmentation RNG draws. Ordered, bounded thread workers load/normalize/prepare microbatches; SciPy/NumPy work can proceed in parallel without CUDA multiprocessing/fork hazards. Workers/queues are currently scoped to a planned optimizer update, so thread startup remains overhead to profile on real workloads. Caches persist across updates. The staging estimate checks full waveform/scratch size before reading; explicit byte bounds are checked again after specimen/microbatch preparation. A failed bound raises instead of shortening the trace.

On CUDA, background workers pin the actual collated batch. A separate copy stream uses nonblocking transfers, waits before consumption, tracks GPU allocator streams and retains pinned sources until transfers complete, including interrupted consumption and initial-copy failure. This follows [PyTorch's asynchronous-transfer/lifetime guidance](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html). Pinned buffers are bounded by the staging queue. CPU cleanup tests exercise stream ownership with mocks; actual CUDA overlap and exceptional behavior remain unverified here.

## True batching, precision and compute

Multiple compatible specimens now share model forward passes. Buckets require the same trace length and reference grid; heterogeneous durations/grids go into distinct exact buckets rather than silent time padding, resampling or ground-truth coarsening. Unavailable records are spatially padded/masked as before, and version 2 encodes only acquired records. Padding NaNs cannot enter waveform/amplitude/FFT computation. A verified index/mask check guards the fast acquired-record path.

Each specimen retains its own known-task/region loss normalization. Batch loss is the mean of those specimen objectives; it is not a pooled Dice or label-count-weighted objective that lets a fully labeled specimen dominate partial supervision. Gradient accumulation averages microbatch objectives before one unscale/clip/optimizer/scheduler update. Tests compare batch loss and gradients against individual specimen evaluation, with absent depth supervision. Compatible materials/domains still require reviewed semantics and frozen domain scales. Different sample intervals are deliberately not jointly mixed into a fixed-Hz spectral stage.

ROI proposals are still deterministic detached center/footprint proposals without true labels. Version 2 transfers the proposal planes together, uses CPU plate/count metadata where already available, then batches local attention, crops and residual decoding across all selected ROIs. Accumulation back into each plate uses per-plate reductions rather than a new atomic scatter. Nonzero-refinement tests match batched versus individual plate outputs within `atol=3e-6, rtol=3e-5`. Global fallback, physical-depth identities, footprint/seam heads and coverage reporting remain.

Waveform convolutions, spectral projections and TCN processing can now use configured BF16 autocast; complex FFT, statistics/clock computations, ROI interpolation, physical distributions and losses retain appropriate FP32/FP64 arithmetic. This does not assert numerical identity to FP32. Source arrays and all recording samples remain intact. Selective encoder checkpointing is controlled by `accuracy_checkpoint_min_samples`; short traces avoid unnecessary checkpointing while long traces retain bounded activation storage. Encoder record chunk and spatial query chunk are configurable.

Attention shares a broadcast physics mask across heads, retaining every acquired token. `attention_backend` selects `auto`, `math`, `flash` or `efficient` through [PyTorch SDPA dispatch](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html). `auto` permits a supported fallback; forcing an unsupported masked kernel raises rather than dropping physics, measurements or precision requirements. No FlashAttention/other kernel dispatch or H100 speed is asserted without a GPU profile. Strict CUDA reproducibility remains unsupported for the full accuracy path; the recorded `warn` policy is retained. Exact CPU resume passes; GPU resume tolerances still need measurement.

Reporting consolidates scalar transfers per update. Prepared label support avoids repeated synchronization in loss branches, and tensor validation uses asynchronous CUDA assertions. GPU ROI selection, finite-update checks, serialization and accurate timing still require synchronization; this is not claimed to be a synchronization-free graph.

## Recovery, evaluation and calibration

`checkpoint_interval` publishes versioned `step-XXXXXX.pt` files atomically after completed optimizer updates, in addition to best/final checkpoints. Histories, model/optimizer/scheduler/scaler, all RNGs, selected groups, SSL decoder/mask state and early stopping remain recoverable. Prefetch is exhausted before publication and never draws a future update's RNG. Cache contents are reproducible derived state, so they are rebuilt instead of checkpointed. A worker-enabled, batched, accumulated run resumed from a periodic checkpoint with **bitwise identical CPU parameters and matching loss**.

Logs record every specimen/subset/augmentation/domain, effective exposures, unique groups this update, task/term support counts, cache statistics, throughput and memory. Multiple views of one plate are not counted as independent specimens. `effective_specimens_per_update` is an exposure count; the authoritative per-specimen records and unique-group field distinguish repetition. Checkpoint frequency increases disk use; versioned evidence is not silently deleted.

Validation uses exact buckets and batched forward passes across the declared budgets while retaining per-group/per-budget losses and selection rules. There is no automatic reduction of validation groups, skipped unfavorable cases or test-driven tuning. Users must choose a defensible validation interval for their exposure budget.

Evaluation supports `--device cuda`, explicit precision, RAM/physics caches and `--no-plots`. Predictions/maps, validity, JSONL metrics and failure receipts remain saved; optional figure suppression only avoids rendering overhead. GPU evaluation currently processes one case/budget at a time; training validation is batched. Model checkpoint weights move to GPU while optimizer/provenance/RNG payloads remain on CPU. Output maps share one D2H transfer instead of one per head. Timings explicitly cover H2D + model + D2H with CUDA synchronization; per-row CUDA peaks are cumulative since evaluation reset, not isolated per-case peaks.

Temperature fitting vectorizes the bounded known-pixel objective and can fit its one scalar on the selected GPU. The eight-million-known-pixel limit is retained. Probability/depth artifacts now bind inference precision/device as well as checkpoint/pass/budget lineage. Sampling interval checks bind them to physically compatible input framing. TF32 is disabled for explicit GPU FP32 evaluation. Separate probability-A, depth-interval-B and test-C groups/geometries remain required. Changing precision/device requires new calibration; fitting on a test set remains forbidden. Conditional depth and expected loss remain distinct and coherent for both local/global predictions.

All existing reconstruction metrics and scientific protections remain. Numeric/cache/batching tests are software evidence, **not physical calibration or accuracy**. A unimodal conditional Beta, interacting defects, size/depth identifiability, unknown coupling and sim-to-real shift remain research limits.

## H100 configuration and deferred recommendations

The updated `configs/accuracy-h100-pcie.json` targets the stated 81-GB/251-GB hardware with version 2, BF16, four specimens/microbatch, four accumulated microbatches (16 exposures/update), four CPU loading workers and four queued CPU batches. It uses eight-record encoder chunks, 128 spatial-query chunks, checkpointing for traces of at least 4,096 samples, 16-GiB array/8-GiB physics/1-GiB target payload ceilings and 1,024-MiB staging bounds. Individual caches also have item limits; payload ceilings are not promised occupancy. Parent/worker temporaries and pinned queues add to this, so RSS is checked separately.

Configured process ceilings are 100,000 MiB host RSS, 72,000 MiB allocated CUDA memory, 76,000 MiB reserved CUDA memory and at least 4,096 MiB free VRAM. These are stop thresholds, **not measured requirements, reservations or proof of fit**. A single operation can OOM before a between-operation guard. Current free allocation and other processes must be checked before launch. These settings are not a local 8-GB GPU configuration. No allocation, pod or other user's process was started/stopped/changed.

The CPU target template selects version 2 with smaller caches. The two-update H100 pilot uses one specimen/update, one selected training group, explicit 100-record inputs and a 300-second guard; it writes a recoverable checkpoint each update. Use a bounded independent validation manifest and actual available acquisitions. All configurations remain **unexecuted research templates**, not selected optimal schedules. Accumulation/batching changes exposure per update: match exposures, groups, seeds, budget subsets and selection criteria in comparisons, not optimizer steps alone.

The seven methods remain: patch SSL, masked multi-task learning, acquired-only physics, guarded symmetry, compatible multi-fidelity/domain stages, recommendation-only data active learning and regularization. Measurement-budget curriculum, hard-example sampling, new sim-to-real amplitude/noise augmentation and multimode path conditioning were assessed and deferred. There is no qualified corpus or measured noise/mode/coupling model to justify them; amplitude jitter can erase depth evidence, hard mining can overfit sparse labels, and guessed multimode velocities can mislead attention. Existing balanced specimen/task/domain sampling and uniform supported budgets provide controls. Revisit those methods with reviewed data and independent ablations, not invented physical parameters or new simulations in this task.

## Actual tests and measurements

Final evidence is `evidence/optimization-final-delivery/report.json` and `tests.txt`: **110 tests discovered, 108 passed, zero failures/errors, two CUDA-only tests skipped**. Total verification/profiling/audit took about **50.12 seconds**. CPU PyTorch reports no CUDA build/device. No GPU probe or research training was executed.

The initial `optimization-debug-v1` run retained one legacy clock-validation error; the old permutation test correctly caught validating unused new metadata in an older model. Gating precise clocks to version 2 fixed it. That failed run and every later successful tag remain unchanged. Stream ownership, constructor-failure cleanup and profiling failure receipts were additionally tested; profiling exceptions preserve partial measurements and mark the result failed.

New tests cover sample/STFT clocks including a one-sample tail and large absolute origins, per-record window independence, common-Hz guards, attentive-pooling SSL gradients, hash reuse/mutation/read-only cache/eviction, direct-versus-cached acquired physics, physical rectangular SDF spacing, unknown-ID masks, heterogeneous-duration SSL buckets, task-balanced batched loss/gradient equivalence, batched nonzero ROI equivalence, periodic checkpoint replay with workers, precision-bound calibration, budget weighting, math-versus-auto attention, map collection and asynchronous-source cleanup. Previous baseline, symmetry, multi-fidelity, active-learning, partial-label, uncertainty and metric regressions remain.

Single-thread CPU observations from the final tag:

| Probe | Actual measurement and scope |
| --- | --- |
| Full native 256 model, one random fixture case with two 512-sample records | 1.039 s forward / 1.869 s backward; finite gradients, zero optimizer updates. Approximately 0.344 fixture forward+backward cases/s by that single observation. Not production latency. |
| One archived numerical voltage channel, 65,537 samples, same encoder | 0.157 s forward / 0.165 s backward, 64 global/128 local tokens; source SHA unchanged. Encoder timing only, profile-only RMS and known missing-baseline placeholder. |
| Host preparation of two timing-only copied archival-channel cases (two records each) | Process-cache cold 0.04178 s (47.87 fixture cases/s), warm 0.01815 s (110.22 fixture cases/s). No extra hash checks on warm pass: 12 before/after. Cached signal maximum difference **0.0**. |
| CPU BF16 versus FP32 on a small random untrained model | Maximum expected-depth difference **0.00883 mm**, difference RMSE **0.00257 mm**. This is numerical sensitivity, **not depth-estimation error or CUDA equivalence**. |
| RAM sampled every 5 ms over CPU probes | Peak sampled process RSS about **1,020 MiB**; about 5,364 MiB RAM free before the full-model probe. This is sampled RSS, not exact peak RAM or required H100 host memory. |
| Actual GPU throughput / allocated VRAM / reserved VRAM | **Unmeasured**, recorded as unavailable/null. GPU BF16, prefetch overlap, dispatched kernels, fit, numerical differences and replay remain unverified. |

The host data-flow cases are duplicate-channel plumbing cases, not independent physical specimens. Their geometry/labels are fixtures without waveform/defect correspondence; they never establish training labels or accuracy. OS disk caches were uncontrolled. Earlier tags show different single-invocation times; no stable end-to-end or H100 speedup is claimed. The actual-length profile uses the unchanged archived source and does not load it into accepted training. No full-model 100×65k H100 workload was run.

## Later commands; not executed

Run inside the AI worktree with an AI-only environment. Qualify/freeze waveform/label correspondence, compatibility, sample interval, physical metadata and independent splits first. Labels need a common reference grid at least as fine as the chosen output. Do not install GPU dependencies into the simulator's environment.

```powershell
# CPU correctness/profile/integrity repetition; preserve prior tags.
python -B -m reconstruction_ai.verify_optimization --tag another-fresh-check

# On an ALREADY authorized/checked GPU allocation only: a bounded random
# cost probe, not a simulation or trained-accuracy experiment. Start small.
python -B -m reconstruction_ai.verify_optimization --tag h100-bounded-profile --gpu-profile --records 5 --samples 65537 --specimens 1

# Two-update genuine-data pilot: requires the stated actual acquisition count
# and one independent validation group in a bounded manifest view.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/pilot/manifest.json --config reconstruction_ai/configs/accuracy-h100-pilot.json --output reconstruction_ai/runs/h100-pilot

# Full training LATER, only after acceptance, actual memory/throughput/numeric
# profiling and reviewed batch/exposure/validation budgets.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/accuracy-h100-pcie.json --output reconstruction_ai/runs/h100-target

# Recover from a fully published periodic checkpoint into a NEW segment.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/accuracy-h100-pcie.json --resume reconstruction_ai/runs/h100-target/step-000100.pt --output reconstruction_ai/runs/h100-resumed

# GPU evaluation example. Calibrate independent A/B pools with the SAME
# device/precision settings before using their artifacts on test-C.
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/test-C/manifest.json --checkpoint reconstruction_ai/runs/h100-target/best-000100.pt --device cuda --precision bfloat16 --cache-mib 4096 --physics-cache-mib 2048 --no-plots --budgets 5 10 25 50 100 full --output reconstruction_ai/runs/h100-test-C
python -B -m reconstruction_ai.audit check
```

Replace checkpoint names with actual validation-selected artifacts. The evaluation command without interval artifacts intentionally reports uncalibrated predictive moments; use the existing independent probability-A/interval-B procedure with matching device/precision flags to obtain coverage results. `--no-plots` keeps maps/metrics; default evaluation still creates figures. CUDA cost profiling records actual peak allocated/reserved memory and timing if available, but its random inputs cannot certify real-data fit or accuracy. Increase measurement/specimen dimensions only after reviewing the preceding measured headroom, RAM and runtime; do not infer fit from parameter count alone.

## Files and protection

Added: `storage.py`, `targets.py`, `pipeline.py`, `performance.py`, `verify_optimization.py`, `tests/test_optimization.py`, this report and fresh optimization evidence tags.

Modified: `model.py`, `information.py`, `accuracy.py`, `accuracy_context.py`, `accuracy_loss.py`, `data.py`, `physics.py`, `train.py`, `runtime.py`, `evaluate.py`, `probability_calibration.py`, `active_learning.py`, `__main__.py`, the three accuracy target/H100/pilot JSONs, `README.md`, `DEVELOPMENT_REPORT.md` and `DATASETS.md`. No files were deleted. Shared dependencies and existing simulation/adaptive code were not changed.

The repeated audit verifies all **1,389 original protected files** remain byte/tree-identical, all modifications are AI-local, and there are no protected simulation imports. All **22 inventoried numerical source files** and every earlier evidence file remain unchanged. Existing branches/worktrees are preserved. This content/provenance check does not claim a rerun of simulation accuracy or performance benchmarks.
