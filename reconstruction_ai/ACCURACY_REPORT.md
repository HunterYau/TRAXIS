# Accuracy-focused reconstruction redesign

This work continues `000007cb642b1871acc14fcfa3c8cadf41056607` on the existing `research/ai-reconstruction-v2` branch, in `.worktrees/ai-reconstruction-v2`. No new branch, merge, simulator invocation, adaptive measurement-selection development, full training, GPU workload or cloud operation was needed. Every change is inside `reconstruction_ai/`; other worktrees were not accessed. Earlier Phase 1/2 reports and evidence remain historical records.

The deliverable is a functional research implementation with bounded software verification. **Its reconstruction accuracy and improvement over the baseline have not been demonstrated.** No compatible public archive or independent target-depth corpus was newly accepted. Architecture choices are scientifically motivated starting points, not experimentally optimized settings.

## One new model, with the original baseline retained

`build_model(ModelConfig(...))` dispatches to `AccuracyReconstructor` when `architecture: accuracy`; `Reconstructor` remains the independent compact baseline. Missing architecture fields in older checkpoint configurations default to the baseline. Its encoder, decoder and original state-dictionary names/shapes remain available. Loading an accuracy configuration through the baseline constructor is rejected rather than misidentifying weights. Earlier checkpoint-prediction regression tests still pass.

The intended 256-grid configuration has **4,701,520 trainable parameters**. Inference uses only acquired waveforms, their legitimate baseline residuals and documented metadata. It requires no forward physics solve.

| Stage | Implemented design and purpose |
| --- | --- |
| Waveform processing | Four stride-one convolution branches (kernels 3/7/15/31), ordered raw patches of 16 samples and residual gated TCN blocks with dilations 1/2/4/8/16 retain sample detail and broader temporal context. There is no inherited stride-32 encoder. |
| Time-frequency processing | Hann-window complex STFT at 128/512/4096 samples, hop one-quarter window, keeps real and imaginary coefficients of both input channels. Learned spectral projections align with the temporal patch stream. No magnitude-only or rendered-image conversion discards phase. FFT arithmetic stays float32 under optional downstream AMP. |
| Waveform memory | 64 ordered global tokens and 128 local tokens per acquired record, plus time/frequency, TX/RX geometry, thickness and material/domain conditioning. Short fixtures use only the available patch count; they do not fabricate 64 distinct time cells. |
| Spatial inversion | Geometry-aware cross-attention at 8×8, 16×16 and 32×32, passing the previous spatial representation to the next. Every valid acquired token remains available at every level. Query chunks of 64 bound attention working tensors; record chunks and activation checkpointing reduce encoder activation storage. |
| Physics guidance | Existing acquired-only DAS/RAPID evidence and coverage channels enter a full-resolution residual image encoder. Optional soft travel-time and phase-path biases use documented per-frequency single-mode group/phase velocities. Learned finite biases assist attention without excluding other paths. |
| Spatial reconstruction | Native-resolution ResUNet encoder/decoder with residual blocks, full-resolution coordinate/physics skips, and waveform features injected at all three deep scales. Default output is 256×256; 128 and other supported power-of-two grids can be configured. |
| Quantitative tasks | Independent residual feature heads predict footprint, conditional Beta depth parameters, true center, surrogate center, conditional remaining thickness, boundary and instance-separation seam. Depth, footprint and uncertainty remain spatially associated. |
| Global-to-local | Up to four predicted center maxima propose regions of extent 0.2 of the plate axes. Separate local attention uses the retained 128-token waveform memory. Local 64×64 residual refinements blend into the global logits. Proposals never use ground truth; the global output is retained and directly footprint-supervised. No proposal or `roi_count: 0` gives the global fallback. |

The local residual output is zero-initialized: its final projection learns first, and deeper local features receive nonzero reconstruction gradients as that projection learns. There is no separate expensive crop model or inference-time optimization. The ROI count limits refinements, not the number of defects representable by the global map. Weak centers, plate edges or more than four defects can reduce local refinement coverage. A larger tensor does not establish finer physical resolution.

These techniques follow established ideas: residual/dilated temporal models from [TCN](https://arxiv.org/abs/1803.01271) and [WaveNet](https://arxiv.org/abs/1609.03499), unordered measurement aggregation motivated by [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html), waveform-to-property inversion exemplified by [OpenFWI/InversionNet](https://github.com/lanl/OpenFWI), and multi-scale residual segmentation from [ResUNet](https://arxiv.org/abs/1711.10684). [WaveDL](https://github.com/ductho-le/WaveDL) is a useful waveform-learning reference, not a verified matching PZT checkpoint. [Guided-wave full-waveform inversion](https://www.sciencedirect.com/science/article/pii/S0963869524001063) and [global/local guided-wave imaging](https://www.sciencedirect.com/science/article/abs/pii/S0963869522001529) motivate quantitative physics and local refinement. This implementation does not copy their complete systems, claim their results, or perform iterative FWI. Existing [DAS/RAPID references](https://doi.org/10.1088/0964-1726/23/7/075007) and assumptions remain in the Phase 2 report. No external backbone, pretrained weights or new core dependency was installed.

## Physical predictions and objectives

The distinction between conditional physical depth and expected material loss is explicit:

* `conditional_depth_mm = E[D | defect]`, bounded by the plate thickness `h` through Beta parameters.
* `depth_mm` and `material_loss_mm = P(defect) × E[D | defect]`, appropriate for a soft whole-plate loss map and expected volume.
* `conditional_remaining_thickness_mm = h − E[D | defect]`; `remaining_thickness_mm = h − E[loss]`.
* `remaining_head_mm` is a separately supervised conditional prediction, with a depth/thickness consistency penalty. The exported primary thickness maps use the coherent identities above.

Detected-component depth and matched depth error now use the **conditional** map. A hand case with probability 0.6 and physical depth 2 mm correctly reports 2 mm for a detected defect, rather than 1.2 mm. The soft expected loss stays 1.2 mm. Whole-plate and true-defect-region expected-map errors are still recorded separately. Historical component-depth results must not be silently compared with the corrected statistic; rows name it explicitly.

`accuracy_loss.py` combines masked proper footprint BCE, auxiliary soft Dice, known-neighborhood boundary BCE, true/surrogate center losses, balanced expected-loss regression, conditional positive-depth regression and Beta likelihood, independent remaining-head supervision/consistency, two area-averaged reconstruction scales, and optional instance-ID seam supervision. Missing labels never become zero labels. Boundaries require a fully known local neighborhood; plate padding is unknown. Coarse targets require fully known cells. Location-only/magnet data cannot supervise depth. The global footprint auxiliary loss preserves useful fallback supervision even when local proposals miss a defect. Weights are explicit initial choices in this module; they were not selected on test results.

Instance extraction retains the existing connected-component control and optional center-seeded physical-distance geodesic method. The new seam map adds a soft propagation cost without deleting footprint pixels. True seams are supervised only from valid explicit instance IDs. A union mask cannot reveal touching true instance identities. Thresholds, minimum physical seed separation and extraction mode must be fixed using validation data; center/seam heads cannot guarantee separation of indistinguishable scattering.

## Reused sample-efficient methods

All seven training methods remain usable through the existing infrastructure:

| Method | Integration |
| --- | --- |
| Self-supervised pretraining | A small per-token masked-patch decoder replaces the accuracy model's full-waveform dense decoder. Raw samples are masked **before both** convolution and STFT, preventing leakage through hidden spectral content. Loss covers only hidden real samples, excluding padded tails. Decoder size is independent of recording length. The baseline's original pretrainer remains independent. |
| Masked multi-task learning | Task/group-balanced sampling and validity-aware objectives retain scarce genuine depth supervision alongside partial location/footprint labels. Independent task heads reduce direct feature conflict; shared-encoder conflict remains possible and gradient diagnostics remain available. |
| Physics guidance | DAS/RAPID retain acquired-only preprocessing, real baseline requirements and coverage/missingness channels. `physics_mode: none` disables maps **and travel/phase priors** for a valid guidance-off control. `accuracy_travel_time: false` separately disables those priors while leaving configured maps. |
| Symmetry | Existing reviewed sensor automorphisms transform TX/RX actions, coordinates, acquired masks, label values/validity, depth and instance IDs after group splitting. Guidance/context are built from the transformed acquired records. No augmented specimen becomes an independent group. |
| Multi-fidelity | Domain-restricted stages, training-domain scales, balanced sampling and compatible full-model fine-tuning are retained. One stage requires a reviewed physical compatibility group/observable/component. Full-model transfer checks that signature in addition to fidelity rules; encoder-only cross-domain pretraining remains an explicit negative-transfer experiment. |
| Active learning for data | Existing independent-pool uncertainty and coverage/complexity/validation-deficiency recommendations now construct the new model's context and check compatibility. Recommendations never launch simulation or choose measurement actions. |
| Regularization | AdamW, dropout, clipping, early stopping, training-only normalization, frozen-encoder options, scheduler and group-aware validation remain available. Multi-budget validation records each supported count plus an equal specimen/budget mean for selection. |

`plan` with the new base configuration prepares only scratch, SSL-transfer and surrogate-localization-transfer comparisons across the requested seeds and actual independent group counts. It does not generate a meaningless mean-pooling ablation for the accuracy network. `plan --phase2` is explicitly restricted to the compact model's architecture switches. One new architecture is implemented; no capacity search or full comparison was executed.

## Data compatibility and conditioning

All accuracy stages and all research-mode stages require:

```json
"compatibility": {
  "reviewed": true,
  "group": "an actually reviewed common acquisition/physics family",
  "source": "path or citation to the physical compatibility assessment"
},
"domain_type": "simulation",
"material_properties": {
  "density_kg_m3": 2700,
  "young_modulus_pa": 69000000000,
  "poisson_ratio": 0.33,
  "source": "replace these illustrative constants with actual source metadata"
}
```

The numbers above are **illustrations, not TRAXIS calibration**. `domain_type` is `simulation`, `experimental`, `surrogate` or debug-only `fixture`. Mechanical data require `observable_component`. Unknown material constants should be omitted: three validity flags distinguish their zero placeholders from actual values. Declared constants require provenance and basic range checks. Material conditioning contains constants/validity, observable and domain type, while acquisition geometry/thickness remain per-record context. A compatibility label is not a physical test; a reviewer must substantiate it with actual materials, supports, PZT coupling, units, excitation and damage semantics. Distinct incompatible materials/observables belong in separate stages or deliberately reviewed representation-transfer studies.

Travel-time metadata uses the Phase 2 isotropic single-mode contract: `path_model`, `assumption_source`, `wave_mode`, `velocity_source`, per-frequency `group_velocity_m_s` and explicit `packet_delay_s`. Optional `phase_velocity_m_s` additionally needs `phase_velocity_source`. No phase speed is derived from group speed. Undocumented/unsupported paths have false validity and zero bias. Frequency tables can represent dispersion across excitations; this is **not** full multimode, broadband, anisotropic dispersion compensation. DAS/RAPID still require an actually matched healthy baseline. Missing-map metadata raises by default; explicit `physics_missing: mask` records missing coverage/reasons instead. Original waveforms remain available to correct imperfect guidance.

STFT sizes, patch size and token counts must be reviewed against actual sampling frequency, bandwidth and relevant arrival separations. There is no silent resampling/truncation or guarantee that a fixed window resolves every recording. Long traces are still compressed to finite token memories. Large capacity and finer grids cannot overcome absent paths, unknown physics or non-identifiability.

## Uncertainty, calibration and reporting

Existing deep ensembles, MC dropout, physically bounded occupancy/Beta variance and group-conformal intervals remain. The new inference path additionally returns conditional depth variance, independent of the occupancy-mixture variance. For ensembles, component weights are normalized by each component's defect probability when conditioning on a defect; the conditional mean is not shrunk by occupancy. This preserves `mean expected loss = mean occupancy × conditional mixture depth` and uses the same conditional weights for variance. A known-answer two-component test verifies depth 2.6 mm and variance 1.49 mm². Conditional depth intervals and defect-region coverage/width are recorded separately from whole-plate expected-loss intervals. Conditional calibration scores use only actually known positive-depth regions and do not count healthy groups as conditional-depth specimens.

Optional temperature scaling fits **one scalar per deterministic checkpoint**, with group-balanced footprint NLL on dedicated calibration groups. It binds checkpoint hash, calibration groups/geometries and budgets. Changing occupancy recalculates expected loss, thickness and mixture variance coherently; physical conditional depth stays unchanged. Brier score and ten-bin ECE supplement Dice/IoU and calibration coverage. BCE plus Dice does not itself guarantee calibration.

When using both temperature scaling and conformal depth intervals, reserve disjoint independent **probability pool A**, **depth-interval pool B**, and **test pool C**. Use separately audited manifests/views; do not rename the same specimen/geometry to create independence. Both A/B have the existing `uncertainty_calibration` split, but a particular invocation selects only one pool. Reuse of A for subsequent interval fitting/evaluation is rejected. Fit a deterministic temperature artifact for each ensemble member, then calibrate intervals for the final frozen ensemble/inference settings on B. Applying temperature artifacts currently refuses MC dropout. With too few independent groups, valid conformal intervals correctly remain vacuous. The Beta family may underrepresent multimodal inverse solutions, and no calibration claim holds automatically under domain shift.

Metrics now include physical conditional-depth/remaining-thickness errors, boundary mean surface distance/95th-percentile Hausdorff distance/tolerance F1, Brier/ECE and conditional intervals, alongside existing expected loss/thickness MAE/RMSE, Dice/IoU, area/diameter/localization/volume errors, false positives, misses and computational costs. Unknown neighborhoods are excluded from boundary metrics. Cases with a missing boundary record undefined distances and failed F1 rather than a fabricated finite distance. Existing JSONL/NPZ maps, error/uncertainty plots, learning curves, checkpoint/config/manifest/source fingerprints, group counts and acquired subset indices remain. Aggregation preserves group-level averaging and unfavorable valid results. Historical metrics are not overwritten.

Exact resumption reuses existing atomic checkpoint publication and restoration of model/optimizer/scheduler/scaler, all RNGs, subset/augmentation sampling, patch-SSL decoder/masks, normalization, history and early-stopping progress. New accuracy checkpoints passed interrupted-versus-uninterrupted CPU tests with dropout and multi-budget validation. Same-source/data/config checks remain strict; code changes require deliberate transfer rather than falsely claiming exact continuation. CUDA/AMP/cross-platform equivalence has not been tested.

## Actual bounded verification

Final evidence: `evidence/accuracy-final-audit/report.json` and `tests.txt`. **68 tests passed, zero failures/errors/skips**, with the test suite taking **22.51 seconds** and total verification/profiling/audit wall time about **27.03 seconds**. This includes all 52 previous regression tests. Added checks cover model capacity, retained tokens, conditional depth/thickness bounds, task/local gradients, permutation/hidden-NaN/null handling, compatibility/missing physical constants, masked patch SSL, independent physical-depth reporting, boundary/probability known answers, calibrated/ensemble moment consistency, SSL/auxiliary transfer, exact resume, acquired-only physics/travel priors and their disable controls, unavailable-label zero gradients, calibration/evaluation artifacts and nonexecuting comparison plans.

All learning checks use random plumbing fixtures with no physical waveform/defect relationship; no training call exceeds three planned updates. These checks establish executable software behavior, **not useful reconstruction or magnet-transfer benefit**. Early resource skips and intermediate development checks are retained in separate evidence directories; `accuracy-development-notes.json` records the parameter-bound test failure and correction. Earlier unfavorable scientific evidence was not discarded.

The final CPU profile (one torch thread) observed:

| Probe | Actual observations |
| --- | --- |
| Full intended 256×256 model; 2 records × 512 samples; random input | Forward 1.083 s, backward 1.812 s; finite gradients, zero optimizer updates. Sampled process RSS 452 MiB before, 949 MiB after forward, 567 MiB after backward. Available RAM before profile about 4,294 MiB. |
| Same waveform encoder; one archived 65,537-sample numerical voltage channel | Forward 0.103 s, backward 0.161 s; 64 global/128 local tokens; sampled RSS about 506 MiB. Source SHA-256 unchanged. Profile-only RMS and a zero residual placeholder; no validated baseline/geometry or physical accuracy inference. |

These are single debugging timings, sensitive to process/library warmup and current memory. Sampled RSS is **not peak memory**. Another retained fresh-process profile records different timings; neither is a benchmark average. Model/gradient/Adam tensors alone require roughly 16 bytes/parameter (about 72 MiB), excluding activations, optimizer temporaries, FFT/attention workspaces, data and libraries. Query chunking/checkpointing do not remove all retained graph costs. No 100-record × 65k-sample full-model run, CUDA run or 8-GB VRAM fit was attempted or certified. Full scans may exceed 100 records and need separate actual-length profiling. Preserve physical resolution and precision rather than silently shortening inputs to fit.

## Future commands; not executed

Run from this AI worktree. Qualify real data first, then create a **debug-mode, at most eight-step CPU pilot** with the intended architecture/trace lengths and conservative explicit resource limits. Check available RAM/VRAM immediately before larger work. The local 3060 Ti has 8 GB VRAM; no cloud GPU was used. An H200 must be rechecked and any required explicit compute authorization obtained before starting it.

```powershell
# Repeat bounded software checks, preserving all earlier tags.
python -B -m reconstruction_ai.verify_accuracy --tag another-fresh-check
python -B -m reconstruction_ai.audit check

# Prepare matched scratch / magnet SSL / auxiliary-location transfer plans.
# Counts must not exceed accepted independent training groups.
python -B -m reconstruction_ai.plan --manifest reconstruction_ai/data/accepted/manifest.json --base-config reconstruction_ai/configs/accuracy-target.json --output reconstruction_ai/runs/accuracy-plans --sizes 100 250 --seeds 2026 2027 2028

# Full research training LATER, after data qualification and resource pilot.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/accuracy-target.json --output reconstruction_ai/runs/accuracy-target
# Exact continuation uses a NEW segment directory and the SAME planned config.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/accuracy-target.json --resume reconstruction_ai/runs/accuracy-target/last.pt --output reconstruction_ai/runs/accuracy-resumed

# Optional probability pool A, then independent interval pool B and test pool C.
# Replace checkpoint names with actual validation-selected artifacts.
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/probability-A/manifest.json --checkpoint reconstruction_ai/runs/accuracy-target/best-000100.pt --split uncertainty_calibration --fit-probability --budgets 5 10 25 50 100 full --output reconstruction_ai/runs/probability-A
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/interval-B/manifest.json --checkpoint reconstruction_ai/runs/accuracy-target/best-000100.pt --split uncertainty_calibration --probability-calibration reconstruction_ai/runs/probability-A/probability-calibration.json --budgets 5 10 25 50 100 full --output reconstruction_ai/runs/interval-B
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/test-C/manifest.json --checkpoint reconstruction_ai/runs/accuracy-target/best-000100.pt --probability-calibration reconstruction_ai/runs/probability-A/probability-calibration.json --calibration reconstruction_ai/runs/interval-B/calibration.json --instance-mode center --budgets 5 10 25 50 100 full --output reconstruction_ai/runs/test-C
python -B -m reconstruction_ai.aggregate --run accuracy=reconstruction_ai/runs/test-C --output reconstruction_ai/runs/accuracy-summary
```

To train without physics metadata, explicitly set `physics_mode: none` in a separate recorded configuration. To study guidance, ROI refinement, symmetry or fidelity, change one applicable setting at a time and keep data/groups/seed/subsets/schedule/common reference grid/selection budgets fixed. The legacy `temporal_bins`, `spatial_grid`, `aggregation`, `decoder_blocks` and `task_blocks` belong to the compact baseline, not the new hierarchy. Use the `accuracy_*`/`roi_*` fields for the new network. Fair baseline-versus-new comparisons require the same label reference grid (at least 256), independently tuned validation schedules and reported compute, rather than silently comparing different loss definitions. Train the baseline with its own loss; report both using the corrected shared evaluation.

Required scientific studies remain: real full-scan feasibility, sparse measurement-count curves, independent training-size curves, matched with/without magnet pretraining, nearby/multiple defect cases, independently varied depth/size alternatives, domain/fidelity controls and held-out probability/physical-depth calibration. Surrogate disturbances, actual thinning, cracks, delamination, strain, displacement and voltage remain distinct. Tests do not resolve size-depth ambiguity, overlapping scattering, coupling uncertainty, negative transfer or sim-to-real generalization.

## Files and protection

Added implementation: `accuracy.py`, `accuracy_context.py`, `accuracy_loss.py`, `probability_calibration.py`, `verify_accuracy.py`, `tests/test_accuracy.py`, `configs/accuracy-target.json`, this report and new accuracy evidence.

Modified integration: `model.py`, `train.py`, `data.py`, `uncertainty.py`, `evaluate.py`, `metrics.py`, `instances.py`, `active_learning.py`, `plan.py`, `__main__.py`, `README.md`, `DEVELOPMENT_REPORT.md`, `DATASETS.md`. No files were deleted. Shared package/dependency files were not changed.

The final audit verifies all **1,389 protected original files** retain their exact bytes/tree entries, no changes outside the AI allowlist and no protected simulation imports. All **22 inventoried numerical source files** and all prior evidence files remain unchanged. This is content/provenance verification; no simulator runtime or accuracy benchmark was invoked. The simulation and existing adaptive-selection code remain untouched.
