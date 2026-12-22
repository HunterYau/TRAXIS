# DSM Stage 6: ray wall correction for recess B and the A <-> B interaction fix: pre-registration

Written 2026-12-21. Sections are added and committed before each test runs; limits are never changed afterwards.

## Q1. Processing consistency (before any build)
- **Question:** do the method and the direct runs go through identical post-processing?
- **Method route:** the record spectrum at the 404 assembly bins (DFT of the record on its slots t = (j + 1) dt, zero
  beyond the record), then W4 in frequency, then synthesis on the 900 µs period at the record slots, then the 5-cycle
  Hann burst (`dsm_assemble.to_time`, `bursts_of`).
- **Direct route:** the burst on the impulse record, then `band_v4` (W4 on the full record zero-padded to 4n), then
  the window (`dsm_compare.direct_signals`).
- **Test signals** (the same transfer function through both routes):
  1. the single-B defect − healthy impulse record, P1 → P2;
  2. the same, P1 → P5;
  3. P1 → P7;
  4. a synthetic causal pulse: a 3-cycle Hann burst at 60 kHz starting at 30 µs, plus one at 250 kHz starting at
     200 µs, sampled on the record slots.
- **Burst frequencies:** all 8, 50–300 kHz.
- **Metrics:** the Stage 6 envelope and phase metrics for the cumulative windows 150–400 µs and the 50 µs slices (as the
  second-hits driver), plus the relative L2 difference in the window.
- **Limit:** every window and slice holding ≥ 2 % of the full-record energy must show an envelope difference < 1e-3
  and a relative L2 difference < 1e-3.
- **If it fails:** report the cause, and propose how to make the two routes identical before any comparison relies on
  them.

## Q2. PZT returns (defect -> PZT -> defect), estimate
- **Question:** are the defect -> PZT -> defect returns that the wall correction does not include larger than 0.1 % of
  the defect − healthy signal at the receivers?
- **Threshold:** if the estimate could exceed 0.1 %, report it and propose how to include them before relying on the
  wall comparison.
