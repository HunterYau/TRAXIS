# Dataset method, step 1 (2D proof): accepted — official v3 re-analysis skipped by the user's decision

Recorded 2026-12-15.

- **Decision (the user's):** the 2D proof of the scattering-table method is accepted as working. The basis is the v3-style diagnostic in `docs/dataset-2d-proof-v2.md` (variant D3: band filter applied to the untruncated signals before the cut):
  - Case A (absorbing ends): worst 0.024% envelope, 3.4e-5 periods phase (limits 0.5% / 0.005);
  - Case B (free ends) with the wall correction: ≤ 0.016% envelope.
- **The official v3 re-analysis** (a protocol committed first, then the re-analysis under it) **was skipped by the user's decision.** D3 was found after the v2 verdict, so it is a diagnostic, not a pre-registered result. v1 (FAIL) and v2 (FAIL) stay on record unchanged.
- **The v3 processing rule applies to all work from now on:**
  - band-filter the full record first with the fixed dataset band W(f): 0 below 20 kHz, cosine 20–30 kHz, 1 on 30–450 kHz, cosine to 0 at 500 kHz;
  - then cut;
  - every comparison window ends at least 50 µs before the record end.
