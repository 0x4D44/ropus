# ROP-BUG-NMI-00026 — Projection encoder runs tonality analysis on the mixed signal; C analyses the raw input

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:21Z
- **Discovery source:** Agent
- **Owner:** -
- **Owner role:** -
- **Owner run:** -
- **Owner host:** -
- **Owner branch:** -
- **Owner base:** -
- **Owner fingerprint:** -
- **Owner since:** -
- **Owner until:** -
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:57:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:01:42Z, deltic:auto role=fix run=fix-20261220T135821Z-05b72266 branch=task/bug-ROP-BUG-NMI-00026-run-fix-20261220T135821Z-05b72266 code=984c32e34f36a939a6434812e25a93aa24181046 gate=manual) -> Closed (2026-12-20T21:39:14Z, deltic:manual role=verify run=verify-20261220T212035Z-c7fed76a verified_fix_run=fix-20261220T135821Z-05b72266 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C opus_projection_encode (opus_projection_encoder.c:400-408) calls opus_multistream_encode_native with opus_projection_copy_channel_in_short and the raw pcm; mixing happens only in the copy callback, and run_analysis(.., analysis_pcm = pcm, .., downmix) sees the unmixed ambisonic channels. ropus/src/opus/multistream.rs:2272-2299 mixes first into `mixed` and calls self.ms_encoder.encode(&mixed, ..); encode_native then builds analysis_pcm (:1090, :1189) from that buffer.
Trigger: OpusProjectionEncoder::new(48000, 4, 3, AUDIO), set_complexity(10) (fixed-point analysis gate complexity >= 10), encode non-trivial FOA: tonality, bandwidth detection, music probability and leak_boost inputs differ, so CELT decisions and packet bytes differ from opus_projection_encode. No projection differential test at complexity 10 exists.
Fix: let the internal encode path take the raw pcm for analysis separately from the mixed buffer used for coding.

Evidence fingerprint: `manual:v1:projection-encoder-runs-tonality-analysis-on-th-f0d9cccdcdae8a87`


## Fix


Cause: OpusProjectionEncoder::encode mixed the input into stream
channels and then called OpusMSEncoder::encode on the mixed buffer, so
the tonality analysis (complexity >= 10) saw the mixed signal. C
opus_projection_encode mixes only inside the copy callback and passes
the raw pcm to run_analysis, with the caller's frame_size.

Fix: encode_native takes a separate analysis source. The plain
multistream path passes pcm for both; projection passes the mixed
buffer for coding and the raw pcm and raw frame_size for analysis.

Test: harness c_ref_differential_param_grid
test_projection_foa_cx10_matches_c, a new FOA projection differential
at complexity 10 (failed with "[proj/foa-cx10/frame1] compressed bytes
mismatch" before the fix).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 6f9ce403023ebce697d18d4788da960b5a42d810

### Verification summary (2026-12-20T21:39:14Z, deltic:manual run=verify-20261220T212035Z-c7fed76a verified_fix_run=fix-20261220T135821Z-05b72266 verdict=close)

Verifier note: Manual verify: Verified on trunk 9597bac (fix 984c32e). harness c_ref_differential_param_grid test_projection_foa_cx10_matches_c green. Reverted the projection call to ms_encoder.encode(&mixed, frame_size, ..) locally: test selected and fails at param_grid.rs:1174 '[proj/foa-cx10/frame1] compressed bytes mismatch'; restored -> green. Matches C opus_projection_encode (raw pcm + caller frame_size to encode_native, mixing in copy callback).

## Notes
