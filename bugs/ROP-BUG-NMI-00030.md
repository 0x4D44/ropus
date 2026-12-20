# ROP-BUG-NMI-00030 — frame_size_select rejects frame_size above 120 ms even with an expert frame duration (C accepts)

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:58:13Z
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
- **State history:** Open (2026-12-20T12:58:13Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:18:40Z, deltic:auto role=fix run=fix-20261220T135748Z-2a62e3b0 branch=task/bug-ROP-BUG-NMI-00030-run-fix-20261220T135748Z-2a62e3b0 code=d08833acb4c25440500ac442374a61c309598664 gate=manual) -> Closed (2026-12-20T21:35:50Z, deltic:manual role=verify run=verify-20261220T211402Z-fe6c04da verified_fix_run=fix-20261220T135748Z-2a62e3b0 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs:429 frame_size_select: `if frame_size < fs / 400 || frame_size > max_frame_size { return -1; }`. C frame_size_select (opus_encoder.c:826-851) has no upper bound on the input frame_size: with variable_duration = OPUS_FRAMESIZE_20_MS and frame_size = 11520 it picks new_size = 960 <= frame_size, which is valid.
Trigger: OpusEncoder (or OpusMSEncoder) set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), then encode(pcm, 11520, ..): C encodes 960 samples; Rust returns OPUS_BAD_ARG. Likely introduced by the KIL-00050 "enforce codec maximums" fix.
Fix: apply the max only when variable_duration == OPUS_FRAMESIZE_ARG (or bound new_size after selection).

Evidence fingerprint: `manual:v1:frame-size-select-rejects-frame-size-above-120--7307d1f6098d0c57`


## Fix


Cause: frame_size_select and the OpusEncoder encode/encode_float wrappers
rejected any input frame_size above the 120 ms maximum before selection.
C frame_size_select (opus_encoder.c:826-851) has no upper bound on the
input: with OPUS_FRAMESIZE_20_MS and frame_size 11520 it encodes 960
samples. Multistream reaches the same check through frame_size_select.

Fix: drop the pre-selection upper bound; the selected size is still
checked against the maximum and the valid-duration list, so
OPUS_FRAMESIZE_ARG above 120 ms is still rejected.

Regression tests: harness/tests/encoder_bugfix_differential.rs
bug_00030_expert_duration_accepts_frame_size_above_120ms (C-reference
differential; failed before with "step 0: C encoded 180 bytes, Rust
Err(-1)"), plus frame_size_select assertions in test_frame_size_select.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:35:50Z, deltic:manual run=verify-20261220T211402Z-fe6c04da verified_fix_run=fix-20261220T135748Z-2a62e3b0 verdict=close)

Verifier note: Manual verify: Verified on trunk 6b1bcf7 (fix d08833a). C frame_size_select (opus_encoder.c 788cc89c) has only frame_size<Fs/400 lower bound; Rust now matches, selected size still checked. harness encoder_bugfix_differential::bug_00030_expert_duration_accepts_frame_size_above_120ms green (C-ref differential); with frame_size_select upper bound + encode/encode_float max_frame_size checks restored it fails "step 0: C encoded 180 bytes, Rust Err(-1)" (original observation). frame_size_select-only revert also reds opus::encoder::tests::test_frame_size_select (left -1, right 960). Restored, green.

## Notes
