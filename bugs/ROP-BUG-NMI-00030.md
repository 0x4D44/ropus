# ROP-BUG-NMI-00030 — frame_size_select rejects frame_size above 120 ms even with an expert frame duration (C accepts)

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:58:13Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135748Z-2a62e3b0
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00030-run-fix-20261220T135748Z-2a62e3b0
- **Owner base:** 1198609ed173ab3969ff4e63370dcbc17415167d
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:57:48Z
- **Owner until:** 2026-12-20T17:57:48Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135748Z-2a62e3b0)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:58:13Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs:429 frame_size_select: `if frame_size < fs / 400 || frame_size > max_frame_size { return -1; }`. C frame_size_select (opus_encoder.c:826-851) has no upper bound on the input frame_size: with variable_duration = OPUS_FRAMESIZE_20_MS and frame_size = 11520 it picks new_size = 960 <= frame_size, which is valid.
Trigger: OpusEncoder (or OpusMSEncoder) set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), then encode(pcm, 11520, ..): C encodes 960 samples; Rust returns OPUS_BAD_ARG. Likely introduced by the KIL-00050 "enforce codec maximums" fix.
Fix: apply the max only when variable_duration == OPUS_FRAMESIZE_ARG (or bound new_size after selection).

Evidence fingerprint: `manual:v1:frame-size-select-rejects-frame-size-above-120--7307d1f6098d0c57`


## Fix

<unfixed — raised only>

## Notes
