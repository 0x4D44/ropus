# ROP-BUG-NMI-00027 — Projection encode clamps oversized frame_size to 120 ms instead of rejecting it like C

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:37Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T140207Z-1dda9751
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00027-run-fix-20261220T140207Z-1dda9751
- **Owner base:** 8f0cce6db3ca357c15a00dabad71831a5946a656
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T14:02:07Z
- **Owner until:** 2026-12-20T18:02:07Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T140207Z-1dda9751)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:57:37Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/multistream.rs:2278 `let frame_size = frame_size.min(self.ms_encoder.get_sample_rate() / 25 * 3);` (comment says it matches the nested MS encoder, which actually validates rather than clamps). C passes the raw frame_size to frame_size_select (opus_multistream_encoder.c:888, opus_encoder.c:827-851), which returns -1 for non-standard sizes.
Trigger: 48 kHz FOA encoder, encode(pcm, 6000, ..) or 11520 with default OPUS_FRAMESIZE_ARG: C returns OPUS_BAD_ARG; Rust encodes 5760 samples and silently drops the rest. Introduced by 8b51233 (the CRUCIBLE-00005 allocation fix).
Fix: run frame_size_select first, reject <= 0, then allocate mixed for the selected size.

Evidence fingerprint: `manual:v1:projection-encode-clamps-oversized-frame-size-t-fcce7025fcbc3477`


## Fix

<unfixed — raised only>

## Notes
