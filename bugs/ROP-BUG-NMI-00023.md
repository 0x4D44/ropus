# ROP-BUG-NMI-00023 — opus_packet_get_bandwidth/_samples_per_frame/_nb_channels panic on an empty slice

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/decoder
- **Raised:** 2026-12-20T12:56:33Z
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
- **State history:** Open (2026-12-20T12:56:33Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:34:27Z, deltic:auto role=fix run=fix-20261220T211212Z-b3216436 branch=task/bug-ROP-BUG-NMI-00023-run-fix-20261220T211212Z-b3216436 code=9e1984163d92a9cdeae98cd8b75056b82314dfd6 gate=manual) -> Closed (2026-12-20T22:45:53Z, deltic:manual role=verify run=verify-20261220T223918Z-663221ba verified_fix_run=fix-20261220T211212Z-b3216436 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/decoder.rs:74-137: the public packet helpers read data[0] with no length check (e.g. `if data[0] & 0x80 != 0`); the neighbouring opus_packet_get_nb_frames returns Err(OPUS_BAD_ARG) on empty input.
Trigger: a safe caller inspecting an untrusted packet calls ropus::opus::decoder::opus_packet_get_bandwidth(&[]) -> index out of bounds panic. (C reads out of bounds; there is no C behaviour to match.) The decode path itself is guarded.
Fix: return OPUS_INVALID_PACKET / OPUS_BAD_ARG on empty input (signature change) or make them pub(crate) behind length-checked wrappers.

Evidence fingerprint: `manual:v1:opus-packet-get-bandwidth-samples-per-frame-nb--70dbb0f1bd90ccba`


## Fix


opus_packet_get_bandwidth, _samples_per_frame and _nb_channels indexed
data[0] unchecked and panicked on an empty slice. They now return the
codes capi already returns for a null pointer: OPUS_INVALID_PACKET for
bandwidth and nb_channels, OPUS_BAD_ARG for samples_per_frame. C reads
out of bounds here, so there is no C behaviour to match. Signatures are
unchanged.

Test: opus::decoder::tests::toc_helpers_reject_empty_packet.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 9da137750a205d878138b3b3b9760f3298fa5e95

### Verification summary (2026-12-20T22:45:53Z, deltic:manual run=verify-20261220T223918Z-663221ba verified_fix_run=fix-20261220T211212Z-b3216436 verdict=close)

Verifier note: Manual verify: Verified on trunk 4ba1ef0 (fix 9e19841) against partner decision (i32 error on empty input): bandwidth/nb_channels -> OPUS_INVALID_PACKET, samples_per_frame -> OPUS_BAD_ARG; no C behaviour (C reads OOB). Mutant: data.first() guards replaced by data[0] in the three helpers -> opus::decoder::tests::toc_helpers_reject_empty_packet FAILED decoder.rs:111 "index out of bounds: the len is 0 but the index is 0" (the recorded panic); restored -> ok. Internal parse path already guards len==0.

## Notes
