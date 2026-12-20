# ROP-BUG-NMI-00023 — opus_packet_get_bandwidth/_samples_per_frame/_nb_channels panic on an empty slice

- **State:** Fixed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/decoder
- **Raised:** 2026-12-20T12:56:33Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T223918Z-663221ba
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00023-run-verify-20261220T223918Z-663221ba
- **Owner base:** 9ac4d7775a66a916f15c71601b10725152aa8446
- **Owner fingerprint:** sha256:fe266063bb5867320d94e4f919e867ddbd8a6b34e4235a33284f37d428e90338
- **Owner since:** 2026-12-20T22:39:18Z
- **Owner until:** 2026-12-21T02:39:18Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T223918Z-663221ba)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:56:33Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:34:27Z, deltic:auto role=fix run=fix-20261220T211212Z-b3216436 branch=task/bug-ROP-BUG-NMI-00023-run-fix-20261220T211212Z-b3216436 code=9e1984163d92a9cdeae98cd8b75056b82314dfd6 gate=manual)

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

## Notes
