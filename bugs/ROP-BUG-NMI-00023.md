# ROP-BUG-NMI-00023 — opus_packet_get_bandwidth/_samples_per_frame/_nb_channels panic on an empty slice

- **State:** Open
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
- **State history:** Open (2026-12-20T12:56:33Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/decoder.rs:74-137: the public packet helpers read data[0] with no length check (e.g. `if data[0] & 0x80 != 0`); the neighbouring opus_packet_get_nb_frames returns Err(OPUS_BAD_ARG) on empty input.
Trigger: a safe caller inspecting an untrusted packet calls ropus::opus::decoder::opus_packet_get_bandwidth(&[]) -> index out of bounds panic. (C reads out of bounds; there is no C behaviour to match.) The decode path itself is guarded.
Fix: return OPUS_INVALID_PACKET / OPUS_BAD_ARG on empty input (signature change) or make them pub(crate) behind length-checked wrappers.

Evidence fingerprint: `manual:v1:opus-packet-get-bandwidth-samples-per-frame-nb--70dbb0f1bd90ccba`


## Fix

<unfixed — raised only>

## Notes
