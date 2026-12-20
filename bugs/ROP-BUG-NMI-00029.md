# ROP-BUG-NMI-00029 — Multistream and projection encode/decode panic on undersized PCM slices

- **State:** Open
- **Priority:** Should
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:58:01Z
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
- **State history:** Open (2026-12-20T12:58:01Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

OpusEncoder/OpusDecoder were hardened under ROP-BUG-KIL-00050 to return OPUS_BAD_ARG / OPUS_BUFFER_TOO_SMALL for short PCM. The multistream and projection wrappers were not:
- ropus/src/opus/multistream.rs:712-727 copy_channel_out_short indexes dst[i*stride + ch] with no length check (decode path).
- :2465 projection decode `pcm[..nb_channels as usize * ret as usize]` slices without a check.
- :1105-1138 encode via copy_channel_in_short and surround_analysis pcm[i*channels+c]; :2077-2097 multiply_channel_in_short input[..].
Triggers: OpusMSEncoder::encode(&[0i16; 100], 960, ..) on a 6ch encoder -> index out of bounds; OpusMSDecoder::decode(Some(pkt), n, &mut [0i16; 10], 960, false) with a valid 20 ms packet -> panic in copy_channel_out_short.
Fix: check pcm.len() >= frame_size * nb_channels after frame size selection/clamping in MS encode, MS decode, decode24 and projection decode, returning the same error codes as the single-stream API.

Evidence fingerprint: `manual:v1:multistream-and-projection-encode-decode-panic--b0ae8d062cf870eb`


## Fix

<unfixed — raised only>

## Notes
