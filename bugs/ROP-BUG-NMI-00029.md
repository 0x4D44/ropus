# ROP-BUG-NMI-00029 — Multistream and projection encode/decode panic on undersized PCM slices

- **State:** Closed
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
- **State history:** Open (2026-12-20T12:58:01Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:09:28Z, deltic:auto role=fix run=fix-20261220T135708Z-344e1698 branch=task/bug-ROP-BUG-NMI-00029-run-fix-20261220T135708Z-344e1698 code=921508a920c7649b862ed247b781089dd2865153 gate=manual) -> Closed (2026-12-20T21:35:33Z, deltic:manual role=verify run=verify-20261220T210752Z-504161ea verified_fix_run=fix-20261220T135708Z-344e1698 verdict=close)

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


Cause: the multistream and projection wrappers indexed the caller's PCM
slice for frame_size * channels samples without checking its length
(copy_channel_in_short, surround_analysis, copy_channel_out_*,
multiply_channel_in_short, the projection decode zeroing slice), so an
undersized slice panicked. OpusEncoder/OpusDecoder already return errors.

Fix: after frame size selection/clamping, check pcm.len() against
frame_size * channels: MS encode and projection encode return
OPUS_BAD_ARG, MS decode, decode24 and projection decode return
OPUS_BUFFER_TOO_SMALL, matching the single-stream API.

Test: test_ms_and_projection_short_pcm_return_errors calls each of the
five entry points with a short slice under catch_unwind and expects the
error code.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 96f538a6f88bc59c6d24815d2089cfe02d2d11d3

### Verification summary (2026-12-20T21:35:33Z, deltic:manual run=verify-20261220T210752Z-504161ea verified_fix_run=fix-20261220T135708Z-344e1698 verdict=close)

Verifier note: Manual verify: Verified on trunk 6b1bcf7 (fix 921508a). test_ms_and_projection_short_pcm_return_errors green on trunk. Per-site mutants: MS encode check removed -> "index out of bounds: len 100 index 102" then "MS encode short pcm: Err(Any)"; MS decode/decode24 checks removed -> panic multistream.rs:722 (copy_channel_out_short), "MS decode short pcm: Err(Any)"; projection encode pcm.len check removed -> panic :2118, "projection encode short pcm: Err(Any)"; projection decode check removed -> panic :2501, "projection decode short pcm: Err(Any)". Error codes match single-stream API (BAD_ARG encode, BUFFER_TOO_SMALL decode). Restored, green.

## Notes
