# ROP-BUG-NMI-00021 — api::Decoder::decode with an empty packet conceals the whole output buffer (e.g. 120 ms)

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** api
- **Raised:** 2026-12-20T12:55:59Z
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
- **State history:** Open (2026-12-20T12:55:59Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:34:01Z, deltic:auto role=fix run=fix-20261220T205903Z-ba8d9972 branch=task/bug-ROP-BUG-NMI-00021-run-fix-20261220T205903Z-ba8d9972 code=3a079691ad8fdac2034ec190d3380913e75c133f gate=manual) -> Closed (2026-12-20T22:45:25Z, deltic:manual role=verify run=verify-20261220T223719Z-9e7df406 verified_fix_run=fix-20261220T205903Z-ba8d9972 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/api.rs:1023-1072: Decoder::decode / decode_float document "An empty packet triggers PLC" and "output must be sized to hold the maximum frame ... (typically 120 ms * sample_rate / 1000 * channels)". They derive frame_size from output.len() (frame_size_from_pcm_len), and opus/decoder.rs:1258-1272 conceals in a loop until pcm_count >= frame_size, as C opus_decode_native does. In C frame_size is an explicit argument; here it is the buffer capacity.
Trigger: Decoder::new(48000, Mono); decode a 20 ms packet into [0i16; 5760] -> 960; then decode(&[], &mut [0i16; 5760], Normal) -> 5760: 120 ms of concealment for one lost 20 ms packet, so the stream drifts by 100 ms per loss if the caller follows the docs. ropus-tools-core/src/commands/decode.rs:373 already works around this by slicing to plc_len, so the trap is known in-tree but undocumented in the published API.
Fix: add an explicit PLC/FEC duration (e.g. DecodeMode::Plc { frame_size } or decode_lost(output, samples_per_channel)) or document that for PLC/FEC the slice length is the concealed duration; add a test.

Evidence fingerprint: `manual:v1:api-decoder-decode-with-an-empty-packet-conceal-5c53c5902f024ddb`


## Fix


An empty packet to Decoder::decode/decode_float now conceals one frame of
the last decoded packet's duration (C's last_packet_duration, the
frame_size libopus callers pass for PLC), or 20 ms before any packet,
capped by the output capacity. Previously it concealed the whole buffer
(120 ms with the documented 5760-sample buffer).

ropus-tools-core's PLC path now loops until the lost packet's duration
is covered, since one call may conceal less than that.

Test: api::tests::plc_conceals_last_packet_duration_not_buffer_capacity,
api::tests::plc_before_any_packet_conceals_20ms.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T22:45:25Z, deltic:manual run=verify-20261220T223719Z-9e7df406 verified_fix_run=fix-20261220T205903Z-ba8d9972 verdict=close)

Verifier note: Manual verify: Verified on trunk 4ba1ef0 (fix 3a07969) against partner decision (one frame of last packet duration, 20 ms before any packet, capped by output). Original trigger: decode 20 ms packet into 5760 buf then decode(&[]) now returns 960 (was 5760) and matches C OpusDecoder PLC samples. Mutant: frame_size_for always returns buffer capacity -> api::tests::plc_conceals_last_packet_duration_not_buffer_capacity FAILED api.rs:1438 "PLC must conceal one 20 ms frame, not the buffer" left 5760 right 960; plc_before_any_packet_conceals_20ms FAILED Ok(1920) vs Ok(320); restored -> both ok. ropus-tools-core tests green (170+4+23).

## Notes
