# ROP-BUG-NMI-00021 — api::Decoder::decode with an empty packet conceals the whole output buffer (e.g. 120 ms)

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** api
- **Raised:** 2026-12-20T12:55:59Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T205903Z-ba8d9972
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00021-run-fix-20261220T205903Z-ba8d9972
- **Owner base:** cbdfd58ba5011468bd7722b905a2d84bf443564d
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T20:59:03Z
- **Owner until:** 2026-12-21T00:59:03Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T205903Z-ba8d9972)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:55:59Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/api.rs:1023-1072: Decoder::decode / decode_float document "An empty packet triggers PLC" and "output must be sized to hold the maximum frame ... (typically 120 ms * sample_rate / 1000 * channels)". They derive frame_size from output.len() (frame_size_from_pcm_len), and opus/decoder.rs:1258-1272 conceals in a loop until pcm_count >= frame_size, as C opus_decode_native does. In C frame_size is an explicit argument; here it is the buffer capacity.
Trigger: Decoder::new(48000, Mono); decode a 20 ms packet into [0i16; 5760] -> 960; then decode(&[], &mut [0i16; 5760], Normal) -> 5760: 120 ms of concealment for one lost 20 ms packet, so the stream drifts by 100 ms per loss if the caller follows the docs. ropus-tools-core/src/commands/decode.rs:373 already works around this by slicing to plc_len, so the trap is known in-tree but undocumented in the published API.
Fix: add an explicit PLC/FEC duration (e.g. DecodeMode::Plc { frame_size } or decode_lost(output, samples_per_channel)) or document that for PLC/FEC the slice length is the concealed duration; add a test.

Evidence fingerprint: `manual:v1:api-decoder-decode-with-an-empty-packet-conceal-5c53c5902f024ddb`


## Fix

<unfixed — raised only>

## Notes
