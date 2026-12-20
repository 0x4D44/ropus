# ROP-BUG-NMI-00028 — OpusMSDecoder decode/decode24 validate with len but decode the whole slice past len

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:49Z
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
- **State history:** Open (2026-12-20T12:57:49Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/multistream.rs:1709 and :1851 pass `Some(&data.unwrap()[data_offset..])` to the per-stream decode_native, which parses packet_data.len(); neither remaining nor len bounds it. C opus_multistream_decoder.c:253 calls opus_decode_native(dec, data, len, ..) with len = remaining bytes.
Trigger: 1-stream MS decoder, decode(Some(&buf[..4000]), n, ..) with n the real packet length and stale bytes after it: multistream_packet_validate passes (uses len = n), then the last (non-self-delimited) stream is decoded as a 3999-byte frame: OPUS_INVALID_PACKET with a >= 1276-byte tail, otherwise different audio (CELT raw bits come from the end of the frame). The C ABI shim builds the slice from (ptr, len), so only Rust API callers are affected.
Fix: slice &data[..len] once after checking len <= data.len() (else OPUS_BAD_ARG), in both decode paths.

Evidence fingerprint: `manual:v1:opusmsdecoder-decode-decode24-validate-with-len-764d84df2164de2d`


## Fix

<unfixed — raised only>

## Notes
