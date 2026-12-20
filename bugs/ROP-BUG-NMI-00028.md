# ROP-BUG-NMI-00028 — OpusMSDecoder decode/decode24 validate with len but decode the whole slice past len

- **State:** Closed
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
- **State history:** Open (2026-12-20T12:57:49Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:09:11Z, deltic:auto role=fix run=fix-20261220T135613Z-0fea3c42 branch=task/bug-ROP-BUG-NMI-00028-run-fix-20261220T135613Z-0fea3c42 code=d4d7621c7b546f2f5187cff3e3bba8ce85384fd3 gate=manual) -> Closed (2026-12-20T21:35:06Z, deltic:manual role=verify run=verify-20261220T210238Z-a706acfa verified_fix_run=fix-20261220T135613Z-0fea3c42 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/multistream.rs:1709 and :1851 pass `Some(&data.unwrap()[data_offset..])` to the per-stream decode_native, which parses packet_data.len(); neither remaining nor len bounds it. C opus_multistream_decoder.c:253 calls opus_decode_native(dec, data, len, ..) with len = remaining bytes.
Trigger: 1-stream MS decoder, decode(Some(&buf[..4000]), n, ..) with n the real packet length and stale bytes after it: multistream_packet_validate passes (uses len = n), then the last (non-self-delimited) stream is decoded as a 3999-byte frame: OPUS_INVALID_PACKET with a >= 1276-byte tail, otherwise different audio (CELT raw bits come from the end of the frame). The C ABI shim builds the slice from (ptr, len), so only Rust API callers are affected.
Fix: slice &data[..len] once after checking len <= data.len() (else OPUS_BAD_ARG), in both decode paths.

Evidence fingerprint: `manual:v1:opusmsdecoder-decode-decode24-validate-with-len-764d84df2164de2d`


## Fix


Cause: OpusMSDecoder::decode/decode24 validated the packet with len but
passed &data[offset..] to each stream, so the last (non-self-delimited)
stream parsed every byte to the end of the caller's slice. Stale bytes
after the packet gave OPUS_INVALID_PACKET or different audio. C passes
len as the packet length (opus_multistream_decoder.c).

Fix: slice data to [..len] once after the len < 0 check in both decode
paths; len greater than the slice returns OPUS_BAD_ARG.

Test: test_ms_decode_bounds_last_stream_by_len decodes a packet inside a
4000-byte stale buffer and compares with an exact-slice decode (i16 and
24-bit), and checks len > data.len() gives OPUS_BAD_ARG.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:35:06Z, deltic:manual run=verify-20261220T210238Z-a706acfa verified_fix_run=fix-20261220T135613Z-0fea3c42 verdict=close)

Verifier note: Manual verify: Verified on trunk 6b1bcf7 (fix d4d7621). Root cause matches C opus_multistream_decoder.c (opus_decode_native gets len, not the slice tail). opus::multistream::tests::test_ms_decode_bounds_last_stream_by_len green on trunk; with both data[..len] slicing blocks removed (decode + decode24) it fails "decode must honour len: left Err(-4), right Ok(960)" (OPUS_INVALID_PACKET on stale 4000-byte buffer = original observation). Restored, green.

## Notes
