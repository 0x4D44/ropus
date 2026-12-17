# ROP-BUG-NMI-00001 — Surround MS encode with OPUS_AUTO bitrate diverges from C (bandwidth pick)

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** opus/multistream
- **Raised:** 2026-12-17T18:54:43Z
- **Discovery source:** Human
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
- **State history:** Open (2026-12-17T18:54:43Z, raised via `deltic bugs new --land` model=claude-opus-5-5)

## Observation

Surround multistream encoding with the bitrate left at OPUS_AUTO is reported to produce different packets from the C reference.

Source: a comment in the test added by PR #2 (commit f142f53), `harness/tests/c_ref_differential_param_grid.rs`, `test_multistream_getters_rld_10ms`:

> with OPUS_AUTO, C picks the surround bandwidth from the raw sentinel while Rust uses the allocated rate sum, so the packets differ.

The test avoids the case by setting an explicit bitrate (64 kb/s per channel) before encoding. No existing differential test covers surround + OPUS_AUTO.

Status: not reproduced independently. This record is based on the contributor's note. The reviewer checked only the getter fix, not this divergence.

Suspected location: the surround bandwidth selection in `OpusMSEncoder::encode_native` (`ropus/src/opus/multistream.rs`), compared with `opus_multistream_encode_native` in `reference/src/opus_multistream_encoder.c`. The C reference appears to use the raw `bitrate_bps` (the OPUS_AUTO sentinel) where Rust uses the summed per-stream allocation.

To reproduce: copy `test_multistream_getters_rld_10ms`, remove the `set_bitrate` / `OPUS_SET_BITRATE` calls, and compare the encoded bytes against C for a 6-channel family-1 encoder.

Evidence fingerprint: `manual:v1:surround-ms-encode-with-opus-auto-bitrate-diver-05d8412e747acd5b`


## Fix

<unfixed — raised only>

## Notes
