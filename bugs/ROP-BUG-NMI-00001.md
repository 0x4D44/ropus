# ROP-BUG-NMI-00001 — Surround MS encode with OPUS_AUTO bitrate diverges from C (bandwidth pick)

- **State:** Closed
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
- **State history:** Open (2026-12-17T18:54:43Z, raised via `deltic bugs new --land` model=claude-opus-5-5) -> Fixed (2026-12-20T21:28:30Z, deltic:auto role=fix run=fix-20261220T205903Z-d4f24d13 branch=task/bug-ROP-BUG-NMI-00001-run-fix-20261220T205903Z-d4f24d13 code=ec2ac1c2bb08a4dbe6ee949fb531b107b64ccc0a gate=manual) -> Closed (2026-12-20T22:44:57Z, deltic:manual role=verify run=verify-20261220T223547Z-03bf35f7 verified_fix_run=fix-20261220T205903Z-d4f24d13 verdict=close)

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


opus_multistream_encode_native sets each stream's surround bandwidth from
st->bitrate_bps as stored, OPUS_AUTO and OPUS_BITRATE_MAX sentinels included.
Rust substituted the allocated per-stream rate sum for the sentinels, so a
surround encoder left at OPUS_AUTO chose a wider bandwidth than C and emitted
different packets. Use the raw value.

Test: c_ref_differential_param_grid::test_multistream_surround_opus_auto_bitrate
(6ch family 1, OPUS_AUTO, 10 and 20 ms) compares packets against C; it failed
before the fix on frame0 (TOC 244 vs C 148).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T22:44:57Z, deltic:manual run=verify-20261220T223547Z-03bf35f7 verified_fix_run=fix-20261220T205903Z-d4f24d13 verdict=close)

Verifier note: Manual verify: Verified on trunk 4ba1ef0 (fix ec2ac1c). C ref 788cc89c opus_multistream_encoder.c:941-944 uses raw st->bitrate_bps (sentinels included) for surround equiv_rate; Rust now matches. Mutant: restored the OPUS_AUTO/BITRATE_MAX -> bitrates sum substitution in multistream.rs -> c_ref_differential_param_grid::test_multistream_surround_opus_auto_bitrate selected, FAILED at c_ref_differential_param_grid.rs:1314 "[ms/surround-6ch-auto-app2051-fs480/frame0] compressed bytes mismatch" (TOC 244 vs C 148); restored -> 1 passed.

## Notes
