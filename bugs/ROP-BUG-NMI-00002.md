# ROP-BUG-NMI-00002 — Trunk red: Rust decode rejects oversized frame_size; libopus conformance tests abort

- **State:** Closed
- **Priority:** Must
- **Severity:** High
- **Area:** opus/decoder
- **Raised:** 2026-12-18T19:24:31Z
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
- **State history:** Open (2026-12-18T19:24:31Z, raised via `deltic bugs new --land` model=claude-opus-5-5) -> Fixed (2026-12-19T07:04:26Z, deltic:auto role=fix run=fix-20261219T070417Z-e0b09d87 branch=task/bug-ROP-BUG-NMI-00002-run-fix-20261219T070417Z-e0b09d87 code=df76a46 gate=manual) -> Closed (2026-12-22T11:16:03Z, deltic:manual role=verify run=verify-20261222T105420Z-908bd988 verified_fix_run=fix-20261219T070417Z-e0b09d87 verdict=close)

## Observation

Found by the ropus 0.13.0 release gate on 2026-12-18 (`cargo test --workspace --locked` at origin/main cef079b plus lint-only edits, with reference and weights fetched). The trunk has no sentinel, so this was not seen earlier.

Failures:

1. `harness/tests/c_ref_differential_param_grid.rs`: 8 cells fail with "Rust decode failed: -1" (OPUS_BAD_ARG): bandwidth NB/MB/WB/SWB, force-mode SILK/hybrid, and RLD cx9/cx10 at 16 kHz. The test decodes with `frame_size = 5760` and a buffer of that size. C `opus_decode` accepts this; Rust rejects it.
   Cause (from git log -L): `OpusDecoder::validate_frame_size` (`ropus/src/opus/decoder.rs`, about line 553), added in 714b1d5 "Fix low-level Opus buffer bounds" (2026-09-13), returns BAD_ARG when `frame_size > max_frame_size(fs)`. C has no such upper bound. It only needs the decoded count to fit (OPUS_BUFFER_TOO_SMALL otherwise). Callers that pass one buffer of 120 ms at 48 kHz for every rate break.

2. `tests/conformance` (the libopus test programs run through the C ABI), each aborting with STATUS_STACK_BUFFER_OVERRUN after a libopus assertion:
   - decode: `reference/tests/test_opus_decode.c:195`
   - encode: `reference/tests/test_opus_encode.c:648`
   - extensions: `reference/tests/test_opus_extensions.c:607` ("FAIL - expected frame between 0 and nb_frames-1")
   Suspected (not confirmed): the same bounds-hardening series in September (714b1d5, 80d762b, d937f3b, 2a9229b) tightened checks beyond what C does.

3. `tests/conformance/tests/ietf_vectors.rs`: all 24 fail only because `tests/vectors/ietf` was not fetched in the gate tree (run `tools/fetch_ietf_vectors`). These are not yet known to be regressions.

Impact: blocks the 0.13.0 release. Published 0.12.18 predates these commits.

Evidence fingerprint: `manual:v1:trunk-red-rust-decode-rejects-oversized-frame-s-81b47623bbbc343f`


## Fix


Two causes, two fixes, both on origin/main:
- 151eb2a Accept frame_size above 120 ms in OpusDecoder, as C does (cause: 714b1d5 capped decode frame_size at 120 ms; C has no upper bound). Regression: ropus test_decode_accepts_frame_size_above_120ms_like_c, observed failing with Err(-1) before the fix.
- df76a46 Size C ABI extension parse output for repeated extensions (cause: 177fb54 capped parse output at payload byte count; repeat indicators give up to len*nb_frames records). Regression: capi parse_returns_more_extensions_than_payload_bytes and parse_ext_returns_more_extensions_than_payload_bytes, observed failing with -2 before the fix.
Clippy 1.100 lints fixed alongside in 65b1f72 and 6094db0.
Evidence on the branch tip before landing: libopus conformance decode/encode/extensions and 24/24 IETF vectors pass; c_ref_differential_param_grid 18/18; cargo test --workspace (excl. conformance) 2724 passed, 0 failed; clippy -D warnings green. Released as ropus 0.13.0 (tag v0.13.0).

### Verification summary (2026-12-22T11:16:03Z, deltic:manual run=verify-20261222T105420Z-908bd988 verified_fix_run=fix-20261219T070417Z-e0b09d87 verdict=close)

Verifier note: Manual verify: Verified at origin/main 787644c. ropus test_decode_accepts_frame_size_above_120ms_like_c ok; opus::decoder::tests 159/159. capi more_extensions_than_payload_bytes 2/2 ok. MUT1 (151eb2a: restored max_frame_size cap in validate_frame_size) -> test_decode_accepts_frame_size_above_120ms_like_c FAILED decoder.rs:2533 Err(-1) vs Ok(320). MUT2a (df76a46: parse cap back to .min(slice.len())) -> parse_returns_more_extensions_than_payload_bytes FAILED -2 vs 0. MUT2b (same in parse_ext) -> parse_ext_returns_more_extensions_than_payload_bytes FAILED -2 vs 0. All reverted; diff empty; green. Conformance release --test-threads=1: decode 1/1, encode 1/1, extensions 1/1 (580s) ok. harness c_ref_differential_param_grid 20/20 ok.

## Notes
