# ROP-BUG-NMI-00036 — Public celt_encode_with_ec panics on short pcm; frame_size*upsample unchecked

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/encoder
- **Raised:** 2026-12-20T22:46:45Z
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
- **State history:** Open (2026-12-20T22:46:45Z, raised via `deltic bugs new --land`) -> Fixed (2026-12-22T01:58:37Z, deltic:auto role=fix run=fix-20261222T015814Z-cc0918de branch=task/bug-ROP-BUG-NMI-00036-run-fix-20261222T015814Z-cc0918de code=dd86ebf gate=manual) -> Closed (2026-12-22T10:59:41Z, deltic:manual role=verify run=verify-20261222T105613Z-896973e4 verified_fix_run=fix-20261222T015814Z-cc0918de verdict=close)

## Observation

Found while verifying ROP-BUG-NMI-00018 (2026-12-20); split from that record, which is now Closed. Read-only observation, from the 00018 record and the verifier's check of trunk 4ba1ef0.

The public `ropus::celt::encoder::celt_encode_with_ec` still has two input-validation defects in the same entry point:
- A `pcm` slice shorter than frame_size * channels panics at a slice index (C would read out of bounds; there is no C behaviour to match). Safe callers should get an error, not a panic.
- `frame_size * upsample` is computed in i32 without a check and can overflow (panic in debug builds, wrap in release). The decoder's `frame_size * downsample` has the same pattern.

Not reachable through the Opus-level encoder, which validates frame_size first. Fix: validate lengths at entry and return OPUS_BAD_ARG, or make the CELT entry points pub(crate) in the planned 0.14 visibility narrowing (see NMI-00003).

Evidence fingerprint: `manual:v1:public-celt-encode-with-ec-panics-on-short-pcm--175fbc58c434df19`


## Fix


celt_encode_with_ec and CeltDecoder::decode_with_ec trusted their
callers: `frame_size * upsample` (and `* downsample`) was an unchecked
multiply, and a short `pcm` panicked on a slice or index deep in the
frame. Both now use checked arithmetic and return OPUS_BAD_ARG (the
decoder's Err(-1)) for an overflowing frame size or a `pcm` shorter than
frame_size samples per channel. Valid calls take the same path as before.

Regression tests (ropus unit tests, feature off):
- encode_with_ec_short_pcm_is_bad_arg: before, panicked at the pcm slice
  (celt/encoder.rs, silence detection).
- encode_with_ec_overflowing_frame_size_is_bad_arg: at 8 kHz,
  frame_size = i32::MIN + 160 wraps to 960; before, it encoded a frame and
  returned 200.
- decode_with_ec_short_pcm_is_bad_arg: before, panicked indexing pcm in
  deemphasis.
- decode_with_ec_overflowing_frame_size_is_bad_arg: before, it decoded
  and returned Ok(-2147483488).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-22T10:59:41Z, deltic:manual run=verify-20261222T105613Z-896973e4 verified_fix_run=fix-20261222T015814Z-cc0918de verdict=close)

Verifier note: Manual verify: Verified on origin/main 787644c (dd86ebf in history). cargo test -p ropus --lib _is_bad_arg: 4 target tests green; celt:: 612 passed. Hand-reversed mutants, each rebuilt (enc+dec): A=pcm-len check off: short_pcm x2 FAIL (OOB panic encoder.rs:2382, decoder.rs:350), overflow x2 pass. B=checked_mul->wrapping_mul or original unchecked *: all 4 pass = RESIDUAL (overflow tests do not isolate checked_mul: pcm check also rejects the negative wrapped frame_size; dev profile overflow-checks=false). A+B: all 4 FAIL, overflow tests on assertion (enc 200 vs -1; dec Ok(-2147483488) vs Err(-1)). Fix restored, diff empty, green. Conformance not run (no reference/ in main clone, not needed).

## Notes
