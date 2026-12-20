# ROP-BUG-NMI-00010 — 120 ms VBR encode caps each CELT sub-frame one byte below C (clamped out_data_bytes)

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:53:29Z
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
- **State history:** Open (2026-12-20T12:53:29Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:18:14Z, deltic:auto role=fix run=fix-20261220T135614Z-d91835d6 branch=task/bug-ROP-BUG-NMI-00010-run-fix-20261220T135614Z-d91835d6 code=98652eca09940748a220783eb090aedfba2b4925 gate=manual) -> Closed (2026-12-20T21:36:00Z, deltic:manual role=verify run=verify-20261220T205907Z-badbe008 verified_fix_run=fix-20261220T135614Z-d91835d6 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs about :2416-2421 calls encode_multiframe(pcm, frame_size, data, max_data_bytes, max_data_bytes, ...), where max_data_bytes = imin(1276*6, out_data_bytes) (:1825). Inside, orig_max_data_bytes is used as repacketize_len for VBR/BITRATE_MAX (:2524-2528). C uses the raw argument: `if (st->use_vbr || st->user_bitrate_bps==OPUS_BITRATE_MAX) repacketize_len = out_data_bytes;` (opus_encoder.c:1749-1755).
Trigger (hand calculation, not run): 48 kHz mono, RESTRICTED_LOWDELAY, set_bitrate(OPUS_BITRATE_MAX), VBR, frame_size 5760, out buffer 10000 bytes. C: max_len_sum = 6 + 10000 - 12 = 9994, curr_max = min(1276, 1665) = 1276. Rust: max_len_sum = 6 + 7656 - 12 = 7650, curr_max = min(1276, 1275) = 1275. Each CELT sub-frame gets one byte less; output differs whenever the CELT VBR target reaches the cap (very high bitrates). 40-100 ms frames have slack and are unaffected.
Fix: pass the raw out_data_bytes as orig_max_data_bytes; for CBR keep imin(cbr_bytes, out_data_bytes) as C does.

Evidence fingerprint: `manual:v1:120-ms-vbr-encode-caps-each-celt-sub-frame-one--001358764ae1b9e9`


## Fix


Cause: encode_native passed max_data_bytes (clamped to 1276*6) as
encode_multiframe's orig_max_data_bytes, so VBR/OPUS_BITRATE_MAX 120 ms
packets with a large output buffer got max_len_sum 7650 instead of C's
9994 and each CELT sub-frame was capped one byte below C.

Fix: pass the raw out_data_bytes, as C's repacketize_len does
(opus_encoder.c:1749-1755). CBR still uses IMIN(cbr_bytes, out_data_bytes).

Regression test: harness/tests/encoder_bugfix_differential.rs
bug_00010_120ms_vbr_bitrate_max_large_buffer_matches_c (C-reference
differential; failed before with packet length Rust 7646 vs C 7652).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:36:00Z, deltic:manual run=verify-20261220T205907Z-badbe008 verified_fix_run=fix-20261220T135614Z-d91835d6 verdict=close)

Verifier note: Manual verify: Verified on trunk 908f6fe (contains fix 98652eca) vs C ref 788cc89c: Rust now passes raw out_data_bytes as orig_max_data_bytes, matching C repacketize_len (opus_encoder.c:1749-1755). harness/tests/encoder_bugfix_differential.rs bug_00010_120ms_vbr_bitrate_max_large_buffer_matches_c green with fix; with encoder.rs hunk 1 reversed (uncommitted) it fails at :113 "step 0: packet length differs (Rust 7646, C 7652)". Restored, diff clean.

## Notes
