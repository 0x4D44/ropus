# ROP-BUG-NMI-00016 — SILK decode_core LTP add can overflow i32 on crafted packets, panicking in debug builds

- **State:** Closed
- **Priority:** Should
- **Severity:** Low
- **Area:** silk/decoder
- **Raised:** 2026-12-20T12:54:56Z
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
- **State history:** Open (2026-12-20T12:54:56Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:05:43Z, deltic:auto role=fix run=fix-20261220T135651Z-5c00a4eb branch=task/bug-ROP-BUG-NMI-00016-run-fix-20261220T135651Z-5c00a4eb code=46a12f887f245e9c61eb9e33a6e22c8c0e61ccc9 gate=manual) -> Closed (2026-12-20T21:37:44Z, deltic:manual role=verify run=verify-20261220T212304Z-e181b80f verified_fix_run=fix-20261220T135651Z-5c00a4eb verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/decoder.rs:1068 `res_q14[i] = dec.exc_q14[exc_offset + i] + shl32(ltp_pred_q13, 1);` uses a plain add. C decode_core.c:193 uses silk_ADD_LSHIFT32, which wraps in practice. The workspace sets [profile.dev] overflow-checks = false (Cargo.toml:21-22), but that does not apply to downstream users of the published crate in debug builds, nor to tests/fuzz (its own workspace).
Trigger (reviewer's model of the Rust recurrence, not run by me): voiced 20 ms NB frame, lag index 0 (lag 16), per_index 2, ltp_index 29, constant gains, large shell pulses with 10 LSB shifts: |res| exceeds i32::MAX within the frame -> "attempt to add with overflow". Release wraps like C.
Fix: wrapping_add (and check the sibling plain adds in silk_plc_conceal, e.g. shl32(ltp_pred, 2) + ...). A fuzz run with overflow checks on would confirm reachability.

Evidence fingerprint: `manual:v1:silk-decode-core-ltp-add-can-overflow-i32-on-cr-0ae5fbbd32f4764e`


## Fix


Cause: silk_decode_core combined excitation and LTP prediction with a plain
i32 add, where C uses silk_ADD_LSHIFT32, which wraps. Crafted voiced frames
overflow it and panic when overflow checks are on (debug builds of downstream
users, fuzz). The sibling in silk_plc_conceal also used a plain add, and
computed (LTP_pred << 2) + (rand * scale >> 14) instead of C's
LSHIFT32(SMLAWB(LTP_pred, rand, scale), 2) (PLC.c:348), which also differs in
the low two bits.

Fix: wrapping_add in decode_core; port PLC.c:348 literally in conceal.

Regression tests (silk::decoder::glue_and_overflow_regressions):
decode_core_ltp_add_wraps and plc_conceal_excitation_wraps. Both panic with
"attempt to add with overflow" before the fix when run with
--config profile.dev.overflow-checks=true (the workspace dev profile turns
overflow checks off, so they only fail under that override).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: f0eb3846949188e464833c1774e86477b792d523

### Verification summary (2026-12-20T21:37:44Z, deltic:manual run=verify-20261220T212304Z-e181b80f verified_fix_run=fix-20261220T135651Z-5c00a4eb verdict=close)

Verifier note: Manual verify: Verified on trunk 908f6fe (contains fix 46a12f88) vs C ref decode_core.c:193 (silk_ADD_LSHIFT32) and PLC.c:348 (LSHIFT32(SMLAWB(..),2)). Green with fix under --config profile.dev.overflow-checks=true: decode_core_ltp_add_wraps, plc_conceal_excitation_wraps. Mutant A (decode_core hunk reversed): decode_core_ltp_add_wraps panics "attempt to add with overflow" at decoder.rs:1068. Mutant B (conceal hunk reversed): plc_conceal_excitation_wraps panics "attempt to add with overflow" at decoder.rs:1358. Restored, diff clean.

## Notes
