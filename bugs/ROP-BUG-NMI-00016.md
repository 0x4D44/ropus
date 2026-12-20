# ROP-BUG-NMI-00016 — SILK decode_core LTP add can overflow i32 on crafted packets, panicking in debug builds

- **State:** Open
- **Priority:** Should
- **Severity:** Low
- **Area:** silk/decoder
- **Raised:** 2026-12-20T12:54:56Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135651Z-5c00a4eb
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00016-run-fix-20261220T135651Z-5c00a4eb
- **Owner base:** 545d9ca930daa6c4c8ef7a8f748b7513983fa44b
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:51Z
- **Owner until:** 2026-12-20T17:56:51Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135651Z-5c00a4eb)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:54:56Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/decoder.rs:1068 `res_q14[i] = dec.exc_q14[exc_offset + i] + shl32(ltp_pred_q13, 1);` uses a plain add. C decode_core.c:193 uses silk_ADD_LSHIFT32, which wraps in practice. The workspace sets [profile.dev] overflow-checks = false (Cargo.toml:21-22), but that does not apply to downstream users of the published crate in debug builds, nor to tests/fuzz (its own workspace).
Trigger (reviewer's model of the Rust recurrence, not run by me): voiced 20 ms NB frame, lag index 0 (lag 16), per_index 2, ltp_index 29, constant gains, large shell pulses with 10 LSB shifts: |res| exceeds i32::MAX within the frame -> "attempt to add with overflow". Release wraps like C.
Fix: wrapping_add (and check the sibling plain adds in silk_plc_conceal, e.g. shl32(ltp_pred, 2) + ...). A fuzz run with overflow checks on would confirm reachability.

Evidence fingerprint: `manual:v1:silk-decode-core-ltp-add-can-overflow-i32-on-cr-0ae5fbbd32f4764e`


## Fix

<unfixed — raised only>

## Notes
