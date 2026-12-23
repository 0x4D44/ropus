# ROP-BUG-NMI-00038 — SILK encoder reset reallocates state and panics if allocation fails

- **State:** Open
- **Priority:** Should
- **Severity:** Low
- **Area:** silk/encoder
- **Raised:** 2026-12-23T16:44:55Z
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
- **State history:** Open (2026-12-23T16:44:55Z, raised via `deltic bugs new --land` model=claude-opus-5-6@medium)

## Observation

Encoder twin of ROP-BUG-NMI-00037 (decoder side, fixed).

`OpusEncoder::reset()` calls `silk_init_encoder_top` (ropus/src/silk/encoder.rs), which does `*enc = SilkEncoder::new()`: an infallible constructor that allocates. C re-initialises the existing state in place and cannot fail.

Observed 2026-12-23 with a throwaway test: `allocation::test_support::fail_after(0)` then `enc.reset()` on a 16 kHz stereo VOIP encoder panics with "SILK encoder allocation failed" (silk/encoder.rs:696).

By reading only, not run: `s_nsq = NsqState::default()` at silk/encoder.rs:1596 and :8661 allocates the same way, during encoding.

Expected: resetting or switching a live encoder never allocates.

Evidence fingerprint: `manual:v1:silk-encoder-reset-reallocates-state-and-panics-08699b2810a51d25`


## Fix

<unfixed — raised only>

## Notes
