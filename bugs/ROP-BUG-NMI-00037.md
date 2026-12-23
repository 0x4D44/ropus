# ROP-BUG-NMI-00037 — SILK decoder reset and mode/stereo transitions reallocate state and panic if allocation fails

- **State:** Fixed
- **Priority:** Should
- **Severity:** Low
- **Area:** silk/decoder
- **Raised:** 2026-12-23T16:32:14Z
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
- **State history:** Open (2026-12-23T16:32:14Z, raised via `deltic bugs new --land` model=claude-opus-5-6@medium) -> Fixed (2026-12-23T16:44:46Z, deltic:auto role=fix run=fix-20261223T163224Z-eff3f39d branch=task/bug-ROP-BUG-NMI-00037-run-fix-20261223T163224Z-eff3f39d code=bcea5eb gate=manual)

## Observation

Split from ROP-BUG-NMI-00012 (Arthur asked for this part to be fixed now).

`SilkDecoder::init()` (ropus/src/silk/decoder.rs) and the mono->stereo transition in `silk_decode` replace channel states with `SilkDecoderState::new()`, which is `try_new().expect("SILK decoder state allocation failed")`. Each call allocates two Vecs. C resets the existing state in place and cannot fail.

Reached on a live decoder from:
- `OpusDecoder::reset()` and `ms_reset()`;
- the first SILK or hybrid frame after a CELT-only frame;
- the first stereo SILK frame after mono.

Expected: resetting a decoder that already owns its buffers never allocates.
Actual: if the allocator is exhausted at that moment, decode or reset panics.

Found by code reading on 2026-12-20; reproduce with allocation::test_support::fail_after(0) before the call.

Evidence fingerprint: `manual:v1:silk-decoder-reset-and-mode-stereo-transitions--efe0b578dad77495`


## Fix


OpusDecoder::reset, the CELT to SILK/hybrid switch and the SILK mono to
stereo switch rebuilt state with an infallible constructor, so a live
decoder panicked if the allocator was exhausted. C clears in place.

Reuse the owned SILK buffers, and clear the neural PLC analysis and GRU
states in place too: reset() hit the same failure there next.

Regression tests fail before the fix with "SILK decoder state allocation
failed". Reverting only the stereo site fails the transitions test.
Decoded output is unchanged against main over 3600 mixed-mode frames.

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Deltic-Lane-Tip: e9840ec9b44a51b39ac5d9e247fd147bc0e7f442

## Notes
