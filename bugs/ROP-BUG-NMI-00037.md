# ROP-BUG-NMI-00037 — SILK decoder reset and mode/stereo transitions reallocate state and panic if allocation fails

- **State:** Open
- **Priority:** Should
- **Severity:** Low
- **Area:** silk/decoder
- **Raised:** 2026-12-23T16:32:14Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261223T163224Z-eff3f39d
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00037-run-fix-20261223T163224Z-eff3f39d
- **Owner base:** a4441360fb5c0767d5d4ae78785386861628fe3e
- **Owner fingerprint:** -
- **Owner since:** 2026-12-23T16:32:24Z
- **Owner until:** 2026-12-23T20:32:24Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261223T163224Z-eff3f39d)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-23T16:32:14Z, raised via `deltic bugs new --land` model=claude-opus-5-6@medium)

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

<unfixed — raised only>

## Notes
