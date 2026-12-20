# ROP-BUG-NMI-00009 — OpusEncoder::get_in_dtx differs from C OPUS_GET_IN_DTX (use_dtx gate, stereo second channel)

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:51:51Z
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
- **State history:** Open (2026-12-20T12:51:51Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:15:49Z, deltic:auto role=fix run=fix-20261220T135633Z-834da787 branch=task/bug-ROP-BUG-NMI-00009-run-fix-20261220T135633Z-834da787 code=ed7cbb60e2b8586e7156a00fcc72247ded05405a gate=manual) -> Closed (2026-12-20T21:36:15Z, deltic:manual role=verify run=verify-20261220T212323Z-75efb5ff verified_fix_run=fix-20261220T135633Z-834da787 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs get_in_dtx (about :4087-4103) returns 0 early when self.use_dtx == 0, then reads only state_fxx[0].no_speech_counter. C (opus_encoder.c:3306-3321) branches on silk_mode.useDTX && prev_mode SILK/HYBRID first, without checking use_dtx, and for stereo also requires state_Fxx[1] when nChannelsInternal == 2 && prev_decode_only_middle == 0; else use_dtx -> nb_no_activity_ms_Q1; else 0.
Triggers: (a) stereo VOIP, DTX on, SILK mode, input with L = -R (mid silent, side active): Rust reports 1, C reports 0. (b) set_dtx(1), encode into DTX, set_dtx(0), query before the next encode: C still reports 1 (silk_mode.useDTX stale), Rust reports 0.
Fix: port the C branch structure exactly, including the second-channel check.

Evidence fingerprint: `manual:v1:opusencoder-get-in-dtx-differs-from-c-opus-get--7add02123a11d70a`


## Fix


Cause: OpusEncoder::get_in_dtx returned 0 early when use_dtx == 0 and, in
the SILK branch, read only state_fxx[0]. C tests the latched
silk_mode.useDTX with prev_mode SILK/HYBRID first, and for stereo with the
side channel coded (nChannelsInternal == 2, prev_decode_only_middle == 0)
also requires state_Fxx[1]; only then falls back to use_dtx ->
nb_no_activity_ms_Q1, else 0.

Fix: port the C branch structure exactly.

Regression tests: opus::encoder::tests::test_get_in_dtx_checks_second_silk_channel
(stereo L = -R: mid in DTX, side active) and
test_get_in_dtx_uses_latched_silk_dtx_flag (set_dtx(0) after SILK DTX
engaged still reports 1 until the next encode).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: fbb24fbbf4c51be1df35a2ec2801e69bf8b64ab7

### Verification summary (2026-12-20T21:36:15Z, deltic:manual run=verify-20261220T212323Z-75efb5ff verified_fix_run=fix-20261220T135633Z-834da787 verdict=close)

Verifier note: Manual verify: Verified on trunk 1361803 (fix ed7cbb6) vs C opus_encoder.c:3306-3321 (latched silk_mode.useDTX, SILK/HYBRID, state_Fxx[1] when nChannelsInternal==2 && !prev_decode_only_middle; else use_dtx). Mutant: old get_in_dtx body -> opus::encoder::tests::test_get_in_dtx_uses_latched_silk_dtx_flag FAILED "C reports the SILK DTX state until the next encode latches useDTX" (0 vs 1) and test_get_in_dtx_checks_second_silk_channel FAILED "frame 9: side channel active" (1 vs 0). Restored: green.

## Notes
