# ROP-BUG-NMI-00009 — OpusEncoder::get_in_dtx differs from C OPUS_GET_IN_DTX (use_dtx gate, stereo second channel)

- **State:** Fixed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:51:51Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T212323Z-75efb5ff
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00009-run-verify-20261220T212323Z-75efb5ff
- **Owner base:** 1af9271f7726a9549f2133bd70ab2a750aea0850
- **Owner fingerprint:** sha256:98844a246df55fab2023d76110e122e6e830372231261e6a1289aa4f6f4f7475
- **Owner since:** 2026-12-20T21:23:23Z
- **Owner until:** 2026-12-21T01:23:23Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T212323Z-75efb5ff)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:51:51Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:15:49Z, deltic:auto role=fix run=fix-20261220T135633Z-834da787 branch=task/bug-ROP-BUG-NMI-00009-run-fix-20261220T135633Z-834da787 code=ed7cbb60e2b8586e7156a00fcc72247ded05405a gate=manual)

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

## Notes
