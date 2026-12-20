# ROP-BUG-NMI-00009 — OpusEncoder::get_in_dtx differs from C OPUS_GET_IN_DTX (use_dtx gate, stereo second channel)

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:51:51Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135633Z-834da787
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00009-run-fix-20261220T135633Z-834da787
- **Owner base:** 341bd8049d5127daabe38f1c3828d4c163abf6f3
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:33Z
- **Owner until:** 2026-12-20T17:56:33Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135633Z-834da787)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:51:51Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs get_in_dtx (about :4087-4103) returns 0 early when self.use_dtx == 0, then reads only state_fxx[0].no_speech_counter. C (opus_encoder.c:3306-3321) branches on silk_mode.useDTX && prev_mode SILK/HYBRID first, without checking use_dtx, and for stereo also requires state_Fxx[1] when nChannelsInternal == 2 && prev_decode_only_middle == 0; else use_dtx -> nb_no_activity_ms_Q1; else 0.
Triggers: (a) stereo VOIP, DTX on, SILK mode, input with L = -R (mid silent, side active): Rust reports 1, C reports 0. (b) set_dtx(1), encode into DTX, set_dtx(0), query before the next encode: C still reports 1 (silk_mode.useDTX stale), Rust reports 0.
Fix: port the C branch structure exactly, including the second-channel check.

Evidence fingerprint: `manual:v1:opusencoder-get-in-dtx-differs-from-c-opus-get--7add02123a11d70a`


## Fix

<unfixed — raised only>

## Notes
