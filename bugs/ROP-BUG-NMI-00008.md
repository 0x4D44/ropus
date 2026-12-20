# ROP-BUG-NMI-00008 — OpusEncoder::reset leaves prev_channels, dred_duration and energy_masking set where C clears them

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:51:32Z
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
- **State history:** Open (2026-12-20T12:51:32Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:15:35Z, deltic:auto role=fix run=fix-20261220T135850Z-80721128 branch=task/bug-ROP-BUG-NMI-00008-run-fix-20261220T135850Z-80721128 code=ea6e237373215edd8f4959ec962aec4ae40640fe gate=manual) -> Closed (2026-12-20T21:35:58Z, deltic:manual role=verify run=verify-20261220T212018Z-aecf54df verified_fix_run=fix-20261220T135850Z-80721128 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C OPUS_RESET_STATE does OPUS_CLEAR from OPUS_ENCODER_RESET_START (stream_channels) to the end of the struct (opus_encoder.c:111-140, 3253-3254). That zeroes prev_channels, energy_masking (NULL) and, with DRED, dred_duration/dred_q0/dred_dQ/dred_qmax/dred_target_chunks. ropus/src/opus/encoder.rs reset() (about :1635-1674):
- sets `self.prev_channels = self.channels;` (C: 0);
- does not touch dred_duration (C: 0, so no DRED after reset until set again);
- does not touch energy_masking (C: NULL).

Trigger (prev_channels): OpusEncoder::new(48000, 2, VOIP), set_force_channels(1), set_bitrate(16000), encode one 20 ms frame, reset(), encode the same frame. After reset Rust has prev_channels == 2, prev_mode 0, so the toMono check (C opus_encoder.c:1562-1567 equivalent, encoder.rs about :2232-2239) forces stream_channels = 2 / to_mono = 1: the TOC stereo bit is set and the SILK payload differs. C has prev_channels == 0 and encodes plain mono. Fresh encoders are unaffected, which is why parity tests that never reset miss it.
Trigger (dred_duration): DRED model loaded, set_dred_duration(40), encode, reset(), encode: C emits no DRED extension and spends all bits on SILK/CELT; Rust keeps carving DRED bits.
The dred_duration and energy_masking behaviour in C may be an upstream quirk; the repo rule is to match C, or document a deliberate deviation at reset().
Fix: in reset(), prev_channels = 0; dred_duration (and the derived dred_* fields) = 0; energy_masking = None. Test: reset then compare against a fresh encoder / the C reference.

Evidence fingerprint: `manual:v1:opusencoder-reset-leaves-prev-channels-dred-dur-8887900b73d1afd5`


## Fix


Cause: OpusEncoder::reset set prev_channels = channels and left
dred_duration/dred_q0/dred_d_q/dred_qmax/dred_target_chunks and
energy_masking untouched; CeltEncoder::reset left energy_mask set. C
OPUS_RESET_STATE OPUS_CLEARs from OPUS_ENCODER_RESET_START (and CELT from
ENCODER_RESET_START), zeroing all of them. A stale prev_channels == 2 sent a
forced-mono encode after reset down the stereo->mono transition path,
setting the TOC stereo bit.

Fix: zero those fields in OpusEncoder::reset and clear energy_mask in
CeltEncoder::reset, matching C.

Regression test: opus::encoder::tests::
test_reset_clears_prev_channels_dred_and_energy_masking.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:35:58Z, deltic:manual run=verify-20261220T212018Z-aecf54df verified_fix_run=fix-20261220T135850Z-80721128 verdict=close)

Verifier note: Manual verify: Verified on trunk 1361803 (fix ea6e237) vs C OPUS_ENCODER_RESET_START OPUS_CLEAR (prev_channels, energy_masking, dred_* in range) and CELT ENCODER_RESET_START (energy_mask). Mutant: prev_channels=channels, dred_*/energy_masking not cleared, CELT energy_mask not cleared -> opus::encoder::tests::test_reset_clears_prev_channels_dred_and_energy_masking FAILED "C reset zeroes prev_channels" (left 2, right 0). Restored: green.

## Notes

- 2026-12-20 (same CR pass, claude-opus-5-5): same cause one layer down. CeltEncoder::reset (celt/encoder.rs:3422-3456) never clears energy_mask; C celt_encoder.c clears from ENCODER_RESET_START (rng, :90) which includes energy_mask (:123), so OPUS_RESET_STATE nulls it. The Opus encoder resets CELT on mode change and before the SILK->CELT redundancy frame (C opus_encoder.c:2481, :2523; Rust opus/encoder.rs:3465, :3544), so in C those encodes run with no mask (no surround_dynalloc, surround_masking/trim 0) while Rust applies the stale surround mask. Trigger: 6ch family-1 surround encoder, frame 1 forced HYBRID, frame 2 forced CELT_ONLY (redundancy frame), frame 3 CELT: dynalloc offsets and VBR target differ. Fix: self.energy_mask = None in CeltEncoder::reset (multistream re-sends the mask every frame).
