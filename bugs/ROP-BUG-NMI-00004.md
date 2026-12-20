# ROP-BUG-NMI-00004 — DNN resets keep LPCNet/PitchDNN analysis state that C zeroes (DRED encoder reset, LPCNet PLC reset)

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** dnn
- **Raised:** 2026-12-20T12:50:45Z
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
- **State history:** Open (2026-12-20T12:50:45Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:16:59Z, deltic:auto role=fix run=fix-20261220T135615Z-e78d10c2 branch=task/bug-ROP-BUG-NMI-00004-run-fix-20261220T135615Z-e78d10c2 code=e54c127eb2f404477eb0a96b2604c2b71525de39 gate=manual) -> Closed (2026-12-20T21:34:34Z, deltic:manual role=verify run=verify-20261220T205909Z-1d2aca66 verified_fix_run=fix-20261220T135615Z-e78d10c2 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

Two sites, one cause: Rust reset paths do not re-init the LPCNet encoder / PitchDNN runtime memories that C's reset clears.

1. ropus/src/dnn/dred.rs DREDEnc::reset (about :1736-1747) clears input/latent/state buffers, resample_mem and rdovae_enc but never touches self.lpcnet_enc_state. C dred_encoder_reset (dnn/dred_encoder.c:69-77) calls lpcnet_encoder_init(&enc->lpcnet_enc_state), which memsets the state and runs pitchdnn_init (OPUS_CLEAR, so GRU and xcorr memories are zeroed). The Rust doc comment claims it mirrors this.
   Trigger: encoder with DRED on (weights loaded, dred_duration > 0), encode some frames, OpusEncoder::reset() (encoder.rs calls dred.reset()), encode again: first post-reset LPCNet features, RDOVAE latents and DRED extension bytes differ from C.
   Secondary: DREDEnc::load_model calls self.reset() after loading; C dred_encoder_load_model does not reset.

2. ropus/src/dnn/lpcnet.rs LPCNetPLCState::reset (about :2312-2314) does take(pitchdnn) / LPCNetEncState::new() / put pitchdnn back, which keeps PitchDnnState.gru_state, xcorr_mem1 and xcorr_mem2 (pitchdnn.rs:100-108). C lpcnet_plc_reset -> lpcnet_encoder_init -> pitchdnn_init clears them.
   Trigger: decoder with neural PLC, lose a packet (PitchDNN memories become non-zero), OpusDecoder::reset(), decode good frames, lose one: Rust PitchDNN starts from stale memories, C from zero; dnn_pitch, features and FARGAN concealment differ. This is a reset divergence, not the documented float drift.

Expected: state after reset equals a freshly initialised encoder/decoder, as in C. Fix: add PitchDnnState::reset_state() zeroing the three memories (keep model); call it from both resets; rebuild lpcnet_enc_state in DREDEnc::reset keeping the pitchdnn model. Test: encode/conceal, reset, compare with a fresh instance.

Evidence fingerprint: `manual:v1:dnn-resets-keep-lpcnet-pitchdnn-analysis-state--e626c9c226c8b4fa`


## Fix


Cause: DREDEnc::reset never re-initialised lpcnet_enc_state, and
LPCNetPLCState::reset rebuilt the LPCNet encoder but carried the old
PitchDNNState across, keeping its GRU and xcorr memories. C's
dred_encoder_reset and lpcnet_plc_reset both call lpcnet_encoder_init,
which zeroes the encoder and runs pitchdnn_init (OPUS_CLEAR).

Fix: add PitchDnnState::reset_state (zero gru_state, xcorr_mem1,
xcorr_mem2; keep the model) and LPCNetEncState::reset (fresh analysis
state, keep the PitchDNN model, clear its memories). Call it from both
resets.

Not changed: DREDEnc::load_model still calls reset() (C does not). The
encoder's lazy DNN-blob path builds DREDEnc::new_unloaded and relies on
that reset for input_buffer_fill, so removing it needs a change in
opus/encoder.rs.

Tests: dnn::dred::tests::reset_encoder_matches_fresh_encoder (failed
before: features differ after reset) and
dnn::lpcnet::tests::test_plc_reset_clears_pitchdnn_memories_and_keeps_model
(failed before: "gru_state not cleared").

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: d749ffd14575c389ca81ce964f3009c8717c6781

### Verification summary (2026-12-20T21:34:34Z, deltic:manual run=verify-20261220T205909Z-1d2aca66 verified_fix_run=fix-20261220T135615Z-e78d10c2 verdict=close)

Verifier note: Manual verify: Verified on trunk 1361803 (fix e54c127) vs C dred_encoder_reset/lpcnet_plc_reset -> lpcnet_encoder_init -> pitchdnn_init (OPUS_CLEAR). Mutant: removed self.lpcnet_enc_state.reset() in DREDEnc::reset and restored old take/new/put in LPCNetPLCState::reset -> dnn::dred::tests::reset_encoder_matches_fresh_encoder FAILED (assert_eq features, idx18 0.88843584 vs 0.8885162; weights blob present, not skipped) and dnn::lpcnet::tests::test_plc_reset_clears_pitchdnn_memories_and_keeps_model FAILED "gru_state not cleared". Restored: both green. Residual (known, documented by fixer): DREDEnc::load_model still calls reset(), C does not.

## Notes
