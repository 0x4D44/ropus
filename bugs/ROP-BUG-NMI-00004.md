# ROP-BUG-NMI-00004 — DNN resets keep LPCNet/PitchDNN analysis state that C zeroes (DRED encoder reset, LPCNet PLC reset)

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** dnn
- **Raised:** 2026-12-20T12:50:45Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135615Z-e78d10c2
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00004-run-fix-20261220T135615Z-e78d10c2
- **Owner base:** 030d41b8c9449bf096edab187c31b077d7f1eff5
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:15Z
- **Owner until:** 2026-12-20T17:56:15Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135615Z-e78d10c2)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:50:45Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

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

<unfixed — raised only>

## Notes
