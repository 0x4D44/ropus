# ROP-BUG-NMI-00006 — FARGAN panics (pitch_buf index 256) when a pitch feature decodes to period 0, reachable via fec_add

- **State:** Closed
- **Priority:** Should
- **Severity:** Low
- **Area:** dnn/fargan
- **Raised:** 2026-12-20T12:51:09Z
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
- **State history:** Open (2026-12-20T12:51:09Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:14:23Z, deltic:auto role=fix run=fix-20261220T135802Z-b6160f97 branch=task/bug-ROP-BUG-NMI-00006-run-fix-20261220T135802Z-b6160f97 code=43f535db606c93ea964a7887c760cf3e9e70952d gate=manual) -> Closed (2026-12-20T21:35:25Z, deltic:manual role=verify run=verify-20261220T210957Z-4acd24aa verified_fix_run=fix-20261220T135802Z-b6160f97 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/fargan.rs decode_pitch_period (about :511-517) returns floor(0.5 + 256/2^(feat+1.5)) as i32 with no clamp. run_fargan_subframe (about :626-633) reads st.pitch_buf[pos.max(0)] and wraps with `if pos == PITCH_MAX_PERIOD { pos -= period; }`. With period 0, pos reaches 256 and stays there, so pitch_buf[256] on a 256-element buffer panics. C has the same code and reads out of bounds (fargan.c:92-97, 154, 204).
Trigger: OpusDecoder::fec_add(Some(&f)) (decoder.rs:710; only the slice width is checked) with f[NB_BANDS] (index 18) = 10.0, or NaN (NaN as i32 == 0); any value > 7.5 gives period 0. Then decode a lost frame with neural PLC active: conceal -> get_fec_or_pred -> fargan.cont sets last_period = 0 -> run_fargan_subframe panics.
Expected: no panic for any caller-supplied feature vector. Fix: clamp the period to >= 1 (valid features give 32..256, so normal output is unchanged), or reject non-finite or out-of-range pitch features in fec_add. Add a test.

Evidence fingerprint: `manual:v1:fargan-panics-pitch-buf-index-256-when-a-pitch--b7c2c8a64288287e`


## Fix


Cause: decode_pitch_period returned floor(0.5 + 256/2^(feat+1.5)) with
no lower bound. A caller-supplied pitch feature > 7.5 (or NaN, since
NaN as i32 == 0), reachable through OpusDecoder::fec_add, decoded to
period 0; run_fargan_subframe's wrap (pos -= period) then never moved
pos off PITCH_MAX_PERIOD and indexed pitch_buf[256] on a 256-element
buffer. C has the same code and reads out of bounds.

Fix: clamp the decoded period to >= 1. Valid features decode to
32..256, so normal output (and C parity) is unchanged.

Test: dnn::fargan::tests::test_synthesize_with_zero_period_feature_does_not_panic
(feature 10.0 and NaN, two synthesize calls). Before the fix it panicked
with "index out of bounds: the len is 256 but the index is 256" at
fargan.rs run_fargan_subframe; it passes after.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 3c9b58f698dfbb1bc7fe0dfc51df9538fe62b2f9

### Verification summary (2026-12-20T21:35:25Z, deltic:manual run=verify-20261220T210957Z-4acd24aa verified_fix_run=fix-20261220T135802Z-b6160f97 verdict=close)

Verifier note: Manual verify: Verified on trunk 1361803 (fix 43f535d). Mutant: decode_pitch_period .max(1) removed -> dnn::fargan::tests::test_synthesize_with_zero_period_feature_does_not_panic FAILED, panic "index out of bounds: the len is 256 but the index is 256" at fargan.rs:631 (the recorded symptom). Restored: green. Clamp only affects period 0 (valid features give 32..256), so C parity is unchanged.

## Notes
