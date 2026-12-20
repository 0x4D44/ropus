# ROP-BUG-NMI-00007 — DRED parse with negative max_dred_samples decodes all latents where C decodes none

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** dnn/dred
- **Raised:** 2026-12-20T12:51:20Z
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
- **State history:** Open (2026-12-20T12:51:20Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:16:42Z, deltic:auto role=fix run=fix-20261220T135725Z-996c5814 branch=task/bug-ROP-BUG-NMI-00007-run-fix-20261220T135725Z-996c5814 code=471f7ce97353f20c4aebde86f5670e4d88d58eec gate=manual) -> Closed (2026-12-20T21:35:41Z, deltic:manual role=verify run=verify-20261220T211526Z-60bc68f7 verified_fix_run=fix-20261220T135725Z-996c5814 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/dred.rs ec_decode (about :2464): `let cap = DRED_NUM_REDUNDANCY_FRAMES.min(((min_feature_frames + 1) / 2) as usize) as i32;`. A negative value casts to a huge usize, so cap = DRED_NUM_REDUNDANCY_FRAMES. C dred_decoder.c uses IMIN(DRED_NUM_REDUNDANCY_FRAMES, (min_feature_frames+1)/2), which is negative, so the loop runs zero times.
Trigger: OpusDREDDecoder::parse(pkt_with_dred, max_dred_samples = -2400, 48000) (opus/dred.rs:145-147): offset -5, min_feature_frames -3, (-2)/2 = -1 -> usize::MAX. Rust decodes every latent; C returns nb_latents = 0, so usable_samples/process differ. Also `min_feature_frames + 1` overflows in debug if the pub fn is called with i32::MAX.
Fix: compute the bound in i32 with saturating_add and loop while i < cap (<= 0 means none); optionally reject max_dred_samples < 0 in parse.

Evidence fingerprint: `manual:v1:dred-parse-with-negative-max-dred-samples-decod-66441098dd9fec5b`


## Fix


Cause: OpusDred::ec_decode cast (min_feature_frames + 1) / 2 to usize, so a
negative bound (OpusDREDDecoder::parse with max_dred_samples < 0) became
usize::MAX and every latent was decoded; C's signed IMIN bound decodes none.
parse also computed 100 * max_dred_samples in i32, which wraps for huge
values and turns a large bound negative.

Fix: compute the loop bound in i32 with saturating_add, as C does, and
compute the parse offset in i64 before clamping to 2*DRED_NUM_REDUNDANCY_FRAMES.
Negative max_dred_samples is still accepted, matching C.

Tests: dnn::dred::tests::ec_decode_negative_min_feature_frames_decodes_no_latents
and opus::dred::tests::parse_bounds_latents_by_max_dred_samples (both failed
before: 26 latents decoded where 0 expected).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:35:41Z, deltic:manual run=verify-20261220T211526Z-60bc68f7 verified_fix_run=fix-20261220T135725Z-996c5814 verdict=close)

Verifier note: Manual verify: Verified on trunk 1361803 (fix 471f7ce) vs C dred_decoder.c:108 IMIN(DRED_NUM_REDUNDANCY_FRAMES,(min_feature_frames+1)/2) signed. Mutant: usize cap in OpusDred::ec_decode and i32 offset in OpusDREDDecoder::parse restored -> dnn::dred::tests::ec_decode_negative_min_feature_frames_decodes_no_latents FAILED "min_feature_frames -3 decoded 26 latents" and opus::dred::tests::parse_bounds_latents_by_max_dred_samples FAILED "max_dred_samples -2400" (26 vs 0). Restored: green. Gap: the i64 offset hunk was not proven red on its own (the cap mutant fails the test first). Negative max_dred_samples is still accepted, as in C.

## Notes

- 2026-12-20 (same CR pass, claude-opus-5-5): also opus/dred.rs:145-146 `let offset = 100 * max_dred_samples / sampling_rate;` overflows (debug panic) for max_dred_samples around 30_000_000; C has signed-overflow UB there. Fix in the same change: reject max_dred_samples < 0 with OPUS_BAD_ARG and compute offset in i64 or saturate.
