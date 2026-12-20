# ROP-BUG-NMI-00007 — DRED parse with negative max_dred_samples decodes all latents where C decodes none

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** dnn/dred
- **Raised:** 2026-12-20T12:51:20Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135725Z-996c5814
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00007-run-fix-20261220T135725Z-996c5814
- **Owner base:** de44d2870fd8d5229f5f8a079d70610a0e92df8b
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:57:25Z
- **Owner until:** 2026-12-20T17:57:25Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135725Z-996c5814)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:51:20Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/dred.rs ec_decode (about :2464): `let cap = DRED_NUM_REDUNDANCY_FRAMES.min(((min_feature_frames + 1) / 2) as usize) as i32;`. A negative value casts to a huge usize, so cap = DRED_NUM_REDUNDANCY_FRAMES. C dred_decoder.c uses IMIN(DRED_NUM_REDUNDANCY_FRAMES, (min_feature_frames+1)/2), which is negative, so the loop runs zero times.
Trigger: OpusDREDDecoder::parse(pkt_with_dred, max_dred_samples = -2400, 48000) (opus/dred.rs:145-147): offset -5, min_feature_frames -3, (-2)/2 = -1 -> usize::MAX. Rust decodes every latent; C returns nb_latents = 0, so usable_samples/process differ. Also `min_feature_frames + 1` overflows in debug if the pub fn is called with i32::MAX.
Fix: compute the bound in i32 with saturating_add and loop while i < cap (<= 0 means none); optionally reject max_dred_samples < 0 in parse.

Evidence fingerprint: `manual:v1:dred-parse-with-negative-max-dred-samples-decod-66441098dd9fec5b`


## Fix

<unfixed — raised only>

## Notes

- 2026-12-20 (same CR pass, claude-opus-5-5): also opus/dred.rs:145-146 `let offset = 100 * max_dred_samples / sampling_rate;` overflows (debug panic) for max_dred_samples around 30_000_000; C has signed-overflow UB there. Fix in the same change: reject max_dred_samples < 0 with OPUS_BAD_ARG and compute offset in i64 or saturate.
