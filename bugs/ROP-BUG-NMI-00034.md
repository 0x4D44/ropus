# ROP-BUG-NMI-00034 — DRED activity_mem back-patch after SILK runs only when DRED is on; C always stamps it

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T14:01:20Z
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
- **State history:** Open (2026-12-20T14:01:20Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:51:25Z, deltic:auto role=fix run=fix-20261220T210416Z-1413c0c5 branch=task/bug-ROP-BUG-NMI-00034-run-fix-20261220T210416Z-1413c0c5 code=e3f2d748e21b3b3ea9cffe0a498bf365f9316b3e gate=manual) -> Closed (2026-12-20T22:44:33Z, deltic:manual role=verify run=verify-20261220T223901Z-d1daafb8 verified_fix_run=fix-20261220T210416Z-1413c0c5 verdict=close)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs:3154-3162: after SILK resolves a VAD_NO_DECISION activity, Rust stamps activity_mem[0..frame_size*400/Fs] only `if self.dred_duration > 0 && self.dred_encoder.as_ref().is_some_and(|d| d.loaded)`. C opus_encoder.c:2235-2240 stamps it whenever ENABLE_DRED is compiled, with no runtime gate (`if (activity == VAD_NO_DECISION) { activity = ...; for (i=0;i<frame_size*400/st->Fs;i++) st->activity_mem[i] = activity; }`).
Trigger (reviewer's hand trace, not run): SILK frame k with tonality analysis invalid (8/12 kHz or complexity < 7), DRED off, speech. Before frame k+1, set_dred_duration(>0) with a model loaded; frame k+1 silent. After the shift, activity_mem[8..16] is 1 in C and 0 in Rust; dred_voice_active(mem, 0) checks 0..15 (dred_encoder.c:271-277), so C sees voice and Rust does not; last_extra_dred_offset differs (1 vs 0); on frame k+2 Rust takes the delayed path and emits no chunk while C emits chunk 0. Packets differ.
Fix: drop the runtime gate and stamp unconditionally, as C. Test: enable DRED mid-stream after a SILK speech frame and compare with C.

Evidence fingerprint: `manual:v1:dred-activity-mem-back-patch-after-silk-runs-on-f799023953f65f81`


## Fix


C opus_encoder.c:2235-2240 writes the resolved SILK activity into
activity_mem whenever ENABLE_DRED is compiled, with no runtime check.
Rust only did so when DRED was enabled and loaded, so enabling DRED
mid-stream after a SILK speech frame shifted zeros instead of ones into
the DRED voice-activity window and changed which DRED chunks were sent.
Stamp unconditionally, as C.

Test: ropus opus::encoder::tests::
test_silk_activity_back_patch_stamps_activity_mem_without_dred (8 kHz
SILK, DRED off: activity_mem[0..8] must hold SILK's VAD flag).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T22:44:33Z, deltic:manual run=verify-20261220T223901Z-d1daafb8 verified_fix_run=fix-20261220T210416Z-1413c0c5 verdict=close)

Verifier note: Manual verify: Two-eyes verify on trunk 88c3cca: activity_mem back-patch now unconditional, as C opus_encoder.c:2235-2240 (C clears activity_mem at :2039 when DRED off, as Rust :2874). Mutant: restored dred_duration/loaded gate -> test_silk_activity_back_patch_stamps_activity_mem_without_dred FAILED frame 0 left [0;8] right [1;8]; restored -> 1 passed. Residual: no mid-stream DRED-enable packet differential vs C.

## Notes
