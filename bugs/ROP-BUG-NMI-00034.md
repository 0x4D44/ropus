# ROP-BUG-NMI-00034 — DRED activity_mem back-patch after SILK runs only when DRED is on; C always stamps it

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T14:01:20Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T210416Z-1413c0c5
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00034-run-fix-20261220T210416Z-1413c0c5
- **Owner base:** d5be0022465be43fb5dd88f181b7b597e3f01304
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T21:04:16Z
- **Owner until:** 2026-12-21T01:04:16Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T210416Z-1413c0c5)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T14:01:20Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs:3154-3162: after SILK resolves a VAD_NO_DECISION activity, Rust stamps activity_mem[0..frame_size*400/Fs] only `if self.dred_duration > 0 && self.dred_encoder.as_ref().is_some_and(|d| d.loaded)`. C opus_encoder.c:2235-2240 stamps it whenever ENABLE_DRED is compiled, with no runtime gate (`if (activity == VAD_NO_DECISION) { activity = ...; for (i=0;i<frame_size*400/st->Fs;i++) st->activity_mem[i] = activity; }`).
Trigger (reviewer's hand trace, not run): SILK frame k with tonality analysis invalid (8/12 kHz or complexity < 7), DRED off, speech. Before frame k+1, set_dred_duration(>0) with a model loaded; frame k+1 silent. After the shift, activity_mem[8..16] is 1 in C and 0 in Rust; dred_voice_active(mem, 0) checks 0..15 (dred_encoder.c:271-277), so C sees voice and Rust does not; last_extra_dred_offset differs (1 vs 0); on frame k+2 Rust takes the delayed path and emits no chunk while C emits chunk 0. Packets differ.
Fix: drop the runtime gate and stamp unconditionally, as C. Test: enable DRED mid-stream after a SILK speech frame and compare with C.

Evidence fingerprint: `manual:v1:dred-activity-mem-back-patch-after-silk-runs-on-f799023953f65f81`


## Fix

<unfixed — raised only>

## Notes
