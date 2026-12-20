# ROP-BUG-NMI-00011 — celt_exp2 lacks C's opus_val16 truncation; hybrid HB_gain differs at high CELT rates

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/math_ops
- **Raised:** 2026-12-20T12:53:42Z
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
- **State history:** Open (2026-12-20T12:53:42Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:18:54Z, deltic:auto role=fix run=fix-20261220T140115Z-38fc5129 branch=task/bug-ROP-BUG-NMI-00011-run-fix-20261220T140115Z-38fc5129 code=196dedd26b9b96317a9054ece1052b9d0a2d45fd gate=manual) -> Closed (2026-12-20T21:36:48Z, deltic:manual role=verify run=verify-20261220T210308Z-0c560a23 verified_fix_run=fix-20261220T140115Z-38fc5129 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C fixed-point celt_exp2 is `static OPUS_INLINE opus_val32 celt_exp2(opus_val16 x)` (celt/mathops.h:431). The hybrid HB gain call `HB_gain = Q15ONE - SHR32(celt_exp2(-celt_rate * QCONST16(1.f/1024, 10)), 1);` (opus_encoder.c:2061) passes an int that is converted to opus_val16 (wraps to 16 bits). ropus/src/celt/math_ops.rs:400 `pub fn celt_exp2(x: i32)` has no such truncation, and opus/encoder.rs about :2912 calls celt_exp2(-celt_rate), then imax(0, hb_gain) (a clamp C does not have).
Trigger (hand calculation, not run): mono 20 ms VBR, hybrid forced, 144 kbps: silk 78000, celt_rate 66000. C: -66000 as i16 = -464, integer = -1, exp2 ~ 23930, HB_gain ~ 8837. Rust: -66000 >> 10 = -65 < -15 -> 0, HB_gain = 32767. Encoded bytes differ for celt_rate roughly in [51200, 80896]. Other celt_exp2 callers pass values already in i16 range.
Fix: truncate at entry (let x = x as i16 as i32) or at this call site to mirror C; decide whether the imax(0, ..) clamp stays.

Evidence fingerprint: `manual:v1:celt-exp2-lacks-c-s-opus-val16-truncation-hybri-0df7fc55abeb5754`


## Fix


Cause: C's fixed-point celt_exp2 takes an opus_val16, so the hybrid
HB_gain call celt_exp2(-celt_rate) wraps celt_rate to 16 bits; Rust's
celt_exp2(i32) did not, giving HB_gain 32767 for celt_rate in about
[51200, 80896]. Rust also clamped HB_gain at 0 where C stores a
(possibly negative) opus_val16, so a negative celt_rate at low hybrid
bitrates gave Rust 0 vs C about -733, carried into the next frame's
gain fade via prev_hb_gain.

Fix: truncate the celt_exp2 input to i16 at entry (all other callers
already pass i16-range values), and store HB_gain as C does: wrapped to
16 bits, no clamp.

Regression tests: harness/tests/encoder_bugfix_differential.rs
bug_00011_hybrid_hb_gain_high_celt_rate_matches_c (144 kbps forced
hybrid SWB; failed before with "step 0: packet bytes differ (len 377)")
and bug_00011_hybrid_hb_gain_negative_celt_rate_matches_c (2 kbps then
32 kbps; failed before with "step 0: packet bytes differ (len 1276)"),
plus math_ops celt_exp2_wraps_input_to_i16.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 05aa4f7a576b6501a0694e357de31d1d19a7070b

### Verification summary (2026-12-20T21:36:48Z, deltic:manual run=verify-20261220T210308Z-0c560a23 verified_fix_run=fix-20261220T140115Z-38fc5129 verdict=close)

Verifier note: Manual verify: Verified on trunk 908f6fe (contains fix 196dedd2) vs C ref 788cc89c: celt_exp2 wraps input to i16 (C opus_val16 arg, mathops.h:431); HB_gain stored as wrapped opus_val16 with no clamp (opus_encoder.c:2061). Green with fix: harness bug_00011_hybrid_hb_gain_high_celt_rate_matches_c, bug_00011_hybrid_hb_gain_negative_celt_rate_matches_c, lib celt_exp2_wraps_input_to_i16. Mutant A (math_ops truncation reversed): celt_exp2_wraps_input_to_i16 fails (left 0, right 47868) and high_celt_rate fails "step 0: packet bytes differ (len 377)". Mutant B (encoder HB_gain clamp restored): negative_celt_rate fails "step 0: packet bytes differ (len 1276)" and high_celt_rate fails "packet length differs (Rust 373, C 377)". Restored, diff clean.

## Notes

- 2026-12-20 (gap CR pass, claude-opus-5-5): second trigger at the same line, low rate. 48 kHz mono, VBR, forced hybrid, SWB, set_bitrate(2000), 20 ms: total_bitRate 1600, silk 1633, celt_rate -33; C HB_gain ~ -733 (opus_val16, no clamp), Rust imax(0, ..) gives 0; prev_hb_gain carries the difference into gain_fade on the next frame. Fix: drop the clamp and store as opus_val16 together with the truncation fix.
