# ROP-BUG-NMI-00011 — celt_exp2 lacks C's opus_val16 truncation; hybrid HB_gain differs at high CELT rates

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/math_ops
- **Raised:** 2026-12-20T12:53:42Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T140115Z-38fc5129
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00011-run-fix-20261220T140115Z-38fc5129
- **Owner base:** ce29d0db9fdca9ffe6db59fcb81550ca98989193
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T14:01:15Z
- **Owner until:** 2026-12-20T18:01:15Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T140115Z-38fc5129)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:53:42Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C fixed-point celt_exp2 is `static OPUS_INLINE opus_val32 celt_exp2(opus_val16 x)` (celt/mathops.h:431). The hybrid HB gain call `HB_gain = Q15ONE - SHR32(celt_exp2(-celt_rate * QCONST16(1.f/1024, 10)), 1);` (opus_encoder.c:2061) passes an int that is converted to opus_val16 (wraps to 16 bits). ropus/src/celt/math_ops.rs:400 `pub fn celt_exp2(x: i32)` has no such truncation, and opus/encoder.rs about :2912 calls celt_exp2(-celt_rate), then imax(0, hb_gain) (a clamp C does not have).
Trigger (hand calculation, not run): mono 20 ms VBR, hybrid forced, 144 kbps: silk 78000, celt_rate 66000. C: -66000 as i16 = -464, integer = -1, exp2 ~ 23930, HB_gain ~ 8837. Rust: -66000 >> 10 = -65 < -15 -> 0, HB_gain = 32767. Encoded bytes differ for celt_rate roughly in [51200, 80896]. Other celt_exp2 callers pass values already in i16 range.
Fix: truncate at entry (let x = x as i16 as i32) or at this call site to mirror C; decide whether the imax(0, ..) clamp stays.

Evidence fingerprint: `manual:v1:celt-exp2-lacks-c-s-opus-val16-truncation-hybri-0df7fc55abeb5754`


## Fix

<unfixed — raised only>

## Notes

- 2026-12-20 (gap CR pass, claude-opus-5-5): second trigger at the same line, low rate. 48 kHz mono, VBR, forced hybrid, SWB, set_bitrate(2000), 20 ms: total_bitRate 1600, silk 1633, celt_rate -33; C HB_gain ~ -733 (opus_val16, no clamp), Rust imax(0, ..) gives 0; prev_hb_gain carries the difference into gain_fade on the next frame. Fix: drop the clamp and store as opus_val16 together with the truncation fix.
