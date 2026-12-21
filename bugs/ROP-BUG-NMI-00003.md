# ROP-BUG-NMI-00003 — Public celt::vq::alg_quant writes past fixed 176-element stack arrays via get_unchecked when n > 176

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** celt/vq
- **Raised:** 2026-12-20T12:49:23Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261221T195150Z-3c7fdc66
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00003-run-fix-20261221T195150Z-3c7fdc66
- **Owner base:** 69e27c9515bd34f416e53fce281db9c507423d34
- **Owner fingerprint:** -
- **Owner since:** 2026-12-21T19:51:50Z
- **Owner until:** 2026-12-21T23:51:50Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261221T195150Z-3c7fdc66)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:49:23Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/), read-only; not run.

Observation: ropus/src/celt/vq.rs `alg_quant` (pub, reachable as ropus::celt::vq::alg_quant because lib.rs:112 `pub mod celt;` and celt/mod.rs:16 `pub mod vq;` are public) allocates `let mut iy = [0i32; 176 + 3];` and calls `op_pvq_search`, which has `let mut y = [0i32; 176]; let mut signx = [0i32; 176];` and loops `for j in 0..n { uc_set!(signx, j, ..); uc_set!(y, j, 0); }`. `uc_set!` (lib.rs:258) is `unsafe { *slice.get_unchecked_mut(idx) = val }`. The only bound on n is a comment (caller keeps n <= 176) and debug_assert!(n > 1). C sizes these arrays from N (vq.c ALLOC(y,N), ALLOC(signx,N), ALLOC(iy,N+3)).

Trigger (safe code): RangeEncoder::new(&mut [0u8;64]) then ropus::celt::vq::alg_quant(&mut enc, &mut vec![1<<20;178], 178, 1, 0, 1, i32::MAX, false). Spread 0 skips exp_rotation; signx/y writes at j=176,177 are out of bounds of 176-element stack arrays: undefined behaviour from a safe public function. The codec's own calls never pass n > 176, so normal encode/decode is unaffected.

Expected: a safe public function cannot cause UB for any input. Fix: make the internal vq entry points pub(crate) (same approach as ROP-BUG-FLUX-00007 for silk_lpc_analysis_filter), and/or assert!(n as usize <= 176) at entry. Check other pub fns that use uc!/uc_set! with caller-controlled lengths in the same change.

Evidence fingerprint: `manual:v1:public-celt-vq-alg-quant-writes-past-fixed-176--310bb42e303473ae`


## Fix

<unfixed — raised only>

## Notes

- 2026-12-20 (same CR pass, claude-opus-5-5): more instances of the same cause (public safe CELT DSP fns reaching uc!/get_unchecked with caller-controlled lengths). celt/simd.rs:52-66 xcorr_kernel_simd guards only with debug_assert!; pub fn celt::pitch::xcorr_kernel and celt_pitch_xcorr (pitch.rs:124, :163) are reachable from safe code. Release-build triggers: ropus::celt::pitch::xcorr_kernel(&[1,2,3], &[0;3], &mut [0;4], 3) reads y[3..5] out of bounds; ropus::celt::lpc::celt_autocorr(&[0,0], &mut [0;5], None, 0, 4, 2) wraps fast_n = n - lag (lpc.rs:121-130) to ~2^64 and reads far past the input. Not reachable from packet data. Fix together: pub(crate) for these entry points (and celt_fir/celt_iir), or real assert!s at entry (assert!(lag < n) in celt_autocorr).
- 2026-12-20 (lead, claude-opus-5-5): partial fix landed as 5b89388: `alg_quant` now hard-asserts n <= 176 (panic, not out-of-bounds write). Still open, so the bug stays Open: the other unchecked instances recorded here (`xcorr_kernel`, `celt_pitch_xcorr`, `celt_autocorr` reachable from safe public callers). Planned route: the 0.14 visibility narrowing (pub(crate) internals), or per-function asserts if that slips.
