# ROP-BUG-NMI-00003 — Public celt::vq::alg_quant writes past fixed 176-element stack arrays via get_unchecked when n > 176

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** celt/vq
- **Raised:** 2026-12-20T12:49:23Z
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
- **State history:** Open (2026-12-20T12:49:23Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-22T01:58:01Z, deltic:auto role=fix run=fix-20261222T015719Z-57c8117f branch=task/bug-ROP-BUG-NMI-00003-run-fix-20261222T015719Z-57c8117f code=88677ba gate=manual) -> Closed (2026-12-22T11:03:51Z, deltic:manual role=verify run=verify-20261222T105631Z-a6c74a4b verified_fix_run=fix-20261222T015719Z-57c8117f verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/), read-only; not run.

Observation: ropus/src/celt/vq.rs `alg_quant` (pub, reachable as ropus::celt::vq::alg_quant because lib.rs:112 `pub mod celt;` and celt/mod.rs:16 `pub mod vq;` are public) allocates `let mut iy = [0i32; 176 + 3];` and calls `op_pvq_search`, which has `let mut y = [0i32; 176]; let mut signx = [0i32; 176];` and loops `for j in 0..n { uc_set!(signx, j, ..); uc_set!(y, j, 0); }`. `uc_set!` (lib.rs:258) is `unsafe { *slice.get_unchecked_mut(idx) = val }`. The only bound on n is a comment (caller keeps n <= 176) and debug_assert!(n > 1). C sizes these arrays from N (vq.c ALLOC(y,N), ALLOC(signx,N), ALLOC(iy,N+3)).

Trigger (safe code): RangeEncoder::new(&mut [0u8;64]) then ropus::celt::vq::alg_quant(&mut enc, &mut vec![1<<20;178], 178, 1, 0, 1, i32::MAX, false). Spread 0 skips exp_rotation; signx/y writes at j=176,177 are out of bounds of 176-element stack arrays: undefined behaviour from a safe public function. The codec's own calls never pass n > 176, so normal encode/decode is unaffected.

Expected: a safe public function cannot cause UB for any input. Fix: make the internal vq entry points pub(crate) (same approach as ROP-BUG-FLUX-00007 for silk_lpc_analysis_filter), and/or assert!(n as usize <= 176) at entry. Check other pub fns that use uc!/uc_set! with caller-controlled lengths in the same change.

Evidence fingerprint: `manual:v1:public-celt-vq-alg-quant-writes-past-fixed-176--310bb42e303473ae`


## Fix


HLD step 5: every function that holds unchecked indexing (uc!, uc_set!,
uc_mut!, get_unchecked) now asserts its own length and bound
preconditions once at entry, outside any loop. With unstable-internals on,
the internals can panic on bad input but can no longer read or write out
of bounds. Most of these were debug_assert! before, so release builds had
no check at all.

Asserts added (function: precondition):
- celt/fft.rs fft_downshift: x.len() >= n
- celt/fft.rs kf_bfly2: fout.len() >= 8 * n
- celt/fft.rs kf_bfly4: fout.len() >= 4 * n (m == 1), else
  fout covers (n - 1) * mm + 4 * m and twiddles index 3 * (m - 1) * fstride
- celt/fft.rs kf_bfly3: same, radix 3
- celt/fft.rs kf_bfly5: same, radix 5
  (shared helper assert_bfly_bounds)
- celt/fft.rs opus_fft: fin, fout and bitrev hold nfft
- celt/fft.rs opus_ifft: fin, fout and bitrev hold nfft
- celt/simd.rs xcorr_kernel_simd: x.len() >= len, y.len() >= len + 3
- celt/simd.rs denormalise_band_simd: x and out hold len
- celt/simd.rs mdct_window_simd: output and window hold overlap
- celt/vq.rs exp_rotation1: x.len() >= len
- celt/vq.rs normalise_residual: iy and x hold n
- celt/vq.rs extract_collapse_mask: iy.len() >= b * n0
- celt/vq.rs op_pvq_search: 1 <= n <= 176, x and iy hold n
- silk/common.rs silk_lpc_analysis_filter: d >= 1, s holds len,
  a_q12 holds d
- silk/encoder.rs silk_noise_shape_quantizer: length <= 80,
  predict order <= 16 and covered by a_q12, 1 <= shaping order <= 24 and
  covered by ar_shp_q13
- silk/encoder.rs silk_warped_autocorrelation: input holds length,
  order even and <= 24
- silk/encoder.rs silk_corr_matrix: order >= 1, x holds l + order - 1
- silk/encoder.rs silk_corr_vector: t holds l, x holds l + order - 1
- silk/encoder.rs silk_burg_modified: d <= subfr_length,
  x holds subfr_length * nb_subfr
- celt/pitch.rs celt_pitch_xcorr: max_pitch > 0, x holds len, xcorr holds
  max_pitch, y holds len + max_pitch - 1 (doc comment said len +
  max_pitch, one more than the code reads; corrected)
- celt/lpc.rs celt_autocorr: lag <= n

Unchanged: celt/simd.rs celt_maxabs32_simd (its bounds come from
x.len(), so it has no precondition), and celt/mdct.rs clt_mdct_backward
(already asserts its buffers and pins the FFT state to the static tables).
opus_fft and opus_ifft trust bitrev entries: KissFftState values only come
from the static tables (opus_fft is pub(crate); opus_ifft is unsafe fn).

Regression tests: harness/tests/internal_entry_asserts.rs, one
should_panic test per entry point named in the bug (pitch_downsample with
len < 4, xcorr_kernel, celt_pitch_xcorr, alg_unquant with a short x),
each expecting the new assert's message. With the ropus/src change
reverse-applied all four fail in a debug build: each panics only at the
debug_assert that guards the unchecked read (absent in release, where the
read goes out of bounds).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-22T11:03:51Z, deltic:manual run=verify-20261222T105631Z-a6c74a4b verified_fix_run=fix-20261222T015719Z-57c8117f verdict=close)

Verifier note: Manual verify: Base origin/main eaf0f11 (fix 88677ba+5b89388). cargo test -p ropus: 1944+3+7 pass. harness --test internal_entry_asserts 4/4 pass; vq unit alg_quant_rejects_n_above_max_band_width pass; scratch original trigger alg_quant n=178 panics at assert (debug+release). Mutants, each caught on should_panic expected-text: M2 celt_autocorr lag<=n removed -> pitch_downsample_short_len; M3 xcorr_kernel_simd assert->debug_assert -> xcorr_kernel_short_y; M4 celt_pitch_xcorr assert->debug_assert -> celt_pitch_xcorr_short_y; M5 normalise_residual assert->debug_assert -> alg_unquant_short_x. M1c both alg_quant+op_pvq_search n<=176 asserts removed -> n=178 tests abort get_unchecked_mut vq.rs:278 (original UB). Removing only one still passes (layered). Entry asserts outside loops. Conformance not run.

## Notes

- 2026-12-20 (same CR pass, claude-opus-5-5): more instances of the same cause (public safe CELT DSP fns reaching uc!/get_unchecked with caller-controlled lengths). celt/simd.rs:52-66 xcorr_kernel_simd guards only with debug_assert!; pub fn celt::pitch::xcorr_kernel and celt_pitch_xcorr (pitch.rs:124, :163) are reachable from safe code. Release-build triggers: ropus::celt::pitch::xcorr_kernel(&[1,2,3], &[0;3], &mut [0;4], 3) reads y[3..5] out of bounds; ropus::celt::lpc::celt_autocorr(&[0,0], &mut [0;5], None, 0, 4, 2) wraps fast_n = n - lag (lpc.rs:121-130) to ~2^64 and reads far past the input. Not reachable from packet data. Fix together: pub(crate) for these entry points (and celt_fir/celt_iir), or real assert!s at entry (assert!(lag < n) in celt_autocorr).
- 2026-12-20 (lead, claude-opus-5-5): partial fix landed as 5b89388: `alg_quant` now hard-asserts n <= 176 (panic, not out-of-bounds write). Still open, so the bug stays Open: the other unchecked instances recorded here (`xcorr_kernel`, `celt_pitch_xcorr`, `celt_autocorr` reachable from safe public callers). Planned route: the 0.14 visibility narrowing (pub(crate) internals), or per-function asserts if that slips.
