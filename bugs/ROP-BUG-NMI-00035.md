# ROP-BUG-NMI-00035 — DEEP_PLC Burg cepstrum uses double constants and products where C uses float

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** dnn/lpcnet
- **Raised:** 2026-12-20T14:03:05Z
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
- **State history:** Open (2026-12-20T14:03:05Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:51:37Z, deltic:auto role=fix run=fix-20261220T210840Z-75dbab77 branch=task/bug-ROP-BUG-NMI-00035-run-fix-20261220T210840Z-75dbab77 code=a93f92aded3bbbb95bca96159cfd04123b11275b gate=manual) -> Closed (2026-12-20T22:44:46Z, deltic:manual role=verify run=verify-20261220T223932Z-e43afb52 verified_fix_run=fix-20261220T210840Z-75dbab77 verdict=close)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/lpcnet.rs:62 `const FIND_LPC_COND_FAC: f64 = 1e-5;` and :900 `caf[0] = c0_full + FIND_LPC_COND_FAC * c0_full + 1e-9;`. C dnn/burg.c:41 `#define FIND_LPC_COND_FAC 1e-5f` and :129 `... + 1e-9f` (float constants promoted to double: 9.99999974738e-06 and 1e-9f). The same constant feeds nrg_f (:241).
burg.c:142 `C_first_row[k] -= x_ptr[n] * x_ptr[n-k-1];` rounds the product in float, then subtracts in double; Rust (:910-912, and C_last_row likewise) multiplies in f64. Also freq.c compute_burg_cepstrum's Eburg scale `.45*g*(1.f/(...))` is a double expression; Rust :988 does it all in f32.
Trigger: every neural-PLC concealment that runs burg_cepstral_analysis (lpcnet.rs:2520 via conceal): last-bit differences in CAf/CAb, then LPC, Eburg and plc_features. DEEP_PLC is Tier-2 (SNR-bounded), but this is a precision mismatch rather than float ordering, and the same function copies C's double promotion elsewhere on purpose (comments at :1002 and :1020).
Fix: use 1e-5f32 as f64 and 1e-9f32 as f64; compute the products in f32 then widen; do the Eburg scale in f64. Check the tier-2 SNR tests still pass (they should improve or hold).

Evidence fingerprint: `manual:v1:deep-plc-burg-cepstrum-uses-double-constants-an-1dd43e998b21bdce`


## Fix


Match the C reference's mixed precision in the Burg cepstrum path:
- burg.c: FIND_LPC_COND_FAC and the CAf/CAb seed use float constants
  (1e-5f, 1e-9f) promoted to double.
- burg.c:142-143: the correlation-row update products are rounded in
  float, then subtracted in double.
- freq.c:172: the Eburg scale .45*g*(1.f/WS^3) is a double expression.
- freq.c:68: compute_band_energy_inverse's 1.f/(tmp + 1e-9) runs in
  double (1e-9 is a double literal). Not in the bug record; found by the
  same differential test after the listed fixes, same cause.

Test: harness-deep-plc/tests/burg_cepstral_analysis_diff.rs
silk_burg_analysis_random_bit_exact and
burg_cepstral_analysis_random_bit_exact compare against C bit for bit
over 200 randomised frames each.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T22:44:46Z, deltic:manual run=verify-20261220T223932Z-e43afb52 verified_fix_run=fix-20261220T210840Z-75dbab77 verdict=close)

Verifier note: Manual verify: Two-eyes verify on trunk 88c3cca: lpcnet.rs uses 1e-5f/1e-9f promoted, f32 products then f64 subtract (burg.c:129,142-143), f64 Eburg scale (freq.c:172) and f64 1/(tmp+1e-9) (freq.c:68), all checked vs 788cc89c. Mutant: reverted a93f92ad lpcnet.rs -> silk_burg_analysis_random_bit_exact FAILED (A[0] bits differ) and burg_cepstral_analysis_random_bit_exact FAILED (ceps[2] bits differ); restored -> 4 passed.

## Notes
