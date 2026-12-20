# ROP-BUG-NMI-00032 — silk_nlsf_encode returns survivor 0's RD value instead of the minimum, unlike C

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** silk/encoder
- **Raised:** 2026-12-20T13:59:06Z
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
- **State history:** Open (2026-12-20T13:59:06Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:51:14Z, deltic:auto role=fix run=fix-20261220T205903Z-372557e3 branch=task/bug-ROP-BUG-NMI-00032-run-fix-20261220T205903Z-372557e3 code=bb6f7dcbda7953c81cf79a14a1fdacccac2af790 gate=manual) -> Closed (2026-12-20T22:44:04Z, deltic:manual role=verify run=verify-20261220T223630Z-cb10df96 verified_fix_run=fix-20261220T205903Z-372557e3 verdict=close)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/encoder.rs:2289-2309 sorts a copy (`let mut rd_copy = rd_q25.clone(); ... silk_insertion_sort_increasing(&mut rd_copy, &mut idx_arr, n_surv, 1)`) and then returns `rd_q25[0]` from the unsorted array. C NLSF_encode.c sorts RD_Q25 in place (silk_insertion_sort_increasing(RD_Q25, &bestIndex, nSurvivors, 1)) and returns RD_Q25[0], the minimum.
Trigger: any frame where survivor 0 does not win after the trellis and stage-1 rate term, e.g. RD_Q25 = {500, 300}: C returns 300, Rust 500.
Impact: indices and quantised NLSFs are correct (best_index is right); silk_process_nlsfs ignores the return value (encoder.rs:2374), so the bitstream is unaffected. Unit tests at encoder.rs:10635/10660 read it.
Fix: return rd_copy[0] (or sort in place as C does); add an assertion that the return equals the minimum RD.

Evidence fingerprint: `manual:v1:silk-nlsf-encode-returns-survivor-0-s-rd-value--5911a66652b37eef`


## Fix


C NLSF_encode.c sorts RD_Q25 in place and returns RD_Q25[0], the minimum.
Rust sorted a copy and returned survivor 0's unsorted RD. Sort in place.
The bitstream was unaffected (best_index was right; the caller ignores
the return value).

Test: harness/tests/parity_fix_differential.rs
nlsf_encode_returns_min_rd_like_c compares indices, quantised NLSFs and
the return value with C silk_NLSF_encode over 2000 random inputs.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T22:44:04Z, deltic:manual run=verify-20261220T223630Z-cb10df96 verified_fix_run=fix-20261220T205903Z-372557e3 verdict=close)

Verifier note: Manual verify: Two-eyes verify on trunk 88c3cca: silk_nlsf_encode sorts rd_q25 in place and returns rd_q25[0], as C NLSF_encode.c:113-121. Mutant: reverted bb6f7dcb encoder.rs hunk -> harness parity_fix_differential nlsf_encode_returns_min_rd_like_c FAILED case 0 (Rust 18475956, C 17569141); restored -> 1 passed.

## Notes
