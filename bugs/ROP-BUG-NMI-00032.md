# ROP-BUG-NMI-00032 — silk_nlsf_encode returns survivor 0's RD value instead of the minimum, unlike C

- **State:** Fixed
- **Priority:** Could
- **Severity:** Low
- **Area:** silk/encoder
- **Raised:** 2026-12-20T13:59:06Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T223630Z-cb10df96
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00032-run-verify-20261220T223630Z-cb10df96
- **Owner base:** 310dee1bb2d25c6832bd7f8c384ceed33e7a4312
- **Owner fingerprint:** sha256:06f9ce9c190f6b9b37673fd70325d73939f49928dc84a6f7b584db1c9ef0494b
- **Owner since:** 2026-12-20T22:36:30Z
- **Owner until:** 2026-12-21T02:36:30Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T223630Z-cb10df96)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T13:59:06Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:51:14Z, deltic:auto role=fix run=fix-20261220T205903Z-372557e3 branch=task/bug-ROP-BUG-NMI-00032-run-fix-20261220T205903Z-372557e3 code=bb6f7dcbda7953c81cf79a14a1fdacccac2af790 gate=manual)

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

## Notes
