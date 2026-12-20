# ROP-BUG-NMI-00032 — silk_nlsf_encode returns survivor 0's RD value instead of the minimum, unlike C

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** silk/encoder
- **Raised:** 2026-12-20T13:59:06Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T205903Z-372557e3
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00032-run-fix-20261220T205903Z-372557e3
- **Owner base:** cbdfd58ba5011468bd7722b905a2d84bf443564d
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T20:59:03Z
- **Owner until:** 2026-12-21T00:59:03Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T205903Z-372557e3)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T13:59:06Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/encoder.rs:2289-2309 sorts a copy (`let mut rd_copy = rd_q25.clone(); ... silk_insertion_sort_increasing(&mut rd_copy, &mut idx_arr, n_surv, 1)`) and then returns `rd_q25[0]` from the unsorted array. C NLSF_encode.c sorts RD_Q25 in place (silk_insertion_sort_increasing(RD_Q25, &bestIndex, nSurvivors, 1)) and returns RD_Q25[0], the minimum.
Trigger: any frame where survivor 0 does not win after the trellis and stage-1 rate term, e.g. RD_Q25 = {500, 300}: C returns 300, Rust 500.
Impact: indices and quantised NLSFs are correct (best_index is right); silk_process_nlsfs ignores the return value (encoder.rs:2374), so the bitstream is unaffected. Unit tests at encoder.rs:10635/10660 read it.
Fix: return rd_copy[0] (or sort in place as C does); add an assertion that the return equals the minimum RD.

Evidence fingerprint: `manual:v1:silk-nlsf-encode-returns-survivor-0-s-rd-value--5911a66652b37eef`


## Fix

<unfixed — raised only>

## Notes
