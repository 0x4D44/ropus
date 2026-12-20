# ROP-BUG-NMI-00025 — Projection decoder saturates the demix accumulation where C wraps int16

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:00Z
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
- **State history:** Open (2026-12-20T12:57:00Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:30:18Z, deltic:auto role=fix run=fix-20261220T210720Z-3172b803 branch=task/bug-ROP-BUG-NMI-00025-run-fix-20261220T210720Z-3172b803 code=94b6373c66bbc22cdc8b277a488f9f0f69e804a7 gate=manual) -> Closed (2026-12-20T22:43:50Z, deltic:manual role=verify run=verify-20261220T223550Z-1c366b1f verified_fix_run=fix-20261220T210720Z-3172b803 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/multistream.rs:2118 `output[out_idx] = sat16(output[out_idx] as i32 + ((tmp + 16384) >> 15));`. C mapping_matrix.c:218 `output[MATRIX_INDEX(output_rows, row, i)] += (tmp + 16384) >> 15;` on opus_int16 output, which wraps on gcc/clang/MSVC. No comment marks the saturation as intentional.
Trigger: FOA projection decoder (4 ch, 2 streams, 2 coupled); loud or crafted packets where several stream channels are near +32767 at the same sample: e.g. row sum about 55938 -> C -9598 (wrapped), Rust 32767. Per-step saturation also makes Rust's result order-dependent.
Note: Rust's behaviour is arguably better audio, so this is a decision: match C (wrapping) or document the deviation. Add a loud-FOA differential test either way.

Evidence fingerprint: `manual:v1:projection-decoder-saturates-the-demix-accumula-b4ef7913d2b8a76b`


## Fix


C mapping_matrix_multiply_channel_out_short accumulates into opus_int16
with +=, which wraps. Rust saturated each step, so loud FOA input gave
32767 where C gives a wrapped value, and the result depended on order.
Wrap like C (partner decision: match C).

Test: opus::multistream::tests::test_mapping_matrix_multiply_out_wraps_like_c;
before the fix it failed with left 32767, right -9538.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: d95bc44e1a52b9bab56a2c0cf95422c9f587716a

### Verification summary (2026-12-20T22:43:50Z, deltic:manual run=verify-20261220T223550Z-1c366b1f verified_fix_run=fix-20261220T210720Z-3172b803 verdict=close)

Verifier note: Manual verify: Two-eyes verify on trunk 88c3cca: multistream.rs demix accumulate now wraps (as i16), matching C mapping_matrix.c:218 int16 += (partner decision: wrap like C). Mutant: restored sat16() -> test_mapping_matrix_multiply_out_wraps_like_c FAILED left 32767 right -9538; restored -> 1 passed. Residual: no loud-FOA decoder differential vs C was added (unit-level only); not minted.

## Notes
