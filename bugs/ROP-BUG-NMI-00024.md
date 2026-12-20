# ROP-BUG-NMI-00024 — Surround log_sum table has non-zero entries 9..16 where C's are zero, changing energy masks

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:56:44Z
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
- **State history:** Open (2026-12-20T12:56:44Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:01:20Z, deltic:auto role=fix run=fix-20261220T135614Z-f1dae49c branch=task/bug-ROP-BUG-NMI-00024-run-fix-20261220T135614Z-f1dae49c code=b4ec04f1222554b8fa4e8810ba00c4737b81671a gate=manual) -> Closed (2026-12-20T21:39:01Z, deltic:manual role=verify run=verify-20261220T211644Z-65693420 verified_fix_run=fix-20261220T135614Z-f1dae49c verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C opus_multistream_encoder.c:198-202 declares `static const celt_glog diff_table[17] = { GCONST(0.5000000f), ..., GCONST(0.0028123f) };` with 9 initialisers, so entries 9..16 are 0. ropus/src/opus/multistream.rs:296-315 fills 9..16 with gconst(0.0014060) ... gconst(0.0000110) ("pad with very small values for safety"). In fixed point low = diff >> (DB_SHIFT-1) reaches 15 for diff < 8.0, so entries 9..16 are used.
Trigger: log_sum(0, gconst(4.5)): low 9, frac 0. C returns (opus_val16)(b + 0) = 0 (0x4800000 truncates to 0); Rust returns (b + 23589) as i16 = 23589. surround_analysis calls log_sum for every band of every channel; real 5.1/7.1 content gives band diffs of 4-8 log2 units, so CELT sub-encoders get different energy_mask values and surround packets can differ from C. The 6ch family-1 grid test passing does not cover this.
Fix: entries 9..16 = 0, fix the comment, add a unit test log_sum(0, gconst(4.5)) == 0. Check whether this contributes to ROP-BUG-NMI-00001.

Evidence fingerprint: `manual:v1:surround-log-sum-table-has-non-zero-entries-9-1-9debc8e04d116fd7`


## Fix


Cause: C opus_multistream_encoder.c logSum declares diff_table[17] with
9 initialisers, so entries 9..16 are zero. The Rust port padded them
with small non-zero values. In fixed point low = diff >> (DB_SHIFT-1)
reaches 15 for diff < 8.0, so those entries are used: log_sum(0, 4.5)
returned 23589 where C returns 0, changing surround energy masks.

Fix: entries 9..16 are 0, matching C.

Test: opus::multistream::tests::test_log_sum_diff_table_tail_is_zero
(failed with left 23589, right 0 before the fix).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:39:01Z, deltic:manual run=verify-20261220T211644Z-65693420 verified_fix_run=fix-20261220T135614Z-f1dae49c verdict=close)

Verifier note: Manual verify: Verified on trunk 9597bac (fix b4ec04f). opus::multistream::tests::test_log_sum_diff_table_tail_is_zero green. Restored the old non-zero 9..16 entries locally: test selected and fails at multistream.rs:2576 left 23589 right 0; restored -> green. Matches C opus_multistream_encoder.c diff_table[17] with 9 initialisers.

## Notes
