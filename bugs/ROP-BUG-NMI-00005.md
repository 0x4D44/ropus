# ROP-BUG-NMI-00005 — Crafted DNN weight blob panics in find_idx_check; parse_weights accepts blobs C rejects

- **State:** Fixed
- **Priority:** Should
- **Severity:** Medium
- **Area:** dnn/core
- **Raised:** 2026-12-20T12:50:57Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T210426Z-77c82322
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00005-run-verify-20261220T210426Z-77c82322
- **Owner base:** 2bb36d8035910db2f01f49b3f8909fe9052cb52d
- **Owner fingerprint:** sha256:387e0911aecc223cee4b599d77df929c28640a702c090683738bfb7e8baaae39
- **Owner since:** 2026-12-20T21:04:26Z
- **Owner until:** 2026-12-21T01:04:26Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T210426Z-77c82322)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:50:57Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:13:51Z, deltic:auto role=fix run=fix-20261220T135616Z-fc4179f9 branch=task/bug-ROP-BUG-NMI-00005-run-fix-20261220T135616Z-fc4179f9 code=8a874005b2918adc5f587b23a64272e1acbc848d gate=manual)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/core.rs find_idx_check (about :1090-1098): `let nb_blocks = idx[pos] as usize; pos += 1; if pos + nb_blocks > idx.len()` and `let col_pos = idx[pos] as usize; if col_pos + 3 >= nb_in`. A negative i32 becomes a huge usize.
Trigger: OpusEncoder::load_dnn_blob (or the decoder set_dnn_blob path) with a blob whose gdense1_weights_idx record is FF FF FF FF. Debug: `pos + nb_blocks` overflows and panics. Release: the sum wraps to 0, the check passes, and `for _ in 0..usize::MAX` indexes past the 1-element vec and panics. load_model returns Result, so callers expect Err(-1), not a panic. (C is also broken here: nb_blocks = -1 loops forever.)

Related validation gaps in the same parser (core.rs about :991-1060, :903-906):
- C parse_weights rejects a zero-size record (accepts only ret > 0); Rust accepts it.
- C find_array_entry takes the first record by name, then checks size; Rust .find(name && size) skips a wrong-sized first duplicate and uses a later one.
- conv2d_init accepts a missing float_weights record, but compute_conv2d later does .expect("conv2d requires float weights"): a blob without conv2d_1_weight_float loads, then panics on the first PitchDNN call.

Expected: any malformed blob is rejected with an error at load time, never a panic. Fix: reject idx[pos] < 0 and col_pos < 0 before casting and use checked_add; reject size == 0; match by name first then compare size; fail init_pitchdnn when conv weights are absent. Add tests next to test_linear_init_sparse_idx_*.

Evidence fingerprint: `manual:v1:crafted-dnn-weight-blob-panics-in-find-idx-chec-b52cde4188a2a531`


## Fix


Cause: find_idx_check cast i32 sparse-index entries to usize, so a
negative block count or column (e.g. FF FF FF FF) overflowed pos +
nb_blocks / col_pos + 3 and panicked (debug) or ran past the vec
(release). The parser also diverged from C parse_lpcnet_weights.c:
parse_weights accepted zero-size records (C requires size > 0),
find_array_check matched name AND size so a later right-sized duplicate
won over a wrong-sized first one (C takes the first by name), and
init_pitchdnn loaded a blob without conv2d float weights, which then
panicked in compute_conv2d.

Fix: reject negative idx entries via usize::try_from with
overflow-free bounds checks; reject size == 0 records in parse_weights;
find_array_check finds the first record by name, then checks size;
init_pitchdnn errors when either conv2d layer has no float weights.
Valid blobs load as before.

Tests: dnn::core::tests::test_find_idx_check_negative_entries_are_err,
test_parse_weights_rejects_zero_size_record,
test_find_array_check_uses_first_record_by_name, and
dnn::pitchdnn::tests::test_init_rejects_missing_conv2d_weights; all
failed before the fix and pass after.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

## Notes
