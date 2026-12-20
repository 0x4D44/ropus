# ROP-BUG-NMI-00017 — Hybrid decode runs CELT instead of PLC when redundancy leaves CELT len <= 1 (C conceals)

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/decoder
- **Raised:** 2026-12-20T12:55:09Z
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
- **State history:** Open (2026-12-20T12:55:09Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:24:13Z, deltic:auto role=fix run=fix-20261220T135614Z-ac7b80bd branch=task/bug-ROP-BUG-NMI-00017-run-fix-20261220T135614Z-ac7b80bd code=ce24ef529c9d01114525928c373624b2153acd68 gate=manual) -> Closed (2026-12-20T21:38:20Z, deltic:manual role=verify run=verify-20261220T205911Z-9796401d verified_fix_run=fix-20261220T135614Z-ac7b80bd verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/decoder.rs:1538-1539 decides loss from the whole slice: `let data_len = data.map_or(0, |d| d.len()); if data.is_none() || data_len <= 1 { self.decode_lost(..) }`. opus/decoder.rs:1061-1066 passes the whole frame slice; redundancy is subtracted only from the local len and via dec.reduce_storage (:983-991). C passes the reduced len (opus_decoder.c:606) and celt_decoder.c:1277 conceals when len <= 1.
Trigger: crafted hybrid packet where the redundancy flag decodes 1 and ec_dec_uint(256)+2 exceeds what remains, so the sanity branch sets len = 0, redundancy_bytes = 0 (opus_decoder.c:516-526; Rust :985-989). C calls CELT with len 0 -> noise PLC (start 17) and PLC state updates; Rust decodes the CELT layer from the remaining range coder. PCM and subsequent decoder state differ. C notes this sanity path is "not normative", but the repo rule is C parity, and the state divergence persists into later frames.
(A second reviewer judged this unreachable; that reasoning was backwards: the sanity branch is what sets len = 0.)
Fix: use dec.storage() for the loss test when a decoder is passed, or pass &frame_data[..len]. Add a regression test against C.

Evidence fingerprint: `manual:v1:hybrid-decode-runs-celt-instead-of-plc-when-red-a06291e4cba320e7`


## Fix


Cause: opus decode_frame passed the whole frame slice to the CELT decoder,
whose loss test reads the slice length. C passes the length left after
redundancy (opus_decoder.c:606), so when the redundancy sanity branch sets
len = 0, C conceals CELT while ropus decoded the CELT layer from the range
coder.

Fix: pass data[..len] (the post-redundancy length) to decode_with_ec, as C
does. CELT's bit budget still comes from the range decoder storage.

Regression test: harness c_ref_differential
test_hybrid_redundancy_sanity_branch_conceals_celt_like_c decodes a 60-byte
truncated hybrid FB stereo packet that hits the sanity branch and compares
PCM with C (failed at sample 13 before the fix).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:38:20Z, deltic:manual run=verify-20261220T205911Z-9796401d verified_fix_run=fix-20261220T135614Z-ac7b80bd verdict=close)

Verifier note: Manual verify: Verified on trunk 9597bac (fix ce24ef5). harness c_ref_differential test_hybrid_redundancy_sanity_branch_conceals_celt_like_c green (1 passed). Fix's non-test hunk reverted locally (celt_data = data, whole slice): test selected and fails at c_ref_differential.rs:281 'first PCM sample where Rust and C differ' left Some(13) right None; restored -> green. Root cause matches C opus_decoder.c:606 (CELT gets post-redundancy len). Follow-on check: packet then 3 lost frames (48k st 960) and 36 sr/ch/PLC-size combos decode bit-exact with C on trunk; the sample-638 lost-frame divergence the fixer saw does not reproduce.

## Notes
