# ROP-BUG-NMI-00017 — Hybrid decode runs CELT instead of PLC when redundancy leaves CELT len <= 1 (C conceals)

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/decoder
- **Raised:** 2026-12-20T12:55:09Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135614Z-ac7b80bd
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00017-run-fix-20261220T135614Z-ac7b80bd
- **Owner base:** 030d41b8c9449bf096edab187c31b077d7f1eff5
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:14Z
- **Owner until:** 2026-12-20T17:56:14Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135614Z-ac7b80bd)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:55:09Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/decoder.rs:1538-1539 decides loss from the whole slice: `let data_len = data.map_or(0, |d| d.len()); if data.is_none() || data_len <= 1 { self.decode_lost(..) }`. opus/decoder.rs:1061-1066 passes the whole frame slice; redundancy is subtracted only from the local len and via dec.reduce_storage (:983-991). C passes the reduced len (opus_decoder.c:606) and celt_decoder.c:1277 conceals when len <= 1.
Trigger: crafted hybrid packet where the redundancy flag decodes 1 and ec_dec_uint(256)+2 exceeds what remains, so the sanity branch sets len = 0, redundancy_bytes = 0 (opus_decoder.c:516-526; Rust :985-989). C calls CELT with len 0 -> noise PLC (start 17) and PLC state updates; Rust decodes the CELT layer from the remaining range coder. PCM and subsequent decoder state differ. C notes this sanity path is "not normative", but the repo rule is C parity, and the state divergence persists into later frames.
(A second reviewer judged this unreachable; that reasoning was backwards: the sanity branch is what sets len = 0.)
Fix: use dec.storage() for the loss test when a decoder is passed, or pass &frame_data[..len]. Add a regression test against C.

Evidence fingerprint: `manual:v1:hybrid-decode-runs-celt-instead-of-plc-when-red-a06291e4cba320e7`


## Fix

<unfixed — raised only>

## Notes
