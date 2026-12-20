# ROP-BUG-NMI-00033 — celt::tables::E_MEANS is public, documented as C eMeans, but all 25 values are wrong

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/tables
- **Raised:** 2026-12-20T14:00:38Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T210708Z-5fab4559
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00033-run-fix-20261220T210708Z-5fab4559
- **Owner base:** 83c1fcd091ee19fc1b6b996077d58bad0ae945b8
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T21:07:08Z
- **Owner until:** 2026-12-21T01:07:08Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T210708Z-5fab4559)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T14:00:38Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/tables.rs:5-10: `pub static E_MEANS: [i8; 25] = [9, 10, 10, 11, ...]` with the doc "Matches C eMeans[25] from quant_bands.c. Used by denormalise_bands". C quant_bands.c fixed eMeans is {103,100,92,85,81,77,...,60}; 25 of 25 entries differ (compared by script). The codec uses the correct copy, quant_bands::EMEANS (quant_bands.rs:26, 25/25 match); nothing in ropus, harness or capi references tables::E_MEANS.
Trigger: external code reading ropus::celt::tables::E_MEANS (pub via lib.rs:112 pub mod celt and celt/mod.rs pub mod tables) gets wrong band means while the doc says they are C's. Codec output unaffected.
Fix: delete tables.rs and its pub mod (dead code) or re-export quant_bands::EMEANS. Removing a pub item is a public API change; see also ROP-BUG-NMI-00003 on narrowing pub internals.

Evidence fingerprint: `manual:v1:celt-tables-e-means-is-public-documented-as-c-e-983315b15c4406d2`


## Fix

<unfixed — raised only>

## Notes
