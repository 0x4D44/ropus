# ROP-BUG-NMI-00019 — CELT decoder set_start_band accepts nb_ebands (21); C rejects value >= nbEBands

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/decoder
- **Raised:** 2026-12-20T12:55:32Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135834Z-34b7715c
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00019-run-fix-20261220T135834Z-34b7715c
- **Owner base:** 22aa8e5f49f4df8375c5e041137ed50256b3b798
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:58:34Z
- **Owner until:** 2026-12-20T17:58:34Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135834Z-34b7715c)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:55:32Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/decoder.rs:2100 `if band < 0 || band > self.mode.nb_ebands`; C celt_decoder.c:1752 `if (value<0 || value>=st->mode->nbEBands) goto bad_arg;`. The encoder's SetStartBand already uses >=.
Trigger: dec.set_start_band(21) returns Ok where C returns OPUS_BAD_ARG; decoding then runs with every band loop empty (no panic).
Fix: use >=; add a case to ctl_error_paths_and_sticky_error_clear.

Evidence fingerprint: `manual:v1:celt-decoder-set-start-band-accepts-nb-ebands-2-a69d3885e5aa84f0`


## Fix

<unfixed — raised only>

## Notes
