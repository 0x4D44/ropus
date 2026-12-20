# ROP-BUG-NMI-00019 — CELT decoder set_start_band accepts nb_ebands (21); C rejects value >= nbEBands

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/decoder
- **Raised:** 2026-12-20T12:55:32Z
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
- **State history:** Open (2026-12-20T12:55:32Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:24:27Z, deltic:auto role=fix run=fix-20261220T135834Z-34b7715c branch=task/bug-ROP-BUG-NMI-00019-run-fix-20261220T135834Z-34b7715c code=5836ad18295164395bd50e72a9826b66b1cfbfee gate=manual) -> Closed (2026-12-20T21:38:34Z, deltic:manual role=verify run=verify-20261220T210718Z-943a667f verified_fix_run=fix-20261220T135834Z-34b7715c verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/decoder.rs:2100 `if band < 0 || band > self.mode.nb_ebands`; C celt_decoder.c:1752 `if (value<0 || value>=st->mode->nbEBands) goto bad_arg;`. The encoder's SetStartBand already uses >=.
Trigger: dec.set_start_band(21) returns Ok where C returns OPUS_BAD_ARG; decoding then runs with every band loop empty (no panic).
Fix: use >=; add a case to ctl_error_paths_and_sticky_error_clear.

Evidence fingerprint: `manual:v1:celt-decoder-set-start-band-accepts-nb-ebands-2-a69d3885e5aa84f0`


## Fix


Cause: set_start_band accepted band == nb_ebands (21); C
CELT_SET_START_BAND (celt_decoder.c) rejects value >= nbEBands with
OPUS_BAD_ARG.

Fix: use >= like C (and like the encoder's set_start_band).

Regression test: ctl_error_paths_and_sticky_error_clear now asserts
set_start_band(nb_ebands) is an error (failed before the fix).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:38:34Z, deltic:manual run=verify-20261220T210718Z-943a667f verified_fix_run=fix-20261220T135834Z-34b7715c verdict=close)

Verifier note: Manual verify: Verified on trunk 9597bac (fix 5836ad1). celt::decoder::tests::ctl_error_paths_and_sticky_error_clear green. Reverted '>=' to '>' locally: test selected and panics at decoder.rs:2336 assert!(dec.set_start_band(dec.mode.nb_ebands).is_err()); restored -> green. Matches C celt_decoder.c:1752 (value>=nbEBands -> bad_arg).

## Notes
