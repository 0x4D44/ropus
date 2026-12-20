# ROP-BUG-NMI-00031 — SILK 10 ms pitch stage 3 checks lag limit with the 10 ms codebook; C uses the 20 ms one

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** silk/encoder
- **Raised:** 2026-12-20T12:58:31Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135637Z-82055db3
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00031-run-fix-20261220T135637Z-82055db3
- **Owner base:** 341bd8049d5127daabe38f1c3828d4c163abf6f3
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:37Z
- **Owner until:** 2026-12-20T17:56:37Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135637Z-82055db3)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:58:31Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/encoder.rs:6626-6633 (silk_pitch_analysis_core): `let lag_cb_val = if use_20ms_3 { SILK_CB_LAGS_STAGE3[0][j] } else { SILK_CB_LAGS_STAGE3_10_MS[0][j] }; if cc_new > cc_max_3 && (d + lag_cb_val) <= max_lag`. C silk/fixed/pitch_analysis_core_FIX.c:529 always uses `silk_CB_lags_stage3[ 0 ][ j ]` (the 20 ms table) in this check, even for 10 ms frames; the 10 ms table (Lag_CB_ptr) is used only for pitch_out (:540). Row 0 differs: 20 ms {0,0,1,-1,0,1,-1,0,-1,1,-2,2} vs 10 ms {0,0,1,-1,1,-1,2,-2,2,-2,3,-3}.
Trigger: SILK at 12 or 16 kHz with 10 ms frames, voiced input whose lag sits near max_lag (16 kHz: lag >= 283, max_lag 287; pitch around 55 Hz, e.g. a pulse train with period 286-287). At d = max_lag C allows contours {0,1,3,4,6,7,8,10}, Rust {0,1,3,5,7,9,11}; d = max_lag-1/-2 differ too. When the best candidate is in the difference, lag_index/contour_index/pitch_L differ and the bitstream and later NSQ/LTP state diverge. Dates from 70030cc.
Fix: use SILK_CB_LAGS_STAGE3[0][j] unconditionally here (comment that it mirrors C), keep the 10 ms table for pitch_out; add an FFI test at 16 kHz nb_subfr = 2 with a period-287 impulse train comparing lag_index, contour_index and pitch_out.

Evidence fingerprint: `manual:v1:silk-10-ms-pitch-stage-3-checks-lag-limit-with--f52f6675eb0e0051`


## Fix

<unfixed — raised only>

## Notes
