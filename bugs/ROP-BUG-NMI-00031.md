# ROP-BUG-NMI-00031 — SILK 10 ms pitch stage 3 checks lag limit with the 10 ms codebook; C uses the 20 ms one

- **State:** Fixed
- **Priority:** Should
- **Severity:** Medium
- **Area:** silk/encoder
- **Raised:** 2026-12-20T12:58:31Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T211728Z-f18286b4
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00031-run-verify-20261220T211728Z-f18286b4
- **Owner base:** 0f44651fbcdad39ed4d16c3d06bc4546990d0533
- **Owner fingerprint:** sha256:e389addeab31502e8e0d357787b8138953d31eda2cabbd757b820e21cf5337cb
- **Owner since:** 2026-12-20T21:17:28Z
- **Owner until:** 2026-12-21T01:17:28Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T211728Z-f18286b4)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:58:31Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T14:11:54Z, deltic:auto role=fix run=fix-20261220T135637Z-82055db3 branch=task/bug-ROP-BUG-NMI-00031-run-fix-20261220T135637Z-82055db3 code=cf8dce88b2f7362897bfcdf2f54e7c723a7e428c gate=manual)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/encoder.rs:6626-6633 (silk_pitch_analysis_core): `let lag_cb_val = if use_20ms_3 { SILK_CB_LAGS_STAGE3[0][j] } else { SILK_CB_LAGS_STAGE3_10_MS[0][j] }; if cc_new > cc_max_3 && (d + lag_cb_val) <= max_lag`. C silk/fixed/pitch_analysis_core_FIX.c:529 always uses `silk_CB_lags_stage3[ 0 ][ j ]` (the 20 ms table) in this check, even for 10 ms frames; the 10 ms table (Lag_CB_ptr) is used only for pitch_out (:540). Row 0 differs: 20 ms {0,0,1,-1,0,1,-1,0,-1,1,-2,2} vs 10 ms {0,0,1,-1,1,-1,2,-2,2,-2,3,-3}.
Trigger: SILK at 12 or 16 kHz with 10 ms frames, voiced input whose lag sits near max_lag (16 kHz: lag >= 283, max_lag 287; pitch around 55 Hz, e.g. a pulse train with period 286-287). At d = max_lag C allows contours {0,1,3,4,6,7,8,10}, Rust {0,1,3,5,7,9,11}; d = max_lag-1/-2 differ too. When the best candidate is in the difference, lag_index/contour_index/pitch_L differ and the bitstream and later NSQ/LTP state diverge. Dates from 70030cc.
Fix: use SILK_CB_LAGS_STAGE3[0][j] unconditionally here (comment that it mirrors C), keep the 10 ms table for pitch_out; add an FFI test at 16 kHz nb_subfr = 2 with a period-287 impulse train comparing lag_index, contour_index and pitch_out.

Evidence fingerprint: `manual:v1:silk-10-ms-pitch-stage-3-checks-lag-limit-with--f52f6675eb0e0051`


## Fix


Cause: silk_pitch_analysis_core stage 3 checked d + cb[0][j] <= max_lag
with the 10 ms codebook row 0 for 10 ms frames. C
(pitch_analysis_core_FIX.c:529) always uses silk_CB_lags_stage3[0][j]
(the 20 ms table) there; the 10 ms table is used only for pitch_out. With
a lag near max_lag at 12/16 kHz, Rust excluded contours C allows (and
vice versa), so lag_index/contour_index/pitch_out diverged.

Fix: use SILK_CB_LAGS_STAGE3[0][j] unconditionally in the limit check.

Regression test: harness/tests/silk_pitch_differential.rs
(pitch_10ms_near_max_lag_matches_c) calls C and Rust
silk_pitch_analysis_core at 16 kHz, nb_subfr = 2, complexity 0-2, on
harmonic waves gliding around period 280-292. Before the fix 108 cases
differed (e.g. C contour 6 pitch [288, 286], Rust contour 0 [287, 287]).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 61b5c7d83b95657a13e0a70bab54c04dc76ed0c3

## Notes
