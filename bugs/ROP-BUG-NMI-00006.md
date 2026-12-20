# ROP-BUG-NMI-00006 — FARGAN panics (pitch_buf index 256) when a pitch feature decodes to period 0, reachable via fec_add

- **State:** Open
- **Priority:** Should
- **Severity:** Low
- **Area:** dnn/fargan
- **Raised:** 2026-12-20T12:51:09Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135802Z-b6160f97
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00006-run-fix-20261220T135802Z-b6160f97
- **Owner base:** 02337d2e2c7586d087d6b1ad23353be99e6d3869
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:58:02Z
- **Owner until:** 2026-12-20T17:58:02Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135802Z-b6160f97)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:51:09Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/fargan.rs decode_pitch_period (about :511-517) returns floor(0.5 + 256/2^(feat+1.5)) as i32 with no clamp. run_fargan_subframe (about :626-633) reads st.pitch_buf[pos.max(0)] and wraps with `if pos == PITCH_MAX_PERIOD { pos -= period; }`. With period 0, pos reaches 256 and stays there, so pitch_buf[256] on a 256-element buffer panics. C has the same code and reads out of bounds (fargan.c:92-97, 154, 204).
Trigger: OpusDecoder::fec_add(Some(&f)) (decoder.rs:710; only the slice width is checked) with f[NB_BANDS] (index 18) = 10.0, or NaN (NaN as i32 == 0); any value > 7.5 gives period 0. Then decode a lost frame with neural PLC active: conceal -> get_fec_or_pred -> fargan.cont sets last_period = 0 -> run_fargan_subframe panics.
Expected: no panic for any caller-supplied feature vector. Fix: clamp the period to >= 1 (valid features give 32..256, so normal output is unchanged), or reject non-finite or out-of-range pitch features in fec_add. Add a test.

Evidence fingerprint: `manual:v1:fargan-panics-pitch-buf-index-256-when-a-pitch--b7c2c8a64288287e`


## Fix

<unfixed — raised only>

## Notes
