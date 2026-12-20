# ROP-BUG-NMI-00015 — SILK silk_plc_glue_frames normalises energies the wrong way and uses a different gain formula

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** silk/decoder
- **Raised:** 2026-12-20T12:54:37Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135613Z-f7a5fe9d
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00015-run-fix-20261220T135613Z-f7a5fe9d
- **Owner base:** 030d41b8c9449bf096edab187c31b077d7f1eff5
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:13Z
- **Owner until:** 2026-12-20T17:56:13Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135613Z-f7a5fe9d)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:54:37Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/decoder.rs:1410-1458: `shift_diff = conc_energy_shift - new_shift; conc_e = if shift_diff > 0 { conc >> shift_diff } else { conc << -shift_diff }` then `gain_q16 = silk_sqrt_approx(((conc_e as i64) << 16) as i32 / new_energy)`. C silk/PLC.c:452-486: if energy_shift > conc_shift, conc >>= (energy_shift - conc_shift); else if energy_shift < conc_shift, energy >>= (conc_shift - energy_shift); then LZ = CLZ32(conc)-1, conc <<= LZ, energy >>= max(24-LZ, 0), frac_Q24 = conc/energy, gain_Q16 = SQRT_APPROX(frac_Q24) << 4, slope = DIV32_16((1<<16) - gain, length) << 2, SMULWB loop that breaks once gain > 1<<16. Rust shifts the wrong operand in the wrong direction, and its (i64 << 16) as i32 truncates.
Trigger: NB or MB SILK (fs 8/12 kHz; 16 kHz skips the fade loop in both), a lost frame with conc_energy 1000, conc_shift 4, then a good frame with energy 2000, shift 0. C: energy 2000 >> 4 = 125, not > 1000, no fade. Rust: conc_e = 1000 >> 4 = 62 < 2000, fades the first good frame from about sqrt(62/2000). When both fade, gains differ.
This hits the first good frame after a loss, not the concealed audio, so it is separate from the known SILK PLC drift.
Fix: port PLC.c:452-486 literally, keeping the fs_kHz != 16 gate.

Evidence fingerprint: `manual:v1:silk-silk-plc-glue-frames-normalises-energies-t-22574044d4454178`


## Fix

<unfixed — raised only>

## Notes
