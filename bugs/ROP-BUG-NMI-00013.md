# ROP-BUG-NMI-00013 — SILK stereo decode on lost/FEC frames ignores C has_side and prev_decode_only_middle rules

- **State:** Closed
- **Priority:** Should
- **Severity:** High
- **Area:** silk/decoder
- **Raised:** 2026-12-20T12:54:08Z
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
- **State history:** Open (2026-12-20T12:54:08Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:06:58Z, deltic:auto role=fix run=fix-20261220T135612Z-9b77ba8f branch=task/bug-ROP-BUG-NMI-00013-run-fix-20261220T135612Z-9b77ba8f code=da457eae4c545e16d16e475b1710aa976df93980 gate=manual) -> Closed (2026-12-20T21:37:02Z, deltic:manual role=verify run=verify-20261220T210814Z-dc08c5cf verified_fix_run=fix-20261220T135612Z-9b77ba8f verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/silk/decoder.rs:2713 uses `let should_decode = n == 0 || !decode_only_middle;`. C dec_API.c:324-329 computes has_side: for FLAG_DECODE_NORMAL, !decode_only_middle; otherwise !psDec->prev_decode_only_middle || (nChannelsInternal == 2 && lostFlag == FLAG_DECODE_LBRR && channel_state[1].LBRR_flags[channel_state[1].nFramesDecoded] == 1). Rust has no has_side.
Also decoder.rs:2836 sets `decoder.prev_decode_only_middle = decode_only_middle;` unconditionally; C (dec_API.c:466-472) updates it only when lostFlag != FLAG_PACKET_LOST.

Triggers:
(a) stereo SILK stream, packet N is mid-only (side VAD 0), packet N+1 lost: C zeroes the side channel (has_side = 0); Rust runs PLC on the side state (stale exc/PLC state), so L != R where C gives L = R = mid.
(b) FEC decode where the previous frame was not mid-only, side LBRR flag 0, decoded mid_only 1: C decodes the side (PLC path), Rust outputs zeros.
(c) previous frame mid-only, side LBRR flag 0, mid_only decodes 0: C outputs zeros, Rust conceals.
(d) after (a), a normal packet N+2 coding the side: in C the flag is still 1, so the side state is reset and condCoding is CODE_INDEPENDENTLY_NO_LTP_SCALING; Rust cleared the flag, so it decodes from the PLC-polluted side state. N+2 differs.
This is a stereo control-flow divergence, separate from the known slight SILK PLC sample drift.
Fix: compute has_side as C does and use n == 0 || has_side; move the prev_decode_only_middle update into the not-lost branch. Test with a stereo mid-only packet followed by loss / FEC, against C.

Evidence fingerprint: `manual:v1:silk-stereo-decode-on-lost-fec-frames-ignores-c-93b2d7f1102d891d`


## Fix


Cause: silk_decode decided whether to decode the side channel with
`n == 0 || !decode_only_middle` on every frame, and set
prev_decode_only_middle unconditionally. C dec_API.c computes has_side:
on a normal frame !decode_only_middle; on a lost or FEC frame
!prev_decode_only_middle, or the side LBRR flag on an LBRR decode. C also
updates prev_decode_only_middle only when the frame was not lost. So after
a mid-only frame, a lost frame concealed the side channel from stale state
(C zeroes it), and the following normal frame skipped the side reset.

Fix: compute has_side as C does and gate the side decode on it; move the
prev_decode_only_middle update into the not-lost branch.

Test: test_silk_decode_lost_after_mid_only_skips_side_and_keeps_flag
(fails before the fix: side loss_cnt 2, expected 1). The existing
test_silk_decode_stereo_transition_resets_side_channel_state asserted the
old flag clearing on a lost frame; it now asserts C's behaviour (flag kept,
side not concealed, so lag_prev stays at the reset value 100).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:37:02Z, deltic:manual run=verify-20261220T210814Z-dc08c5cf verified_fix_run=fix-20261220T135612Z-9b77ba8f verdict=close)

Verifier note: Manual verify: Verified on trunk 908f6fe (contains fix da457eae) vs C ref dec_API.c:324-329 and :466-472: has_side computed as C, prev_decode_only_middle updated only when not lost. Green with fix: test_silk_decode_lost_after_mid_only_skips_side_and_keeps_flag, test_silk_decode_stereo_transition_resets_side_channel_state. With decoder.rs hunks 1-2 reversed: first fails "side channel must not be concealed after a mid-only frame" (left 2, right 1); second fails lag_prev (left 0, right 100). Restored, diff clean. Gap: LBRR/FEC triggers (b)/(c) not covered by a test; code matches C literally.

## Notes
