# ROP-BUG-NMI-00013 — SILK stereo decode on lost/FEC frames ignores C has_side and prev_decode_only_middle rules

- **State:** Open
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
- **State history:** Open (2026-12-20T12:54:08Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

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

<unfixed — raised only>

## Notes
