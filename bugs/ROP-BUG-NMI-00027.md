# ROP-BUG-NMI-00027 — Projection encode clamps oversized frame_size to 120 ms instead of rejecting it like C

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:37Z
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
- **State history:** Open (2026-12-20T12:57:37Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:01:31Z, deltic:auto role=fix run=fix-20261220T140207Z-1dda9751 branch=task/bug-ROP-BUG-NMI-00027-run-fix-20261220T140207Z-1dda9751 code=d4f7f61bafe725137588c0c667b399962ac62f39 gate=manual) -> Closed (2026-12-20T21:34:38Z, deltic:manual role=verify run=verify-20261220T205905Z-a66fff1d verified_fix_run=fix-20261220T140207Z-1dda9751 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/multistream.rs:2278 `let frame_size = frame_size.min(self.ms_encoder.get_sample_rate() / 25 * 3);` (comment says it matches the nested MS encoder, which actually validates rather than clamps). C passes the raw frame_size to frame_size_select (opus_multistream_encoder.c:888, opus_encoder.c:827-851), which returns -1 for non-standard sizes.
Trigger: 48 kHz FOA encoder, encode(pcm, 6000, ..) or 11520 with default OPUS_FRAMESIZE_ARG: C returns OPUS_BAD_ARG; Rust encodes 5760 samples and silently drops the rest. Introduced by 8b51233 (the CRUCIBLE-00005 allocation fix).
Fix: run frame_size_select first, reject <= 0, then allocate mixed for the selected size.

Evidence fingerprint: `manual:v1:projection-encode-clamps-oversized-frame-size-t-fcce7025fcbc3477`


## Fix


Cause: OpusProjectionEncoder::encode clamped frame_size to 120 ms before
mixing, so 6000 or 11520 at 48 kHz encoded 5760 samples and dropped the
rest. C passes the raw frame_size to frame_size_select, which returns -1
and the encode fails with OPUS_BAD_ARG.

Fix: run frame_size_select (with the encoder's variable_duration) first,
reject <= 0 with OPUS_BAD_ARG, then size the mixed buffer for the
selected frame size.

Test: opus::multistream::tests::
test_projection_encode_rejects_non_standard_frame_size (failed with
"frame_size 6000: left Ok(3594), right Err(-1)" before the fix).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Verification summary (2026-12-20T21:34:38Z, deltic:manual run=verify-20261220T205905Z-a66fff1d verified_fix_run=fix-20261220T140207Z-1dda9751 verdict=close)

Verifier note: Manual verify: Verified on trunk 6b1bcf7 (fix d4f7f61). C ref 788cc89c: opus_projection_encode -> opus_multistream_encode_native -> frame_size_select(raw frame_size) returns -1 for 6000/11520 => OPUS_BAD_ARG; Rust now runs frame_size_select before allocating, matches. opus::multistream::tests::test_projection_encode_rejects_non_standard_frame_size green on trunk. Fails-before: reverting only the d4f7f61 hunk (restore .min(fs/25*3) clamp) on trunk leaves the test GREEN, because 984c32e (NMI-00026) now passes raw_frame_size to encode_native, whose frame_size_select also rejects; reverting the 00026 raw_frame_size arg alone is also green; reverting both -> red "frame_size 6000: left Ok(3594), right Err(-1)". Behaviour correct and covered on trunk by two independent guards.

## Notes
