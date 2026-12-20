# ROP-BUG-NMI-00027 — Projection encode clamps oversized frame_size to 120 ms instead of rejecting it like C

- **State:** Fixed
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:37Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T205905Z-a66fff1d
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00027-run-verify-20261220T205905Z-a66fff1d
- **Owner base:** cbdfd58ba5011468bd7722b905a2d84bf443564d
- **Owner fingerprint:** sha256:0e844799dd709dc8696d6e1ad89e75865039b819906f578325d370b7d1f8f273
- **Owner since:** 2026-12-20T20:59:05Z
- **Owner until:** 2026-12-21T00:59:05Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T205905Z-a66fff1d)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:57:37Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:01:31Z, deltic:auto role=fix run=fix-20261220T140207Z-1dda9751 branch=task/bug-ROP-BUG-NMI-00027-run-fix-20261220T140207Z-1dda9751 code=d4f7f61bafe725137588c0c667b399962ac62f39 gate=manual)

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

## Notes
