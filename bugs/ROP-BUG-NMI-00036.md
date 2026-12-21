# ROP-BUG-NMI-00036 — Public celt_encode_with_ec panics on short pcm; frame_size*upsample unchecked

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/encoder
- **Raised:** 2026-12-20T22:46:45Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261221T195202Z-7eddb7e8
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00036-run-fix-20261221T195202Z-7eddb7e8
- **Owner base:** 8f893af1c68bd3863fcc2c5f289f7ad6b72bc800
- **Owner fingerprint:** -
- **Owner since:** 2026-12-21T19:52:02Z
- **Owner until:** 2026-12-21T23:52:02Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261221T195202Z-7eddb7e8)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T22:46:45Z, raised via `deltic bugs new --land`)

## Observation

Found while verifying ROP-BUG-NMI-00018 (2026-12-20); split from that record, which is now Closed. Read-only observation, from the 00018 record and the verifier's check of trunk 4ba1ef0.

The public `ropus::celt::encoder::celt_encode_with_ec` still has two input-validation defects in the same entry point:
- A `pcm` slice shorter than frame_size * channels panics at a slice index (C would read out of bounds; there is no C behaviour to match). Safe callers should get an error, not a panic.
- `frame_size * upsample` is computed in i32 without a check and can overflow (panic in debug builds, wrap in release). The decoder's `frame_size * downsample` has the same pattern.

Not reachable through the Opus-level encoder, which validates frame_size first. Fix: validate lengths at entry and return OPUS_BAD_ARG, or make the CELT entry points pub(crate) in the planned 0.14 visibility narrowing (see NMI-00003).

Evidence fingerprint: `manual:v1:public-celt-encode-with-ec-panics-on-short-pcm--175fbc58c434df19`


## Fix

<unfixed — raised only>

## Notes
