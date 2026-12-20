# ROP-BUG-NMI-00014 — SILK stereo-to-mono switch copies left into right instead of resampling channel 1 as C does

- **State:** Closed
- **Priority:** Should
- **Severity:** Medium
- **Area:** silk/decoder
- **Raised:** 2026-12-20T12:54:21Z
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
- **State history:** Open (2026-12-20T12:54:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:07:11Z, deltic:auto role=fix run=fix-20261220T135635Z-79cbefad branch=task/bug-ROP-BUG-NMI-00014-run-fix-20261220T135635Z-79cbefad code=0080021134f17ce4618e6d52f29318a942dd5e9d gate=manual) -> Closed (2026-12-20T21:37:16Z, deltic:manual role=verify run=verify-20261220T211430Z-9f08557b verified_fix_run=fix-20261220T135635Z-79cbefad verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C dec_API.c:181-182 computes stereo_to_mono = nChannelsInternal == 1 && psDec->nChannelsInternal == 2 && internalSampleRate == 1000*channel_state[0].fs_kHz, and at :440-454, when the API is stereo and internal mono, resamples the right channel through channel_state[1].resampler_state (`silk_resampler(&channel_state[1].resampler_state, resample_out_ptr, &samplesOut1_tmp[0][1], nSamplesOutDec)`). Only otherwise does it duplicate left. ropus/src/silk/decoder.rs:2808-2815 always duplicates (`samples_out[2*i+1] = samples_out[2*i]`); there is no stereo_to_mono anywhere in ropus/src/silk.
Trigger: stereo decoder, a SILK stereo packet, then a SILK mono packet at the same internal bandwidth. C's right channel for that first mono frame starts from channel 1's resampler delay/filter memory (the tail of the real right channel); Rust emits an exact copy of left, so the right-channel samples differ.
Fix: compute stereo_to_mono with C's condition before state updates and, when true, resample into the odd output slots via channel 1's resampler.

Evidence fingerprint: `manual:v1:silk-stereo-to-mono-switch-copies-left-into-rig-34b0df9e49bf6246`


## Fix


Cause: when the API is stereo and the SILK stream is mono, silk_decode
always copied the left output into the right channel. C dec_API.c computes
stereo_to_mono (internal channels drop from 2 to 1 at an unchanged internal
rate) before set_fs and, for that first mono frame, resamples the mid signal
through channel 1's resampler, so the right channel starts from the right
channel's own filter memory.

Fix: compute stereo_to_mono with C's condition before set_fs, and when it
holds, resample into the odd output slots via channel_state[1]'s resampler;
otherwise duplicate left as before.

Test: test_silk_decode_stereo_to_mono_resamples_right_through_channel_1
(fails before the fix: "assertion `left != right` failed: right channel
must come from channel 1's resampler memory").

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: 79b46c65273c18c425806c7f360e2eb9aeb36f62

### Verification summary (2026-12-20T21:37:16Z, deltic:manual run=verify-20261220T211430Z-9f08557b verified_fix_run=fix-20261220T135635Z-79cbefad verdict=close)

Verifier note: Manual verify: Verified on trunk 908f6fe (contains fix 00800211) vs C ref dec_API.c:181-182, :440-454: stereo_to_mono computed before set_fs; right channel resampled via channel_state[1] resampler. Green with fix: test_silk_decode_stereo_to_mono_resamples_right_through_channel_1. With decoder.rs hunks 1-2 reversed it fails "assertion left != right failed: right channel must come from channel 1's resampler memory". Restored, diff clean. Unit-level only, no C-differential test.

## Notes
