# ROP-BUG-NMI-00014 — SILK stereo-to-mono switch copies left into right instead of resampling channel 1 as C does

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** silk/decoder
- **Raised:** 2026-12-20T12:54:21Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135635Z-79cbefad
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00014-run-fix-20261220T135635Z-79cbefad
- **Owner base:** 341bd8049d5127daabe38f1c3828d4c163abf6f3
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:35Z
- **Owner until:** 2026-12-20T17:56:35Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135635Z-79cbefad)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:54:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C dec_API.c:181-182 computes stereo_to_mono = nChannelsInternal == 1 && psDec->nChannelsInternal == 2 && internalSampleRate == 1000*channel_state[0].fs_kHz, and at :440-454, when the API is stereo and internal mono, resamples the right channel through channel_state[1].resampler_state (`silk_resampler(&channel_state[1].resampler_state, resample_out_ptr, &samplesOut1_tmp[0][1], nSamplesOutDec)`). Only otherwise does it duplicate left. ropus/src/silk/decoder.rs:2808-2815 always duplicates (`samples_out[2*i+1] = samples_out[2*i]`); there is no stereo_to_mono anywhere in ropus/src/silk.
Trigger: stereo decoder, a SILK stereo packet, then a SILK mono packet at the same internal bandwidth. C's right channel for that first mono frame starts from channel 1's resampler delay/filter memory (the tail of the real right channel); Rust emits an exact copy of left, so the right-channel samples differ.
Fix: compute stereo_to_mono with C's condition before state updates and, when true, resample into the odd output slots via channel 1's resampler.

Evidence fingerprint: `manual:v1:silk-stereo-to-mono-switch-copies-left-into-rig-34b0df9e49bf6246`


## Fix

<unfixed — raised only>

## Notes
