# ROP-BUG-NMI-00026 — Projection encoder runs tonality analysis on the mixed signal; C analyses the raw input

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:21Z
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
- **State history:** Open (2026-12-20T12:57:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C opus_projection_encode (opus_projection_encoder.c:400-408) calls opus_multistream_encode_native with opus_projection_copy_channel_in_short and the raw pcm; mixing happens only in the copy callback, and run_analysis(.., analysis_pcm = pcm, .., downmix) sees the unmixed ambisonic channels. ropus/src/opus/multistream.rs:2272-2299 mixes first into `mixed` and calls self.ms_encoder.encode(&mixed, ..); encode_native then builds analysis_pcm (:1090, :1189) from that buffer.
Trigger: OpusProjectionEncoder::new(48000, 4, 3, AUDIO), set_complexity(10) (fixed-point analysis gate complexity >= 10), encode non-trivial FOA: tonality, bandwidth detection, music probability and leak_boost inputs differ, so CELT decisions and packet bytes differ from opus_projection_encode. No projection differential test at complexity 10 exists.
Fix: let the internal encode path take the raw pcm for analysis separately from the mixed buffer used for coding.

Evidence fingerprint: `manual:v1:projection-encoder-runs-tonality-analysis-on-th-f0d9cccdcdae8a87`


## Fix

<unfixed — raised only>

## Notes
