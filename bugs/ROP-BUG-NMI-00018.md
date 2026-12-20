# ROP-BUG-NMI-00018 — Public CELT encode entry sizes the range coder from the buffer, not nb_compressed_bytes

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/encoder
- **Raised:** 2026-12-20T12:55:21Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T210708Z-9b666a61
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00018-run-fix-20261220T210708Z-9b666a61
- **Owner base:** 83c1fcd091ee19fc1b6b996077d58bad0ae945b8
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T21:07:08Z
- **Owner until:** 2026-12-21T01:07:08Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T210708Z-9b666a61)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:55:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/encoder.rs:2249 celt_encode_with_ec(.., enc = None) does `RangeEncoder::new(compressed)` (storage = compressed.len()); C celt_encoder.c:1927-1931 does ec_enc_init(&_enc, compressed, nbCompressedBytes) after the 1275 clamp. With vbr = 0 and bitrate OPUS_BITRATE_MAX (try_new defaults, :3370-3371) nothing shrinks the encoder, so raw bits go to the end of the larger buffer while the return value is nb_compressed_bytes.
Trigger: CeltEncoder::new(48000,1), compressed = vec![0;1500], celt_encode_with_ec(&mut e, &pcm, 960, &mut compressed, 100, None): the first 100 bytes lack the raw-bit tail and decode wrong; C writes a valid 100-byte frame.
Same public entry: pcm shorter than cc*n/upsample panics at the slice (:2354); a huge frame_size overflows frame_size * upsample (:2287) in debug (decoder has the same frame_size * downsample). Internal Opus callers always pass exact-length buffers, so Opus-level encode is unaffected.
Fix: clamp nb and use RangeEncoder::new(&mut compressed[..nb]); validate pcm length and use checked multiplication; or make these entry points pub(crate).

Evidence fingerprint: `manual:v1:public-celt-encode-entry-sizes-the-range-coder--cbcbbb2e7ae9ff36`


## Fix

<unfixed — raised only>

## Notes
