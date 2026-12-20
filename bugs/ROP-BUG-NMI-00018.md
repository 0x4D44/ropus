# ROP-BUG-NMI-00018 — Public CELT encode entry sizes the range coder from the buffer, not nb_compressed_bytes

- **State:** Fixed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/encoder
- **Raised:** 2026-12-20T12:55:21Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** verify
- **Owner run:** verify-20261220T223559Z-5cd43787
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00018-run-verify-20261220T223559Z-5cd43787
- **Owner base:** 67f831d5695e3862c29c05a38338fb0bdb7091d2
- **Owner fingerprint:** sha256:b2ad21d5974202de53b715d04d312265985f8dbcac87a7ea69a45c3aac88e49c
- **Owner since:** 2026-12-20T22:35:59Z
- **Owner until:** 2026-12-21T02:35:59Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run verify-20261220T223559Z-5cd43787)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:55:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:30:43Z, deltic:auto role=fix run=fix-20261220T210708Z-9b666a61 branch=task/bug-ROP-BUG-NMI-00018-run-fix-20261220T210708Z-9b666a61 code=3573343e986fa60a047ffb077333232d4b47cc89 gate=manual)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/encoder.rs:2249 celt_encode_with_ec(.., enc = None) does `RangeEncoder::new(compressed)` (storage = compressed.len()); C celt_encoder.c:1927-1931 does ec_enc_init(&_enc, compressed, nbCompressedBytes) after the 1275 clamp. With vbr = 0 and bitrate OPUS_BITRATE_MAX (try_new defaults, :3370-3371) nothing shrinks the encoder, so raw bits go to the end of the larger buffer while the return value is nb_compressed_bytes.
Trigger: CeltEncoder::new(48000,1), compressed = vec![0;1500], celt_encode_with_ec(&mut e, &pcm, 960, &mut compressed, 100, None): the first 100 bytes lack the raw-bit tail and decode wrong; C writes a valid 100-byte frame.
Same public entry: pcm shorter than cc*n/upsample panics at the slice (:2354); a huge frame_size overflows frame_size * upsample (:2287) in debug (decoder has the same frame_size * downsample). Internal Opus callers always pass exact-length buffers, so Opus-level encode is unaffected.
Fix: clamp nb and use RangeEncoder::new(&mut compressed[..nb]); validate pcm length and use checked multiplication; or make these entry points pub(crate).

Evidence fingerprint: `manual:v1:public-celt-encode-entry-sizes-the-range-coder--cbcbbb2e7ae9ff36`


## Fix


celt_encode_with_ec with enc = None built the range coder over the whole
buffer, so with a buffer larger than nb_compressed_bytes the raw-bit
tail went to the buffer end and the returned frame was corrupt. As C
(ec_enc_init(.., nbCompressedBytes) after the 1275 clamp), size it from
min(clamped nb, buffer length).

Test: celt::encoder::tests::encode_sizes_range_coder_from_nb_compressed_bytes
(before: "frame differs with a larger buffer").

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

## Notes
