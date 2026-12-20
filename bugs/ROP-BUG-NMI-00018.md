# ROP-BUG-NMI-00018 — Public CELT encode entry sizes the range coder from the buffer, not nb_compressed_bytes

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/encoder
- **Raised:** 2026-12-20T12:55:21Z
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
- **State history:** Open (2026-12-20T12:55:21Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:30:43Z, deltic:auto role=fix run=fix-20261220T210708Z-9b666a61 branch=task/bug-ROP-BUG-NMI-00018-run-fix-20261220T210708Z-9b666a61 code=3573343e986fa60a047ffb077333232d4b47cc89 gate=manual) -> Closed (2026-12-20T22:45:10Z, deltic:manual role=verify run=verify-20261220T223559Z-5cd43787 verified_fix_run=fix-20261220T210708Z-9b666a61 verdict=close)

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

### Verification summary (2026-12-20T22:45:10Z, deltic:manual run=verify-20261220T223559Z-5cd43787 verified_fix_run=fix-20261220T210708Z-9b666a61 verdict=close)

Verifier note: Manual verify: Verified on trunk 4ba1ef0 (fix 3573343). C ref celt_encoder.c:1898,1931 ec_enc_init(compressed, nbCompressedBytes) after the 1275 cap; Rust sizes local coder to min(clamped nb, buf len) and core shrinks as C. Mutant: RangeEncoder::new(compressed) -> celt::encoder::tests::encode_sizes_range_coder_from_nb_compressed_bytes FAILED encoder.rs:3784 "frame differs with a larger buffer"; restored -> ok. Residual (not minted, reported to lead): the record's secondary notes (short pcm slice panic, frame_size*upsample overflow on the public entry) are not addressed by this fix.

## Notes
