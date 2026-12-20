# ROP-BUG-NMI-00020 — CELT decoder returns Ok when tell > 8*len and ignores the range decoder error flag

- **State:** Closed
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/decoder
- **Raised:** 2026-12-20T12:55:44Z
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
- **State history:** Open (2026-12-20T12:55:44Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T15:24:42Z, deltic:auto role=fix run=fix-20261220T140219Z-e86ac580 branch=task/bug-ROP-BUG-NMI-00020-run-fix-20261220T140219Z-e86ac580 code=8805da2c26b6043cf04124b6c4e361dacbb9d9b1 gate=manual) -> Closed (2026-12-20T21:38:47Z, deltic:manual role=verify run=verify-20261220T211322Z-8840c968 verified_fix_run=fix-20261220T140219Z-e86ac580 verdict=close)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/decoder.rs:2073-2078: `if dec.tell() > len * 8 { self.error = 1; } Ok(frame_size)`. C celt_decoder.c:1600-1611: `if (ec_tell(dec) > 8*len) return OPUS_INTERNAL_ERROR; ... if(ec_get_error(dec)) st->error = 1;`.
Trigger: a packet whose PVQ codeword (raw bits through ec_dec_uint) decodes to t > ft sets the range decoder error (entdec.c:235); C reports CELT_GET_AND_CLEAR_ERROR = 1, Rust 0. The tell > 8*len branch was not driven from crafted input (unconfirmed reachability).
Impact: low; only get_and_clear_error reads the flag. Fix: return Err(OPUS_INTERNAL_ERROR) for tell > 8*len and set self.error from dec.error(), in C's order.

Evidence fingerprint: `manual:v1:celt-decoder-returns-ok-when-tell-8-len-and-ign-1a0eb61375809c70`


## Fix


Cause: the end of decode_with_ec set self.error when tell > 8*len and
returned Ok, and never read the range decoder's error flag. C
(celt_decoder.c) returns OPUS_INTERNAL_ERROR when ec_tell > 8*len, then
sets st->error from ec_get_error.

Fix: return Err(-3) (OPUS_INTERNAL_ERROR) on overrun and set the sticky
error from dec.error(), in C's order.

Regression test: decode_sets_sticky_error_from_range_decoder_error decodes
a random 32-byte CELT packet whose raw-bit codeword sets the range decoder
error and checks get_and_clear_error() == 1 (was 0 before the fix). The
overrun branch has no driving test (reachability unconfirmed).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Deltic-Lane-Tip: ccb58f33ba531b8833f98d760402a40cdb25c342

### Verification summary (2026-12-20T21:38:47Z, deltic:manual run=verify-20261220T211322Z-8840c968 verified_fix_run=fix-20261220T140219Z-e86ac580 verdict=close)

Verifier note: Manual verify: Verified on trunk 9597bac (fix 8805da2). celt::decoder::tests::decode_sets_sticky_error_from_range_decoder_error green. Reverted the end-of-decode hunk (tell>8*len sets error, no Err, no dec.error()) locally: test selected and fails at decoder.rs:2314 'range decoder error not reported' left 0 right 1; restored -> green. Code matches C celt_decoder.c:1604-1611 order. Residual (as the fixer noted): the tell>8*len -> Err(-3) branch has no driving test.

## Notes
