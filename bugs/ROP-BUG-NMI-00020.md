# ROP-BUG-NMI-00020 — CELT decoder returns Ok when tell > 8*len and ignores the range decoder error flag

- **State:** Open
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
- **State history:** Open (2026-12-20T12:55:44Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/celt/decoder.rs:2073-2078: `if dec.tell() > len * 8 { self.error = 1; } Ok(frame_size)`. C celt_decoder.c:1600-1611: `if (ec_tell(dec) > 8*len) return OPUS_INTERNAL_ERROR; ... if(ec_get_error(dec)) st->error = 1;`.
Trigger: a packet whose PVQ codeword (raw bits through ec_dec_uint) decodes to t > ft sets the range decoder error (entdec.c:235); C reports CELT_GET_AND_CLEAR_ERROR = 1, Rust 0. The tell > 8*len branch was not driven from crafted input (unconfirmed reachability).
Impact: low; only get_and_clear_error reads the flag. Fix: return Err(OPUS_INTERNAL_ERROR) for tell > 8*len and set self.error from dec.error(), in C's order.

Evidence fingerprint: `manual:v1:celt-decoder-returns-ok-when-tell-8-len-and-ign-1a0eb61375809c70`


## Fix

<unfixed — raised only>

## Notes
