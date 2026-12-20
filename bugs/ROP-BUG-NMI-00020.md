# ROP-BUG-NMI-00020 — CELT decoder returns Ok when tell > 8*len and ignores the range decoder error flag

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt/decoder
- **Raised:** 2026-12-20T12:55:44Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T140219Z-e86ac580
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00020-run-fix-20261220T140219Z-e86ac580
- **Owner base:** 1e96a8998ebbafa22cedd4192fa4c7f2acd411b3
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T14:02:19Z
- **Owner until:** 2026-12-20T18:02:19Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T140219Z-e86ac580)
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
