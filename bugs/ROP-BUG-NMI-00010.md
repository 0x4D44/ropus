# ROP-BUG-NMI-00010 — 120 ms VBR encode caps each CELT sub-frame one byte below C (clamped out_data_bytes)

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/encoder
- **Raised:** 2026-12-20T12:53:29Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T135614Z-d91835d6
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00010-run-fix-20261220T135614Z-d91835d6
- **Owner base:** 030d41b8c9449bf096edab187c31b077d7f1eff5
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T13:56:14Z
- **Owner until:** 2026-12-20T17:56:14Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T135614Z-d91835d6)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:53:29Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/encoder.rs about :2416-2421 calls encode_multiframe(pcm, frame_size, data, max_data_bytes, max_data_bytes, ...), where max_data_bytes = imin(1276*6, out_data_bytes) (:1825). Inside, orig_max_data_bytes is used as repacketize_len for VBR/BITRATE_MAX (:2524-2528). C uses the raw argument: `if (st->use_vbr || st->user_bitrate_bps==OPUS_BITRATE_MAX) repacketize_len = out_data_bytes;` (opus_encoder.c:1749-1755).
Trigger (hand calculation, not run): 48 kHz mono, RESTRICTED_LOWDELAY, set_bitrate(OPUS_BITRATE_MAX), VBR, frame_size 5760, out buffer 10000 bytes. C: max_len_sum = 6 + 10000 - 12 = 9994, curr_max = min(1276, 1665) = 1276. Rust: max_len_sum = 6 + 7656 - 12 = 7650, curr_max = min(1276, 1275) = 1275. Each CELT sub-frame gets one byte less; output differs whenever the CELT VBR target reaches the cap (very high bitrates). 40-100 ms frames have slack and are unaffected.
Fix: pass the raw out_data_bytes as orig_max_data_bytes; for CBR keep imin(cbr_bytes, out_data_bytes) as C does.

Evidence fingerprint: `manual:v1:120-ms-vbr-encode-caps-each-celt-sub-frame-one--001358764ae1b9e9`


## Fix

<unfixed — raised only>

## Notes
