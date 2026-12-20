# ROP-BUG-NMI-00025 — Projection decoder saturates the demix accumulation where C wraps int16

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** opus/multistream
- **Raised:** 2026-12-20T12:57:00Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T210720Z-3172b803
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00025-run-fix-20261220T210720Z-3172b803
- **Owner base:** 1d564e5fcd22bfec583547609a8eb7aa04171f68
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T21:07:20Z
- **Owner until:** 2026-12-21T01:07:20Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T210720Z-3172b803)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:57:00Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/opus/multistream.rs:2118 `output[out_idx] = sat16(output[out_idx] as i32 + ((tmp + 16384) >> 15));`. C mapping_matrix.c:218 `output[MATRIX_INDEX(output_rows, row, i)] += (tmp + 16384) >> 15;` on opus_int16 output, which wraps on gcc/clang/MSVC. No comment marks the saturation as intentional.
Trigger: FOA projection decoder (4 ch, 2 streams, 2 coupled); loud or crafted packets where several stream channels are near +32767 at the same sample: e.g. row sum about 55938 -> C -9598 (wrapped), Rust 32767. Per-step saturation also makes Rust's result order-dependent.
Note: Rust's behaviour is arguably better audio, so this is a decision: match C (wrapping) or document the deviation. Add a loud-FOA differential test either way.

Evidence fingerprint: `manual:v1:projection-decoder-saturates-the-demix-accumula-b4ef7913d2b8a76b`


## Fix

<unfixed — raised only>

## Notes
