# ROP-BUG-NMI-00035 — DEEP_PLC Burg cepstrum uses double constants and products where C uses float

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** dnn/lpcnet
- **Raised:** 2026-12-20T14:03:05Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T210840Z-75dbab77
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00035-run-fix-20261220T210840Z-75dbab77
- **Owner base:** 741f254290b02b5e57d9f9eb354d55735e9a729f
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T21:08:40Z
- **Owner until:** 2026-12-21T01:08:40Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T210840Z-75dbab77)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T14:03:05Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review gap pass (2026-12-20, second CR pass over ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/dnn/lpcnet.rs:62 `const FIND_LPC_COND_FAC: f64 = 1e-5;` and :900 `caf[0] = c0_full + FIND_LPC_COND_FAC * c0_full + 1e-9;`. C dnn/burg.c:41 `#define FIND_LPC_COND_FAC 1e-5f` and :129 `... + 1e-9f` (float constants promoted to double: 9.99999974738e-06 and 1e-9f). The same constant feeds nrg_f (:241).
burg.c:142 `C_first_row[k] -= x_ptr[n] * x_ptr[n-k-1];` rounds the product in float, then subtracts in double; Rust (:910-912, and C_last_row likewise) multiplies in f64. Also freq.c compute_burg_cepstrum's Eburg scale `.45*g*(1.f/(...))` is a double expression; Rust :988 does it all in f32.
Trigger: every neural-PLC concealment that runs burg_cepstral_analysis (lpcnet.rs:2520 via conceal): last-bit differences in CAf/CAb, then LPC, Eburg and plc_features. DEEP_PLC is Tier-2 (SNR-bounded), but this is a precision mismatch rather than float ordering, and the same function copies C's double promotion elsewhere on purpose (comments at :1002 and :1020).
Fix: use 1e-5f32 as f64 and 1e-9f32 as f64; compute the products in f32 then widen; do the Eburg scale in f64. Check the tier-2 SNR tests still pass (they should improve or hold).

Evidence fingerprint: `manual:v1:deep-plc-burg-cepstrum-uses-double-constants-an-1dd43e998b21bdce`


## Fix

<unfixed — raised only>

## Notes
