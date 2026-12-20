# ROP-BUG-NMI-00022 — Public safe allocation helpers are unsound (try_box_zeroed for any T; zero-size alloc_zeroed)

- **State:** Open
- **Priority:** Should
- **Severity:** Medium
- **Area:** allocation
- **Raised:** 2026-12-20T12:56:11Z
- **Discovery source:** Agent
- **Owner:** deltic:manual
- **Owner role:** fix
- **Owner run:** fix-20261220T210631Z-a6ac492e
- **Owner host:** NMI
- **Owner branch:** task/bug-ROP-BUG-NMI-00022-run-fix-20261220T210631Z-a6ac492e
- **Owner base:** de47d987e8522521e1fa4792b5667057b1f4c93e
- **Owner fingerprint:** -
- **Owner since:** 2026-12-20T21:06:31Z
- **Owner until:** 2026-12-21T01:06:31Z
- **Owner session:** NMI/12584cbd-6407-4f5f-99c3-ee3a40a2935c (run fix-20261220T210631Z-a6ac492e)
- **Verify retry after:** -
- **Held branch:** -
- **Legacy fixed run:** -
- **Attempts:** fix=0, doubt=0, indeterminate=0
- **State history:** Open (2026-12-20T12:56:11Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/allocation.rs is `#[doc(hidden)] pub mod allocation` (lib.rs:110-111), so its pub fns are callable from safe downstream code.
- :126 `pub fn try_box_zeroed<T>() -> Result<Box<T>, ()>` is safe, with "zero must be valid for T" only as a doc comment: ropus::allocation::try_box_zeroed::<&'static u8>() returns a Box holding a null reference (UB).
- :55 try_alloc_zeroed_layout and :70 try_box call alloc::alloc_zeroed(layout) with no size-0 check; a zero-size layout is UB per std (try_box(()) or try_alloc_zeroed_layout(Layout::new::<()>())).
Fix: make try_box_zeroed / try_alloc_zeroed* unsafe fn or pub(crate) (with a capi-only seam), and special-case layout.size() == 0 (NonNull::dangling / Box::new).

Evidence fingerprint: `manual:v1:public-safe-allocation-helpers-are-unsound-try--63b32d7b98038e9a`


## Fix

<unfixed — raised only>

## Notes
