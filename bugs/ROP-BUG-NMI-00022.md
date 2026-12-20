# ROP-BUG-NMI-00022 — Public safe allocation helpers are unsound (try_box_zeroed for any T; zero-size alloc_zeroed)

- **State:** Fixed
- **Priority:** Should
- **Severity:** Medium
- **Area:** allocation
- **Raised:** 2026-12-20T12:56:11Z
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
- **State history:** Open (2026-12-20T12:56:11Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium) -> Fixed (2026-12-20T21:34:14Z, deltic:auto role=fix run=fix-20261220T210631Z-a6ac492e branch=task/bug-ROP-BUG-NMI-00022-run-fix-20261220T210631Z-a6ac492e code=8caf1b53c6f816505d11935f8b524e096a6e36f6 gate=manual)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

ropus/src/allocation.rs is `#[doc(hidden)] pub mod allocation` (lib.rs:110-111), so its pub fns are callable from safe downstream code.
- :126 `pub fn try_box_zeroed<T>() -> Result<Box<T>, ()>` is safe, with "zero must be valid for T" only as a doc comment: ropus::allocation::try_box_zeroed::<&'static u8>() returns a Box holding a null reference (UB).
- :55 try_alloc_zeroed_layout and :70 try_box call alloc::alloc_zeroed(layout) with no size-0 check; a zero-size layout is UB per std (try_box(()) or try_alloc_zeroed_layout(Layout::new::<()>())).
Fix: make try_box_zeroed / try_alloc_zeroed* unsafe fn or pub(crate) (with a capi-only seam), and special-case layout.size() == 0 (NonNull::dangling / Box::new).

Evidence fingerprint: `manual:v1:public-safe-allocation-helpers-are-unsound-try--63b32d7b98038e9a`


## Fix


try_box_zeroed was a safe pub fn that could build a Box holding an
invalid value (e.g. a null &u8). It is now pub(crate) unsafe fn with a
# Safety contract; its one caller (TonalityAnalysisState) states why
zero is valid. try_alloc_zeroed_layout and try_box no longer call
alloc_zeroed with a zero-size layout (UB): they return a dangling,
aligned pointer and Box::new respectively. try_alloc_zeroed* stay safe:
returning a raw pointer cannot cause UB, and capi uses them.

Test: allocation::tests::zero_size_layouts_do_not_allocate and the
compile_fail doctest in ropus/src/allocation.rs.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

## Notes
