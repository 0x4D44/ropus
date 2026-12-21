//! CELT static tables.
//!
//! Precomputed lookup tables shared across CELT modules.

/// Mean energy per band in Q4 (signed char).
/// Matches C `eMeans[25]` from `quant_bands.c` (fixed-point build); the codec
/// itself uses the identical `quant_bands::EMEANS`.
#[cfg(any(test, feature = "unstable-internals"))]
pub static E_MEANS: [i8; 25] = [
    103, 100, 92, 85, 81, 77, 72, 70, 78, 75, 73, 71, 78, 74, 69, 72, 70, 74, 76, 71, 60, 60, 60,
    60, 60,
];
