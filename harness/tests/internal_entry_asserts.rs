//! Entry-assert regression tests for ROP-BUG-NMI-00003.
//!
//! Each public internal below reached unchecked indexing (`uc!` /
//! `get_unchecked`) with a short buffer. They must now panic at the entry
//! assert of the function that indexes, before any out-of-bounds access.
//! The `expected` strings name those asserts, so a panic from anywhere else
//! (a debug_assert, a slice index) fails the test.

use ropus::celt::pitch::{celt_pitch_xcorr, pitch_downsample, xcorr_kernel};
use ropus::celt::range_coder::RangeDecoder;
use ropus::celt::vq::alg_unquant;

/// `pitch_downsample` with `len < 4` used to call `celt_autocorr` with
/// lag 4 > n, so `n - lag` wrapped and `xcorr_kernel` read far past `x`.
#[test]
#[should_panic(expected = "celt_autocorr: lag exceeds n")]
fn pitch_downsample_short_len_panics_at_autocorr_assert() {
    let len = 2;
    let factor = 2;
    let ch0 = [1000_i32; 4];
    let x: [&[i32]; 1] = [&ch0];
    let mut x_lp = [0_i32; 2];
    pitch_downsample(&x, &mut x_lp, len, 1, factor);
}

/// `xcorr_kernel` reads `y[len + 2]`; a `y` of only `len` elements was read
/// out of bounds.
#[test]
#[should_panic(expected = "xcorr_kernel: x needs len and y needs len + 3 elements")]
fn xcorr_kernel_short_y_panics_at_entry_assert() {
    let x = [1_i32; 8];
    let y = [1_i32; 8];
    let mut sum = [0_i32; 4];
    xcorr_kernel(&x, &y, &mut sum, 8);
}

/// `celt_pitch_xcorr` needs `y` of `len + max_pitch - 1`; a shorter `y` was
/// read out of bounds through `xcorr_kernel`.
#[test]
#[should_panic(expected = "celt_pitch_xcorr: buffers too short for len and max_pitch")]
fn celt_pitch_xcorr_short_y_panics_at_entry_assert() {
    let x = [1_i32; 8];
    let y = [1_i32; 8];
    let mut xcorr = [0_i32; 4];
    celt_pitch_xcorr(&x, &y, &mut xcorr, 8, 4);
}

/// `alg_unquant` passed an unsliced `x` to `normalise_residual`, which wrote
/// `n` elements into it unchecked.
#[test]
#[should_panic(expected = "normalise_residual: iy or x is shorter than n")]
fn alg_unquant_short_x_panics_at_normalise_residual_assert() {
    let data = [0x5a_u8; 16];
    let mut dec = RangeDecoder::new(&data);
    let mut x = [0_i32; 2];
    alg_unquant(&mut dec, &mut x, 8, 1, 0, 1, 32767);
}
