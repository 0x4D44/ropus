#![cfg(not(no_reference))]
//! C-reference differential test for `silk_pitch_analysis_core` (ROP-BUG-NMI-00031).
//!
//! 10 ms frames at 16 kHz with a pitch period near max_lag: C checks the
//! stage-3 lag limit with the 20 ms codebook row 0 even for 10 ms frames.

use std::os::raw::c_int;

#[link(name = "opus_ref", kind = "static")]
unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn silk_pitch_analysis_core(
        frame_unscaled: *const i16,
        pitch_out: *mut c_int,
        lag_index: *mut i16,
        contour_index: *mut i8,
        ltp_corr_q15: *mut c_int,
        prev_lag: c_int,
        search_thres1_q16: i32,
        search_thres2_q13: c_int,
        fs_khz: c_int,
        complexity: c_int,
        nb_subfr: c_int,
        arch: c_int,
    ) -> c_int;
}

type PitchOut = (i32, Vec<i32>, i16, i8, i32);

fn run_c(frame: &[i16], fs_khz: i32, complexity: i32, nb_subfr: i32) -> PitchOut {
    let mut pitch = vec![0 as c_int; 4];
    let (mut li, mut ci, mut corr) = (0i16, 0i8, 0 as c_int);
    let r = unsafe {
        silk_pitch_analysis_core(
            frame.as_ptr(),
            pitch.as_mut_ptr(),
            &mut li,
            &mut ci,
            &mut corr,
            0,
            (0.8 * 65536.0) as i32,
            (0.6 * 8192.0) as c_int,
            fs_khz,
            complexity,
            nb_subfr,
            0,
        )
    };
    pitch.truncate(nb_subfr as usize);
    (r, pitch, li, ci, corr)
}

fn run_rust(frame: &[i16], fs_khz: i32, complexity: i32, nb_subfr: i32) -> PitchOut {
    let mut pitch = vec![0i32; 4];
    let (mut li, mut ci, mut corr) = (0i16, 0i8, 0i32);
    let r = ropus::silk::encoder::silk_pitch_analysis_core(
        frame,
        &mut pitch,
        &mut li,
        &mut ci,
        &mut corr,
        0,
        (0.8 * 65536.0) as i32,
        (0.6 * 8192.0) as i32,
        fs_khz,
        complexity,
        nb_subfr,
    );
    pitch.truncate(nb_subfr as usize);
    (r, pitch, li, ci, corr)
}

#[test]
fn pitch_10ms_near_max_lag_matches_c() {
    let (fs_khz, nb_subfr) = (16, 2);
    let frame_len = (20 + 5 * nb_subfr as usize) * fs_khz as usize;
    let mut voiced_near_max = 0;
    let mut mismatches = Vec::new();
    for complexity in 0..=2 {
        for p_mid in 280i32..=292 {
            for slope in -6i32..=2 {
                // Harmonic-rich wave whose period glides by `slope` samples per
                // 5 ms subframe, so the two subframes of the 10 ms frame want different lags;
                // `p_mid` is the period at the subframe boundary (sample 400).
                let mut phase = 0.0f64;
                let frame: Vec<i16> = (0..frame_len)
                    .map(|i| {
                        let period = p_mid as f64 + slope as f64 * (i as f64 - 400.0) / 80.0;
                        phase += 1.0 / period;
                        let s: f64 = (1..=12)
                            .map(|h| {
                                (2.0 * std::f64::consts::PI * h as f64 * phase).sin() / h as f64
                            })
                            .sum();
                        (s * 6000.0) as i16
                    })
                    .collect();
                let c = run_c(&frame, fs_khz, complexity, nb_subfr);
                let r = run_rust(&frame, fs_khz, complexity, nb_subfr);
                if c.0 == 0 && c.1.iter().any(|&p| p >= 280) {
                    voiced_near_max += 1;
                }
                if r != c {
                    mismatches.push(format!(
                        "complexity={complexity} p_mid={p_mid} slope={slope}: C={c:?} Rust={r:?}"
                    ));
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "Rust vs C (ret, pitch_out, lag_index, contour_index, ltp_corr) differ in {} cases:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
    assert!(voiced_near_max > 0, "no case reached the lag-limit region");
}
