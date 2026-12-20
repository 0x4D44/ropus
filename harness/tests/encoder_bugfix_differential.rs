#![cfg(not(no_reference))]
//! Encoder differential tests against the C reference for encoder-path
//! bug fixes (ROP-BUG-NMI-00010, -00011, -00030). Each case drives the C and
//! Rust encoders with the same CTLs and PCM and requires identical results.

use ropus::opus::encoder::OpusEncoder;
use std::os::raw::c_int;

#[link(name = "opus_ref", kind = "static")]
unsafe extern "C" {
    fn opus_encoder_create(
        fs: i32,
        channels: c_int,
        application: c_int,
        error: *mut c_int,
    ) -> *mut u8;
    fn opus_encode(
        st: *mut u8,
        pcm: *const i16,
        frame_size: c_int,
        data: *mut u8,
        max_data_bytes: i32,
    ) -> i32;
    fn opus_encoder_destroy(st: *mut u8);
    fn opus_encoder_ctl(st: *mut u8, request: c_int, ...) -> c_int;
}

const SET_BITRATE: c_int = 4002;
const SET_VBR: c_int = 4006;
const SET_BANDWIDTH: c_int = 4008;
const SET_EXPERT_FRAME_DURATION: c_int = 4040;
const SET_FORCE_MODE: c_int = 11002;

const APP_AUDIO: c_int = 2049;
const APP_RESTRICTED_LOWDELAY: c_int = 2051;
const BITRATE_MAX: i32 = -1;
const BANDWIDTH_SWB: i32 = 1104;
const FRAMESIZE_20_MS: i32 = 5004;
const MODE_HYBRID: i32 = 1001;

/// Deterministic full-scale white noise (LCG), loud enough to push CELT VBR
/// to its per-frame byte cap.
fn noise_pcm(samples: usize, seed: u32) -> Vec<i16> {
    let mut s = seed;
    (0..samples)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) as u16 as i16
        })
        .collect()
}

fn rust_ctl(enc: &mut OpusEncoder, request: c_int, value: i32) {
    let ret = match request {
        SET_BITRATE => enc.set_bitrate(value),
        SET_VBR => enc.set_vbr(value),
        SET_BANDWIDTH => enc.set_bandwidth(value),
        SET_EXPERT_FRAME_DURATION => enc.set_expert_frame_duration(value),
        SET_FORCE_MODE => enc.set_force_mode(value),
        _ => panic!("unmapped ctl {request}"),
    };
    assert_eq!(ret, 0, "rust ctl {request}={value} failed");
}

/// One encode call: CTLs applied first, then `frame_size` samples per channel
/// encoded into a buffer of `buf_len` bytes.
struct Step {
    ctls: Vec<(c_int, i32)>,
    frame_size: i32,
    buf_len: i32,
}

/// Runs the same steps through the C and Rust encoders; asserts identical
/// return codes and packet bytes. Returns the packet lengths.
fn assert_encode_matches_c(fs: i32, channels: i32, app: c_int, steps: &[Step]) -> Vec<i32> {
    let mut rust = OpusEncoder::new(fs, channels, app).unwrap();
    let mut err: c_int = 0;
    let c = unsafe { opus_encoder_create(fs, channels, app, &mut err) };
    assert!(!c.is_null() && err == 0, "C encoder create failed: {err}");
    let mut lens = Vec::new();
    for (i, step) in steps.iter().enumerate() {
        for &(req, val) in &step.ctls {
            assert_eq!(
                unsafe { opus_encoder_ctl(c, req, val) },
                0,
                "C ctl {req}={val}"
            );
            rust_ctl(&mut rust, req, val);
        }
        let pcm = noise_pcm(
            (step.frame_size * channels) as usize,
            0x1234_5678 ^ i as u32,
        );
        let mut c_out = vec![0u8; step.buf_len as usize];
        let c_len = unsafe {
            opus_encode(
                c,
                pcm.as_ptr(),
                step.frame_size,
                c_out.as_mut_ptr(),
                step.buf_len,
            )
        };
        let mut r_out = vec![0u8; step.buf_len as usize];
        let r = rust.encode(&pcm, step.frame_size, &mut r_out, step.buf_len);
        if c_len < 0 {
            assert_eq!(r, Err(c_len), "step {i}: C error {c_len}, Rust {r:?}");
            lens.push(c_len);
            continue;
        }
        let r_len =
            r.unwrap_or_else(|e| panic!("step {i}: C encoded {c_len} bytes, Rust Err({e})"));
        assert_eq!(
            r_len, c_len,
            "step {i}: packet length differs (Rust {r_len}, C {c_len})"
        );
        assert!(
            r_out[..r_len as usize] == c_out[..c_len as usize],
            "step {i}: packet bytes differ (len {c_len})"
        );
        lens.push(c_len);
    }
    unsafe { opus_encoder_destroy(c) };
    lens
}

/// ROP-BUG-NMI-00010: a 120 ms VBR packet with OPUS_BITRATE_MAX and a large
/// output buffer must give each CELT sub-frame the same byte cap as C (C sizes
/// the repacketize budget from the raw out_data_bytes, not the 7656 clamp).
#[test]
fn bug_00010_120ms_vbr_bitrate_max_large_buffer_matches_c() {
    let mut steps = vec![Step {
        ctls: vec![(SET_BITRATE, BITRATE_MAX), (SET_VBR, 1)],
        frame_size: 5760,
        buf_len: 10_000,
    }];
    for _ in 0..2 {
        steps.push(Step {
            ctls: vec![],
            frame_size: 5760,
            buf_len: 10_000,
        });
    }
    let lens = assert_encode_matches_c(48_000, 1, APP_RESTRICTED_LOWDELAY, &steps);
    // The case only bites when sub-frames reach the cap.
    assert!(
        lens.iter().all(|&l| l > 6 * 1200),
        "packets too small to hit the cap: {lens:?}"
    );
}

/// ROP-BUG-NMI-00011 (high rate): hybrid HB_gain uses celt_exp2 on an
/// opus_val16 argument; celt_rate 51200..80896 wraps in C.
#[test]
fn bug_00011_hybrid_hb_gain_high_celt_rate_matches_c() {
    let steps: Vec<Step> = (0..6)
        .map(|i| Step {
            ctls: if i == 0 {
                vec![
                    (SET_FORCE_MODE, MODE_HYBRID),
                    (SET_BANDWIDTH, BANDWIDTH_SWB),
                    (SET_VBR, 1),
                    (SET_BITRATE, 144_000),
                ]
            } else {
                vec![]
            },
            frame_size: 960,
            buf_len: 1500,
        })
        .collect();
    assert_encode_matches_c(48_000, 1, APP_AUDIO, &steps);
}

/// ROP-BUG-NMI-00011 (low rate): a negative celt_rate gives a negative
/// HB_gain in C (no clamp); it is carried into the next frame's gain fade.
#[test]
fn bug_00011_hybrid_hb_gain_negative_celt_rate_matches_c() {
    let mut steps: Vec<Step> = (0..3)
        .map(|i| Step {
            ctls: if i == 0 {
                vec![
                    (SET_FORCE_MODE, MODE_HYBRID),
                    (SET_BANDWIDTH, BANDWIDTH_SWB),
                    (SET_VBR, 1),
                    (SET_BITRATE, 2_000),
                ]
            } else {
                vec![]
            },
            frame_size: 960,
            buf_len: 1500,
        })
        .collect();
    for i in 0..4 {
        steps.push(Step {
            ctls: if i == 0 {
                vec![(SET_BITRATE, 32_000)]
            } else {
                vec![]
            },
            frame_size: 960,
            buf_len: 1500,
        });
    }
    assert_encode_matches_c(48_000, 1, APP_AUDIO, &steps);
}

/// ROP-BUG-NMI-00030: with an expert frame duration, C accepts an input
/// frame_size above 120 ms and encodes the selected duration.
#[test]
fn bug_00030_expert_duration_accepts_frame_size_above_120ms() {
    let steps = vec![
        Step {
            ctls: vec![(SET_EXPERT_FRAME_DURATION, FRAMESIZE_20_MS)],
            frame_size: 11_520,
            buf_len: 1500,
        },
        Step {
            ctls: vec![],
            frame_size: 11_520,
            buf_len: 1500,
        },
    ];
    let lens = assert_encode_matches_c(48_000, 1, APP_AUDIO, &steps);
    assert!(
        lens.iter().all(|&l| l > 0),
        "C rejected the frame: {lens:?}"
    );
}
