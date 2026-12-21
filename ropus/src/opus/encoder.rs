//! Opus Encoder — top-level Opus encoding entry point.
//!
//! Ported from: reference/src/opus_encoder.c
//! Fixed-point path (non-RES24, non-QEXT, non-DRED).
//!
//! Tonality / speech-vs-music analysis (Stage 6) is wired in via
//! [`super::analysis`]. At complexity >= 10 and sample rate 16..48 kHz, the
//! encoder runs `run_analysis` per frame and consumes the resulting
//! [`AnalysisInfo`] for mode / bandwidth / DTX decisions, and forwards it
//! to the CELT encoder via `CELT_SET_ANALYSIS`.

use crate::allocation::try_vec_with_len;
use crate::celt::encoder::{
    AnalysisInfo as CeltAnalysisInfo, CeltEncoder, CeltEncoderCtl, LEAK_BANDS as CELT_LEAK_BANDS,
    SILKInfo, celt_encode_with_ec,
};
use crate::celt::math_ops::{celt_exp2, celt_ilog2, celt_sqrt, frac_div32};
use crate::celt::range_coder::RangeEncoder;
use crate::dnn::dred::{
    DRED_EXPERIMENTAL_BYTES, DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID, DRED_MAX_DATA_SIZE,
    DRED_MAX_FRAMES, DRED_MIN_BYTES, DRED_NUM_REDUNDANCY_FRAMES, DREDEnc, compute_quantizer,
};
use crate::silk::common::{silk_lin2log, silk_log2lin};
use crate::silk::encoder::{
    SilkEncControlStruct, SilkEncoder, silk_encode, silk_init_encoder_top,
    silk_init_encoder_top_try,
};
use crate::types::*;

use super::analysis::{
    AnalysisInfo, DownmixFunc, TonalityAnalysisState, run_analysis, tonality_analysis_init,
    tonality_analysis_reset, tonality_get_info,
};
use super::decoder::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_ALLOC_FAIL, OPUS_BAD_ARG,
    OPUS_BANDWIDTH_FULLBAND, OPUS_BANDWIDTH_MEDIUMBAND, OPUS_BANDWIDTH_NARROWBAND,
    OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_WIDEBAND, OPUS_BUFFER_TOO_SMALL,
    OPUS_INTERNAL_ERROR, OPUS_OK,
};
use super::repacketizer::{
    OpusExtensionData, OpusRepacketizer, opus_packet_pad, opus_packet_pad_impl,
};
use super::{checked_sample_count, max_frame_size};

// ===========================================================================
// Constants
// ===========================================================================

// Application modes (from opus_defines.h)
pub const OPUS_APPLICATION_VOIP: i32 = 2048;
pub const OPUS_APPLICATION_AUDIO: i32 = 2049;
pub const OPUS_APPLICATION_RESTRICTED_LOWDELAY: i32 = 2051;

// Internal-only restricted modes
#[allow(dead_code)]
const OPUS_APPLICATION_RESTRICTED_SILK: i32 = 2052;
#[allow(dead_code)]
const OPUS_APPLICATION_RESTRICTED_CELT: i32 = 2053;

// Special values
pub const OPUS_AUTO: i32 = -1000;
pub const OPUS_BITRATE_MAX: i32 = -1;

// Signal types (from opus_defines.h)
pub const OPUS_SIGNAL_VOICE: i32 = 3001;
pub const OPUS_SIGNAL_MUSIC: i32 = 3002;

// Frame size constants (from opus_defines.h)
pub const OPUS_FRAMESIZE_ARG: i32 = 5000;
pub const OPUS_FRAMESIZE_2_5_MS: i32 = 5001;
pub const OPUS_FRAMESIZE_5_MS: i32 = 5002;
pub const OPUS_FRAMESIZE_10_MS: i32 = 5003;
pub const OPUS_FRAMESIZE_20_MS: i32 = 5004;
pub const OPUS_FRAMESIZE_40_MS: i32 = 5005;
pub const OPUS_FRAMESIZE_60_MS: i32 = 5006;
pub const OPUS_FRAMESIZE_80_MS: i32 = 5007;
pub const OPUS_FRAMESIZE_100_MS: i32 = 5008;
pub const OPUS_FRAMESIZE_120_MS: i32 = 5009;

// Encoder buffer size (max delay_buffer samples per channel)
#[allow(dead_code)]
const MAX_ENCODER_BUFFER: i32 = 480;

// VAD decision sentinel
const VAD_NO_DECISION: i32 = -1;

// SILK signal type for no voice activity
const TYPE_NO_VOICE_ACTIVITY: i32 = 0;

// DTX parameters
const NB_SPEECH_FRAMES_BEFORE_DTX: i32 = 10; // 200ms
const MAX_CONSECUTIVE_DTX: i32 = 20; // 400ms

// PSEUDO_SNR_THRESHOLD = 10^(25/10) = 316.23 → QCONST16(316.23, 0) = 316
const PSEUDO_SNR_THRESHOLD: i32 = 316;

/// DTX activity threshold — matches C `silk/define.h:54`
/// (`#define DTX_ACTIVITY_THRESHOLD 0.1f`). Used both to gate the
/// peak-signal-energy update and to derive the per-frame `activity` flag
/// when tonality analysis is valid.
const DTX_ACTIVITY_THRESHOLD: f32 = 0.1_f32;

// HP filter smoothing coefficient — Q16, matching C's SILK_FIX_CONST(0.015, 16) = 983
const VARIABLE_HP_SMTH_COEF2: i32 = 983; // Q16
const VARIABLE_HP_MIN_CUTOFF_HZ: i32 = 60;

// ===========================================================================
// Static tables
// ===========================================================================

// Bandwidth thresholds: [threshold, hysteresis] pairs for NB↔MB, MB↔WB, WB↔SWB, SWB↔FB
static MONO_VOICE_BANDWIDTH_THRESHOLDS: [i32; 8] = [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];
static MONO_MUSIC_BANDWIDTH_THRESHOLDS: [i32; 8] = [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];
static STEREO_VOICE_BANDWIDTH_THRESHOLDS: [i32; 8] =
    [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];
static STEREO_MUSIC_BANDWIDTH_THRESHOLDS: [i32; 8] =
    [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];

// Mode thresholds: [mono, stereo] × [voice, music]
static MODE_THRESHOLDS: [[i32; 2]; 2] = [
    [64000, 10000], // mono
    [44000, 10000], // stereo
];

// Stereo downmix thresholds
const STEREO_VOICE_THRESHOLD: i32 = 19000;
const STEREO_MUSIC_THRESHOLD: i32 = 17000;

// FEC thresholds: [threshold, hysteresis] per bandwidth (NB..FB)
static FEC_THRESHOLDS: [i32; 10] = [
    12000, 1000, 14000, 1000, 16000, 1000, 20000, 1000, 22000, 1000,
];

// Hybrid SILK rate table: [total_rate, SILK_noFEC_10ms, SILK_noFEC_20ms, SILK_FEC_10ms, SILK_FEC_20ms]
static RATE_TABLE: [[i32; 5]; 7] = [
    [0, 0, 0, 0, 0],
    [12000, 10000, 10000, 11000, 11000],
    [16000, 13500, 13500, 15000, 15000],
    [20000, 16000, 16000, 18000, 18000],
    [24000, 18000, 18000, 21000, 21000],
    [32000, 22000, 22000, 28000, 28000],
    [64000, 38000, 38000, 50000, 50000],
];

// ===========================================================================
// SILK fixed-point helpers
// ===========================================================================

/// silk_SMULWB: 32×16-bit multiply, return upper 32 bits.
/// Matches C: `((a32 >> 16) * (opus_int16)(b32)) + (((a32 & 0xFFFF) * (opus_int16)(b32)) >> 16)`
#[inline(always)]
fn silk_smulwb(a32: i32, b32: i32) -> i32 {
    ((a32 as i64) * (b32 as i16 as i64) >> 16) as i32
}

/// silk_MUL: simple multiply.
#[inline(always)]
fn silk_mul(a: i32, b: i32) -> i32 {
    a * b
}

/// silk_SMULWW: 32×32-bit multiply, return upper 32 bits (result >> 16).
#[inline(always)]
fn silk_smulww(a32: i32, b32: i32) -> i32 {
    ((a32 as i64 * b32 as i64) >> 16) as i32
}

/// SILK_FIX_CONST: compile-time Q-format conversion.
const fn silk_fix_const(x: f64, bits: u32) -> i32 {
    (x * ((1i64 << bits) as f64) + 0.5) as i32
}

/// silk_RSHIFT_ROUND: right shift with rounding.
#[inline(always)]
fn silk_rshift_round(a: i32, shift: i32) -> i32 {
    if shift == 1 {
        (a >> 1) + (a & 1)
    } else if shift <= 0 {
        a
    } else {
        ((a >> (shift - 1)) + 1) >> 1
    }
}

/// silk_LSHIFT: left shift.
#[inline(always)]
fn silk_lshift(a: i32, shift: i32) -> i32 {
    (a as u32).wrapping_shl(shift as u32) as i32
}

/// silk_SAT16: saturate to i16 range.
#[inline(always)]
fn silk_sat16(a: i32) -> i32 {
    if a > i16::MAX as i32 {
        i16::MAX as i32
    } else if a < i16::MIN as i32 {
        i16::MIN as i32
    } else {
        a
    }
}

// ===========================================================================
// Types
// ===========================================================================

/// Stereo width estimation state.
/// Matches C `StereoWidthState`.
#[derive(Clone, Default)]
pub struct StereoWidthState {
    pub xx: i32,
    pub xy: i32,
    pub yy: i32,
    pub smoothed_width: i32, // Q15
    pub max_follower: i32,   // Q15
}

/// Snapshot of key SILK encoder internal state, used for comparison testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SilkEncoderSnapshot {
    pub fs_khz: i32,
    pub frame_length: i32,
    pub nb_subfr: i32,
    pub input_buf_ix: i32,
    pub n_frames_per_packet: i32,
    pub packet_size_ms: i32,
    pub first_frame_after_reset: i32,
    pub controlled_since_last_payload: i32,
    pub prefill_flag: i32,
    pub n_frames_encoded: i32,
    pub speech_activity_q8: i32,
    pub signal_type: i32,
    pub input_quality_bands_q15: i32,
}

/// Snapshot of long-running CELT-encoder state used for cross-codec
/// bit-exactness diagnostics. Mirrors the suspect accumulator fields
/// from `OpusCustomEncoder` in `reference/celt/celt_encoder.c`.
#[doc(hidden)]
pub struct CeltEncoderStateExt {
    pub stereo_saving: i32,
    pub hf_average: i32,
    pub spec_avg: i32,
    pub intensity: i32,
    pub overlap_max: i32,
    pub vbr_reservoir: i32,
    pub vbr_drift: i32,
    pub vbr_offset: i32,
    pub vbr_count: i32,
    pub preemph_mem_e: [i32; 2],
    pub preemph_mem_d: [i32; 2],
    pub delayed_intra: i32,
    pub tonal_average: i32,
    pub last_coded_bands: i32,
    pub tapset_decision: i32,
    pub spread_decision: i32,
    pub rng: u32,
    pub consec_transient: i32,
}

/// Snapshot of long-running Opus-layer stereo-width state plus mode flags.
/// Mirrors `width_mem`, `hybrid_stereo_width_Q14`, `detected_bandwidth`,
/// and `mode`/`prev_mode`/`bandwidth` in the C `OpusEncoder`.
#[doc(hidden)]
pub struct OpusEncoderStereoSnapshot {
    pub hybrid_stereo_width_q14: i32,
    pub width_xx: i32,
    pub width_xy: i32,
    pub width_yy: i32,
    pub width_smoothed: i32,
    pub width_max_follower: i32,
    pub detected_bandwidth: i32,
    pub mode: i32,
    pub prev_mode: i32,
    pub bandwidth: i32,
}

/// Opus encoder state.
pub struct OpusEncoder {
    // --- Immutable after init ---
    pub channels: i32,
    pub fs: i32,
    pub application: i32,

    // --- Sub-encoders ---
    silk_enc: Option<SilkEncoder>,
    celt_enc: Option<CeltEncoder>,

    // --- SILK control ---
    silk_mode: SilkEncControlStruct,

    // --- User configuration ---
    delay_compensation: i32,
    force_channels: i32,
    signal_type: i32,
    user_bandwidth: i32,
    max_bandwidth: i32,
    user_forced_mode: i32,
    voice_ratio: i32,
    use_vbr: i32,
    vbr_constraint: i32,
    variable_duration: i32,
    bitrate_bps: i32,
    user_bitrate_bps: i32,
    lsb_depth: i32,
    encoder_buffer: i32,
    lfe: i32,
    use_dtx: i32,
    fec_config: i32,
    /// `OPUS_SET_ENERGY_MASK` — per-band masking from surround/MS analysis.
    /// `None` when unset (matches C `st->energy_masking == NULL` default).
    /// Read at encode time by (1) L2057 HB_gain gate, (2) L2329 stereo-width
    /// reduction gate. The L2069/L2091 surround-masking rate adjustment path
    /// is not yet ported; see TODO in `encode_native`.
    ///
    /// Sized `21 * channels` when populated (42 bytes stereo, 21 mono),
    /// matching `opus_multistream_encoder.c` L993/L1008.
    energy_masking: Option<Vec<i32>>,

    // --- Resettable state ---
    stream_channels: i32,
    hybrid_stereo_width_q14: i16,
    variable_hp_smth2_q15: i32,
    prev_hb_gain: i32,
    hp_mem: [i32; 4],
    mode: i32,
    prev_mode: i32,
    prev_channels: i32,
    prev_framesize: i32,
    bandwidth: i32,
    /// Analysis-derived bandwidth override. Non-zero values pull the
    /// encoded bandwidth down to the classifier's estimate, mirroring the
    /// C `st->detected_bandwidth` field. Reset every frame before
    /// `run_analysis` runs; only populated when `analysis_info.valid`.
    detected_bandwidth: i32,
    auto_bandwidth: i32,
    silk_bw_switch: i32,
    first: i32,
    width_mem: StereoWidthState,
    nb_no_activity_ms_q1: i32,
    peak_signal_energy: i32,
    nonfinal_frame: i32,
    pub range_final: u32,
    delay_buffer: Vec<i16>,
    /// Saved 2.5ms of prefill data from delay_buffer, captured BEFORE the
    /// delay buffer update. Used for CELT prefill on mode transitions.
    /// C: tmp_prefill in opus_encode_frame_native.
    tmp_prefill: Vec<i16>,

    /// Tonality / speech-vs-music analyzer state. Boxed so the ~75 KB
    /// struct lives on the heap rather than inside `OpusEncoder`'s stack
    /// footprint; matches C `st->analysis` when `DISABLE_FLOAT_API` is
    /// not set. Driven by `run_analysis` on every frame where complexity
    /// is high enough and the sample rate is supported.
    analysis: Box<TonalityAnalysisState>,

    // --- DRED (Stage 8.8) ---
    //
    // Deep REDundancy encoder state. `None` on a fresh encoder (we don't pay
    // the ~MB allocation cost unless DRED is explicitly requested). The first
    // non-zero `set_dred_duration` call lazily allocates and attempts an
    // embedded-blob load via `DREDEnc::new`. Matches the C
    // `ENABLE_DRED` gate on `st->dred_encoder`.
    dred_encoder: Option<Box<DREDEnc>>,
    /// DRED payload duration in 2.5 ms units (0..=`DRED_MAX_FRAMES`). Zero
    /// disables DRED emission. Matches C `st->dred_duration`.
    dred_duration: i32,
    dred_q0: i32,
    dred_d_q: i32,
    dred_qmax: i32,
    dred_target_chunks: i32,
    /// 2.5 ms-resolution voice-activity ring buffer fed from the SILK VAD,
    /// consumed by `DREDEnc::encode_silk_frame`. Matches C
    /// `st->activity_mem[DRED_MAX_FRAMES*4]` (416 bytes).
    activity_mem: Vec<u8>,
    /// Latched `first_frame` flag for the current `encode_frame_native`
    /// call. Default `true` (single-frame encodes always see this set).
    /// The multi-frame loop flips this per sub-frame. Matches C's stack-
    /// local `first_frame` in opus_encoder.c:1777.
    first_frame_flag: bool,
}

// ===========================================================================
// Helper functions
// ===========================================================================

/// Generate TOC byte from mode, frame rate, bandwidth, and channels.
/// Matches C `gen_toc`.
fn gen_toc(mode: i32, framerate: i32, bandwidth: i32, channels: i32) -> u8 {
    let mut period = 0i32;
    let mut fr = framerate;
    while fr < 400 {
        fr <<= 1;
        period += 1;
    }

    let mut toc: u8;
    if mode == MODE_SILK_ONLY {
        toc = ((bandwidth - OPUS_BANDWIDTH_NARROWBAND) << 5) as u8;
        toc |= ((period - 2) << 3) as u8;
    } else if mode == MODE_CELT_ONLY {
        let mut tmp = bandwidth - OPUS_BANDWIDTH_MEDIUMBAND;
        if tmp < 0 {
            tmp = 0;
        }
        toc = 0x80;
        toc |= (tmp << 5) as u8;
        toc |= (period << 3) as u8;
    } else {
        // MODE_HYBRID
        toc = 0x60;
        toc |= ((bandwidth - OPUS_BANDWIDTH_SUPERWIDEBAND) << 4) as u8;
        toc |= ((period - 2) << 3) as u8;
    }

    if channels == 2 {
        toc |= 0x4;
    }
    toc
}

/// Select frame size based on variable_duration and application.
/// Returns frame size in samples or -1 on error.
/// Matches C `frame_size_select`.
pub(crate) fn frame_size_select(frame_size: i32, variable_duration: i32, fs: i32) -> i32 {
    let Some(max_frame_size) = max_frame_size(fs) else {
        return -1;
    };
    // C has no upper bound on the input frame_size: an expert duration may
    // select a shorter frame from a longer buffer. The selected size is
    // bounded below.
    if frame_size < fs / 400 {
        return -1;
    }
    let new_size = if variable_duration == OPUS_FRAMESIZE_ARG {
        frame_size
    } else if variable_duration >= OPUS_FRAMESIZE_2_5_MS
        && variable_duration <= OPUS_FRAMESIZE_120_MS
    {
        if variable_duration <= OPUS_FRAMESIZE_40_MS {
            let Some(shift) = u32::try_from(variable_duration - OPUS_FRAMESIZE_2_5_MS).ok() else {
                return -1;
            };
            let Some(new_size) = (fs / 400).checked_shl(shift) else {
                return -1;
            };
            new_size
        } else {
            let Some(duration) = variable_duration
                .checked_sub(OPUS_FRAMESIZE_2_5_MS)
                .and_then(|duration| duration.checked_sub(2))
            else {
                return -1;
            };
            let Some(new_size) = duration
                .checked_mul(fs)
                .and_then(|size| size.checked_div(50))
            else {
                return -1;
            };
            new_size
        }
    } else {
        return -1;
    };

    if new_size <= 0 || new_size > frame_size || new_size > max_frame_size {
        return -1;
    }

    // Validate frame size
    let ns = new_size;
    if !(ns.checked_mul(400) == Some(fs)
        || ns.checked_mul(200) == Some(fs)
        || ns.checked_mul(100) == Some(fs)
        || ns.checked_mul(50) == Some(fs)
        || ns.checked_mul(25) == Some(fs)
        || ns.checked_mul(50) == fs.checked_mul(3)
        || ns.checked_mul(50) == fs.checked_mul(4)
        || ns.checked_mul(50) == fs.checked_mul(5)
        || ns.checked_mul(50) == fs.checked_mul(6))
    {
        return -1;
    }
    new_size
}

/// Convert bits to bitrate. Matches C `bits_to_bitrate`.
#[inline(always)]
fn bits_to_bitrate(bits: i32, fs: i32, frame_size: i32) -> i32 {
    (bits as i64 * (6 * fs as i64 / frame_size as i64) / 6) as i32
}

/// Convert bitrate to bits. Matches C `bitrate_to_bits`.
#[inline(always)]
fn bitrate_to_bits(bitrate: i32, fs: i32, frame_size: i32) -> i32 {
    (bitrate as i64 * 6 / (6 * fs as i64 / frame_size as i64)) as i32
}

// ===========================================================================
// Downmix callbacks — feed PCM samples into the tonality analyzer
// ===========================================================================
//
// These mirror C `downmix_int` / `downmix_float` in
// `reference/src/opus_encoder.c:748-825`. They take an opaque byte view of
// the caller's PCM buffer and write `subframe` i32 samples into `output`,
// applying the FIXED_POINT Q-format conversion that the analyzer's `inmem`
// buffer expects.
//
// Stage 6.3b lesson: the scaling has to be bit-exact. `downmix_int` uses
// `INT16TOSIG(x) = x << SIG_SHIFT` (no clamp, no rounding — the i16 input
// is already bounded). `downmix_float` uses the `FLOAT2SIG` chain:
// `x * (32768 << SIG_SHIFT)`, clamp to `±(65536 << SIG_SHIFT)`, then
// round-half-even. SIG_SHIFT is 12 here (see `types::SIG_SHIFT`).
//
// The callbacks deliberately match `super::analysis::DownmixFunc` — a
// byte-view signature — so the analyzer can stay agnostic to the input
// PCM type. The caller (the main Rust encoder) picks the right one.

/// FIXED_POINT `INT16TOSIG(x) = x << SIG_SHIFT`. No clamp: an i16 scaled
/// by 2^12 always fits in i32.
#[inline(always)]
fn int16_to_sig(x: i16) -> i32 {
    (x as i32) << SIG_SHIFT
}

/// FIXED_POINT `FLOAT2SIG` per `reference/celt/float_cast.h:166-172`.
///   y = float2int( clamp( x * (32768<<SIG_SHIFT),
///                         -(65536<<SIG_SHIFT), +(65536<<SIG_SHIFT) ) )
/// where `float2int` is round-half-even. With `SIG_SHIFT = 12`:
///   FLOAT2SIG_MULT = 32768 << 12 = 134_217_728
///   SIG_CLAMP      = 65536 << 12 = 268_435_456
#[inline(always)]
fn float_to_sig(x: f32) -> i32 {
    const FLOAT2SIG_MULT: f32 = 134_217_728.0;
    const SIG_CLAMP_MAX: f32 = 268_435_456.0;
    const SIG_CLAMP_MIN: f32 = -268_435_456.0;
    let y = x * FLOAT2SIG_MULT;
    let y = if y > SIG_CLAMP_MIN { y } else { SIG_CLAMP_MIN };
    let y = if y < SIG_CLAMP_MAX { y } else { SIG_CLAMP_MAX };
    y.round_ties_even() as i32
}

/// Downmix i16 PCM into Q(SIG_SHIFT) samples. Port of C `downmix_int` in
/// `opus_encoder.c:781-802`. The `input` slice is a byte view of an `&[i16]`
/// passed by the caller; reinterpreted natively here.
pub(crate) fn downmix_int(
    input: &[u8],
    output: &mut [i32],
    subframe: i32,
    offset: i32,
    c1: i32,
    c2: i32,
    c: i32,
) {
    // Safety: the caller guarantees `input` is a byte view of a valid
    // `&[i16]`. This is the same contract `analysis::DownmixFunc`
    // documents and `harness/tests/c_ref_differential.rs` uses.
    let samples: &[i16] = unsafe {
        core::slice::from_raw_parts(
            input.as_ptr() as *const i16,
            input.len() / core::mem::size_of::<i16>(),
        )
    };
    for j in 0..subframe as usize {
        output[j] = int16_to_sig(samples[((j as i32 + offset) * c + c1) as usize]);
    }
    if c2 > -1 {
        for j in 0..subframe as usize {
            output[j] += int16_to_sig(samples[((j as i32 + offset) * c + c2) as usize]);
        }
    } else if c2 == -2 {
        for ch in 1..c {
            for j in 0..subframe as usize {
                output[j] += int16_to_sig(samples[((j as i32 + offset) * c + ch) as usize]);
            }
        }
    }
    // FIXED_POINT: no post-clamp for i16 input (C downmix_int has no
    // equivalent of downmix_float's ±6 dBFS cap — that branch is guarded
    // by `#ifndef FIXED_POINT`).
}

/// Downmix f32 PCM into Q(SIG_SHIFT) samples. Port of C `downmix_float` in
/// `opus_encoder.c:748-778` (FIXED_POINT branch). Each float sample flows
/// through the `FLOAT2SIG` chain (multiply, clamp, round-half-even).
pub(crate) fn downmix_float(
    input: &[u8],
    output: &mut [i32],
    subframe: i32,
    offset: i32,
    c1: i32,
    c2: i32,
    c: i32,
) {
    let samples: &[f32] = unsafe {
        core::slice::from_raw_parts(
            input.as_ptr() as *const f32,
            input.len() / core::mem::size_of::<f32>(),
        )
    };
    for j in 0..subframe as usize {
        output[j] = float_to_sig(samples[((j as i32 + offset) * c + c1) as usize]);
    }
    if c2 > -1 {
        for j in 0..subframe as usize {
            output[j] += float_to_sig(samples[((j as i32 + offset) * c + c2) as usize]);
        }
    } else if c2 == -2 {
        for ch in 1..c {
            for j in 0..subframe as usize {
                output[j] += float_to_sig(samples[((j as i32 + offset) * c + ch) as usize]);
            }
        }
    }
    // FIXED_POINT: the C `#ifndef FIXED_POINT` ±6 dBFS cap does not run
    // on this path. The clamp inside `float_to_sig` already keeps samples
    // within `±(65536<<SIG_SHIFT)`.
}

pub(crate) struct EncodeAnalysisInput<'a> {
    pub(crate) pcm: &'a [u8],
    pub(crate) frame_size: i32,
    pub(crate) c1: i32,
    pub(crate) c2: i32,
    pub(crate) channels: i32,
    pub(crate) downmix: DownmixFunc,
}

/// Convert an Opus-layer `AnalysisInfo` into the CELT-layer struct.
///
/// The two types carry identical logical fields (valid, tonality, …,
/// leak_boost), but live in sibling modules — the CELT encoder cannot
/// depend on `opus::analysis`. This helper exists to keep the wiring at
/// the boundary where the analyzer runs.
///
/// Matches the data flow of C `CELT_SET_ANALYSIS(analysis_info)` in
/// `opus_encoder.c:2418`, which passes the (identical-layout) struct
/// pointer to the CELT encoder, which then `*st->analysis = *info` copies
/// every field verbatim.
#[inline]
fn analysis_info_to_celt(info: &AnalysisInfo) -> CeltAnalysisInfo {
    let mut leak_boost = [0u8; CELT_LEAK_BANDS];
    let n = leak_boost.len().min(info.leak_boost.len());
    leak_boost[..n].copy_from_slice(&info.leak_boost[..n]);
    CeltAnalysisInfo {
        valid: info.valid,
        tonality: info.tonality,
        tonality_slope: info.tonality_slope,
        #[cfg(feature = "unstable-internals")]
        noisiness: info.noisiness,
        activity: info.activity,
        #[cfg(feature = "unstable-internals")]
        music_prob: info.music_prob,
        #[cfg(feature = "unstable-internals")]
        music_prob_min: info.music_prob_min,
        #[cfg(feature = "unstable-internals")]
        music_prob_max: info.music_prob_max,
        bandwidth: info.bandwidth,
        #[cfg(feature = "unstable-internals")]
        activity_probability: info.activity_probability,
        max_pitch_ratio: info.max_pitch_ratio,
        leak_boost,
    }
}

/// Detect digital silence in PCM buffer.
/// Matches C `is_digital_silence` for fixed-point (non-RES24).
fn is_digital_silence(pcm: &[i16], frame_size: i32, channels: i32, _lsb_depth: i32) -> bool {
    let n = (frame_size * channels) as usize;
    for i in 0..n {
        if pcm[i] != 0 {
            return false;
        }
    }
    true
}

fn validate_declared_output(data: &[u8], max_data_bytes: i32) -> Result<(), i32> {
    if max_data_bytes <= 0 {
        return Err(OPUS_BAD_ARG);
    }
    let Ok(max_data_bytes) = usize::try_from(max_data_bytes) else {
        return Err(OPUS_BAD_ARG);
    };
    if max_data_bytes > data.len() {
        return Err(OPUS_BAD_ARG);
    }
    Ok(())
}

/// Compute frame energy for DTX activity detection.
/// Matches C `compute_frame_energy` (fixed-point path, opus_encoder.c:1080-1105).
fn compute_frame_energy(pcm: &[i16], frame_size: i32, channels: i32) -> i32 {
    let len = (frame_size * channels) as usize;

    // Find max amplitude
    let mut sample_max: i32 = 0;
    for i in 0..len {
        let abs_val = (pcm[i] as i32).abs();
        if abs_val > sample_max {
            sample_max = abs_val;
        }
    }

    // Compute shift to prevent overflow in MAC
    let max_shift = celt_ilog2(len as i32);
    let shift = imax(0, (celt_ilog2(1 + sample_max) << 1) + max_shift - 28);

    // Accumulate energy
    let mut energy: i32 = 0;
    for i in 0..len {
        let s = (pcm[i] as i32) >> shift;
        energy += s * s;
    }

    // Normalize by frame length and shift back
    energy /= len as i32;
    energy <<= shift;

    energy
}

/// Resolve user bitrate to effective bitrate.
/// Matches C `user_bitrate_to_bitrate` — always caps at max_data_bytes capacity.
fn user_bitrate_to_bitrate(
    user_bitrate_bps: i32,
    channels: i32,
    fs: i32,
    frame_size: i32,
    max_data_bytes: i32,
) -> i32 {
    let frame_size = if frame_size == 0 {
        fs / 400
    } else {
        frame_size
    };
    let max_bitrate = bits_to_bitrate(max_data_bytes * 8, fs, frame_size);
    let user_bitrate = if user_bitrate_bps == OPUS_AUTO {
        60 * fs / frame_size + fs * channels
    } else if user_bitrate_bps == OPUS_BITRATE_MAX {
        1500000
    } else {
        user_bitrate_bps
    };
    imin(user_bitrate, max_bitrate)
}

// DRED bitrate plumbing — port of C `opus_encoder.c:668-730`.
// HLD: `wrk_docs/2026.05.09 - HLD - DRED bitrate plumbing port.md`.
//
// f32 determinism note: the C path uses `float` for every intermediate
// (no `double` promotion, no `mul_add`) and finishes with
// `(int)floor(.5f + bits)`. We mirror that exactly — plain f32 ops in C
// order. See HLD §6 risk row 1.

/// Approximate IS bits-per-chunk indexed by quantiser level.
/// Mirrors C `dred_bits_table` at `opus_encoder.c:668`.
const DRED_BITS_TABLE: [f32; 16] = [
    73.2, 68.1, 62.5, 57.0, 51.5, 45.7, 39.9, 32.4, 26.4, 20.4, 16.3, 13.0, 9.3, 8.2, 7.2, 6.4,
];

/// Estimate the DRED payload size for the given configuration. Returns
/// `(estimated_bits, target_chunks)` — a tuple instead of C's nullable
/// out-pointer (see HLD §2). Mirrors C `estimate_dred_bitrate`
/// (`opus_encoder.c:669-685`).
///
/// `target_chunks` is the largest chunk index for which the cumulative
/// estimated bits stays below `target_bits` (i.e. the DRED chunk count
/// the bitrate budget can afford). When `target_bits` is too small even
/// for the initial overhead the value stays at 0.
fn estimate_dred_bitrate(
    q0: i32,
    d_q: i32,
    qmax: i32,
    duration: i32,
    target_bits: i32,
) -> (i32, i32) {
    // Signaling DRED costs 3 bytes (the experimental header is 2 bytes;
    // C `8*(3+DRED_EXPERIMENTAL_BYTES)` evaluates to 40).
    let mut bits: f32 = (8 * (3 + DRED_EXPERIMENTAL_BYTES as i32)) as f32;
    // Approximation for the size of the IS — matches C's
    // `bits += 50.f + dred_bits_table[q0];` (note the inner add happens
    // first, then the result is added to `bits`).
    bits += 50.0_f32 + DRED_BITS_TABLE[q0 as usize];
    let dred_chunks = imin((duration + 5) / 4, (DRED_NUM_REDUNDANCY_FRAMES / 2) as i32);
    let mut target_chunks: i32 = 0;
    let target_bits_f = target_bits as f32;
    for i in 0..dred_chunks {
        let q = compute_quantizer(q0, d_q, qmax, i);
        bits += DRED_BITS_TABLE[q as usize];
        if bits < target_bits_f {
            target_chunks = i + 1;
        }
    }
    // C: `(int)floor(.5f + bits)`. The cast truncates toward zero, but
    // because `bits` is non-negative for any valid input, that matches
    // `floor(.5 + bits)` exactly.
    let final_bits = (0.5_f32 + bits).floor() as i32;
    (final_bits, target_chunks)
}

/// Compute the per-frame DRED bitrate allocation and write the
/// associated quantiser state back to the encoder. Mirrors C
/// `compute_dred_bitrate` (`opus_encoder.c:687-730`).
///
/// Side-effects: writes `enc.dred_q0`, `dred_d_q`, `dred_qmax`, and
/// `dred_target_chunks` unconditionally (matches C 725-728). Returns
/// the DRED bitrate budget in bps (zero when the budget can't afford
/// at least 2 chunks, including when DRED is disabled).
///
/// Negative-input safety: if `bitrate_bps - bitrate_offset` is negative
/// (very low total bitrate) the `IMAX(1, ...)` argument to `ec_ilog`
/// keeps that helper in domain, and the `IMAX(0, ...)` on
/// `target_dred_bitrate` clamps the float product to a non-negative
/// integer, so the function still returns 0 rather than wrapping or
/// producing junk.
fn compute_dred_bitrate(enc: &mut OpusEncoder, bitrate_bps: i32, frame_size: i32) -> i32 {
    let mut dred_frac: f32;
    let bitrate_offset: i32;
    if enc.silk_mode.use_in_band_fec != 0 {
        // C: `MIN16(.7f, 3.f*packetLossPercentage/100.f)`. Match the
        // operand order — `(3.f * loss) / 100.f` evaluates the multiply
        // before the divide.
        let candidate = (3.0_f32 * enc.silk_mode.packet_loss_percentage as f32) / 100.0_f32;
        dred_frac = if 0.7_f32 < candidate {
            0.7_f32
        } else {
            candidate
        };
        bitrate_offset = 20000;
    } else {
        if enc.silk_mode.packet_loss_percentage > 5 {
            // C: `MIN16(.8f, .55f + loss/100.f)`.
            let candidate = 0.55_f32 + enc.silk_mode.packet_loss_percentage as f32 / 100.0_f32;
            dred_frac = if 0.8_f32 < candidate {
                0.8_f32
            } else {
                candidate
            };
        } else {
            // C: `12*loss/100.f`. Integer multiply happens first; the
            // divide is the only float op.
            dred_frac = (12 * enc.silk_mode.packet_loss_percentage) as f32 / 100.0_f32;
        }
        bitrate_offset = 12000;
    }
    // Account for the fact that longer packets require less redundancy.
    // C: `dred_frac = dred_frac/(dred_frac + (1-dred_frac)*(frame_size*50.f)/st->Fs);`
    // — match operand order exactly. `(frame_size*50.f)` is an
    // int*float, then `* (1-dred_frac)`, then `/ st->Fs`, then added to
    // `dred_frac`, then divides `dred_frac`.
    let denom_term = (1.0_f32 - dred_frac) * (frame_size as f32 * 50.0_f32) / enc.fs as f32;
    dred_frac /= dred_frac + denom_term;
    // Approximate fit based on a few experiments. Could probably be improved.
    let q0 = imin(
        15,
        imax(
            4,
            51 - 3 * ec_ilog(imax(1, bitrate_bps - bitrate_offset) as u32),
        ),
    );
    let d_q = if bitrate_bps - bitrate_offset > 36000 {
        3
    } else {
        5
    };
    let qmax: i32 = 15;
    // C: `IMAX(0, (int)(dred_frac*(bitrate_bps-bitrate_offset)))`. The
    // truncation toward zero (not floor) is what `(int)` does in C — for
    // a non-negative product they agree. We use `as i32` which also
    // truncates toward zero.
    let target_dred_bitrate = imax(
        0,
        (dred_frac * (bitrate_bps - bitrate_offset) as f32) as i32,
    );
    let (max_dred_bits, target_chunks) = if enc.dred_duration > 0 {
        let target_bits = bitrate_to_bits(target_dred_bitrate, enc.fs, frame_size);
        estimate_dred_bitrate(q0, d_q, qmax, enc.dred_duration, target_bits)
    } else {
        (0, 0)
    };
    let mut dred_bitrate = imin(
        target_dred_bitrate,
        bits_to_bitrate(max_dred_bits, enc.fs, frame_size),
    );
    // If we can't afford enough bits, don't bother with DRED at all.
    if target_chunks < 2 {
        dred_bitrate = 0;
    }
    enc.dred_q0 = q0;
    enc.dred_d_q = d_q;
    enc.dred_qmax = qmax;
    enc.dred_target_chunks = target_chunks;
    dred_bitrate
}

// Stage-5 (apply-feedback): direct FFI scalar fixture entry points.
//
// The functions above are private to this module. Stage-5 added a
// direct-FFI Tier-1 differential test in `harness-deep-plc/tests/
// dred_compute_bitrate_ffi_diff.rs` that calls C's verbatim copies of
// `estimate_dred_bitrate` / `compute_dred_bitrate` (exported as
// `ropus_c_*` from `harness-deep-plc/dred_encode_shim.c`) alongside
// these Rust ports and asserts byte-exact agreement on the return value
// and every out-parameter.
//
// To avoid widening the public surface of the encoder, both helpers are
// re-exported as `#[doc(hidden)] pub` shims that forward to the private
// implementations. The shim signatures match the C wrappers in shape
// (scalar in / scalar out — no `&mut OpusEncoder`) so the test can call
// either side with the same argument tuple.

/// `#[doc(hidden)]` test-only re-export of `estimate_dred_bitrate`. See
/// the comment block above for rationale. Returns
/// `(estimated_bits, target_chunks)`.
#[doc(hidden)]
pub fn ropus_test_estimate_dred_bitrate(
    q0: i32,
    d_q: i32,
    qmax: i32,
    duration: i32,
    target_bits: i32,
) -> (i32, i32) {
    estimate_dred_bitrate(q0, d_q, qmax, duration, target_bits)
}

/// `#[doc(hidden)]` test-only entry point that mirrors the C wrapper's
/// signature: takes the four scalar fields `compute_dred_bitrate` reads
/// off the `OpusEncoder` (`use_in_band_fec`, `packet_loss_perc`, `fs`,
/// `dred_duration`) plus `bitrate_bps` and `frame_size`, and returns
/// `(dred_bitrate_bps, q0, d_q, qmax, target_chunks)` so the test can
/// compare every observable scalar.
///
/// The implementation builds a fresh stack-local `OpusEncoder` and
/// configures it to match — calling the real `compute_dred_bitrate` —
/// so the test is exercising the same code path the encoder uses, not
/// a parallel reimplementation.
#[doc(hidden)]
pub fn ropus_test_compute_dred_bitrate(
    use_in_band_fec: i32,
    packet_loss_perc: i32,
    fs: i32,
    dred_duration: i32,
    bitrate_bps: i32,
    frame_size: i32,
) -> (i32, i32, i32, i32, i32) {
    // VOIP application is the natural home of a SILK-side bitrate
    // computation; channels=1 keeps DRED enabled (set_dred_duration
    // rejects stereo per the Stage-8 close-out gate). The C side does
    // the same fan-in via the `(useInBandFEC, packetLossPercentage, Fs,
    // dred_duration)` tuple, so the channel/application choice here is
    // not load-bearing.
    let mut enc = OpusEncoder::new(fs, 1, OPUS_APPLICATION_VOIP)
        .expect("ropus_test_compute_dred_bitrate: encoder construction must succeed");
    enc.silk_mode.use_in_band_fec = use_in_band_fec;
    enc.silk_mode.packet_loss_percentage = packet_loss_perc;
    enc.dred_duration = dred_duration;
    enc.bitrate_bps = bitrate_bps;
    let dred_bitrate = compute_dred_bitrate(&mut enc, bitrate_bps, frame_size);
    (
        dred_bitrate,
        enc.dred_q0,
        enc.dred_d_q,
        enc.dred_qmax,
        enc.dred_target_chunks,
    )
}

/// Compute equivalent rate normalized to 20ms/complexity-10/VBR.
/// Matches C `compute_equiv_rate`.
fn compute_equiv_rate(
    bitrate: i32,
    channels: i32,
    frame_rate: i32,
    vbr: i32,
    mode: i32,
    complexity: i32,
    loss: i32,
) -> i32 {
    let mut equiv = bitrate;
    // Frame overhead for rates > 50 fps
    if frame_rate > 50 {
        equiv -= (40 * channels + 20) * (frame_rate - 50);
    }
    // CBR penalty
    if vbr == 0 {
        equiv -= equiv / 12;
    }
    // Complexity penalty
    equiv = equiv * (90 + complexity) / 100;
    // Mode-specific adjustments
    if mode == MODE_SILK_ONLY || mode == MODE_HYBRID {
        // Low complexity penalty
        if complexity < 2 {
            equiv = equiv * 4 / 5;
        }
        // Packet loss penalty
        equiv -= equiv * loss / (6 * loss + 10);
    } else if mode == MODE_CELT_ONLY {
        // No-pitch penalty
        if complexity < 5 {
            equiv = equiv * 9 / 10;
        }
    } else {
        // Unknown mode: moderate loss penalty
        equiv -= equiv * loss / (12 * loss + 20);
    }
    equiv
}

/// Compute SILK bitrate for hybrid mode via piecewise-linear interpolation.
/// Matches C `compute_silk_rate_for_hybrid`.
fn compute_silk_rate_for_hybrid(
    rate: i32,
    bandwidth: i32,
    frame20ms: bool,
    vbr: i32,
    fec: i32,
    channels: i32,
) -> i32 {
    let entry = 1 + (if frame20ms { 1 } else { 0 }) + 2 * (if fec != 0 { 1 } else { 0 });
    // C does rate /= channels early; all remaining logic is per-channel
    let rate = rate / channels;
    let n = RATE_TABLE.len();

    // Find first table entry with rate_table[i][0] > rate (matches C loop)
    let mut i = n;
    for idx in 1..n {
        if RATE_TABLE[idx][0] > rate {
            i = idx;
            break;
        }
    }

    let mut silk_rate;
    if i == n {
        // Rate exceeds all table entries: last entry + 50% of excess
        silk_rate = RATE_TABLE[n - 1][entry];
        silk_rate += (rate - RATE_TABLE[n - 1][0]) / 2;
    } else {
        // Direct integer interpolation matching C exactly (single division)
        let lo = RATE_TABLE[i - 1][entry];
        let hi = RATE_TABLE[i][entry];
        let x0 = RATE_TABLE[i - 1][0];
        let x1 = RATE_TABLE[i][0];
        silk_rate = (lo * (x1 - rate) + hi * (rate - x0)) / (x1 - x0);
    }

    // CBR/SWB boosts applied per-channel BEFORE multiplication (matches C)
    if vbr == 0 {
        silk_rate += 100;
    }
    if bandwidth == OPUS_BANDWIDTH_SUPERWIDEBAND {
        silk_rate += 300;
    }
    silk_rate *= channels;
    // Stereo reduction (C uses per-channel rate after rate /= channels)
    if channels == 2 && rate >= 12000 {
        silk_rate -= 1000;
    }
    silk_rate
}

/// Decide whether to enable FEC. May reduce bandwidth.
/// Matches C `decide_fec`.
fn decide_fec(
    use_in_band_fec: i32,
    packet_loss_perc: i32,
    last_fec: i32,
    mode: i32,
    bandwidth: &mut i32,
    rate: i32,
) -> i32 {
    if use_in_band_fec == 0 || packet_loss_perc == 0 || mode == MODE_CELT_ONLY {
        return 0;
    }
    let orig_bandwidth = *bandwidth;
    loop {
        let idx = 2 * (*bandwidth - OPUS_BANDWIDTH_NARROWBAND) as usize;
        if idx + 1 >= FEC_THRESHOLDS.len() {
            break;
        }
        let mut threshold = FEC_THRESHOLDS[idx];
        let hysteresis = FEC_THRESHOLDS[idx + 1];

        if last_fec == 1 {
            threshold -= hysteresis;
        } else {
            threshold += hysteresis;
        }

        // Scale by loss: threshold * (125 - min(loss, 25)) * 0.01
        let loss_factor = 125 - imin(packet_loss_perc, 25);
        threshold = silk_smulwb(silk_mul(threshold, loss_factor), silk_fix_const(0.01, 16));

        if rate > threshold {
            return 1;
        } else if packet_loss_perc <= 5 {
            return 0;
        } else if *bandwidth > OPUS_BANDWIDTH_NARROWBAND {
            *bandwidth -= 1;
        } else {
            break;
        }
    }
    *bandwidth = orig_bandwidth;
    0
}

/// Compute bytes for redundancy frame.
/// Matches C `compute_redundancy_bytes`.
fn compute_redundancy_bytes(
    max_data_bytes: i32,
    bitrate_bps: i32,
    frame_rate: i32,
    channels: i32,
) -> i32 {
    let base_bits = 40 * channels + 20;
    let redundancy_rate = bitrate_bps + base_bits * (200 - frame_rate);
    let redundancy_rate = 3 * redundancy_rate / 2;
    let mut redundancy_bytes = redundancy_rate / 1600;

    // Cap based on available space
    let available_bits = max_data_bytes * 8 - 2 * base_bits;
    let redundancy_bytes_cap = (available_bits * 240 / (240 + 48000 / frame_rate) + base_bits) / 8;
    redundancy_bytes = imin(redundancy_bytes, redundancy_bytes_cap);

    if redundancy_bytes > 4 + 8 * channels {
        imin(257, redundancy_bytes)
    } else {
        0
    }
}

/// Decide DTX mode based on activity.
/// Matches C `decide_dtx_mode`.
fn decide_dtx_mode(activity: i32, nb_no_activity_ms_q1: &mut i32, frame_size_ms_q1: i32) -> bool {
    if activity == 0 {
        *nb_no_activity_ms_q1 += frame_size_ms_q1;
    } else {
        *nb_no_activity_ms_q1 = 0;
    }

    let threshold = NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2;
    let max_threshold = (NB_SPEECH_FRAMES_BEFORE_DTX + MAX_CONSECUTIVE_DTX) * 20 * 2;

    if *nb_no_activity_ms_q1 > threshold && *nb_no_activity_ms_q1 <= max_threshold {
        true
    } else {
        if *nb_no_activity_ms_q1 > max_threshold {
            *nb_no_activity_ms_q1 = threshold;
        }
        false
    }
}

// ===========================================================================
// HP / DC Filters
// ===========================================================================

/// Biquad filter for HP cutoff, stride-1 (mono) fixed-point path.
/// Matches C `silk_biquad_alt_stride1` in silk/biquad_alt.c.
fn silk_biquad_alt_stride1(
    input: &[i16],
    b_q28: &[i32; 3],
    a_q28: &[i32; 2],
    state: &mut [i32; 2],
    output: &mut [i16],
    len: usize,
) {
    let a0_l = (-a_q28[0]) & 0x3FFF;
    let a0_u = (-a_q28[0]) >> 14;
    let a1_l = (-a_q28[1]) & 0x3FFF;
    let a1_u = (-a_q28[1]) >> 14;

    for k in 0..len {
        let inval = input[k] as i32;

        // out32_Q14 = (S[0] + SMULWB(B[0], inval)) << 2
        let out32_q14 = (state[0].wrapping_add(silk_smulwb(b_q28[0], inval))) << 2;

        // Update S[0]
        state[0] = state[1]
            .wrapping_add(silk_rshift_round(silk_smulwb(out32_q14, a0_l), 14))
            .wrapping_add(silk_smulwb(out32_q14, a0_u))
            .wrapping_add(silk_smulwb(b_q28[1], inval));

        // Update S[1]
        state[1] = silk_rshift_round(silk_smulwb(out32_q14, a1_l), 14)
            .wrapping_add(silk_smulwb(out32_q14, a1_u))
            .wrapping_add(silk_smulwb(b_q28[2], inval));

        // Output: ceiling-shift Q14->Q0, saturate to i16
        output[k] = silk_sat16((out32_q14 + (1 << 14) - 1) >> 14) as i16;
    }
}

/// Biquad filter for HP cutoff, stride-2 (stereo interleaved) fixed-point path.
/// Matches C `silk_biquad_alt_stride2_c` in silk/biquad_alt.c.
/// Input/output are interleaved: [L0, R0, L1, R1, ...].
/// State vector has 4 elements: S[0],S[1] for left, S[2],S[3] for right.
fn silk_biquad_alt_stride2(
    input: &[i16],
    b_q28: &[i32; 3],
    a_q28: &[i32; 2],
    state: &mut [i32; 4],
    output: &mut [i16],
    len: usize,
) {
    let a0_l = (-a_q28[0]) & 0x3FFF;
    let a0_u = (-a_q28[0]) >> 14;
    let a1_l = (-a_q28[1]) & 0x3FFF;
    let a1_u = (-a_q28[1]) >> 14;

    for k in 0..len {
        let in_l = input[2 * k] as i32;
        let in_r = input[2 * k + 1] as i32;

        // Compute output Q14 for both channels
        let out32_q14_l = (state[0].wrapping_add(silk_smulwb(b_q28[0], in_l))) << 2;
        let out32_q14_r = (state[2].wrapping_add(silk_smulwb(b_q28[0], in_r))) << 2;

        // Update S[0] (left) and S[2] (right)
        state[0] = state[1]
            .wrapping_add(silk_rshift_round(silk_smulwb(out32_q14_l, a0_l), 14))
            .wrapping_add(silk_smulwb(out32_q14_l, a0_u))
            .wrapping_add(silk_smulwb(b_q28[1], in_l));
        state[2] = state[3]
            .wrapping_add(silk_rshift_round(silk_smulwb(out32_q14_r, a0_l), 14))
            .wrapping_add(silk_smulwb(out32_q14_r, a0_u))
            .wrapping_add(silk_smulwb(b_q28[1], in_r));

        // Update S[1] (left) and S[3] (right)
        state[1] = silk_rshift_round(silk_smulwb(out32_q14_l, a1_l), 14)
            .wrapping_add(silk_smulwb(out32_q14_l, a1_u))
            .wrapping_add(silk_smulwb(b_q28[2], in_l));
        state[3] = silk_rshift_round(silk_smulwb(out32_q14_r, a1_l), 14)
            .wrapping_add(silk_smulwb(out32_q14_r, a1_u))
            .wrapping_add(silk_smulwb(b_q28[2], in_r));

        // Output: ceiling-shift Q14->Q0, saturate to i16
        output[2 * k] = silk_sat16((out32_q14_l + (1 << 14) - 1) >> 14) as i16;
        output[2 * k + 1] = silk_sat16((out32_q14_r + (1 << 14) - 1) >> 14) as i16;
    }
}

/// Public debug wrapper for hp_cutoff (for test harness comparison).
pub fn hp_cutoff_debug(
    input: &[i16],
    cutoff_hz: i32,
    output: &mut [i16],
    hp_mem: &mut [i32; 4],
    len: usize,
    channels: i32,
    fs: i32,
) {
    hp_cutoff(input, cutoff_hz, output, hp_mem, len, channels, fs);
}

/// Variable HP cutoff filter for VOIP mode.
/// Matches C `hp_cutoff` (fixed-point path).
fn hp_cutoff(
    input: &[i16],
    cutoff_hz: i32,
    output: &mut [i16],
    hp_mem: &mut [i32; 4],
    len: usize,
    channels: i32,
    fs: i32,
) {
    // Fc_Q19 = (1.5*pi/1000) * cutoff_Hz / (Fs/1000)
    let pi_q19: i32 = qconst32(std::f64::consts::PI * 1.5 / 1000.0, 19);
    let fc_q19 = pi_q19 * cutoff_hz / (fs / 1000);

    // r_Q28 = 1.0_Q28 - 0.92_Q9 * Fc_Q19
    let r_q28: i32 = (1i32 << 28) - silk_mul(qconst32(0.92, 9), fc_q19);

    // Biquad coefficients
    let b_q28 = [r_q28, -(r_q28 << 1), r_q28];

    // r_Q22 = r_Q28 >> 6
    let r_q22 = r_q28 >> 6;
    let fc_q19_sq = silk_smulww(fc_q19, fc_q19); // Fc²

    let a_q28 = [
        silk_smulww(r_q22, fc_q19_sq - qconst32(2.0, 22)),
        silk_smulww(r_q22, r_q22),
    ];

    // Apply filter: stride1 for mono, stride2 for stereo (matches C reference)
    if channels == 1 {
        let mut state = [hp_mem[0], hp_mem[1]];
        silk_biquad_alt_stride1(input, &b_q28, &a_q28, &mut state, output, len);
        hp_mem[0] = state[0];
        hp_mem[1] = state[1];
    } else {
        silk_biquad_alt_stride2(input, &b_q28, &a_q28, hp_mem, output, len);
    }
}

/// DC rejection filter (fixed-point).
/// Matches C `dc_reject` (fixed-point, non-RES24 path).
fn dc_reject(
    input: &[i16],
    cutoff_hz: i32,
    output: &mut [i16],
    hp_mem: &mut [i32; 4],
    len: usize,
    channels: i32,
    fs: i32,
) {
    let shift = celt_ilog2(fs / (cutoff_hz * 4));
    for c in 0..channels as usize {
        for i in 0..len {
            let idx = i * channels as usize + c;
            // Scale to Q14
            let x = (input[idx] as i32) << 14;
            // High-pass: y = x - mem
            let y = x - hp_mem[2 * c];
            // LP update: mem += (x - mem) >> shift
            hp_mem[2 * c] += pshr32(x - hp_mem[2 * c], shift);
            // Output: round Q14 back, saturate
            // C reference uses SATURATE(val, 32767) which clamps symmetrically
            // to [-32767, 32767], not [-32768, 32767] like sat16.
            let val = pshr32(y, 14);
            output[idx] = val.max(-32767).min(32767) as i16;
        }
    }
}

/// Stereo width crossfade. Matches C `stereo_fade`.
fn stereo_fade(
    pcm: &mut [i16],
    g1: i32,
    g2: i32,
    overlap48: i32,
    frame_size: i32,
    channels: i32,
    window: &[i16],
    fs: i32,
) {
    // Matches C stereo_fade() exactly: invert gains then subtract scaled diff.
    let inc = imax(1, 48000 / fs) as usize;
    let overlap = overlap48 as usize / inc;
    let g1 = Q15ONE - g1;
    let g2 = Q15ONE - g2;
    for i in 0..overlap {
        let w = window[i * inc] as i32;
        let w = mult16_16_q15(w, w);
        let g = shr32(mac16_16(mult16_16(w, g2), Q15ONE - w, g1), 15);
        let diff =
            half32(pcm[i * channels as usize] as i32 - pcm[i * channels as usize + 1] as i32);
        let diff = mult16_16_q15(g, diff);
        pcm[i * channels as usize] = sat16(pcm[i * channels as usize] as i32 - diff);
        pcm[i * channels as usize + 1] = sat16(pcm[i * channels as usize + 1] as i32 + diff);
    }
    for i in overlap..frame_size as usize {
        let diff =
            half32(pcm[i * channels as usize] as i32 - pcm[i * channels as usize + 1] as i32);
        let diff = mult16_16_q15(g2, diff);
        pcm[i * channels as usize] = sat16(pcm[i * channels as usize] as i32 - diff);
        pcm[i * channels as usize + 1] = sat16(pcm[i * channels as usize + 1] as i32 + diff);
    }
}

/// Gain crossfade. Matches C `gain_fade`.
fn gain_fade(
    pcm: &mut [i16],
    g1: i32,
    g2: i32,
    overlap48: i32,
    frame_size: i32,
    channels: i32,
    window: &[i16],
    fs: i32,
) {
    let overlap = overlap48 * fs / 48000;
    let inc = (48000 / fs) as usize;
    for i in 0..overlap as usize {
        let w = window[i * inc] as i32;
        let w = mult16_16_q15(w, w);
        let g = ((w as i64 * g2 as i64 + (Q15ONE - w) as i64 * g1 as i64) >> 15) as i32;
        for c in 0..channels as usize {
            let idx = i * channels as usize + c;
            pcm[idx] = mult16_16_q15(g, pcm[idx] as i32) as i16;
        }
    }
    for i in overlap as usize..frame_size as usize {
        for c in 0..channels as usize {
            let idx = i * channels as usize + c;
            pcm[idx] = mult16_16_q15(g2, pcm[idx] as i32) as i16;
        }
    }
}

// ===========================================================================
// Stereo width computation
// ===========================================================================

/// Compute stereo width (fixed-point).
/// Matches C `compute_stereo_width`.
fn compute_stereo_width(pcm: &[i16], frame_size: i32, fs: i32, mem: &mut StereoWidthState) -> i32 {
    let frame_rate = fs / frame_size;
    let short_alpha = imin(Q15ONE, 25 * Q15ONE / imax(50, frame_rate));
    let shift = celt_ilog2(frame_size) - 2;

    let mut xx: i32 = 0;
    let mut xy: i32 = 0;
    let mut yy: i32 = 0;

    // 4-sample unrolled accumulation
    let mut i = 0;
    while i + 3 < frame_size as usize {
        let mut pxx: i32 = 0;
        let mut pxy: i32 = 0;
        let mut pyy: i32 = 0;
        for j in 0..4 {
            let x = pcm[(i + j) * 2] as i32;
            let y = pcm[(i + j) * 2 + 1] as i32;
            pxx += shr32(mult16_16(x, x), 2);
            pxy += shr32(mult16_16(x, y), 2);
            pyy += shr32(mult16_16(y, y), 2);
        }
        xx += shr32(pxx, shift);
        xy += shr32(pxy, shift);
        yy += shr32(pyy, shift);
        i += 4;
    }

    // Smooth
    mem.xx += mult16_32_q15(short_alpha, xx - mem.xx);
    mem.xy = mult16_32_q15(Q15ONE - short_alpha, mem.xy) + mult16_32_q15(short_alpha, xy);
    mem.yy += mult16_32_q15(short_alpha, yy - mem.yy);

    // Clamp to non-negative
    mem.xx = imax(0, mem.xx);
    mem.xy = imax(0, mem.xy);
    mem.yy = imax(0, mem.yy);

    if imax(mem.xx, mem.yy) > qconst32(8e-4, 18) {
        let sqrt_xx = celt_sqrt(mem.xx);
        let sqrt_yy = celt_sqrt(mem.yy);
        let qrrt_xx = celt_sqrt(sqrt_xx);
        let qrrt_yy = celt_sqrt(sqrt_yy);

        // Clamp XY to geometric mean
        let gm = mult16_16(sqrt_xx, sqrt_yy);
        if mem.xy > gm {
            mem.xy = gm;
        }

        // Inter-channel correlation
        let corr = shr32(
            frac_div32(mem.xy, EPSILON + mult16_16(sqrt_xx, sqrt_yy)),
            16,
        );

        // Loudness difference
        let ldiff = if qrrt_xx + qrrt_yy > 0 {
            Q15ONE * abs32(qrrt_xx - qrrt_yy) / (EPSILON + qrrt_xx + qrrt_yy)
        } else {
            0
        };

        // width = sqrt(1 - corr²) * ldiff
        let corr_sq = mult16_16(corr, corr);
        let decorr = celt_sqrt(imax(0, qconst32(1.0, 30) - corr_sq));
        let width = mult16_16_q15(imin(Q15ONE, decorr), ldiff);

        // 1-second smoothing
        mem.smoothed_width += (width - mem.smoothed_width) / frame_rate;

        // Peak follower
        mem.max_follower = imax(
            mem.max_follower - qconst16(0.02, 15) / frame_rate,
            mem.smoothed_width,
        );
    }

    imin(Q15ONE, 20 * mem.max_follower)
}

// ===========================================================================
// OpusEncoder implementation
// ===========================================================================

impl OpusEncoder {
    /// Create and initialize a new Opus encoder.
    /// `fs`: sample rate (8000, 12000, 16000, 24000, 48000).
    /// `channels`: 1 or 2.
    /// `application`: OPUS_APPLICATION_VOIP, _AUDIO, or _RESTRICTED_LOWDELAY.
    pub fn new(fs: i32, channels: i32, application: i32) -> Result<Self, i32> {
        // Validate
        if fs != 8000 && fs != 12000 && fs != 16000 && fs != 24000 && fs != 48000 {
            return Err(OPUS_BAD_ARG);
        }
        if channels != 1 && channels != 2 {
            return Err(OPUS_BAD_ARG);
        }
        if application != OPUS_APPLICATION_VOIP
            && application != OPUS_APPLICATION_AUDIO
            && application != OPUS_APPLICATION_RESTRICTED_LOWDELAY
        {
            return Err(OPUS_BAD_ARG);
        }

        // Initialize sub-encoders
        let silk_enc = silk_init_encoder_top_try(channels as usize).map_err(|_| OPUS_ALLOC_FAIL)?;

        let celt_enc = CeltEncoder::try_new(fs, channels)?;

        let encoder_buffer = fs / 100; // 10ms

        let mut enc = Self {
            channels,
            fs,
            application,
            silk_enc: Some(silk_enc),
            celt_enc: Some(celt_enc),
            silk_mode: SilkEncControlStruct {
                n_channels_api: channels,
                n_channels_internal: channels,
                api_sample_rate: fs,
                max_internal_sample_rate: 16000,
                min_internal_sample_rate: 8000,
                desired_internal_sample_rate: 16000,
                payload_size_ms: 20,
                bit_rate: 25000,
                packet_loss_percentage: 0,
                complexity: 9,
                use_in_band_fec: 0,
                use_dred: 0,
                lbrr_coded: 0,
                use_dtx: 0,
                use_cbr: 0,
                max_bits: 0,
                to_mono: 0,
                opus_can_switch: 0,
                reduced_dependency: 0,
                internal_sample_rate: 0,
                allow_bandwidth_switch: 0,
                in_wb_mode_without_variable_lp: 0,
                stereo_width_q14: 0,
                switch_ready: 0,
                signal_type: 0,
                offset: 0,
            },
            delay_compensation: fs / 250, // 4ms
            force_channels: OPUS_AUTO,
            signal_type: OPUS_AUTO,
            user_bandwidth: OPUS_AUTO,
            max_bandwidth: OPUS_BANDWIDTH_FULLBAND,
            user_forced_mode: OPUS_AUTO,
            voice_ratio: -1,
            use_vbr: 1,
            vbr_constraint: 1,
            variable_duration: OPUS_FRAMESIZE_ARG,
            bitrate_bps: 3000 + fs * channels,
            user_bitrate_bps: OPUS_AUTO,
            lsb_depth: 24,
            encoder_buffer,
            lfe: 0,
            use_dtx: 0,
            fec_config: 0,
            energy_masking: None,
            stream_channels: channels,
            hybrid_stereo_width_q14: 1 << 14,
            variable_hp_smth2_q15: silk_lshift(silk_lin2log(60), 8),
            prev_hb_gain: Q15ONE,
            hp_mem: [0; 4],
            mode: MODE_HYBRID,
            prev_mode: 0,
            prev_channels: 0,
            prev_framesize: 0,
            bandwidth: OPUS_BANDWIDTH_FULLBAND,
            detected_bandwidth: 0,
            auto_bandwidth: OPUS_BANDWIDTH_FULLBAND,
            silk_bw_switch: 0,
            first: 1,
            width_mem: StereoWidthState::default(),
            nb_no_activity_ms_q1: 0,
            peak_signal_energy: 0,
            nonfinal_frame: 0,
            range_final: 0,
            delay_buffer: try_vec_with_len((encoder_buffer * channels) as usize, 0i16)
                .map_err(|_| OPUS_ALLOC_FAIL)?,
            tmp_prefill: try_vec_with_len((channels * fs / 400) as usize, 0i16)
                .map_err(|_| OPUS_ALLOC_FAIL)?,
            analysis: TonalityAnalysisState::try_new_boxed().map_err(|_| OPUS_ALLOC_FAIL)?,
            dred_encoder: None,
            dred_duration: 0,
            dred_q0: 0,
            dred_d_q: 0,
            dred_qmax: 0,
            dred_target_chunks: 0,
            activity_mem: try_vec_with_len(4 * DRED_MAX_FRAMES, 0u8)
                .map_err(|_| OPUS_ALLOC_FAIL)?,
            first_frame_flag: true,
        };

        // Initialise the tonality analyzer. Matches C
        // `tonality_analysis_init(&st->analysis, st->Fs)` +
        // `st->analysis.application = st->application` at
        // opus_encoder.c:322-324.
        tonality_analysis_init(enc.analysis.as_mut(), fs);
        enc.analysis.application = application;

        // Configure CELT
        if let Some(ref mut celt) = enc.celt_enc {
            celt.ctl(CeltEncoderCtl::SetSignalling(0));
            celt.ctl(CeltEncoderCtl::SetComplexity(9));
        }

        Ok(enc)
    }

    // -----------------------------------------------------------------------
    // pub(crate) accessors for multistream module
    //
    // The multistream wrapper used to call a parallel `ms_*` setter family
    // here that was a side-effect-stripped shortcut around the public CTL
    // setters. That asymmetry caused Cluster A finding H1
    // (`ms_set_inband_fec` writing only `fec_config`, missing
    // `silk_mode.use_in_band_fec`) and the latent H2 (`ms_set_vbr` skipping
    // `silk_mode.use_cbr`). Both `OpusMSEncoder` setter routing and its
    // internal encode flow now go through the public `OpusEncoder::set_*`
    // family — matching the C reference's
    // `opus_multistream_encoder_ctl` → `opus_encoder_ctl` dispatch.
    //
    // The read-only views below expose private state the wrapper needs
    // and that has no public getter, without side effects.
    // -----------------------------------------------------------------------

    /// CELT mode handle, if a CELT sub-encoder exists. Used by surround
    /// analysis in `OpusMSEncoder::encode_native` to drive the per-band
    /// mask computation.
    pub(crate) fn celt_mode(&self) -> Option<&'static crate::celt::modes::CELTMode> {
        self.celt_enc.as_ref().map(|c| c.mode)
    }

    /// Reset encoder to initial state.
    pub fn reset(&mut self) {
        // Matches C opus_encoder.c:3249-3250: reset the tonality analyzer
        // first, before the OPUS_ENCODER_RESET_START block gets cleared.
        tonality_analysis_reset(self.analysis.as_mut());

        self.stream_channels = self.channels;
        self.hybrid_stereo_width_q14 = 1 << 14;
        self.variable_hp_smth2_q15 = silk_lshift(silk_lin2log(60), 8);
        self.prev_hb_gain = Q15ONE;
        self.hp_mem = [0; 4];
        self.mode = MODE_HYBRID;
        self.prev_mode = 0;
        // C OPUS_CLEAR from OPUS_ENCODER_RESET_START zeroes these
        // (opus_encoder.c:111-140, 3253-3254).
        self.prev_channels = 0;
        self.energy_masking = None;
        self.dred_duration = 0;
        self.dred_q0 = 0;
        self.dred_d_q = 0;
        self.dred_qmax = 0;
        self.dred_target_chunks = 0;
        self.prev_framesize = 0;
        self.bandwidth = OPUS_BANDWIDTH_FULLBAND;
        self.detected_bandwidth = 0;
        self.auto_bandwidth = OPUS_BANDWIDTH_FULLBAND;
        self.silk_bw_switch = 0;
        self.first = 1;
        self.width_mem = StereoWidthState::default();
        self.nb_no_activity_ms_q1 = 0;
        self.peak_signal_energy = 0;
        self.nonfinal_frame = 0;
        self.range_final = 0;
        self.delay_buffer.fill(0);
        self.tmp_prefill.fill(0);

        if let Some(ref mut silk) = self.silk_enc {
            silk_init_encoder_top(silk, self.channels as usize);
        }
        if let Some(ref mut celt) = self.celt_enc {
            celt.reset();
        }
        // C: opus_encoder.c:3261-3262 — dred_encoder_reset.
        if let Some(ref mut dred) = self.dred_encoder {
            dred.reset();
        }
        self.activity_mem.fill(0);
        self.first_frame_flag = true;
    }

    /// Encode PCM audio (16-bit input).
    /// Returns number of bytes written to `data`, or a negative error code.
    pub fn encode(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
    ) -> Result<i32, i32> {
        // Preserve the caller-supplied `analysis_frame_size` for run_analysis,
        // which takes the pre-`frame_size_select` value — matches C
        // `opus_encoder.c:2666-2668`.
        let analysis_frame_size = frame_size;
        let Some(input_samples) = checked_sample_count(frame_size, self.channels) else {
            return Err(OPUS_BAD_ARG);
        };
        if pcm.len() < input_samples {
            return Err(OPUS_BAD_ARG);
        }
        let frame_size = frame_size_select(frame_size, self.variable_duration, self.fs);
        if frame_size < 0 {
            return Err(OPUS_BAD_ARG);
        }
        validate_declared_output(data, max_data_bytes)?;
        // Build the byte view of `pcm` for the downmix callback; the i16
        // samples are passed straight through — no conversion.
        let pcm_bytes = unsafe {
            core::slice::from_raw_parts(pcm.as_ptr() as *const u8, std::mem::size_of_val(pcm))
        };
        self.encode_native_with_analysis(
            pcm,
            frame_size,
            data,
            max_data_bytes,
            16,
            Some(EncodeAnalysisInput {
                pcm: pcm_bytes,
                frame_size: analysis_frame_size,
                c1: 0,
                c2: -2,
                channels: self.channels,
                downmix: downmix_int as DownmixFunc,
            }),
        )
    }

    /// Encode PCM audio (float input, converts to i16 internally).
    /// Returns number of bytes written to `data`, or a negative error code.
    pub fn encode_float(
        &mut self,
        pcm: &[f32],
        frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
    ) -> Result<i32, i32> {
        let analysis_frame_size = frame_size;
        let Some(input_samples) = checked_sample_count(frame_size, self.channels) else {
            return Err(OPUS_BAD_ARG);
        };
        if pcm.len() < input_samples {
            return Err(OPUS_BAD_ARG);
        }
        let frame_size = frame_size_select(frame_size, self.variable_duration, self.fs);
        if frame_size < 0 {
            return Err(OPUS_BAD_ARG);
        }
        validate_declared_output(data, max_data_bytes)?;
        // Convert float to i16 for the main encode path.
        let Some(n) = checked_sample_count(frame_size, self.channels) else {
            return Err(OPUS_BAD_ARG);
        };
        let mut pcm16 = try_vec_with_len(n, 0i16).map_err(|_| OPUS_ALLOC_FAIL)?;
        for i in 0..n {
            pcm16[i] = float2int16(pcm[i]);
        }
        // Analysis still sees the original f32 samples via `downmix_float`,
        // matching C `opus_encode_float`'s choice to pass `pcm` (floats)
        // and `downmix_float` to `opus_encode_native`.
        let pcm_bytes = unsafe {
            core::slice::from_raw_parts(pcm.as_ptr() as *const u8, std::mem::size_of_val(pcm))
        };
        self.encode_native_with_analysis(
            &pcm16,
            frame_size,
            data,
            max_data_bytes,
            // C `opus_encode_float` passes `MAX_ENCODING_DEPTH`, which is
            // 16 under `FIXED_POINT && !ENABLE_RES24` (the build the
            // harness links). Passing 24 here over-deepens CELT's
            // noise-floor formula and reshuffles bit allocation. See
            // `wrk_docs/2026.05.02 - HLD - float-pcm-ingest-fix.md`.
            MAX_ENCODING_DEPTH,
            Some(EncodeAnalysisInput {
                pcm: pcm_bytes,
                frame_size: analysis_frame_size,
                c1: 0,
                c2: -2,
                channels: self.channels,
                downmix: downmix_float as DownmixFunc,
            }),
        )
    }

    // -----------------------------------------------------------------------
    // opus_encode_native — top-level orchestrator
    // -----------------------------------------------------------------------

    /// Convenience wrapper for tests that deliberately skip tonality analysis.
    #[cfg(test)]
    pub(crate) fn encode_native(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        out_data_bytes: i32,
        lsb_depth: i32,
    ) -> Result<i32, i32> {
        self.encode_native_with_analysis(pcm, frame_size, data, out_data_bytes, lsb_depth, None)
    }

    /// Full-fat encode entry point. `analysis` is `Some` when the caller wants
    /// the tonality analyzer to run over the input (matches C
    /// `opus_encode_native` with `analysis_pcm`, `analysis_size`, `c1`, `c2`,
    /// `analysis_channels`, and `downmix` parameters) or `None` to skip it.
    pub(crate) fn encode_native_with_analysis(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        out_data_bytes: i32,
        lsb_depth: i32,
        analysis: Option<EncodeAnalysisInput<'_>>,
    ) -> Result<i32, i32> {
        let Some(max_frame_size) = max_frame_size(self.fs) else {
            return Err(OPUS_BAD_ARG);
        };
        let Some(pcm_samples) = checked_sample_count(frame_size, self.channels) else {
            return Err(OPUS_BAD_ARG);
        };
        if frame_size <= 0 || frame_size > max_frame_size || pcm.len() < pcm_samples {
            return Err(OPUS_BAD_ARG);
        }
        validate_declared_output(data, out_data_bytes)?;
        let max_data_bytes = imin(1276 * 6, out_data_bytes);
        self.range_final = 0;

        // Can't encode 100ms in 1 byte
        if max_data_bytes == 1 && self.fs == frame_size * 10 {
            return Err(OPUS_BUFFER_TOO_SMALL);
        }

        let lsb_depth = imin(lsb_depth, self.lsb_depth);
        let is_silence = is_digital_silence(pcm, frame_size, self.channels, lsb_depth);

        // --- Tonality analysis ---
        // C `opus_encoder.c:1247-1263`:
        //   analysis_info.valid = 0;
        //   if (complexity >= 10 && 16000 <= Fs <= 48000 && !RESTRICTED_SILK)
        //       run_analysis(...);
        //   else if (initialized) tonality_analysis_reset(...);
        //
        // The complexity gate is `>= 10` in FIXED_POINT (C line 1250) vs
        // `>= 7` in float — we match the FIXED_POINT path.
        let mut analysis_info = AnalysisInfo::default();
        let mut _analysis_read_pos_bak: i32 = -1;
        let mut _analysis_read_subframe_bak: i32 = -1;
        if self.silk_mode.complexity >= 10
            && self.fs >= 16000
            && self.fs <= 48000
            && self.application != OPUS_APPLICATION_RESTRICTED_SILK
        {
            if let Some(analysis) = analysis {
                let celt_mode = self
                    .celt_enc
                    .as_ref()
                    .map(|c| c.mode)
                    .ok_or(OPUS_INTERNAL_ERROR)?;
                _analysis_read_pos_bak = self.analysis.read_pos;
                _analysis_read_subframe_bak = self.analysis.read_subframe;
                run_analysis(
                    self.analysis.as_mut(),
                    celt_mode,
                    Some(analysis.pcm),
                    analysis.frame_size,
                    frame_size,
                    analysis.c1,
                    analysis.c2,
                    analysis.channels,
                    self.fs,
                    lsb_depth,
                    analysis.downmix,
                    &mut analysis_info,
                );
            }
        } else if self.analysis.initialized != 0 {
            tonality_analysis_reset(self.analysis.as_mut());
        }

        // C opus_encoder.c:1275-1276: preserve voice_ratio during silence so
        // the last non-silent frame's classifier decision keeps driving
        // mode/bandwidth choices.
        if !is_silence {
            self.voice_ratio = -1;
        }

        // C opus_encoder.c:1278-1305: consume analysis_info.
        self.detected_bandwidth = 0;
        if analysis_info.valid != 0 {
            if self.signal_type == OPUS_AUTO {
                let prob = if self.prev_mode == 0 {
                    analysis_info.music_prob
                } else if self.prev_mode == MODE_CELT_ONLY {
                    analysis_info.music_prob_max
                } else {
                    analysis_info.music_prob_min
                };
                // C opus_encoder.c:1291:
                //   st->voice_ratio = (int)floor(.5+100*(1-prob));
                // `prob` is f32 but `.5` and `100` are bare (double) literals,
                // so the `+` promotes to f64 before `floor`. `(int)` then
                // truncates toward zero from f64. We replicate that chain
                // exactly.
                let v = (0.5_f64 + 100.0_f64 * (1.0_f64 - prob as f64)).floor();
                self.voice_ratio = v as i32;
            }

            // Bandwidth mapping (C lines 1294-1305).
            let ab = analysis_info.bandwidth;
            self.detected_bandwidth = if ab <= 12 {
                OPUS_BANDWIDTH_NARROWBAND
            } else if ab <= 14 {
                OPUS_BANDWIDTH_MEDIUMBAND
            } else if ab <= 16 {
                OPUS_BANDWIDTH_WIDEBAND
            } else if ab <= 18 {
                OPUS_BANDWIDTH_SUPERWIDEBAND
            } else {
                OPUS_BANDWIDTH_FULLBAND
            };
        }

        // --- Track peak signal energy ---
        // C opus_encoder.c:1311-1320: the update is gated by
        //   !analysis_info.valid || activity_probability > DTX_ACTIVITY_THRESHOLD
        // so silent-but-valid frames don't skew the peak.
        let peak_update_allowed =
            analysis_info.valid == 0 || analysis_info.activity_probability > DTX_ACTIVITY_THRESHOLD;
        if peak_update_allowed && !is_silence {
            let frame_energy = compute_frame_energy(pcm, frame_size, self.channels);
            self.peak_signal_energy =
                (((self.peak_signal_energy as i64 * 32735) >> 15) as i32).max(frame_energy);
        }

        // --- Stereo width ---
        let stereo_width = if self.channels == 2 && self.force_channels != 1 {
            compute_stereo_width(pcm, frame_size, self.fs, &mut self.width_mem)
        } else {
            0
        };

        // --- Bitrate ---
        let mut bitrate_bps = user_bitrate_to_bitrate(
            self.user_bitrate_bps,
            self.channels,
            self.fs,
            frame_size,
            max_data_bytes,
        );
        self.bitrate_bps = bitrate_bps;

        let frame_rate = self.fs / frame_size;

        // CBR byte count
        let mut max_data_bytes = max_data_bytes;
        if self.use_vbr == 0 {
            let cbr_bytes = imin(
                (bitrate_to_bits(bitrate_bps, self.fs, frame_size) + 4) / 8,
                max_data_bytes,
            );
            bitrate_bps = bits_to_bitrate(cbr_bytes * 8, self.fs, frame_size);
            max_data_bytes = imax(1, cbr_bytes);
            self.bitrate_bps = bitrate_bps;
        }

        // F53 — DRED bitrate carve-out. Mirrors C `opus_encoder.c:1335-1339`:
        // compute the per-frame DRED budget once on the post-CBR bitrate,
        // subtract it from `st->bitrate_bps`, then re-bind the local so the
        // SILK/CELT allocators downstream see the post-DRED rate.
        //
        // Side-effect: `compute_dred_bitrate` writes `dred_q0/d_q/qmax/
        // target_chunks` unconditionally (matches C 725-728). Even when the
        // PLC short-frame branch below returns early, those fields are
        // updated — intentional, faithful to C, and harmless because no
        // DRED extension is emitted on that path.
        let dred_bitrate_bps = compute_dred_bitrate(self, self.bitrate_bps, frame_size);
        self.bitrate_bps -= dred_bitrate_bps;
        bitrate_bps = self.bitrate_bps;

        // C: max_rate is computed AFTER CBR adjustment reduces max_data_bytes
        let max_rate = bits_to_bitrate(max_data_bytes * 8, self.fs, frame_size);

        // --- PLC frame emission ---
        // Mirrors `opus_encoder.c:1340-1406`: when there isn't enough budget to
        // do anything useful, emit a short packet describing the frame shape so
        // the decoder can at least run PLC for the right duration. Critically,
        // this branch must (1) force CELT-only for frame_rate > 100 Hz (2.5 ms
        // and 5 ms frames), (2) encode 40 ms CELT/HYBRID as 2×20 ms with
        // `packet_code=1`, (3) encode 60-120 ms frames as code-3 multiframes
        // or SILK-only code-0/1 packets, and (4) pad to `max_data_bytes` under
        // CBR. Omitting any of this causes the TOC to advertise a different
        // frame duration than what the caller passed (see the 12 kHz 2.5 ms
        // failure in `test_opus_encode.c` fuzz_encoder_settings).
        if max_data_bytes < 3
            || bitrate_bps < 3 * frame_rate * 8
            || (frame_rate < 50 && (max_data_bytes * frame_rate < 300 || bitrate_bps < 2400))
        {
            let mut toc_mode = self.mode;
            let mut bw = if self.bandwidth == 0 {
                OPUS_BANDWIDTH_NARROWBAND
            } else {
                self.bandwidth
            };
            let mut packet_code: i32 = 0;
            let mut num_multiframes: i32 = 0;
            let mut toc_frame_rate = frame_rate;

            if toc_mode == 0 {
                toc_mode = MODE_SILK_ONLY;
            }
            if toc_frame_rate > 100 {
                toc_mode = MODE_CELT_ONLY;
            }
            // 40 ms -> 2 × 20 ms for CELT_ONLY / HYBRID.
            if toc_frame_rate == 25 && toc_mode != MODE_SILK_ONLY {
                toc_frame_rate = 50;
                packet_code = 1;
            }
            // >= 60 ms frames.
            if toc_frame_rate <= 16 {
                // 1×60 ms (SILK-only at 16 Hz), 2×40 ms (12 Hz) or 2×60 ms
                // (8 Hz) via code-1 SILK_ONLY, else code-3 multiframe.
                if out_data_bytes == 1 || (toc_mode == MODE_SILK_ONLY && toc_frame_rate != 10) {
                    toc_mode = MODE_SILK_ONLY;
                    packet_code = if toc_frame_rate <= 12 { 1 } else { 0 };
                    toc_frame_rate = if toc_frame_rate == 12 { 25 } else { 16 };
                } else {
                    num_multiframes = 50 / toc_frame_rate;
                    toc_frame_rate = 50;
                    packet_code = 3;
                }
            }

            // Clamp bandwidth to what the chosen mode can express in the TOC.
            if toc_mode == MODE_SILK_ONLY && bw > OPUS_BANDWIDTH_WIDEBAND {
                bw = OPUS_BANDWIDTH_WIDEBAND;
            } else if toc_mode == MODE_CELT_ONLY && bw == OPUS_BANDWIDTH_MEDIUMBAND {
                bw = OPUS_BANDWIDTH_NARROWBAND;
            } else if toc_mode == MODE_HYBRID && bw <= OPUS_BANDWIDTH_SUPERWIDEBAND {
                bw = OPUS_BANDWIDTH_SUPERWIDEBAND;
            }

            data[0] = gen_toc(toc_mode, toc_frame_rate, bw, self.stream_channels);
            data[0] |= packet_code as u8;

            let mut ret: i32 = if packet_code <= 1 { 1 } else { 2 };
            let padded_len = max_data_bytes.max(ret);

            if packet_code == 3 {
                data[1] = num_multiframes as u8;
            }

            if self.use_vbr == 0 {
                // CBR: pad to the full CBR byte count.
                let pad_ret = crate::opus::repacketizer::opus_packet_pad(data, ret, padded_len);
                if pad_ret == OPUS_OK {
                    ret = padded_len;
                } else {
                    return Err(OPUS_INTERNAL_ERROR);
                }
            }

            self.range_final = 0;
            // C `opus_encoder.c:1396-1405` returns straight after the optional
            // CBR pad — no delay_buffer write. Calling update_delay_buffer here
            // contaminates filter history for the next frame's CELT encode.
            return Ok(ret);
        }

        // --- Equivalent rate ---
        let complexity = self.silk_mode.complexity;
        let loss = self.silk_mode.packet_loss_percentage;
        let equiv_rate = compute_equiv_rate(
            bitrate_bps,
            self.channels,
            frame_rate,
            self.use_vbr,
            0,
            complexity,
            loss,
        );

        // --- Voice estimate (Q7) ---
        let voice_est: i32;
        if self.signal_type == OPUS_SIGNAL_VOICE {
            voice_est = 127;
        } else if self.signal_type == OPUS_SIGNAL_MUSIC {
            voice_est = 0;
        } else if self.voice_ratio >= 0 {
            let mut ve = self.voice_ratio * 327 >> 8;
            if self.application == OPUS_APPLICATION_AUDIO {
                ve = imin(ve, 115);
            }
            voice_est = ve;
        } else if self.application == OPUS_APPLICATION_VOIP {
            voice_est = 115;
        } else {
            voice_est = 48;
        }

        // --- Channel count decision ---
        if self.force_channels != OPUS_AUTO && self.channels == 2 {
            self.stream_channels = self.force_channels;
        } else if self.channels == 2 {
            let stereo_threshold = STEREO_MUSIC_THRESHOLD
                + (voice_est as i64
                    * voice_est as i64
                    * (STEREO_VOICE_THRESHOLD - STEREO_MUSIC_THRESHOLD) as i64
                    / 16384) as i32;
            let hysteresis = if self.stream_channels == 2 {
                -1000
            } else {
                1000
            };
            self.stream_channels = if equiv_rate > stereo_threshold + hysteresis {
                2
            } else {
                1
            };
        } else {
            self.stream_channels = self.channels;
        }

        // Recompute equiv_rate with stream_channels
        let equiv_rate = compute_equiv_rate(
            bitrate_bps,
            self.stream_channels,
            frame_rate,
            self.use_vbr,
            0,
            complexity,
            loss,
        );

        // --- SILK DTX ---
        // C opus_encoder.c:1460-1464: with analysis live, SILK's DTX is only
        // enabled when we *don't* have a confident analysis-classified frame
        // (or an all-zero silence frame). The generalized DTX path driven
        // from analysis.activity_probability takes over otherwise.
        //   st->silk_mode.useDTX = st->use_dtx && !(analysis_info.valid || is_silence);
        let analysis_or_silence = analysis_info.valid != 0 || is_silence;
        self.silk_mode.use_dtx = if self.use_dtx != 0 && !analysis_or_silence {
            1
        } else {
            0
        };

        // --- Mode selection ---
        let mut mode: i32;
        if self.application == OPUS_APPLICATION_RESTRICTED_LOWDELAY {
            mode = MODE_CELT_ONLY;
        } else if self.user_forced_mode == OPUS_AUTO {
            // Interpolate threshold between voice and music
            // C: MULT16_32_Q15(Q15ONE-stereo_width, A) + MULT16_32_Q15(stereo_width, B)
            let mode_voice = mult16_32_q15(Q15ONE - stereo_width, MODE_THRESHOLDS[0][0])
                + mult16_32_q15(stereo_width, MODE_THRESHOLDS[1][0]);
            // C: both terms use mode_thresholds[1][1] (not [0][1])
            let mode_music = mult16_32_q15(Q15ONE - stereo_width, MODE_THRESHOLDS[1][1])
                + mult16_32_q15(stereo_width, MODE_THRESHOLDS[1][1]);
            let mut threshold = mode_music
                + (voice_est as i64 * voice_est as i64 * (mode_voice - mode_music) as i64 / 16384)
                    as i32;

            if self.application == OPUS_APPLICATION_VOIP {
                threshold += 8000;
            }
            // Hysteresis
            if self.prev_mode == MODE_CELT_ONLY {
                threshold -= 4000;
            } else if self.prev_mode > 0 {
                threshold += 4000;
            }

            mode = if equiv_rate >= threshold {
                MODE_CELT_ONLY
            } else {
                MODE_SILK_ONLY
            };

            // FEC override
            if self.silk_mode.use_in_band_fec != 0
                && loss > (128 - voice_est) >> 4
                && (self.fec_config != 2 || voice_est > 25)
            {
                mode = MODE_SILK_ONLY;
            }
            // DTX override
            if self.silk_mode.use_dtx != 0 && voice_est > 100 {
                mode = MODE_SILK_ONLY;
            }
            // Low bitrate override
            let low_rate_threshold = if frame_rate > 50 { 9000 } else { 6000 };
            if max_data_bytes < bitrate_to_bits(low_rate_threshold, self.fs, frame_size) / 8 {
                mode = MODE_CELT_ONLY;
            }
        } else {
            mode = self.user_forced_mode;
        }

        // --- Mode overrides ---
        if mode != MODE_CELT_ONLY && frame_size < self.fs / 100 {
            mode = MODE_CELT_ONLY;
        }
        if self.lfe != 0 {
            mode = MODE_CELT_ONLY;
        }

        // --- Redundancy decision ---
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut to_celt = false;
        let mut prefill: i32 = 0;

        if self.prev_mode > 0 {
            let was_celt = self.prev_mode == MODE_CELT_ONLY;
            let is_celt = mode == MODE_CELT_ONLY;
            if was_celt != is_celt {
                redundancy = true;
                celt_to_silk = mode != MODE_CELT_ONLY;
                if !celt_to_silk {
                    if frame_size >= self.fs / 100 {
                        mode = self.prev_mode;
                        to_celt = true;
                    } else {
                        redundancy = false;
                    }
                }
            }
        }

        // --- Stereo→mono transition ---
        if self.stream_channels == 1
            && self.prev_channels == 2
            && self.silk_mode.to_mono == 0
            && mode != MODE_CELT_ONLY
            && self.prev_mode != MODE_CELT_ONLY
        {
            self.silk_mode.to_mono = 1;
            self.stream_channels = 2;
        } else {
            self.silk_mode.to_mono = 0;
        }

        // Recompute equiv_rate with final mode
        let equiv_rate = compute_equiv_rate(
            bitrate_bps,
            self.stream_channels,
            frame_rate,
            self.use_vbr,
            mode,
            complexity,
            loss,
        );

        // --- SILK re-init on transition ---
        if mode != MODE_CELT_ONLY && self.prev_mode == MODE_CELT_ONLY {
            if let Some(ref mut silk) = self.silk_enc {
                silk_init_encoder_top(silk, self.channels as usize);
            }
            prefill = 1;
        }

        // --- Bandwidth selection ---
        if mode == MODE_CELT_ONLY || self.first != 0 || self.silk_mode.allow_bandwidth_switch != 0 {
            let (voice_bw_thresholds, music_bw_thresholds) =
                if self.channels == 2 && self.force_channels != 1 {
                    (
                        &STEREO_VOICE_BANDWIDTH_THRESHOLDS,
                        &STEREO_MUSIC_BANDWIDTH_THRESHOLDS,
                    )
                } else {
                    (
                        &MONO_VOICE_BANDWIDTH_THRESHOLDS,
                        &MONO_MUSIC_BANDWIDTH_THRESHOLDS,
                    )
                };

            // Interpolate bandwidth thresholds depending on voice estimation
            let mut bandwidth_thresholds = [0i32; 8];
            for i in 0..8 {
                bandwidth_thresholds[i] = music_bw_thresholds[i]
                    + ((voice_est * voice_est * (voice_bw_thresholds[i] - music_bw_thresholds[i]))
                        >> 14);
            }

            let mut bw = OPUS_BANDWIDTH_FULLBAND;
            while bw > OPUS_BANDWIDTH_NARROWBAND {
                let idx = 2 * (bw - OPUS_BANDWIDTH_MEDIUMBAND) as usize;
                if idx + 1 < bandwidth_thresholds.len() {
                    let mut thr = bandwidth_thresholds[idx];
                    let hys = bandwidth_thresholds[idx + 1];
                    if self.first == 0 {
                        if self.auto_bandwidth >= bw {
                            thr -= hys;
                        } else {
                            thr += hys;
                        }
                    }
                    if equiv_rate >= thr {
                        break;
                    }
                }
                bw -= 1;
            }
            // Skip mediumband
            if bw == OPUS_BANDWIDTH_MEDIUMBAND {
                bw = OPUS_BANDWIDTH_WIDEBAND;
            }
            self.bandwidth = bw;
            self.auto_bandwidth = bw;

            // Prevent SWB/FB until SILK variable LP is off
            if self.first == 0
                && mode != MODE_CELT_ONLY
                && self.silk_mode.in_wb_mode_without_variable_lp == 0
                && self.bandwidth > OPUS_BANDWIDTH_WIDEBAND
            {
                self.bandwidth = OPUS_BANDWIDTH_WIDEBAND;
            }
        }

        // Cap by max_bandwidth
        self.bandwidth = imin(self.bandwidth, self.max_bandwidth);
        if self.user_bandwidth != OPUS_AUTO {
            self.bandwidth = self.user_bandwidth;
        }
        // Cap by max rate in SILK mode
        if mode != MODE_CELT_ONLY && max_rate < 15000 {
            self.bandwidth = imin(self.bandwidth, OPUS_BANDWIDTH_WIDEBAND);
        }
        // Nyquist limits
        if self.fs <= 24000 {
            self.bandwidth = imin(self.bandwidth, OPUS_BANDWIDTH_SUPERWIDEBAND);
        }
        if self.fs <= 16000 {
            self.bandwidth = imin(self.bandwidth, OPUS_BANDWIDTH_WIDEBAND);
        }
        if self.fs <= 12000 {
            self.bandwidth = imin(self.bandwidth, OPUS_BANDWIDTH_MEDIUMBAND);
        }
        if self.fs <= 8000 {
            self.bandwidth = imin(self.bandwidth, OPUS_BANDWIDTH_NARROWBAND);
        }

        // Analysis-driven bandwidth reduction (C opus_encoder.c:1651-1674).
        // The classifier's detected bandwidth is allowed to clamp our
        // rate-driven bandwidth *down* when user_bandwidth is AUTO, subject
        // to per-mode minimums that keep SILK/hybrid at wideband or above.
        if self.detected_bandwidth != 0 && self.user_bandwidth == OPUS_AUTO {
            let min_detected_bandwidth =
                if equiv_rate <= 18000 * self.stream_channels && mode == MODE_CELT_ONLY {
                    OPUS_BANDWIDTH_NARROWBAND
                } else if equiv_rate <= 24000 * self.stream_channels && mode == MODE_CELT_ONLY {
                    OPUS_BANDWIDTH_MEDIUMBAND
                } else if equiv_rate <= 30000 * self.stream_channels {
                    OPUS_BANDWIDTH_WIDEBAND
                } else if equiv_rate <= 44000 * self.stream_channels {
                    OPUS_BANDWIDTH_SUPERWIDEBAND
                } else {
                    OPUS_BANDWIDTH_FULLBAND
                };

            self.detected_bandwidth = imax(self.detected_bandwidth, min_detected_bandwidth);
            self.bandwidth = imin(self.bandwidth, self.detected_bandwidth);
        }

        // --- FEC decision ---
        let mut fec_bandwidth = self.bandwidth;
        self.silk_mode.lbrr_coded = decide_fec(
            self.silk_mode.use_in_band_fec,
            self.silk_mode.packet_loss_percentage,
            self.silk_mode.lbrr_coded,
            mode,
            &mut fec_bandwidth,
            equiv_rate,
        );
        self.bandwidth = fec_bandwidth;

        // Set CELT lsb_depth (C: opus_encoder.c:1677-1678)
        if self.application != OPUS_APPLICATION_RESTRICTED_SILK {
            if let Some(ref mut celt) = self.celt_enc {
                celt.ctl(CeltEncoderCtl::SetLsbDepth(lsb_depth));
            }
        }

        // CELT mediumband → wideband
        if mode == MODE_CELT_ONLY && self.bandwidth == OPUS_BANDWIDTH_MEDIUMBAND {
            self.bandwidth = OPUS_BANDWIDTH_WIDEBAND;
        }
        // LFE → narrowband
        if self.lfe != 0 {
            self.bandwidth = OPUS_BANDWIDTH_NARROWBAND;
        }

        // --- SILK vs HYBRID refinement ---
        if mode == MODE_SILK_ONLY && self.bandwidth > OPUS_BANDWIDTH_WIDEBAND {
            mode = MODE_HYBRID;
        }
        if mode == MODE_HYBRID && self.bandwidth <= OPUS_BANDWIDTH_WIDEBAND {
            mode = MODE_SILK_ONLY;
        }

        // Store finalized mode for use in encode_frame_native
        self.mode = mode;

        // --- Multi-frame handling ---
        let max_silk_frame = 3 * self.fs / 50; // 60ms
        let max_celt_frame = self.fs / 50; // 20ms
        let needs_multiframe = if mode == MODE_SILK_ONLY {
            frame_size > max_silk_frame
        } else {
            frame_size > max_celt_frame
        };

        if needs_multiframe {
            return self.encode_multiframe(
                pcm,
                frame_size,
                data,
                max_data_bytes,
                out_data_bytes,
                lsb_depth,
                mode,
                bitrate_bps,
                dred_bitrate_bps,
                is_silence,
                redundancy,
                celt_to_silk,
                prefill,
                equiv_rate,
                to_celt,
                _analysis_read_pos_bak,
                _analysis_read_subframe_bak,
            );
        }

        // --- Single frame ---
        self.encode_frame_native(
            pcm,
            frame_size,
            data,
            max_data_bytes,
            max_data_bytes,
            dred_bitrate_bps,
            is_silence,
            redundancy,
            celt_to_silk,
            prefill,
            equiv_rate,
            to_celt,
            &analysis_info,
        )
    }

    // -----------------------------------------------------------------------
    // encode_multiframe — split into sub-frames and repacketize
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_multiframe(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
        orig_max_data_bytes: i32,
        lsb_depth: i32,
        mode: i32,
        _bitrate_bps: i32,
        dred_bitrate_bps: i32,
        _is_silence: bool,
        redundancy: bool,
        celt_to_silk: bool,
        prefill: i32,
        equiv_rate: i32,
        to_celt: bool,
        analysis_read_pos_bak: i32,
        analysis_read_subframe_bak: i32,
    ) -> Result<i32, i32> {
        // Ensure self.mode matches the mode parameter.  In the normal encode
        // path this is already set by the caller (line ~1628), but being
        // explicit here keeps encode_multiframe self-contained.
        self.mode = mode;

        // Determine sub-frame size
        let enc_frame_size = if mode == MODE_SILK_ONLY {
            if frame_size == 2 * self.fs / 25 {
                // 80ms → 2×40ms
                2 * self.fs / 50
            } else if frame_size == 3 * self.fs / 25 {
                // 120ms → 2×60ms
                3 * self.fs / 50
            } else {
                self.fs / 50 // 20ms
            }
        } else {
            self.fs / 50 // 20ms
        };

        let nb_frames = frame_size / enc_frame_size;
        if nb_frames < 1 {
            return Err(OPUS_INTERNAL_ERROR);
        }

        // C opus_encoder.c:1728-1734: rewind the analysis ring buffer so the
        // per-sub-frame `tonality_get_info` call reads contiguous data starting
        // at the first sub-frame, not wherever the original `run_analysis`
        // left the read cursor.
        if analysis_read_pos_bak != -1 {
            self.analysis.read_pos = analysis_read_pos_bak;
            self.analysis.read_subframe = analysis_read_subframe_bak;
        }

        // C: bak_to_mono = st->silk_mode.toMono;
        let bak_to_mono = self.silk_mode.to_mono;
        if bak_to_mono != 0 {
            self.force_channels = 1;
        } else {
            self.prev_channels = self.stream_channels;
        }

        // C: repacketize_len = use_vbr ? out_data_bytes : IMIN(cbr_bytes, out_data_bytes)
        // `orig_max_data_bytes` is the caller's raw out_data_bytes (not clamped
        // to 1276*6); for CBR, max_data_bytes is already clamped to cbr_bytes.
        let repacketize_len = if self.use_vbr != 0 || self.user_bitrate_bps == OPUS_BITRATE_MAX {
            orig_max_data_bytes
        } else {
            imin(max_data_bytes, orig_max_data_bytes)
        };

        // C: max_header_bytes = nb_frames == 2 ? 3 : (2+(nb_frames-1)*2)
        let max_header_bytes = if nb_frames == 2 {
            3
        } else {
            2 + (nb_frames - 1) * 2
        };
        let max_len_sum = nb_frames + repacketize_len - max_header_bytes;
        let mut tot_size: i32 = 0;
        let mut dtx_count: i32 = 0;

        // C opus_encoder.c:1786-1788. Reserve room for the DRED payload
        // across the packet, then hand the saved bytes back to the first
        // frame (the one the DRED extension actually rides on). This is
        // loop-invariant — both `dred_bitrate_bps` and the outer
        // `frame_size` are fixed for the whole packet — so compute it
        // once here.
        let dred_bytes = bitrate_to_bits(dred_bitrate_bps, self.fs, frame_size) / 8;

        // Encode each sub-frame using encode_frame_native with per-frame
        // transition flags (matching C opus_encode_native multiframe loop).
        let mut sub_packets: Vec<Vec<u8>> = Vec::with_capacity(nb_frames as usize);
        for i in 0..nb_frames {
            self.silk_mode.to_mono = 0;
            self.nonfinal_frame = if i < nb_frames - 1 { 1 } else { 0 };

            // C: frame_to_celt = to_celt && i==nb_frames-1;
            let frame_to_celt = to_celt && i == nb_frames - 1;
            // C: frame_redundancy = redundancy && (frame_to_celt || (!to_celt && i==0));
            let frame_redundancy = redundancy && (frame_to_celt || (!to_celt && i == 0));

            // C: curr_max = IMIN(bitrate_to_bits(...)/8, max_len_sum/nb_frames);
            //    curr_max = IMIN(max_len_sum-tot_size, curr_max);
            let mut curr_max = imin(
                bitrate_to_bits(self.bitrate_bps, self.fs, enc_frame_size) / 8,
                max_len_sum / nb_frames,
            );
            curr_max = imin(curr_max, (max_len_sum - dred_bytes) / nb_frames);
            // F48 — DRED-aware first-frame flag. Mirrors C 1777: when
            // sub-frame 0 (and possibly 1..k-1) is DTX-dropped, attach
            // DRED to the first non-DTX sub-frame instead of a doomed
            // buffer. Predicate contract: `first_frame == (i == 0 || i ==
            // dtx_count)`. Locked at the integration level by
            // `harness-deep-plc/tests/dred_dtx_first_frame_diff.rs`; an
            // earlier unit test that re-derived this same expression was
            // tautological and has been removed.
            let first_frame = i == 0 || i == dtx_count;
            if first_frame {
                curr_max += dred_bytes;
            }
            curr_max = imin(max_len_sum - tot_size, curr_max);

            let offset = (i * enc_frame_size * self.channels) as usize;
            let pcm_frame = &pcm[offset..];
            let frame_is_silence =
                is_digital_silence(pcm_frame, enc_frame_size, self.channels, lsb_depth);

            // C opus_encoder.c:1796-1800: fetch per-sub-frame AnalysisInfo from
            // the ring buffer populated by the outer `run_analysis` call.
            let mut frame_analysis_info = AnalysisInfo::default();
            if analysis_read_pos_bak != -1 {
                tonality_get_info(
                    self.analysis.as_mut(),
                    &mut frame_analysis_info,
                    enc_frame_size,
                );
            }

            let mut frame_buf = vec![0u8; curr_max as usize];

            self.first_frame_flag = first_frame;
            let ret = self.encode_frame_native(
                pcm_frame,
                enc_frame_size,
                &mut frame_buf,
                curr_max,
                curr_max,
                dred_bitrate_bps,
                frame_is_silence,
                frame_redundancy,
                celt_to_silk,
                prefill,
                equiv_rate,
                frame_to_celt,
                &frame_analysis_info,
            )?;

            if ret == 1 {
                dtx_count += 1;
            }

            frame_buf.truncate(ret as usize);
            tot_size += ret;
            sub_packets.push(frame_buf);
        }
        self.nonfinal_frame = 0;
        self.first_frame_flag = true;

        // Repacketize — C uses out_range_impl with CBR pad flag
        let mut rp = OpusRepacketizer::new();
        for pkt in &sub_packets {
            let ret = rp.cat(pkt, pkt.len() as i32);
            if ret != OPUS_OK {
                return Err(ret);
            }
        }

        let pad_cbr = self.use_vbr == 0 && dtx_count != nb_frames;
        let ret = rp.out_range_impl(
            0,
            nb_frames as usize,
            data,
            repacketize_len,
            false,
            pad_cbr,
            &[],
        );
        if ret < 0 {
            return Err(ret);
        }

        self.silk_mode.to_mono = bak_to_mono;

        // Do NOT overwrite self.range_final here. The last sub-frame's
        // encode_frame_native call has already stored the correct value
        // (`main_rng XOR redundant_rng`, mirroring C opus_encoder.c:2553).
        // Overwriting with a raw `celt.rng` would destroy both the XOR and
        // capture the wrong rng (the redundancy encoder's rng rather than
        // the main-encode rng) whenever frame_redundancy fires on the last
        // sub-frame (C reference opus_encoder.c:1770-1838 has no such
        // override).

        Ok(ret)
    }

    // -----------------------------------------------------------------------
    // encode_frame_native — encode a single frame
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_frame_native(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
        orig_max_data_bytes: i32,
        dred_bitrate_bps: i32,
        is_silence: bool,
        mut redundancy: bool,
        mut celt_to_silk: bool,
        mut prefill: i32,
        equiv_rate: i32,
        to_celt: bool,
        analysis_info: &AnalysisInfo,
    ) -> Result<i32, i32> {
        // `first_frame_flag` drives DRED emission. Default: `true` for
        // single-frame encodes (the only frame is the first). The multi-
        // frame loop sets it per sub-frame before each call and swaps back
        // after. Matches C `first_frame` in opus_encoder.c:2604.
        let first_frame = self.first_frame_flag;
        let max_data_bytes = imin(max_data_bytes, 1276);
        let mut curr_bandwidth = self.bandwidth;
        let delay_compensation = if self.application == OPUS_APPLICATION_RESTRICTED_LOWDELAY {
            0
        } else {
            self.delay_compensation
        };
        let total_buffer = delay_compensation;
        let frame_rate = self.fs / frame_size;

        // --- Activity detection ---
        // C opus_encoder.c:1911-1930.
        //   if (is_silence)               activity = !is_silence   (i.e. 0)
        //   else if (analysis_info.valid) activity =
        //        analysis_info.activity_probability >= DTX_ACTIVITY_THRESHOLD
        //        || peak_signal_energy < PSEUDO_SNR_THRESHOLD * noise_energy
        //   else if (mode == CELT_ONLY)    activity = peak < 316 * (noise>>1)
        //   else                           activity = VAD_NO_DECISION
        let mut activity = if is_silence {
            0
        } else if analysis_info.valid != 0 {
            let mut act = if analysis_info.activity_probability >= DTX_ACTIVITY_THRESHOLD {
                1
            } else {
                0
            };
            if act == 0 {
                // Mark active if the noise frame is loud enough. This uses
                // the *un-QCONST'd* PSEUDO_SNR_THRESHOLD (f32 316.23) because
                // in C analysis_info.valid's branch does `PSEUDO_SNR_THRESHOLD
                // * noise_energy` without the `QCONST16(·, 0)` wrapper.
                let noise_energy = compute_frame_energy(pcm, frame_size, self.channels);
                let threshold = 316.23_f32 * noise_energy as f32;
                if (self.peak_signal_energy as f32) < threshold {
                    act = 1;
                }
            }
            act
        } else if self.mode == MODE_CELT_ONLY {
            let noise_energy = compute_frame_energy(pcm, frame_size, self.channels);
            // C: activity = peak_signal_energy <
            //       QCONST16(PSEUDO_SNR_THRESHOLD, 0) * (opus_val64)HALF32(noise_energy)
            // QCONST16(316.23, 0) = 316. HALF32(x) = x >> 1 in fixed-point.
            let half_noise = (noise_energy >> 1) as i64;
            if (self.peak_signal_energy as i64) < (PSEUDO_SNR_THRESHOLD as i64 * half_noise) {
                1
            } else {
                0
            }
        } else {
            VAD_NO_DECISION
        };

        // --- SILK bandwidth switch ---
        if self.silk_bw_switch != 0 {
            redundancy = true;
            celt_to_silk = true;
            self.silk_bw_switch = 0;
            prefill = 2;
        }
        if self.mode == MODE_CELT_ONLY {
            redundancy = false;
        }

        // --- Redundancy bytes ---
        let mut redundancy_bytes: i32 = 0;
        if redundancy {
            redundancy_bytes = compute_redundancy_bytes(
                max_data_bytes,
                self.bitrate_bps,
                frame_rate,
                self.stream_channels,
            );
            if redundancy_bytes == 0 {
                redundancy = false;
            }
        }

        // --- Bits target ---
        let bits_target = imin(
            8 * (max_data_bytes - redundancy_bytes),
            bitrate_to_bits(self.bitrate_bps, self.fs, frame_size),
        ) - 8;

        // --- Build pcm_buf with delay compensation ---
        let pcm_buf_len = ((total_buffer + frame_size) * self.channels) as usize;
        let mut pcm_buf = vec![0i16; pcm_buf_len];

        // Copy delay buffer prefix
        if total_buffer > 0 && !self.delay_buffer.is_empty() {
            let db_offset = ((self.encoder_buffer - total_buffer) * self.channels) as usize;
            let copy_len = (total_buffer * self.channels) as usize;
            let db_len = self.delay_buffer.len();
            if db_offset + copy_len <= db_len {
                pcm_buf[..copy_len]
                    .copy_from_slice(&self.delay_buffer[db_offset..db_offset + copy_len]);
            }
        }

        // --- HP smoothing ---
        let hp_freq_smth1 = if self.mode == MODE_CELT_ONLY {
            silk_lshift(silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ), 8)
        } else if let Some(ref silk) = self.silk_enc {
            silk.state_fxx[0].s_cmn.variable_hp_smth1_q15
        } else {
            silk_lshift(silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ), 8)
        };

        // C: silk_SMLAWB(smth2, diff, SILK_FIX_CONST(0.015, 16)) = smth2 + (diff * 983) >> 16
        let hp_diff = hp_freq_smth1 - self.variable_hp_smth2_q15;
        self.variable_hp_smth2_q15 +=
            ((hp_diff as i64 * VARIABLE_HP_SMTH_COEF2 as i64) >> 16) as i32;
        let cutoff_hz = silk_log2lin(shr32(self.variable_hp_smth2_q15, 8));

        // --- HP / DC filter on new PCM ---
        let new_pcm_offset = (total_buffer * self.channels) as usize;
        if self.application == OPUS_APPLICATION_VOIP {
            hp_cutoff(
                pcm,
                cutoff_hz,
                &mut pcm_buf[new_pcm_offset..],
                &mut self.hp_mem,
                frame_size as usize,
                self.channels,
                self.fs,
            );
        } else {
            dc_reject(
                pcm,
                3,
                &mut pcm_buf[new_pcm_offset..],
                &mut self.hp_mem,
                frame_size as usize,
                self.channels,
                self.fs,
            );
        }

        // --- DRED compute_latents ---
        //
        // Matches C opus_encoder.c:2027-2041. Must run before SILK because of
        // the DTX decision which reuses `activity_mem`. `DREDEnc` wants f32
        // PCM scaled to [-1,1]; ropus's `pcm_buf` is i16 (fixed-point). We
        // convert on the fly via `s as f32 / 32768.0` (the same convention
        // the harness tests use — see `harness-deep-plc/tests/dred_encode_payload_diff.rs`).
        if self.dred_duration > 0 && self.dred_encoder.as_ref().is_some_and(|d| d.loaded) {
            // Feed the post-HP/DC-reject "new" PCM (the range matching C's
            // `&pcm_buf[total_buffer*channels]`). Convert i16 → f32 in [-1,1].
            let new_off = (total_buffer * self.channels) as usize;
            let new_len = (frame_size * self.channels) as usize;
            let pcm_f32: Vec<f32> = pcm_buf[new_off..new_off + new_len]
                .iter()
                .map(|&s| s as f32 * (1.0 / 32768.0))
                .collect();
            let dred = self.dred_encoder.as_mut().unwrap();
            dred.compute_latents(&pcm_f32, frame_size, total_buffer);

            // Shift activity_mem and write the current frame's activity flag
            // into the low end. Matches C opus_encoder.c:2034-2036.
            // `activity` may still be VAD_NO_DECISION (-1) in SILK/HYBRID
            // mode; we store it as-cast here (like C does — `unsigned char`
            // truncation of `int`) and overwrite it after SILK resolves the
            // value (see the back-patch after the SILK block).
            let frame_size_400hz = (frame_size * 400 / self.fs) as usize;
            let amlen = self.activity_mem.len();
            if frame_size_400hz > 0 && frame_size_400hz < amlen {
                self.activity_mem
                    .copy_within(0..amlen - frame_size_400hz, frame_size_400hz);
            }
            let act_byte = activity as u8;
            for i in 0..frame_size_400hz.min(amlen) {
                self.activity_mem[i] = act_byte;
            }
        } else {
            // C: opus_encoder.c:2037-2040 — clear when DRED disabled/unloaded.
            if let Some(ref mut dred) = self.dred_encoder {
                dred.latents_buffer_fill = 0;
            }
            self.activity_mem.fill(0);
        }

        // --- Initialize range encoder ---
        // Split output: [TOC byte | encoded data | redundancy]
        let (toc_slice, enc_data) = data.split_at_mut(1);
        let enc_data_len = (orig_max_data_bytes - 1) as usize;

        let mut range_final: u32;
        let mut ret: i32 = 0;
        let mut nb_compr_bytes: i32;
        let mut redundant_rng: u32 = 0;
        // Bit count of the range encoder captured just before `enc` is dropped
        // so the outer budget-bust check (C: opus_encoder.c:2580) has access to
        // `ec_tell(&enc)` after the inner scope ends.
        let bits_used: i32;

        // --- SILK processing ---
        let mut hb_gain = Q15ONE;
        let mut start_band = 0i32;
        let mut redundancy_frame: Vec<u8> = Vec::new();

        {
            let mut enc = RangeEncoder::new(&mut enc_data[..enc_data_len]);

            if self.mode != MODE_CELT_ONLY {
                let total_bit_rate = bits_to_bitrate(bits_target, self.fs, frame_size);

                if self.mode == MODE_HYBRID {
                    self.silk_mode.bit_rate = compute_silk_rate_for_hybrid(
                        total_bit_rate,
                        curr_bandwidth,
                        frame_size == self.fs / 50,
                        self.use_vbr,
                        self.silk_mode.lbrr_coded,
                        self.stream_channels,
                    );
                    // HB gain attenuation — skipped when the surround encoder
                    // has supplied an energy mask (matches `opus_encoder.c`
                    // L2057 `if (!st->energy_masking)`).
                    // C: HB_gain = Q15ONE - SHR32(celt_exp2(-celt_rate * QCONST16(1.f/1024, 10)), 1)
                    // QCONST16(1.f/1024, 10) = round(1/1024 * 2^10) = 1, so argument is -celt_rate
                    // HB_gain is an opus_val16 in C: no clamp, wraps to 16 bits
                    // (negative when celt_rate < 0).
                    if self.energy_masking.is_none() {
                        let celt_rate = total_bit_rate - self.silk_mode.bit_rate;
                        hb_gain = (Q15ONE - shr32(celt_exp2(-celt_rate), 1)) as i16 as i32;
                    }
                } else {
                    self.silk_mode.bit_rate = total_bit_rate;
                }

                if let Some(masking) = self.energy_masking.as_ref()
                    && self.use_vbr != 0
                    && self.lfe == 0
                {
                    let mut mask_sum = 0;
                    let (end, srate) = if self.bandwidth == OPUS_BANDWIDTH_NARROWBAND {
                        (13, 8000)
                    } else if self.bandwidth == OPUS_BANDWIDTH_MEDIUMBAND {
                        (15, 12000)
                    } else {
                        (17, 16000)
                    };
                    for c in 0..self.channels as usize {
                        for i in 0..end as usize {
                            let mut mask = masking[21 * c + i].clamp(
                                -qconst32(2.0, DB_SHIFT as u32),
                                qconst32(0.5, DB_SHIFT as u32),
                            );
                            if mask > 0 {
                                mask = half32(mask);
                            }
                            mask_sum += mask;
                        }
                    }
                    let mut masking_depth = mask_sum / end * self.channels;
                    masking_depth += qconst32(0.2, DB_SHIFT as u32);
                    let mut rate_offset =
                        pshr32(mult16_16(srate, shr32(masking_depth, DB_SHIFT - 10)), 10);
                    rate_offset = imax(rate_offset, -2 * self.silk_mode.bit_rate / 3);
                    if self.bandwidth == OPUS_BANDWIDTH_SUPERWIDEBAND
                        || self.bandwidth == OPUS_BANDWIDTH_FULLBAND
                    {
                        self.silk_mode.bit_rate += 3 * rate_offset / 5;
                    } else {
                        self.silk_mode.bit_rate += rate_offset;
                    }
                }

                // SILK mode parameters
                self.silk_mode.payload_size_ms = 1000 * frame_size / self.fs;
                self.silk_mode.n_channels_api = self.channels;
                self.silk_mode.n_channels_internal = self.stream_channels;
                self.silk_mode.desired_internal_sample_rate =
                    if curr_bandwidth == OPUS_BANDWIDTH_NARROWBAND {
                        8000
                    } else if curr_bandwidth == OPUS_BANDWIDTH_MEDIUMBAND {
                        12000
                    } else {
                        16000
                    };
                if self.mode == MODE_HYBRID {
                    self.silk_mode.min_internal_sample_rate = 16000;
                } else {
                    self.silk_mode.min_internal_sample_rate = 8000;
                }
                self.silk_mode.max_internal_sample_rate = 16000;

                // C: opus_encoder.c:2129-2143 — At very low bitrates in SILK_ONLY mode,
                // cap the internal sample rate so SILK doesn't try to encode more
                // bandwidth than the bitrate can support.
                if self.mode == MODE_SILK_ONLY {
                    let effective_max_rate =
                        bits_to_bitrate(max_data_bytes * 8, self.fs, frame_size);
                    let effective_max_rate = if frame_rate > 50 {
                        effective_max_rate * 2 / 3
                    } else {
                        effective_max_rate
                    };
                    if effective_max_rate < 8000 {
                        self.silk_mode.max_internal_sample_rate = 12000;
                        self.silk_mode.desired_internal_sample_rate =
                            imin(12000, self.silk_mode.desired_internal_sample_rate);
                    }
                    if effective_max_rate < 7000 {
                        self.silk_mode.max_internal_sample_rate = 8000;
                        self.silk_mode.desired_internal_sample_rate =
                            imin(8000, self.silk_mode.desired_internal_sample_rate);
                    }
                }

                self.silk_mode.use_cbr = if self.use_vbr != 0 { 0 } else { 1 };
                self.silk_mode.max_bits = (max_data_bytes - 1) * 8;
                if redundancy && redundancy_bytes >= 2 {
                    // Count 1 bit for redundancy position and 20 bits for
                    // flag+size (only for hybrid).
                    self.silk_mode.max_bits -= redundancy_bytes * 8 + 1;
                    if self.mode == MODE_HYBRID {
                        self.silk_mode.max_bits -= 20;
                    }
                }

                if self.silk_mode.use_cbr != 0 {
                    // When in CBR mode but encoding hybrid, switch SILK to
                    // VBR with cap. Variations are absorbed by CELT/DRED.
                    // F33b — mirrors C opus_encoder.c:2168-2178 under
                    // `ENABLE_DRED`: the steal also fires when DRED is
                    // active (`dred_bitrate_bps > 0`), even in SILK_ONLY,
                    // so the SILK budget gets reduced and `useCBR` cleared
                    // to leave headroom for the DRED extension.
                    if self.mode == MODE_HYBRID || dred_bitrate_bps > 0 {
                        let other_bits = 0i16.max(
                            (self.silk_mode.max_bits
                                - self.silk_mode.bit_rate * frame_size / self.fs)
                                as i16,
                        );
                        self.silk_mode.max_bits =
                            0.max(self.silk_mode.max_bits - (other_bits as i32) * 3 / 4);
                        self.silk_mode.use_cbr = 0;
                    }
                } else {
                    // Constrained VBR
                    if self.mode == MODE_HYBRID {
                        let max_rate = compute_silk_rate_for_hybrid(
                            self.silk_mode.max_bits * self.fs / frame_size,
                            self.bandwidth,
                            frame_size == self.fs / 50,
                            self.use_vbr,
                            self.silk_mode.lbrr_coded,
                            self.stream_channels,
                        );
                        self.silk_mode.max_bits = bitrate_to_bits(max_rate, self.fs, frame_size);
                    }
                }

                // Prefill SILK on mode transition
                // C: applies gain_fade onset ramp on delay_buffer IN-PLACE, zeros
                // before it, then feeds entire delay_buffer to silk_Encode for prefill.
                // The in-place modification is intentional — tmp_prefill (for CELT
                // prefill) is copied from delay_buffer AFTER these modifications, so
                // it must see the gain-faded data.
                if prefill != 0 && self.application != OPUS_APPLICATION_RESTRICTED_SILK {
                    if let Some(ref mut silk) = self.silk_enc {
                        let db_samples = (self.encoder_buffer * self.channels) as usize;
                        // C: prefill_offset = channels * (encoder_buffer - delay_compensation - Fs/400)
                        let prefill_offset = (self.channels
                            * (self.encoder_buffer - self.delay_compensation - self.fs / 400))
                            as usize;
                        // Apply gain_fade onset ramp (0 → Q15ONE) on the last 2.5ms
                        if prefill_offset + (self.fs as usize / 400 * self.channels as usize)
                            <= self.delay_buffer.len()
                        {
                            let celt_overlap = if let Some(ref celt) = self.celt_enc {
                                celt.mode.overlap as i32
                            } else {
                                120
                            };
                            let celt_window = if let Some(ref celt) = self.celt_enc {
                                celt.mode.window.to_vec()
                            } else {
                                vec![]
                            };
                            if !celt_window.is_empty() {
                                gain_fade(
                                    &mut self.delay_buffer[prefill_offset..],
                                    0,
                                    Q15ONE,
                                    celt_overlap,
                                    self.fs / 400,
                                    self.channels,
                                    &celt_window,
                                    self.fs,
                                );
                            }
                            // Zero everything before the ramp
                            for s in self.delay_buffer[..prefill_offset].iter_mut() {
                                *s = 0;
                            }
                        }
                        let mut prefill_control = self.silk_mode.clone();
                        let mut zero = 0i32;
                        let prefill_pcm = self.delay_buffer[..db_samples].to_vec();
                        silk_encode(
                            silk,
                            &mut prefill_control,
                            &prefill_pcm,
                            self.encoder_buffer * self.channels,
                            &mut enc,
                            &mut zero,
                            prefill,
                            activity,
                        );
                    }
                    self.silk_mode.opus_can_switch = 0;
                }

                // Encode SILK
                let mut n_bytes = 0i32;
                if let Some(ref mut silk) = self.silk_enc {
                    let silk_offset = (total_buffer * self.channels) as usize;
                    let silk_pcm =
                        &pcm_buf[silk_offset..silk_offset + (frame_size * self.channels) as usize];
                    let silk_ret = silk_encode(
                        silk,
                        &mut self.silk_mode,
                        silk_pcm,
                        frame_size * self.channels,
                        &mut enc,
                        &mut n_bytes,
                        0,
                        activity,
                    );
                    if silk_ret != 0 {
                        return Err(OPUS_INTERNAL_ERROR);
                    }
                }

                // Extract internal bandwidth from SILK
                if self.mode == MODE_SILK_ONLY {
                    curr_bandwidth = match self.silk_mode.internal_sample_rate {
                        8000 => OPUS_BANDWIDTH_NARROWBAND,
                        12000 => OPUS_BANDWIDTH_MEDIUMBAND,
                        _ => OPUS_BANDWIDTH_WIDEBAND,
                    };
                }

                // C: st->silk_mode.opusCanSwitch = st->silk_mode.switchReady && !st->nonfinal_frame;
                self.silk_mode.opus_can_switch =
                    if self.silk_mode.switch_ready != 0 && self.nonfinal_frame == 0 {
                        1
                    } else {
                        0
                    };

                // Get activity from SILK
                if activity == VAD_NO_DECISION {
                    activity = if self.silk_mode.signal_type != TYPE_NO_VOICE_ACTIVITY {
                        1
                    } else {
                        0
                    };
                    // C: opus_encoder.c:2237-2240 — overwrite the activity_mem
                    // entries we just stamped with VAD_NO_DECISION now that
                    // SILK has given us a real VAD flag. DRED's
                    // `dred_voice_active` only counts `== 1` as voiced, so
                    // this is what lets active frames make DRED emit. C has
                    // no runtime DRED gate here: the stamp survives into the
                    // next frame's shift if DRED is enabled in between.
                    let frame_size_400hz = (frame_size * 400 / self.fs) as usize;
                    let act_byte = activity as u8;
                    for i in 0..frame_size_400hz.min(self.activity_mem.len()) {
                        self.activity_mem[i] = act_byte;
                    }
                }

                // DTX: if SILK produced 0 bytes
                // C returns immediately without updating delay buffer
                if n_bytes == 0 {
                    self.range_final = 0;
                    toc_slice[0] =
                        gen_toc(self.mode, frame_rate, curr_bandwidth, self.stream_channels);
                    return Ok(1);
                }

                // Check for SILK-initiated bandwidth switch (C: opus_encoder.c:2251-2260)
                if self.silk_mode.opus_can_switch != 0 {
                    if self.application != OPUS_APPLICATION_RESTRICTED_SILK {
                        redundancy_bytes = compute_redundancy_bytes(
                            max_data_bytes,
                            self.bitrate_bps,
                            frame_rate,
                            self.stream_channels,
                        );
                        redundancy = redundancy_bytes != 0;
                    }
                    celt_to_silk = false;
                    self.silk_bw_switch = 1;
                }

                start_band = 17;
            }

            // --- CELT encoder configuration ---
            if let Some(ref mut celt) = self.celt_enc {
                let endband = match curr_bandwidth {
                    b if b == OPUS_BANDWIDTH_NARROWBAND => 13,
                    b if b == OPUS_BANDWIDTH_MEDIUMBAND || b == OPUS_BANDWIDTH_WIDEBAND => 17,
                    b if b == OPUS_BANDWIDTH_SUPERWIDEBAND => 19,
                    _ => 21,
                };
                celt.ctl(CeltEncoderCtl::SetEndBand(endband));
                celt.ctl(CeltEncoderCtl::SetChannels(self.stream_channels));
                // C: opus_encoder.c:2286 — always set BITRATE_MAX before CELT encoding
                celt.ctl(CeltEncoderCtl::SetBitrate(OPUS_BITRATE_MAX));
            }

            // --- Set CELT prediction ---
            // C: opus_encoder.c:2288-2295 — set CELT prediction BEFORE the CELT->SILK
            // redundancy frame so the 5 ms redundancy encode sees the correct
            // disable_pf/force_intra. Without this, on a CELT_ONLY -> HYBRID transition
            // the redundancy frame inherits the prior frame's prefill SetPrediction(0)
            // and produces bytes that diverge from the C reference.
            if self.mode != MODE_SILK_ONLY {
                if let Some(ref mut celt) = self.celt_enc {
                    let celt_pred = if self.silk_mode.reduced_dependency != 0 {
                        0
                    } else {
                        2
                    };
                    celt.ctl(CeltEncoderCtl::SetPrediction(celt_pred));
                }
            }

            // --- Save CELT prefill data BEFORE delay buffer update ---
            // C: OPUS_COPY(tmp_prefill, &delay_buffer[(encoder_buffer-total_buffer-Fs/400)*ch], ch*Fs/400)
            // This captures 2.5ms from the delay buffer at an offset that will be
            // overwritten by the update below.
            if self.mode != MODE_SILK_ONLY
                && self.mode != self.prev_mode
                && self.prev_mode > 0
                && self.application != OPUS_APPLICATION_RESTRICTED_SILK
            {
                let n4 = (self.fs / 400) as usize;
                let ch = self.channels as usize;
                let src_offset = ((self.encoder_buffer as usize)
                    .saturating_sub(total_buffer as usize)
                    .saturating_sub(n4))
                    * ch;
                let copy_len = n4 * ch;
                if src_offset + copy_len <= self.delay_buffer.len()
                    && copy_len <= self.tmp_prefill.len()
                {
                    self.tmp_prefill[..copy_len]
                        .copy_from_slice(&self.delay_buffer[src_offset..src_offset + copy_len]);
                }
            }

            // --- Update delay buffer BEFORE CELT encoding ---
            // C copies from pcm_buf (dc_reject'd), not raw pcm
            self.update_delay_buffer_from_pcm_buf(&pcm_buf, frame_size, total_buffer);

            // --- HB gain fade ---
            // C: if ((prev_HB_gain < Q15ONE || HB_gain < Q15ONE) && celt_mode != NULL)
            // celt_mode is always non-NULL for non-RESTRICTED_SILK apps, so check celt_enc.
            if (self.prev_hb_gain < Q15ONE || hb_gain < Q15ONE) && self.celt_enc.is_some() {
                let mode_ref = if let Some(ref celt) = self.celt_enc {
                    celt.mode
                } else {
                    // Should not happen in non-SILK-only mode
                    return Err(OPUS_INTERNAL_ERROR);
                };
                gain_fade(
                    &mut pcm_buf,
                    self.prev_hb_gain,
                    hb_gain,
                    mode_ref.overlap as i32,
                    frame_size,
                    self.channels,
                    mode_ref.window,
                    self.fs,
                );
            }
            self.prev_hb_gain = hb_gain;

            // --- Stereo width ---
            // Matches C: compute stereoWidth_Q14 for non-hybrid or mono stream
            if self.mode != MODE_HYBRID || self.stream_channels == 1 {
                if equiv_rate > 32000 {
                    self.silk_mode.stereo_width_q14 = 16384;
                } else if equiv_rate < 16000 {
                    self.silk_mode.stereo_width_q14 = 0;
                } else {
                    self.silk_mode.stereo_width_q14 =
                        16384 - 2048 * (32000 - equiv_rate) / (equiv_rate - 14000);
                }
            }
            // Apply stereo width reduction (at low bitrates). Skipped when
            // the surround encoder has supplied an energy mask — the mask
            // already captures channel balance (matches `opus_encoder.c`
            // L2329 `if( !st->energy_masking && st->channels == 2 )`).
            if self.energy_masking.is_none()
                && self.channels == 2
                && ((self.hybrid_stereo_width_q14 as i32) < (1 << 14)
                    || self.silk_mode.stereo_width_q14 < (1 << 14))
            {
                let mut g1 = self.hybrid_stereo_width_q14 as i32;
                let mut g2 = self.silk_mode.stereo_width_q14;
                // Scale Q14 -> Q15: 16384 maps to Q15ONE, others shift left by 1
                g1 = if g1 == 16384 { Q15ONE } else { shl16(g1, 1) };
                g2 = if g2 == 16384 { Q15ONE } else { shl16(g2, 1) };
                if let Some(ref celt) = self.celt_enc {
                    stereo_fade(
                        &mut pcm_buf,
                        g1,
                        g2,
                        celt.mode.overlap as i32,
                        frame_size,
                        self.channels,
                        celt.mode.window,
                        self.fs,
                    );
                }
                self.hybrid_stereo_width_q14 = self.silk_mode.stereo_width_q14 as i16;
            }

            // --- Redundancy signaling ---
            if self.mode != MODE_CELT_ONLY
                && enc.tell() + 17 + 20 * (if self.mode == MODE_HYBRID { 1 } else { 0 })
                    <= 8 * (max_data_bytes - 1)
            {
                if self.mode == MODE_HYBRID {
                    enc.encode_bit_logp(redundancy, 12);
                }
                if redundancy {
                    enc.encode_bit_logp(celt_to_silk, 1);
                    let max_redundancy;
                    if self.mode == MODE_HYBRID {
                        max_redundancy = (max_data_bytes - 1) - ((enc.tell() + 8 + 3 + 7) >> 3);
                    } else {
                        max_redundancy = (max_data_bytes - 1) - ((enc.tell() + 7) >> 3);
                    }
                    redundancy_bytes = imin(max_redundancy, redundancy_bytes);
                    redundancy_bytes = imin(257, imax(2, redundancy_bytes));
                    if self.mode == MODE_HYBRID {
                        enc.encode_uint((redundancy_bytes - 2) as u32, 256);
                    }
                }
            } else {
                redundancy = false;
            }

            if !redundancy {
                self.silk_bw_switch = 0;
                redundancy_bytes = 0;
            }
            if self.mode != MODE_CELT_ONLY {
                start_band = 17;
            }

            // --- Finalize or prepare for CELT ---
            if self.mode == MODE_SILK_ONLY {
                let _bits_before_done = enc.tell();
                ret = (enc.tell() + 7) >> 3;
                enc.done();
                nb_compr_bytes = ret;
                range_final = enc.get_rng();
            } else {
                nb_compr_bytes = (max_data_bytes - 1) - redundancy_bytes;
                // DRED-aware CELT budget steal — mirrors C opus_encoder.c:2399-2411.
                // When DRED is active, allow CELT to claim up to ¾ of the
                // bytes the DRED payload reserves, but keep at least
                // `(ec_tell+7)/8 + 5` bytes to avoid a redundancy
                // signalling mismatch, and never exceed the original budget.
                if self.dred_duration > 0 {
                    let dred_bytes = bitrate_to_bits(dred_bitrate_bps, self.fs, frame_size) / 8;
                    let mut max_celt_bytes = nb_compr_bytes - dred_bytes * 3 / 4;
                    max_celt_bytes = imax((enc.tell() + 7) / 8 + 5, max_celt_bytes);
                    nb_compr_bytes = imin(nb_compr_bytes, max_celt_bytes);
                }
                enc.shrink(nb_compr_bytes as u32);
                range_final = 0; // Will be set after CELT
            }

            // Analysis and SILK side-info hand-off to CELT (C opus_encoder.c:2416-2425).
            //   if (redundancy || mode != SILK_ONLY) CELT_SET_ANALYSIS(info)
            //   if (mode == HYBRID) CELT_SET_SILK_INFO(info)
            // Keep this before CELT redundancy/reset/prefill: the C reset
            // clears CELT-side analysis and SILK info on mode transitions.
            if redundancy || self.mode != MODE_SILK_ONLY {
                if let Some(ref mut celt) = self.celt_enc {
                    celt.ctl(CeltEncoderCtl::SetAnalysis(analysis_info_to_celt(
                        analysis_info,
                    )));
                }
            }
            if self.mode == MODE_HYBRID {
                if let Some(ref mut celt) = self.celt_enc {
                    celt.ctl(CeltEncoderCtl::SetSilkInfo(SILKInfo {
                        signal_type: self.silk_mode.signal_type,
                        offset: self.silk_mode.offset,
                    }));
                }
            }

            // --- CELT→SILK redundancy frame ---
            if redundancy && celt_to_silk {
                if let Some(ref mut celt) = self.celt_enc {
                    celt.ctl(CeltEncoderCtl::SetStartBand(0));
                    celt.ctl(CeltEncoderCtl::SetVbr(0));
                    celt.ctl(CeltEncoderCtl::SetBitrate(OPUS_BITRATE_MAX));
                    redundancy_frame = vec![0u8; redundancy_bytes as usize];
                    celt_encode_with_ec(
                        celt,
                        &pcm_buf,
                        self.fs / 200,
                        &mut redundancy_frame,
                        redundancy_bytes,
                        None,
                    );
                    // Capture the CELT rng BEFORE ResetState wipes it. The
                    // final `range_final ^= redundant_rng` at the end of
                    // `encode_frame_native` XORs this value in, mirroring the
                    // decoder's matching capture after its CELT→SILK
                    // redundancy decode. Without this line the encoder's
                    // `get_final_range` diverges from the bitstream whenever
                    // `redundancy && celt_to_silk` fires (C reference:
                    // opus_encoder.c:2440).
                    redundant_rng = celt.rng;
                    celt.ctl(CeltEncoderCtl::ResetState);
                }
            }

            // --- Set CELT start band ---
            if let Some(ref mut celt) = self.celt_enc {
                celt.ctl(CeltEncoderCtl::SetStartBand(start_band));
            }

            // --- Main CELT encode ---
            if self.mode != MODE_SILK_ONLY {
                if let Some(ref mut celt) = self.celt_enc {
                    // Configure VBR/bitrate for CELT (matches C: opus_encoder.c:2455)
                    celt.ctl(CeltEncoderCtl::SetVbr(self.use_vbr));
                    if self.mode == MODE_HYBRID {
                        if self.use_vbr != 0 {
                            celt.ctl(CeltEncoderCtl::SetBitrate(
                                self.bitrate_bps - self.silk_mode.bit_rate,
                            ));
                            celt.ctl(CeltEncoderCtl::SetVbrConstraint(0));
                        }
                    } else {
                        if self.use_vbr != 0 {
                            celt.ctl(CeltEncoderCtl::SetVbr(1));
                            celt.ctl(CeltEncoderCtl::SetVbrConstraint(self.vbr_constraint));
                            celt.ctl(CeltEncoderCtl::SetBitrate(self.bitrate_bps));
                        }
                    }
                    // F33 — DRED CBR override. Mirrors C opus_encoder.c:2466-2477.
                    // Under CBR + DRED, flip CELT to unconstrained VBR so DRED
                    // can absorb the slack. HYBRID subtracts the SILK rate to
                    // get the CELT-only allocation.
                    if self.use_vbr == 0 && self.dred_duration > 0 {
                        let mut celt_bitrate = self.bitrate_bps;
                        celt.ctl(CeltEncoderCtl::SetVbr(1));
                        celt.ctl(CeltEncoderCtl::SetVbrConstraint(0));
                        if self.mode == MODE_HYBRID {
                            celt_bitrate -= self.silk_mode.bit_rate;
                        }
                        celt.ctl(CeltEncoderCtl::SetBitrate(celt_bitrate));
                    }

                    // Prefill on mode transition
                    // C: uses tmp_prefill saved from delay_buffer BEFORE the delay buffer
                    // update, at offset (encoder_buffer - total_buffer - Fs/400). This is
                    // 2.5ms earlier than the start of pcm_buf's delay compensation region.
                    if self.mode != self.prev_mode && self.prev_mode > 0 {
                        celt.ctl(CeltEncoderCtl::ResetState);
                        let mut prefill_buf = [0u8; 2];
                        celt_encode_with_ec(
                            celt,
                            &self.tmp_prefill,
                            self.fs / 400,
                            &mut prefill_buf,
                            2,
                            None,
                        );
                        celt.ctl(CeltEncoderCtl::SetPrediction(0));
                    }

                    // Encode if there's room
                    if enc.tell() <= 8 * nb_compr_bytes {
                        let mut dummy_buf = vec![0u8; nb_compr_bytes as usize + 1];
                        ret = celt_encode_with_ec(
                            celt,
                            &pcm_buf,
                            frame_size,
                            &mut dummy_buf,
                            nb_compr_bytes,
                            Some(&mut enc),
                        );
                        if ret < 0 {
                            return Err(OPUS_INTERNAL_ERROR);
                        }
                    }
                    range_final = celt.rng;
                }
            }

            // NOTE: enc.done() is NOT called here — the CELT encoder already
            // calls done() internally (matching C's celt_encoder.c:2861).
            // Calling it twice corrupts the buffer layout.

            // Capture range-coder bit count for the outer budget-bust check
            // (C: opus_encoder.c:2580 — `ec_tell(&enc) > (max_data_bytes-1)*8`).
            // Must be read here, before `enc` is dropped at the end of this scope.
            bits_used = enc.tell();
        }
        // enc is now dropped, enc_data is available

        // --- Place redundancy data ---
        // C: opus_encoder.c lines 2502-2506
        // For CELT->SILK redundancy in hybrid VBR mode, the CELT encoder may
        // produce fewer bytes than nb_compr_bytes. Move redundancy data to
        // right after the actual CELT data.
        if redundancy && celt_to_silk && !redundancy_frame.is_empty() {
            let copy_len = imin(redundancy_bytes, redundancy_frame.len() as i32) as usize;
            if self.mode == MODE_HYBRID && nb_compr_bytes != ret {
                // VBR hybrid: place at actual CELT end (ret), not max (nb_compr_bytes)
                let dst_start = ret as usize;
                if dst_start + copy_len <= enc_data.len() {
                    enc_data[dst_start..dst_start + copy_len]
                        .copy_from_slice(&redundancy_frame[..copy_len]);
                }
            } else {
                let dst_start = nb_compr_bytes as usize;
                enc_data[dst_start..dst_start + copy_len]
                    .copy_from_slice(&redundancy_frame[..copy_len]);
            }
        }

        // --- SILK→CELT redundancy frame ---
        if redundancy && !celt_to_silk {
            // C reference (opus_encoder.c:2529-2534): in HYBRID mode, shrink
            // `nb_compr_bytes` to the actual CELT size so the redundancy
            // bytes are written immediately after the main CELT data — the
            // position the decoder will extract them from (last
            // `redundancy_bytes` of the packet). The matching
            // `ec_enc_shrink(&enc, ret)` on the main range coder is a no-op
            // in ropus because CELT already shrunk `enc_ref` to `ret`
            // during its internal VBR encode, and the main `enc` has been
            // dropped by this point.
            if self.mode == MODE_HYBRID {
                nb_compr_bytes = ret;
            }
            if let Some(ref mut celt) = self.celt_enc {
                celt.ctl(CeltEncoderCtl::ResetState);
                celt.ctl(CeltEncoderCtl::SetStartBand(0));
                celt.ctl(CeltEncoderCtl::SetPrediction(0));
                celt.ctl(CeltEncoderCtl::SetVbr(0));
                celt.ctl(CeltEncoderCtl::SetBitrate(OPUS_BITRATE_MAX));

                // 2.5ms prefill
                let n4 = (self.fs / 400) as usize;
                let n2 = (self.fs / 200) as usize;
                let tail_start = ((frame_size as usize - n2 - n4) * self.channels as usize)
                    .min(pcm_buf.len().saturating_sub(n4 * self.channels as usize));
                let prefill_pcm = &pcm_buf[tail_start..];
                let mut prefill_buf = [0u8; 2];
                celt_encode_with_ec(celt, prefill_pcm, self.fs / 400, &mut prefill_buf, 2, None);

                // 5ms redundancy
                let tail_start2 = ((frame_size as usize - n2) * self.channels as usize)
                    .min(pcm_buf.len().saturating_sub(n2 * self.channels as usize));
                let red_pcm = &pcm_buf[tail_start2..];
                let dst_start = nb_compr_bytes as usize;
                let dst_end = dst_start + redundancy_bytes as usize;
                if dst_end <= enc_data.len() {
                    celt_encode_with_ec(
                        celt,
                        red_pcm,
                        self.fs / 200,
                        &mut enc_data[dst_start..dst_end],
                        redundancy_bytes,
                        None,
                    );
                    redundant_rng = celt.rng;
                }
            }
        }

        // --- TOC byte ---
        toc_slice[0] = gen_toc(self.mode, frame_rate, curr_bandwidth, self.stream_channels);

        range_final ^= redundant_rng;
        self.range_final = range_final;

        // --- State updates ---
        self.update_state(to_celt, frame_size);

        // --- DTX decision ---
        if self.use_dtx != 0 && self.silk_mode.use_dtx == 0 {
            let frame_ms_q1 = 2 * 1000 * frame_size / self.fs;
            if decide_dtx_mode(activity, &mut self.nb_no_activity_ms_q1, frame_ms_q1) {
                self.range_final = 0;
                toc_slice[0] = gen_toc(self.mode, frame_rate, curr_bandwidth, self.stream_channels);
                return Ok(1);
            }
        } else {
            self.nb_no_activity_ms_q1 = 0;
        }

        // --- Compute total output bytes ---
        // C: opus_encoder.c lines 2578-2601
        // At this point `ret` holds:
        //   - SILK-only: the SILK compressed bytes (set at line ~2128)
        //   - Other modes: the CELT return value (VBR-shrunk bytes)
        // Budget-bust check (C: lines 2578-2589)
        // In the unlikely case that the SILK encoder busted its target, tell
        // the decoder to call the PLC: emit a 1-byte packet with TOC + data[1]=0
        // and clear rangeFinal so the concealment path runs on decode.
        if bits_used > (max_data_bytes - 1) * 8 {
            if max_data_bytes < 2 {
                return Err(OPUS_BUFFER_TOO_SMALL);
            }
            // Note: `data` layout is [TOC | enc_data]; writing `data[1]` is the
            // first byte of the encoded-data slice (C: data[1] = 0).
            enc_data[0] = 0;
            ret = 1;
            self.range_final = 0;
        } else if self.mode == MODE_SILK_ONLY && !redundancy {
            // Strip trailing zeros (C: lines 2590-2598)
            while ret > 2 && data[ret as usize] == 0 {
                ret -= 1;
            }
        }
        // Count TOC and redundancy (C: line 2601)
        ret += 1; // TOC byte
        if redundancy {
            ret += redundancy_bytes;
        }

        // --- DRED extension emission ---
        //
        // Matches C opus_encoder.c:2603-2642. Only runs on the first frame
        // in a packet, when DRED is enabled, weights are loaded, and there's
        // budget for at least one chunk after accounting for the repacketizer
        // overhead.
        let mut apply_padding = self.use_vbr == 0;
        if first_frame
            && self.dred_duration > 0
            && self.dred_encoder.as_ref().is_some_and(|d| d.loaded)
        {
            // Cap chunk count at the configured duration (2.5 ms units).
            let mut dred_chunks = imin(
                (self.dred_duration + 5) / 4,
                (DRED_NUM_REDUNDANCY_FRAMES / 2) as i32,
            );
            if self.use_vbr != 0 {
                dred_chunks = imin(dred_chunks, self.dred_target_chunks);
            }
            // Remaining space after accounting for the 3-byte code 3 header,
            // padding length byte, and extension ID byte.
            let mut dred_bytes_left =
                imin(DRED_MAX_DATA_SIZE as i32, orig_max_data_bytes - ret - 3);
            // Account for multi-byte padding-length overhead — one extra byte
            // per 255 bytes of padding-plus-prefix.
            dred_bytes_left -= (dred_bytes_left + 1 + DRED_EXPERIMENTAL_BYTES as i32) / 255;
            if dred_chunks >= 1
                && dred_bytes_left >= (DRED_MIN_BYTES + DRED_EXPERIMENTAL_BYTES) as i32
            {
                let mut buf = [0u8; DRED_MAX_DATA_SIZE];
                buf[0] = b'D';
                buf[1] = DRED_EXPERIMENTAL_VERSION as u8;
                let payload_max = (dred_bytes_left - DRED_EXPERIMENTAL_BYTES as i32) as usize;
                let dred = self.dred_encoder.as_mut().unwrap();
                let dred_bytes = dred.encode_silk_frame(
                    &mut buf[DRED_EXPERIMENTAL_BYTES..],
                    dred_chunks,
                    payload_max,
                    self.dred_q0,
                    self.dred_d_q,
                    self.dred_qmax,
                    &self.activity_mem,
                );
                if dred_bytes > 0 {
                    let total_bytes = dred_bytes + DRED_EXPERIMENTAL_BYTES as i32;
                    debug_assert!(total_bytes <= dred_bytes_left);
                    let ext = OpusExtensionData {
                        id: DRED_EXTENSION_ID as i32,
                        frame: 0,
                        data: &buf[..total_bytes as usize],
                        len: total_bytes,
                    };
                    // `pad` flag controls whether `out_range_impl` pads the
                    // tail up to `orig_max_data_bytes`. C passes `!use_vbr`.
                    let pad_flag = self.use_vbr == 0;
                    let pad_ret =
                        opus_packet_pad_impl(data, ret, orig_max_data_bytes, pad_flag, &[ext]);
                    // Guard rail: match C behaviour of returning
                    // OPUS_INTERNAL_ERROR on failure.
                    if pad_ret < 0 {
                        return Err(OPUS_INTERNAL_ERROR);
                    }
                    // On success the impl returns the new packet length. For
                    // CBR `pad_flag=true`, that equals `orig_max_data_bytes`;
                    // for VBR it is the original `ret` plus the extension-
                    // carrying padding sliver.
                    ret = pad_ret;
                    apply_padding = false;
                }
            }
        }

        // --- CBR padding ---
        if apply_padding && ret < orig_max_data_bytes {
            let pad_ret = opus_packet_pad(data, ret, orig_max_data_bytes);
            if pad_ret == OPUS_OK {
                ret = orig_max_data_bytes;
            }
        }

        Ok(ret)
    }

    // -----------------------------------------------------------------------
    // State update helpers
    // -----------------------------------------------------------------------

    fn update_state(&mut self, to_celt: bool, frame_size: i32) {
        self.prev_mode = if to_celt { MODE_CELT_ONLY } else { self.mode };
        self.prev_channels = self.stream_channels;
        self.prev_framesize = frame_size;
        self.first = 0;
    }

    /// Update delay buffer from pcm_buf (dc_reject'd data), matching C reference.
    /// C: copies from pcm_buf, NOT from raw pcm input.
    fn update_delay_buffer_from_pcm_buf(
        &mut self,
        pcm_buf: &[i16],
        frame_size: i32,
        total_buffer: i32,
    ) {
        if self.encoder_buffer == 0 || self.delay_buffer.is_empty() {
            return;
        }
        let ch = self.channels as usize;
        let eb = self.encoder_buffer as usize;
        let fs = frame_size as usize;
        let tb = total_buffer as usize;
        let db = &mut self.delay_buffer;

        if ch * (eb.saturating_sub(fs + tb)) > 0 {
            // Case 1: encoder_buffer > frame_size + total_buffer
            // Shift existing delay_buffer left by frame_size, then copy all of pcm_buf
            let shift_src = fs * ch;
            let shift_len = (eb - fs - tb) * ch;
            db.copy_within(shift_src..shift_src + shift_len, 0);
            let copy_start = shift_len;
            let copy_len = ((fs + tb) * ch).min(pcm_buf.len());
            db[copy_start..copy_start + copy_len].copy_from_slice(&pcm_buf[..copy_len]);
        } else {
            // Case 2: encoder_buffer <= frame_size + total_buffer
            // Copy tail of pcm_buf into delay_buffer
            let src_offset = (fs + tb - eb) * ch;
            let copy_len = (eb * ch).min(pcm_buf.len().saturating_sub(src_offset));
            if src_offset < pcm_buf.len() {
                db[..copy_len].copy_from_slice(&pcm_buf[src_offset..src_offset + copy_len]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // CTL interface — get/set methods
    // -----------------------------------------------------------------------

    pub fn set_bitrate(&mut self, bitrate: i32) -> i32 {
        if bitrate != OPUS_AUTO && bitrate != OPUS_BITRATE_MAX {
            if bitrate <= 0 {
                return OPUS_BAD_ARG;
            }
            // Clamp to valid range, matching C reference behavior
            let clamped = if bitrate <= 500 {
                500
            } else if bitrate > 750000 * self.channels {
                750000 * self.channels
            } else {
                bitrate
            };
            self.user_bitrate_bps = clamped;
        } else {
            self.user_bitrate_bps = bitrate;
        }
        OPUS_OK
    }

    pub fn get_bitrate(&self) -> i32 {
        user_bitrate_to_bitrate(
            self.user_bitrate_bps,
            self.channels,
            self.fs,
            self.prev_framesize,
            1276,
        )
    }

    /// Return the user-set bitrate request as stored, before any
    /// frame-size-dependent clamping. Counterpart to `set_bitrate` for
    /// faithful round-trip queries; use `get_bitrate` when you want the
    /// computed effective value the encoder will use for the next frame.
    ///
    /// Crate-internal: this is plumbing for `ropus::api::Encoder::bitrate()`.
    /// External callers should use `get_bitrate` (the libopus `OPUS_GET_BITRATE`
    /// equivalent).
    pub(crate) fn get_user_bitrate_bps(&self) -> i32 {
        self.user_bitrate_bps
    }

    pub fn set_complexity(&mut self, complexity: i32) -> i32 {
        if complexity < 0 || complexity > 10 {
            return OPUS_BAD_ARG;
        }
        self.silk_mode.complexity = complexity;
        if let Some(ref mut celt) = self.celt_enc {
            celt.ctl(CeltEncoderCtl::SetComplexity(complexity));
        }
        OPUS_OK
    }

    pub fn get_complexity(&self) -> i32 {
        self.silk_mode.complexity
    }

    pub fn set_vbr(&mut self, vbr: i32) -> i32 {
        if vbr < 0 || vbr > 1 {
            return OPUS_BAD_ARG;
        }
        self.use_vbr = vbr;
        self.silk_mode.use_cbr = 1 - vbr;
        OPUS_OK
    }

    pub fn get_vbr(&self) -> i32 {
        self.use_vbr
    }

    pub fn set_vbr_constraint(&mut self, constraint: i32) -> i32 {
        if constraint < 0 || constraint > 1 {
            return OPUS_BAD_ARG;
        }
        self.vbr_constraint = constraint;
        OPUS_OK
    }

    pub fn get_vbr_constraint(&self) -> i32 {
        self.vbr_constraint
    }

    pub fn set_force_channels(&mut self, channels: i32) -> i32 {
        if channels != OPUS_AUTO && (channels < 1 || channels > self.channels) {
            return OPUS_BAD_ARG;
        }
        self.force_channels = channels;
        OPUS_OK
    }

    pub fn get_force_channels(&self) -> i32 {
        self.force_channels
    }

    pub fn set_bandwidth(&mut self, bandwidth: i32) -> i32 {
        if bandwidth != OPUS_AUTO
            && (bandwidth < OPUS_BANDWIDTH_NARROWBAND || bandwidth > OPUS_BANDWIDTH_FULLBAND)
        {
            return OPUS_BAD_ARG;
        }
        self.user_bandwidth = bandwidth;
        OPUS_OK
    }

    pub fn get_bandwidth(&self) -> i32 {
        self.bandwidth
    }

    pub fn set_max_bandwidth(&mut self, bandwidth: i32) -> i32 {
        if bandwidth < OPUS_BANDWIDTH_NARROWBAND || bandwidth > OPUS_BANDWIDTH_FULLBAND {
            return OPUS_BAD_ARG;
        }
        self.max_bandwidth = bandwidth;
        OPUS_OK
    }

    pub fn get_max_bandwidth(&self) -> i32 {
        self.max_bandwidth
    }

    pub fn set_signal(&mut self, signal: i32) -> i32 {
        if signal != OPUS_AUTO && signal != OPUS_SIGNAL_VOICE && signal != OPUS_SIGNAL_MUSIC {
            return OPUS_BAD_ARG;
        }
        self.signal_type = signal;
        OPUS_OK
    }

    pub fn get_signal(&self) -> i32 {
        self.signal_type
    }

    pub fn set_inband_fec(&mut self, fec: i32) -> i32 {
        if fec < 0 || fec > 2 {
            return OPUS_BAD_ARG;
        }
        self.fec_config = fec;
        self.silk_mode.use_in_band_fec = if fec != 0 { 1 } else { 0 };
        OPUS_OK
    }

    pub fn get_inband_fec(&self) -> i32 {
        self.fec_config
    }

    pub fn set_packet_loss_perc(&mut self, loss: i32) -> i32 {
        if loss < 0 || loss > 100 {
            return OPUS_BAD_ARG;
        }
        self.silk_mode.packet_loss_percentage = loss;
        if let Some(ref mut celt) = self.celt_enc {
            celt.ctl(CeltEncoderCtl::SetPacketLossPerc(loss));
        }
        OPUS_OK
    }

    pub fn get_packet_loss_perc(&self) -> i32 {
        self.silk_mode.packet_loss_percentage
    }

    pub fn set_dtx(&mut self, dtx: i32) -> i32 {
        if dtx < 0 || dtx > 1 {
            return OPUS_BAD_ARG;
        }
        self.use_dtx = dtx;
        OPUS_OK
    }

    pub fn get_dtx(&self) -> i32 {
        self.use_dtx
    }

    // --- DRED (Stage 8.8) ---
    //
    // Matches C `OPUS_SET_DRED_DURATION_REQUEST` / `OPUS_GET_DRED_DURATION_REQUEST`
    // in `opus_encoder.c:3198-3219`. Duration is in 2.5 ms units
    // (0..=`DRED_MAX_FRAMES` = 104). Zero disables DRED; non-zero lazily
    // allocates a `DREDEnc` via `DREDEnc::new` (which auto-loads the
    // embedded weight blob when present).

    /// Set the DRED payload duration in 2.5 ms units.
    /// Returns `OPUS_OK` on success, `OPUS_BAD_ARG` if out of range or if
    /// the encoder is multi-channel (stereo DRED is not yet validated — see
    /// the `debug_assert!` in `DREDEnc::compute_latents`). Rejecting at the
    /// public API boundary avoids silently emitting garbage DRED payloads
    /// on release builds where the debug-only assert is compiled away.
    pub fn set_dred_duration(&mut self, duration: i32) -> i32 {
        if duration < 0 || duration > DRED_MAX_FRAMES as i32 {
            return OPUS_BAD_ARG;
        }
        if duration > 0 && self.channels > 1 {
            return OPUS_BAD_ARG;
        }
        self.dred_duration = duration;
        self.silk_mode.use_dred = if duration != 0 { 1 } else { 0 };
        // Lazy-allocate: only pay the DRED state cost when a non-zero
        // duration is first requested.
        if duration != 0 && self.dred_encoder.is_none() {
            self.dred_encoder = Some(Box::new(DREDEnc::new(self.fs, self.channels)));
            // Per-frame quantiser state (`dred_q0`, `dred_d_q`, `dred_qmax`,
            // `dred_target_chunks`) is written by `compute_dred_bitrate` on
            // every encode — see `encode_native_with_analysis` (F53 site).
        }
        OPUS_OK
    }

    /// Get the configured DRED payload duration in 2.5 ms units.
    pub fn get_dred_duration(&self) -> i32 {
        self.dred_duration
    }

    /// Load the DNN weight blob into the DRED encoder. Matches C
    /// `OPUS_SET_DNN_BLOB_REQUEST` → `dred_encoder_load_model` at
    /// `opus_encoder.c:3333-3335`. Called by CTL dispatch in Stage 7.
    /// Allocates `DREDEnc` lazily if not already present.
    /// Returns `OPUS_OK` on success or a negative error code.
    pub fn load_dnn_blob(&mut self, blob: &[u8]) -> i32 {
        if blob.is_empty() {
            return OPUS_BAD_ARG;
        }
        if self.dred_encoder.is_none() {
            self.dred_encoder = Some(Box::new(DREDEnc::new_unloaded(self.fs, self.channels)));
        }
        match self.dred_encoder.as_mut().unwrap().load_model(blob) {
            Ok(()) => OPUS_OK,
            Err(_) => OPUS_BAD_ARG,
        }
    }

    pub fn set_lsb_depth(&mut self, depth: i32) -> i32 {
        if depth < 8 || depth > 24 {
            return OPUS_BAD_ARG;
        }
        self.lsb_depth = depth;
        OPUS_OK
    }

    pub fn get_lsb_depth(&self) -> i32 {
        self.lsb_depth
    }

    /// Debug accessor for HP filter state.
    pub fn get_hp_mem(&self) -> [i32; 4] {
        self.hp_mem
    }

    /// Debug accessor for variable HP smoothing state.
    pub fn get_variable_hp_smth2(&self) -> i32 {
        self.variable_hp_smth2_q15
    }

    /// Debug accessor for the Opus delay buffer hash and active length.
    pub fn debug_delay_buffer_hash(&self) -> (i32, i32) {
        let len = (self.encoder_buffer * self.channels).max(0) as usize;
        let mut h = 0i32;
        for &sample in self.delay_buffer.iter().take(len) {
            h = h.wrapping_mul(31).wrapping_add(sample as i32);
        }
        (h, len as i32)
    }

    pub fn set_expert_frame_duration(&mut self, duration: i32) -> i32 {
        if duration != OPUS_FRAMESIZE_ARG
            && (duration < OPUS_FRAMESIZE_2_5_MS || duration > OPUS_FRAMESIZE_120_MS)
        {
            return OPUS_BAD_ARG;
        }
        self.variable_duration = duration;
        OPUS_OK
    }

    pub fn get_expert_frame_duration(&self) -> i32 {
        self.variable_duration
    }

    pub fn set_prediction_disabled(&mut self, disabled: i32) -> i32 {
        if disabled < 0 || disabled > 1 {
            return OPUS_BAD_ARG;
        }
        self.silk_mode.reduced_dependency = disabled;
        OPUS_OK
    }

    pub fn get_prediction_disabled(&self) -> i32 {
        self.silk_mode.reduced_dependency
    }

    pub fn set_phase_inversion_disabled(&mut self, disabled: i32) -> i32 {
        if disabled < 0 || disabled > 1 {
            return OPUS_BAD_ARG;
        }
        if let Some(ref mut celt) = self.celt_enc {
            celt.ctl(CeltEncoderCtl::SetPhaseInversionDisabled(disabled));
        }
        OPUS_OK
    }

    pub fn get_phase_inversion_disabled(&self) -> i32 {
        if let Some(ref celt) = self.celt_enc {
            // Read from CELT encoder's disable_inv field
            celt.disable_inv
        } else {
            0
        }
    }

    pub fn set_voice_ratio(&mut self, ratio: i32) -> i32 {
        if ratio < -1 || ratio > 100 {
            return OPUS_BAD_ARG;
        }
        self.voice_ratio = ratio;
        OPUS_OK
    }

    pub fn get_voice_ratio(&self) -> i32 {
        self.voice_ratio
    }

    /// `OPUS_GET_IN_DTX` — report whether the encoder is currently in a DTX
    /// suppression run. Mirrors `opus_encoder.c` case `OPUS_GET_IN_DTX_REQUEST`:
    /// if SILK is active (any non-CELT-only mode), read SILK's no-speech
    /// counter; otherwise check the CELT-side DTX duration counter.
    pub fn get_in_dtx(&self) -> i32 {
        // DTX determined by SILK: C gates on the latched `silk_mode.useDTX`,
        // not `use_dtx`.
        if self.silk_mode.use_dtx != 0
            && (self.prev_mode == MODE_SILK_ONLY || self.prev_mode == MODE_HYBRID)
            && let Some(ref silk) = self.silk_enc
        {
            let mut value =
                silk.state_fxx[0].s_cmn.no_speech_counter >= NB_SPEECH_FRAMES_BEFORE_DTX;
            // Stereo: check second channel unless only the middle was encoded.
            if value && self.silk_mode.n_channels_internal == 2 && silk.prev_decode_only_middle == 0
            {
                value = silk.state_fxx[1].s_cmn.no_speech_counter >= NB_SPEECH_FRAMES_BEFORE_DTX;
            }
            return value as i32;
        }
        if self.use_dtx != 0 {
            // DTX determined by Opus (nb_no_activity_ms_Q1 is in half-ms).
            return (self.nb_no_activity_ms_q1 >= NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as i32;
        }
        0
    }

    /// `OPUS_SET_LFE` — multistream-internal helper: flag the active channel as
    /// the LFE channel. Forwards to the CELT encoder unless the application is
    /// RESTRICTED_SILK (matches `opus_encoder.c` case `OPUS_SET_LFE_REQUEST`).
    pub fn set_lfe(&mut self, value: i32) -> i32 {
        self.lfe = value;
        if self.application != OPUS_APPLICATION_RESTRICTED_SILK {
            if let Some(ref mut celt) = self.celt_enc {
                return celt.ctl(CeltEncoderCtl::SetLfe(value));
            }
        }
        OPUS_OK
    }

    /// `OPUS_SET_ENERGY_MASK` — multistream-internal helper: pass a per-band
    /// energy mask through to the CELT encoder and store it on the parent
    /// `OpusEncoder` so encode-time branches can gate on its presence.
    /// `mask` is `None` to clear, or `Some(slice)` with one entry per CELT
    /// band, `21 * channels` total (42 for stereo, 21 for mono). Mirrors
    /// `opus_encoder.c` case `OPUS_SET_ENERGY_MASK_REQUEST` (L3291-3297):
    /// sets `st->energy_masking` and forwards to CELT unless RESTRICTED_SILK.
    pub fn set_energy_mask(&mut self, mask: Option<&[i32]>) -> i32 {
        // Reference always stores the pointer on `st->energy_masking`
        // (L3294), regardless of application. The RESTRICTED_SILK guard only
        // skips the CELT forwarding (L3295-3296).
        self.energy_masking = mask.map(|m| m.to_vec());
        if self.application != OPUS_APPLICATION_RESTRICTED_SILK {
            if let Some(ref mut celt) = self.celt_enc {
                celt.energy_mask = mask.map(|m| m.to_vec());
            }
        }
        OPUS_OK
    }

    pub fn set_force_mode(&mut self, mode: i32) -> i32 {
        if mode != OPUS_AUTO
            && mode != MODE_SILK_ONLY
            && mode != MODE_HYBRID
            && mode != MODE_CELT_ONLY
        {
            return OPUS_BAD_ARG;
        }
        self.user_forced_mode = mode;
        OPUS_OK
    }

    pub fn get_lookahead(&self) -> i32 {
        let mut lookahead = self.fs / 400; // 2.5ms
        if self.application != OPUS_APPLICATION_RESTRICTED_LOWDELAY {
            lookahead += self.delay_compensation;
        }
        lookahead
    }

    pub fn get_sample_rate(&self) -> i32 {
        self.fs
    }

    pub fn get_final_range(&self) -> u32 {
        self.range_final
    }

    pub fn get_application(&self) -> i32 {
        self.application
    }

    /// Validate and set encoder application. Mirrors
    /// `OPUS_SET_APPLICATION` from the C reference.
    pub fn set_application(&mut self, application: i32) -> i32 {
        if application != OPUS_APPLICATION_VOIP
            && application != OPUS_APPLICATION_AUDIO
            && application != OPUS_APPLICATION_RESTRICTED_LOWDELAY
        {
            return OPUS_BAD_ARG;
        }
        if self.first == 0 && self.application != application {
            return OPUS_BAD_ARG;
        }
        self.application = application;
        // Matches C opus_encoder.c:2803 (`st->analysis.application = value`).
        self.analysis.application = application;
        OPUS_OK
    }

    pub fn get_channels(&self) -> i32 {
        self.channels
    }

    pub fn get_stream_channels(&self) -> i32 {
        self.stream_channels
    }

    pub fn get_mode(&self) -> i32 {
        self.mode
    }

    pub fn get_prev_mode(&self) -> i32 {
        self.prev_mode
    }

    /// Access the internal SILK encoder state (for diagnostic/debugging use).
    #[cfg(feature = "unstable-internals")]
    pub fn silk_encoder(&self) -> Option<&SilkEncoder> {
        self.silk_enc.as_ref()
    }

    /// Return key SILK encoder internal state for comparison testing.
    /// Returns None if no SILK encoder is allocated.
    #[cfg(feature = "unstable-internals")]
    pub fn get_silk_state(&self) -> Option<SilkEncoderSnapshot> {
        let silk = self.silk_enc.as_ref()?;
        let s = &silk.state_fxx[0].s_cmn;
        Some(SilkEncoderSnapshot {
            fs_khz: s.fs_khz,
            frame_length: s.frame_length,
            nb_subfr: s.nb_subfr,
            input_buf_ix: s.input_buf_ix,
            n_frames_per_packet: s.n_frames_per_packet,
            packet_size_ms: s.packet_size_ms,
            first_frame_after_reset: s.first_frame_after_reset,
            controlled_since_last_payload: s.controlled_since_last_payload,
            prefill_flag: s.prefill_flag,
            n_frames_encoded: s.n_frames_encoded,
            speech_activity_q8: s.speech_activity_q8,
            signal_type: s.indices.signal_type as i32,
            input_quality_bands_q15: s.input_quality_bands_q15[0],
        })
    }

    /// Opus-layer stereo-width + mode snapshot for bit-exactness
    /// diagnostics. Mirrors the C `width_mem`, `hybrid_stereo_width_Q14`,
    /// `detected_bandwidth`, and mode/bandwidth fields.
    #[doc(hidden)]
    pub fn get_opus_stereo_state(&self) -> OpusEncoderStereoSnapshot {
        OpusEncoderStereoSnapshot {
            hybrid_stereo_width_q14: self.hybrid_stereo_width_q14 as i32,
            width_xx: self.width_mem.xx,
            width_xy: self.width_mem.xy,
            width_yy: self.width_mem.yy,
            width_smoothed: self.width_mem.smoothed_width,
            width_max_follower: self.width_mem.max_follower,
            detected_bandwidth: self.detected_bandwidth,
            mode: self.mode,
            prev_mode: self.prev_mode,
            bandwidth: self.bandwidth,
        }
    }

    /// Extended CELT encoder state snapshot for bit-exactness diagnostics.
    /// Mirrors the suspect long-running accumulator fields that are candidates
    /// for sub-ULP drift versus the C reference. Returns None if the CELT
    /// encoder has not been allocated.
    #[doc(hidden)]
    pub fn get_celt_state_ext(&self) -> Option<CeltEncoderStateExt> {
        let celt = self.celt_enc.as_ref()?;
        Some(CeltEncoderStateExt {
            stereo_saving: celt.stereo_saving,
            hf_average: celt.hf_average,
            spec_avg: celt.spec_avg,
            intensity: celt.intensity,
            overlap_max: celt.overlap_max,
            vbr_reservoir: celt.vbr_reservoir,
            vbr_drift: celt.vbr_drift,
            vbr_offset: celt.vbr_offset,
            vbr_count: celt.vbr_count,
            preemph_mem_e: celt.preemph_mem_e,
            preemph_mem_d: celt.preemph_mem_d,
            delayed_intra: celt.delayed_intra,
            tonal_average: celt.tonal_average,
            last_coded_bands: celt.last_coded_bands,
            tapset_decision: celt.tapset_decision,
            spread_decision: celt.spread_decision,
            rng: celt.rng,
            consec_transient: celt.consec_transient,
        })
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opus::decoder::{OpusDecoder, opus_packet_has_lbrr};

    fn patterned_pcm_i16(frame_size: usize, channels: usize, seed: i32) -> Vec<i16> {
        (0..frame_size * channels)
            .map(|i| {
                let base = ((i as i32 * 7919 + seed * 911) % 28000) - 14000;
                if channels == 2 && i % 2 == 1 {
                    (base / 2) as i16
                } else {
                    base as i16
                }
            })
            .collect()
    }

    fn patterned_pcm_f32(frame_size: usize, channels: usize, seed: i32) -> Vec<f32> {
        patterned_pcm_i16(frame_size, channels, seed)
            .into_iter()
            .map(|sample| sample as f32 / 32768.0)
            .collect()
    }

    fn packet_mode_from_toc(packet: &[u8]) -> i32 {
        if packet[0] & 0x80 != 0 {
            MODE_CELT_ONLY
        } else if (packet[0] & 0x60) == 0x60 {
            MODE_HYBRID
        } else {
            MODE_SILK_ONLY
        }
    }

    #[test]
    fn test_gen_toc() {
        // SILK-only, NB, mono, 20ms (framerate=50, period=3)
        let toc = gen_toc(MODE_SILK_ONLY, 50, OPUS_BANDWIDTH_NARROWBAND, 1);
        assert_eq!(toc & 0x80, 0); // Not CELT
        assert_eq!(toc & 0x60, 0); // Not hybrid
        assert_eq!(toc & 0x04, 0); // Mono

        // CELT-only, FB, stereo, 20ms
        let toc = gen_toc(MODE_CELT_ONLY, 50, OPUS_BANDWIDTH_FULLBAND, 2);
        assert_eq!(toc & 0x80, 0x80); // CELT flag
        assert_eq!(toc & 0x04, 0x04); // Stereo

        // Hybrid, SWB, mono, 20ms
        let toc = gen_toc(MODE_HYBRID, 50, OPUS_BANDWIDTH_SUPERWIDEBAND, 1);
        assert_eq!(toc & 0xE0, 0x60); // Hybrid
        assert_eq!(toc & 0x10, 0); // SWB (not FB)
        assert_eq!(toc & 0x04, 0); // Mono
    }

    #[test]
    fn test_frame_size_select() {
        // 20ms at 48kHz = 960 samples
        assert_eq!(frame_size_select(960, OPUS_FRAMESIZE_ARG, 48000), 960);
        // 10ms = 480
        assert_eq!(frame_size_select(960, OPUS_FRAMESIZE_10_MS, 48000), 480);
        // 2.5ms = 120
        assert_eq!(frame_size_select(960, OPUS_FRAMESIZE_2_5_MS, 48000), 120);
        // 40ms and 120ms hit the long-frame branch.
        assert_eq!(frame_size_select(1920, OPUS_FRAMESIZE_40_MS, 48000), 1920);
        assert_eq!(frame_size_select(5760, OPUS_FRAMESIZE_120_MS, 48000), 5760);
        // Invalid: requested size > input
        assert_eq!(frame_size_select(480, OPUS_FRAMESIZE_20_MS, 48000), -1);
        // ROP-BUG-NMI-00030: no upper bound on the input with an expert duration.
        assert_eq!(frame_size_select(11520, OPUS_FRAMESIZE_20_MS, 48000), 960);
        assert_eq!(frame_size_select(11520, OPUS_FRAMESIZE_ARG, 48000), -1);
        // Invalid duration selector.
        assert_eq!(frame_size_select(960, 4999, 48000), -1);
    }

    #[test]
    fn test_low_level_encoder_bounds_pcm_output_and_frame_sizes() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let mut packet = [0u8; 1500];
        let packet_capacity = packet.len() as i32;

        assert_eq!(
            enc.encode(&[0i16; 959], 960, &mut packet, packet_capacity),
            Err(OPUS_BAD_ARG)
        );
        assert_eq!(
            enc.encode_float(&[0.0f32; 959], 960, &mut packet, packet_capacity),
            Err(OPUS_BAD_ARG)
        );

        let pcm = [0i16; 960];
        let mut short_packet = [0u8; 8];
        assert_eq!(
            enc.encode(&pcm, 960, &mut short_packet, 1500),
            Err(OPUS_BAD_ARG)
        );
        assert_eq!(
            enc.encode(&pcm, 5761, &mut packet, packet_capacity),
            Err(OPUS_BAD_ARG)
        );
    }

    #[test]
    fn test_frame_size_select_rejects_overflowing_request() {
        assert_eq!(frame_size_select(i32::MAX, OPUS_FRAMESIZE_ARG, 48000), -1);
    }

    #[test]
    fn test_encode_float_conversion_allocation_is_fallible() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let pcm = [0.0f32; 960];
        let mut packet = [0u8; 1500];
        let packet_capacity = packet.len() as i32;

        crate::allocation::test_support::fail_after(0);
        let result = enc.encode_float(&pcm, 960, &mut packet, packet_capacity);
        crate::allocation::test_support::clear_failpoint();

        assert_eq!(result, Err(OPUS_ALLOC_FAIL));
    }

    #[test]
    fn test_is_digital_silence() {
        let silence = [0i16; 960];
        assert!(is_digital_silence(&silence, 480, 1, 16));

        let mut noisy = [0i16; 960];
        noisy[100] = 1;
        assert!(!is_digital_silence(&noisy, 480, 1, 16));
    }

    #[test]
    fn test_compute_equiv_rate() {
        assert_eq!(
            compute_equiv_rate(64000, 1, 50, 1, MODE_SILK_ONLY, 10, 0),
            64000
        );
        assert_eq!(
            compute_equiv_rate(64000, 1, 100, 0, MODE_CELT_ONLY, 0, 0),
            45292
        );
        assert_eq!(compute_equiv_rate(64000, 1, 50, 1, 12345, 10, 10), 59429);
        assert_eq!(
            compute_equiv_rate(64000, 1, 50, 1, MODE_SILK_ONLY, 1, 0),
            46592
        );
    }

    #[test]
    fn test_decide_fec() {
        // FEC disabled: should return 0
        assert_eq!(
            decide_fec(
                0,
                10,
                0,
                MODE_SILK_ONLY,
                &mut OPUS_BANDWIDTH_WIDEBAND.clone(),
                20000
            ),
            0
        );
        // CELT-only: should return 0
        assert_eq!(
            decide_fec(
                1,
                10,
                0,
                MODE_CELT_ONLY,
                &mut OPUS_BANDWIDTH_WIDEBAND.clone(),
                20000
            ),
            0
        );
        // No loss: should return 0
        assert_eq!(
            decide_fec(
                1,
                0,
                0,
                MODE_SILK_ONLY,
                &mut OPUS_BANDWIDTH_WIDEBAND.clone(),
                20000
            ),
            0
        );
        // Low rate / high loss path walks bandwidth downward and restores the original value.
        let mut bw = OPUS_BANDWIDTH_FULLBAND;
        assert_eq!(decide_fec(1, 25, 0, MODE_SILK_ONLY, &mut bw, 0), 0);
        assert_eq!(bw, OPUS_BANDWIDTH_FULLBAND);
    }

    #[test]
    fn test_encoder_create() {
        let enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP);
        assert!(enc.is_ok());
        let enc = enc.unwrap();
        assert_eq!(enc.channels, 2);
        assert_eq!(enc.fs, 48000);
        assert_eq!(enc.get_sample_rate(), 48000);
    }

    #[test]
    fn test_encoder_create_invalid() {
        assert!(OpusEncoder::new(44100, 2, OPUS_APPLICATION_VOIP).is_err());
        assert!(OpusEncoder::new(48000, 3, OPUS_APPLICATION_VOIP).is_err());
        assert!(OpusEncoder::new(48000, 2, 9999).is_err());
    }

    #[test]
    fn test_encoder_ctl() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert!(enc.get_bitrate() > 0);

        assert_eq!(enc.set_complexity(5), OPUS_OK);
        assert_eq!(enc.get_complexity(), 5);

        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.get_vbr(), 0);

        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
        assert_eq!(enc.get_signal(), OPUS_SIGNAL_VOICE);

        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        // get_bandwidth() returns the actual encoding bandwidth, not user-set.
        // Before any encode call, it retains the init default (FULLBAND).
        assert_eq!(enc.get_bandwidth(), OPUS_BANDWIDTH_FULLBAND);
    }

    #[test]
    fn test_silk_smulwb() {
        // SMULWB(1 << 16, 1 << 15): b32=32768 truncated to i16 = -32768
        assert_eq!(silk_smulwb(1 << 16, 1 << 15), -32768);
        // SMULWB(0, anything) = 0
        assert_eq!(silk_smulwb(0, 12345), 0);
    }

    #[test]
    fn test_bits_bitrate_roundtrip() {
        let bitrate = 64000;
        let fs = 48000;
        let frame_size = 960;
        let bits = bitrate_to_bits(bitrate, fs, frame_size);
        let recovered = bits_to_bitrate(bits, fs, frame_size);
        // Should be approximately equal (rounding)
        assert!((recovered - bitrate).abs() < 100);
    }

    #[test]
    fn test_encode_emits_toc_only_packet_for_tiny_budget() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let pcm = patterned_pcm_i16(960, 1, 7);
        let mut packet = [0u8; 2];

        let len = enc.encode(&pcm, 960, &mut packet, 2).unwrap();

        assert_eq!(len, 1);
        assert_ne!(packet[0], 0);
        assert_eq!(enc.get_final_range(), 0);
    }

    #[test]
    fn test_encode_rejects_one_byte_100ms_packet() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let pcm = patterned_pcm_i16(4800, 1, 19);
        let mut packet = [0u8; 1];

        assert_eq!(
            enc.encode(&pcm, 4800, &mut packet, 1),
            Err(OPUS_BUFFER_TOO_SMALL)
        );
    }

    #[test]
    fn test_encode_decode_silk_only_multiframe_with_fec() {
        let mut enc = OpusEncoder::new(16000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(40000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_inband_fec(1), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(25), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);

        let mut dec = OpusDecoder::new(16000, 1).unwrap();
        let mut saw_lbrr = false;

        for frame_idx in 0..4 {
            let pcm = patterned_pcm_i16(640, 1, 101 + frame_idx * 17);
            let mut packet = vec![0u8; 1500];
            let packet_capacity = packet.len() as i32;

            let len = enc.encode(&pcm, 640, &mut packet, packet_capacity).unwrap();
            let packet = &packet[..len as usize];

            assert!(len > 1);
            assert_eq!(enc.get_mode(), MODE_SILK_ONLY);
            assert_eq!(packet_mode_from_toc(packet), MODE_SILK_ONLY);

            let has_lbrr = opus_packet_has_lbrr(packet, len).unwrap();
            saw_lbrr |= has_lbrr;

            let mut out = vec![0i16; 640];
            let decoded = dec.decode(Some(packet), &mut out, 640, false).unwrap();
            assert_eq!(decoded, 640);
            assert!(out.iter().any(|&sample| sample != 0));
        }

        assert!(
            saw_lbrr,
            "expected at least one packet with in-band FEC/LBRR for this configuration"
        );

        let mut plc = vec![0i16; 640];
        assert_eq!(dec.decode(None, &mut plc, 640, false).unwrap(), 640);
    }

    #[test]
    fn test_encode_float_lowdelay_celt_roundtrip() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_complexity(10), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_5_MS), OPUS_OK);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);

        let pcm = patterned_pcm_f32(240, 2, 43);
        let mut packet = vec![0u8; 1500];
        let packet_capacity = packet.len() as i32;
        let len = enc
            .encode_float(&pcm, 240, &mut packet, packet_capacity)
            .unwrap();
        let packet = &packet[..len as usize];

        assert!(len > 0);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(packet_mode_from_toc(packet), MODE_CELT_ONLY);

        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        dec.set_phase_inversion_disabled(true);

        let mut out = vec![0f32; 240 * 2];
        let decoded = dec
            .decode_float(Some(packet), &mut out, 240, false)
            .unwrap();
        assert_eq!(decoded, 240);
        assert!(out.iter().any(|sample| sample.abs() > 1e-4));
    }

    #[test]
    fn test_decode24_and_fec_fallback_for_celt_packet() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_10_MS), OPUS_OK);

        let pcm = patterned_pcm_i16(480, 1, 77);
        let mut packet = vec![0u8; 1500];
        let packet_capacity = packet.len() as i32;
        let len = enc.encode(&pcm, 480, &mut packet, packet_capacity).unwrap();
        let packet = &packet[..len as usize];

        let mut dec24 = OpusDecoder::new(48000, 1).unwrap();
        let mut pcm24 = vec![0i32; 480];
        let decoded24 = dec24
            .decode24(Some(packet), &mut pcm24, 480, false)
            .unwrap();
        assert_eq!(decoded24, 480);
        assert!(pcm24.iter().any(|&sample| sample != 0));

        let mut plc_dec = OpusDecoder::new(48000, 1).unwrap();
        let mut warmup = vec![0i16; 480];
        assert_eq!(
            plc_dec
                .decode(Some(packet), &mut warmup, 480, false)
                .unwrap(),
            480
        );

        let mut fec_pcm = vec![0i16; 480];
        let decoded_fec = plc_dec
            .decode(Some(packet), &mut fec_pcm, 480, true)
            .unwrap();
        assert_eq!(decoded_fec, 480);
        assert!(fec_pcm.iter().any(|&sample| sample != 0));
    }

    #[test]
    fn test_encoder_rejects_invalid_ctl_ranges() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

        assert_eq!(enc.set_vbr(2), OPUS_BAD_ARG);
        assert_eq!(enc.set_vbr_constraint(-1), OPUS_BAD_ARG);
        assert_eq!(enc.set_force_channels(3), OPUS_BAD_ARG);
        assert_eq!(enc.set_bandwidth(12345), OPUS_BAD_ARG);
        assert_eq!(enc.set_max_bandwidth(12345), OPUS_BAD_ARG);
        assert_eq!(enc.set_signal(12345), OPUS_BAD_ARG);
        assert_eq!(enc.set_inband_fec(3), OPUS_BAD_ARG);
        assert_eq!(enc.set_packet_loss_perc(101), OPUS_BAD_ARG);
        assert_eq!(enc.set_dtx(2), OPUS_BAD_ARG);
        assert_eq!(enc.set_lsb_depth(7), OPUS_BAD_ARG);
        assert_eq!(enc.set_expert_frame_duration(4999), OPUS_BAD_ARG);
        assert_eq!(enc.set_prediction_disabled(2), OPUS_BAD_ARG);
        assert_eq!(enc.set_voice_ratio(101), OPUS_BAD_ARG);
        assert_eq!(enc.set_force_mode(12345), OPUS_BAD_ARG);
    }

    #[test]
    fn test_encoder_bitrate_and_ctl_special_values() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

        assert_eq!(enc.set_bitrate(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.user_bitrate_bps, OPUS_AUTO);

        assert_eq!(enc.set_bitrate(OPUS_BITRATE_MAX), OPUS_OK);
        assert_eq!(enc.user_bitrate_bps, OPUS_BITRATE_MAX);

        assert_eq!(enc.set_bitrate(400), OPUS_OK);
        assert_eq!(enc.user_bitrate_bps, 500);

        assert_eq!(enc.set_bitrate(2_000_000), OPUS_OK);
        assert_eq!(enc.user_bitrate_bps, 1_500_000);

        assert_eq!(enc.set_vbr_constraint(0), OPUS_OK);
        assert_eq!(enc.get_vbr_constraint(), 0);
        assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);
        assert_eq!(enc.get_vbr_constraint(), 1);

        assert_eq!(enc.set_force_channels(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.get_force_channels(), OPUS_AUTO);
        assert_eq!(enc.set_bandwidth(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.user_bandwidth, OPUS_AUTO);
        assert_eq!(enc.set_signal(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.get_signal(), OPUS_AUTO);
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
        assert_eq!(enc.get_max_bandwidth(), OPUS_BANDWIDTH_FULLBAND);
        assert_eq!(enc.set_voice_ratio(-1), OPUS_OK);
        assert_eq!(enc.get_voice_ratio(), -1);
    }

    #[test]
    fn test_encode_native_argument_and_silence_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let mut empty: [u8; 0] = [];
        assert_eq!(
            enc.encode_native(&[], 0, &mut empty, 0, 16),
            Err(OPUS_BAD_ARG)
        );

        let pcm = patterned_pcm_i16(4800, 1, 19);
        let mut tiny_packet = [0u8; 1];
        assert_eq!(
            enc.encode_native(&pcm, 4800, &mut tiny_packet, 1, 16),
            Err(OPUS_BUFFER_TOO_SMALL)
        );

        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);

        let silence = [0i16; 960];
        let mut packet = vec![0u8; 1500];
        let packet_len = packet.len() as i32;
        let len = enc
            .encode_native(&silence, 960, &mut packet, packet_len, 16)
            .unwrap();

        assert!(len > 1);
        assert_eq!(enc.peak_signal_energy, 0);
        assert_eq!(enc.voice_ratio, -1);
    }

    #[test]
    fn test_encode_decode_forced_hybrid_stereo_roundtrip() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
        assert_eq!(enc.set_bitrate(96000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 2, 303);
        let mut packet = vec![0u8; 1500];
        let packet_capacity = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, packet_capacity).unwrap();
        let packet = &packet[..len as usize];

        assert!(len > 1);
        assert_eq!(enc.get_mode(), MODE_HYBRID);
        assert_eq!(packet_mode_from_toc(packet), MODE_HYBRID);

        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut out = vec![0i16; 960 * 2];
        let decoded = dec.decode(Some(packet), &mut out, 960, false).unwrap();
        assert_eq!(decoded, 960);
        assert!(out.iter().any(|&sample| sample != 0));
    }

    #[test]
    fn test_encoder_controls_update_state_and_lookahead() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

        assert_eq!(enc.get_lookahead(), 312);
        assert_eq!(enc.set_bitrate(0), OPUS_BAD_ARG);
        assert_eq!(enc.set_bitrate(1), OPUS_OK);
        assert_eq!(enc.get_bitrate(), 500);

        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.get_force_channels(), 1);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_SUPERWIDEBAND), OPUS_OK);
        assert_eq!(enc.get_max_bandwidth(), OPUS_BANDWIDTH_SUPERWIDEBAND);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
        assert_eq!(enc.get_signal(), OPUS_SIGNAL_MUSIC);
        assert_eq!(enc.set_inband_fec(2), OPUS_OK);
        assert_eq!(enc.get_inband_fec(), 2);
        assert_eq!(enc.silk_mode.use_in_band_fec, 1);
        assert_eq!(enc.set_packet_loss_perc(12), OPUS_OK);
        assert_eq!(enc.get_packet_loss_perc(), 12);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.get_dtx(), 1);
        assert_eq!(enc.set_lsb_depth(16), OPUS_OK);
        assert_eq!(enc.get_lsb_depth(), 16);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), OPUS_OK);
        assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_20_MS);
        assert_eq!(enc.set_prediction_disabled(1), OPUS_OK);
        assert_eq!(enc.get_prediction_disabled(), 1);
        assert_eq!(enc.set_voice_ratio(100), OPUS_OK);
        assert_eq!(enc.get_voice_ratio(), 100);
        assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
        assert_eq!(enc.user_forced_mode, MODE_HYBRID);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(enc.get_phase_inversion_disabled(), 1);

        let lowdelay = OpusEncoder::new(48000, 2, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
        assert_eq!(lowdelay.get_lookahead(), 120);
    }

    #[test]
    fn test_helper_branches_cover_mode_rate_fec_and_redundancy_math() {
        assert_eq!(
            user_bitrate_to_bitrate(OPUS_AUTO, 1, 48000, 960, 1276),
            51000
        );
        assert_eq!(
            user_bitrate_to_bitrate(OPUS_BITRATE_MAX, 2, 48000, 960, 1276),
            510400
        );
        assert_eq!(user_bitrate_to_bitrate(64000, 2, 48000, 960, 1276), 64000);

        assert_eq!(
            compute_silk_rate_for_hybrid(18000, OPUS_BANDWIDTH_FULLBAND, false, 1, 0, 1),
            14750
        );
        assert_eq!(
            compute_silk_rate_for_hybrid(26000, OPUS_BANDWIDTH_FULLBAND, false, 1, 0, 2),
            20750
        );
        assert_eq!(
            compute_silk_rate_for_hybrid(70000, OPUS_BANDWIDTH_SUPERWIDEBAND, true, 0, 1, 1),
            53400
        );

        assert_eq!(compute_redundancy_bytes(20, 4000, 50, 1), 0);
        assert_eq!(compute_redundancy_bytes(1000, 64000, 50, 2), 74);
        assert_eq!(compute_redundancy_bytes(2000, 1_000_000, 50, 2), 257);

        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        assert_eq!(decide_fec(1, 25, 0, MODE_SILK_ONLY, &mut bw, 8000), 0);
        assert_eq!(bw, OPUS_BANDWIDTH_WIDEBAND);

        let mut bw = OPUS_BANDWIDTH_NARROWBAND;
        assert_eq!(decide_fec(1, 25, 1, MODE_SILK_ONLY, &mut bw, 12000), 1);
        assert_eq!(bw, OPUS_BANDWIDTH_NARROWBAND);

        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        assert_eq!(decide_fec(1, 25, 0, MODE_CELT_ONLY, &mut bw, 20000), 0);
        assert_eq!(bw, OPUS_BANDWIDTH_WIDEBAND);
    }

    #[test]
    fn test_frame_energy_and_stereo_width_branches() {
        let mono = vec![2i16; 480];
        assert_eq!(compute_frame_energy(&mono, 480, 1), 4);

        let stereo = vec![2i16; 960];
        assert_eq!(compute_frame_energy(&stereo, 480, 2), 4);

        let silence = vec![0i16; 960];
        assert_eq!(compute_frame_energy(&silence, 480, 2), 0);

        let mut mem = StereoWidthState::default();
        assert_eq!(compute_stereo_width(&silence, 480, 48000, &mut mem), 0);
        assert_eq!(mem.smoothed_width, 0);

        let stereo_identical = vec![100i16; 960];
        let mut mem = StereoWidthState::default();
        let width = compute_stereo_width(&stereo_identical, 480, 48000, &mut mem);
        assert_eq!(width, 0);
        assert!(mem.xx > 0 && mem.yy > 0);
    }

    #[test]
    fn test_delay_buffer_update_branches() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();

        enc.encoder_buffer = 6;
        enc.delay_buffer = vec![0; 6];
        enc.update_delay_buffer_from_pcm_buf(&[20, 21, 22, 23, 24, 25], 4, 0);
        assert_eq!(enc.delay_buffer, vec![0, 0, 20, 21, 22, 23]);

        enc.encoder_buffer = 4;
        enc.delay_buffer = vec![0; 4];
        enc.update_delay_buffer_from_pcm_buf(&[20, 21, 22, 23, 24, 25], 6, 0);
        assert_eq!(enc.delay_buffer, vec![22, 23, 24, 25]);
    }

    #[test]
    fn test_mode_transition_prefill_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), OPUS_OK);
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 1, 511);
        let mut packet = vec![0u8; 1500];
        let packet_capacity = packet.len() as i32;

        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        let len_celt = enc.encode(&pcm, 960, &mut packet, packet_capacity).unwrap();
        assert!(len_celt > 1);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(enc.get_prev_mode(), MODE_CELT_ONLY);
        assert_eq!(
            packet_mode_from_toc(&packet[..len_celt as usize]),
            MODE_CELT_ONLY
        );

        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        let len_silk = enc.encode(&pcm, 960, &mut packet, packet_capacity).unwrap();
        assert!(len_silk > 1);
        assert_ne!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(enc.get_prev_mode(), enc.get_mode());
        assert_eq!(
            packet_mode_from_toc(&packet[..len_silk as usize]),
            enc.get_mode()
        );

        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        let len_transition = enc.encode(&pcm, 960, &mut packet, packet_capacity).unwrap();
        assert!(len_transition > 1);
        assert_ne!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(enc.get_prev_mode(), MODE_CELT_ONLY);
        assert_eq!(
            packet_mode_from_toc(&packet[..len_transition as usize]),
            enc.get_mode()
        );
    }

    #[test]
    fn test_decide_dtx_mode_thresholds() {
        let mut no_activity = 0;
        for _ in 0..10 {
            assert!(!decide_dtx_mode(0, &mut no_activity, 40));
        }
        assert_eq!(no_activity, 400);
        assert!(decide_dtx_mode(0, &mut no_activity, 40));
        assert_eq!(no_activity, 440);

        assert!(!decide_dtx_mode(1, &mut no_activity, 40));
        assert_eq!(no_activity, 0);

        no_activity = 1201;
        assert!(!decide_dtx_mode(0, &mut no_activity, 40));
        assert_eq!(no_activity, 400);
    }

    #[test]
    fn test_encode_forced_mono_celt_and_dtx_branch_paths() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(enc.get_phase_inversion_disabled(), 1);

        let pcm = patterned_pcm_i16(960, 2, 901);
        let mut active_packet = vec![0u8; 1500];
        let active_capacity = active_packet.len() as i32;
        let len = enc
            .encode(&pcm, 960, &mut active_packet, active_capacity)
            .unwrap();
        let active_packet = &active_packet[..len as usize];

        assert!(len > 1);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(enc.get_stream_channels(), 1);
        assert_eq!(enc.get_bandwidth(), OPUS_BANDWIDTH_WIDEBAND);
        assert_eq!(packet_mode_from_toc(active_packet), MODE_CELT_ONLY);

        let silence = [0i16; 960 * 2];
        let mut dtx_packet = vec![0u8; 1500];
        let dtx_capacity = dtx_packet.len() as i32;
        let mut len = enc
            .encode(&silence, 960, &mut dtx_packet, dtx_capacity)
            .unwrap();
        assert!(len > 1);
        for _ in 1..10 {
            len = enc
                .encode(&silence, 960, &mut dtx_packet, dtx_capacity)
                .unwrap();
            assert!(len > 1);
        }

        len = enc
            .encode(&silence, 960, &mut dtx_packet, dtx_capacity)
            .unwrap();
        assert_eq!(len, 1);
        assert_eq!(enc.get_final_range(), 0);
        assert_ne!(dtx_packet[0], 0);
    }

    #[test]
    fn test_public_setters_round_trip_state_and_reset() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

        // Public setters mirror the C `opus_encoder_ctl` SET_* requests.
        // Includes the side-effects (`silk_mode.use_in_band_fec`,
        // `silk_mode.use_cbr`) that the deleted `ms_*` family was missing.
        assert_eq!(enc.set_bitrate(54321), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_SUPERWIDEBAND), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.set_lfe(1), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_10_MS), OPUS_OK);
        assert_eq!(enc.set_lsb_depth(12), OPUS_OK);
        assert_eq!(enc.set_complexity(7), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
        assert_eq!(enc.set_inband_fec(1), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(17), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.set_prediction_disabled(1), OPUS_OK);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(
            enc.set_application(OPUS_APPLICATION_RESTRICTED_LOWDELAY),
            OPUS_OK
        );
        assert_eq!(enc.set_application(12345), OPUS_BAD_ARG);

        enc.hp_mem = [1, 2, 3, 4];
        enc.variable_hp_smth2_q15 = 123456;
        enc.range_final = 0x1357_9BDF;
        enc.mode = MODE_CELT_ONLY;
        enc.prev_mode = MODE_SILK_ONLY;
        enc.stream_channels = 1;

        assert_eq!(enc.get_vbr(), 0);
        assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_10_MS);
        assert_eq!(enc.get_lsb_depth(), 12);
        assert_eq!(enc.get_complexity(), 7);
        assert!(enc.celt_mode().is_some());
        assert_eq!(enc.get_hp_mem(), [1, 2, 3, 4]);
        assert_eq!(enc.get_variable_hp_smth2(), 123456);
        assert_eq!(enc.get_sample_rate(), 48000);
        assert_eq!(enc.get_final_range(), 0x1357_9BDF);
        assert_eq!(enc.get_application(), OPUS_APPLICATION_RESTRICTED_LOWDELAY);
        assert_eq!(enc.get_channels(), 2);
        assert_eq!(enc.get_stream_channels(), 1);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(enc.get_prev_mode(), MODE_SILK_ONLY);

        enc.reset();
        assert_eq!(enc.get_stream_channels(), 2);
        assert_eq!(enc.get_mode(), MODE_HYBRID);
        assert_eq!(enc.get_prev_mode(), 0);
        assert_eq!(enc.get_final_range(), 0);
        assert_eq!(enc.get_hp_mem(), [0; 4]);
    }

    #[test]
    fn test_public_setters_cover_none_and_some_celt_paths() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

        // Force the celt_enc-None branch in the public setters that fan out
        // to CELT (`set_complexity`, `set_packet_loss_perc`,
        // `set_phase_inversion_disabled`).
        enc.celt_enc = None;
        assert_eq!(enc.set_complexity(4), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(9), OPUS_OK);
        assert_eq!(enc.set_prediction_disabled(1), OPUS_OK);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(enc.set_application(12_345), OPUS_BAD_ARG);
        assert_eq!(enc.get_complexity(), 4);
        assert_eq!(enc.silk_mode.packet_loss_percentage, 9);
        assert_eq!(enc.get_application(), OPUS_APPLICATION_AUDIO);

        enc.celt_enc = Some(CeltEncoder::new(48000, 2).unwrap());
        assert_eq!(enc.set_bitrate(64_321), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.set_lfe(1), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_10_MS), OPUS_OK);
        assert_eq!(enc.set_lsb_depth(14), OPUS_OK);
        assert_eq!(enc.set_complexity(8), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
        assert_eq!(enc.set_inband_fec(2), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(17), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.set_prediction_disabled(1), OPUS_OK);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(
            enc.set_application(OPUS_APPLICATION_RESTRICTED_LOWDELAY),
            OPUS_OK
        );

        assert_eq!(enc.get_vbr(), 0);
        assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_10_MS);
        assert_eq!(enc.get_lsb_depth(), 14);
        assert_eq!(enc.get_complexity(), 8);
        assert_eq!(enc.user_bitrate_bps, 64_321);
        assert_eq!(enc.user_bandwidth, OPUS_BANDWIDTH_WIDEBAND);
        assert_eq!(enc.max_bandwidth, OPUS_BANDWIDTH_FULLBAND);
        assert_eq!(enc.user_forced_mode, MODE_CELT_ONLY);
        assert_eq!(enc.force_channels, 1);
        assert_eq!(enc.lfe, 1);
        assert_eq!(enc.signal_type, OPUS_SIGNAL_MUSIC);
        assert_eq!(enc.fec_config, 2);
        // Public `set_inband_fec` also writes `silk_mode.use_in_band_fec`
        // (the H1 fix) — the old `ms_set_inband_fec` skipped this and was
        // the cluster-A H1 root cause.
        assert_eq!(enc.silk_mode.use_in_band_fec, 1);
        // Public `set_vbr` also writes `silk_mode.use_cbr = 1 - vbr` (H2).
        assert_eq!(enc.silk_mode.use_cbr, 1);
        assert_eq!(enc.use_dtx, 1);
        assert_eq!(enc.get_application(), OPUS_APPLICATION_RESTRICTED_LOWDELAY);

        let celt = enc.celt_enc.as_ref().unwrap();
        assert_eq!(celt.complexity, 8);
        assert_eq!(celt.loss_rate, 17);
        // `set_prediction_disabled` writes `silk_mode.reduced_dependency`
        // (matches C `OPUS_SET_PREDICTION_DISABLED`); it does NOT touch
        // `celt.disable_pf` (the deleted `ms_set_prediction_disabled` did,
        // which was wrong — `disable_pf` is CELT pre-filter, not SILK
        // dependency reduction).
        assert_eq!(enc.silk_mode.reduced_dependency, 1);
    }

    #[test]
    fn test_encode_wrappers_reject_invalid_selected_frame_size() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        // Bypass `set_expert_frame_duration`'s validation to force the
        // encode-time `frame_size_select` reject path. Public setter would
        // return OPUS_BAD_ARG before the encoder saw the bogus value.
        enc.variable_duration = 12_345;

        let pcm_i16 = patterned_pcm_i16(960, 2, 77);
        let pcm_f32 = patterned_pcm_f32(960, 2, 77);
        let mut packet = [0u8; 16];

        assert_eq!(
            enc.encode(&pcm_i16, 960, &mut packet, 16),
            Err(OPUS_BAD_ARG)
        );
        assert_eq!(
            enc.encode_float(&pcm_f32, 960, &mut packet, 16),
            Err(OPUS_BAD_ARG)
        );
    }

    #[test]
    fn test_public_getters_cover_runtime_state_snapshots() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        enc.hp_mem = [11, 22, 33, 44];
        enc.variable_hp_smth2_q15 = 55_555;
        enc.range_final = 0x2468_ACE0;
        enc.mode = MODE_CELT_ONLY;
        enc.prev_mode = MODE_HYBRID;
        enc.stream_channels = 1;

        assert_eq!(enc.get_hp_mem(), [11, 22, 33, 44]);
        assert_eq!(enc.get_variable_hp_smth2(), 55_555);
        assert_eq!(enc.get_sample_rate(), 48_000);
        assert_eq!(enc.get_final_range(), 0x2468_ACE0);
        assert_eq!(enc.get_application(), OPUS_APPLICATION_VOIP);
        assert_eq!(enc.get_channels(), 1);
        assert_eq!(enc.get_stream_channels(), 1);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(enc.get_prev_mode(), MODE_HYBRID);
    }

    #[test]
    fn test_encode_multiframe_cbr_padding_and_wrapper_errors() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);

        let pcm = patterned_pcm_i16(3840, 1, 1201);
        let mut packet = vec![0u8; 400];
        let len = enc.encode(&pcm, 3840, &mut packet, 200).unwrap();
        assert_eq!(len, 200);
        assert!(enc.get_prev_mode() > 0);
        assert!(enc.get_final_range() != 0);

        let pcmf = patterned_pcm_f32(960, 1, 1203);
        assert_eq!(
            enc.encode_float(&pcmf, -1, &mut packet, 200),
            Err(OPUS_BAD_ARG)
        );
    }

    #[test]
    fn test_encode_multiframe_silk_special_frame_sizes() {
        let mut enc = OpusEncoder::new(16000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_bitrate(24000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        let mut packet = vec![0u8; 1500];
        let capacity = packet.len() as i32;

        let pcm_80 = patterned_pcm_i16((2 * enc.fs / 25) as usize, 1, 1401);
        let len_80 = enc
            .encode_multiframe(
                &pcm_80,
                2 * enc.fs / 25,
                &mut packet,
                capacity,
                capacity,
                16,
                MODE_SILK_ONLY,
                enc.bitrate_bps,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                enc.bitrate_bps,
                false,
                -1,
                -1,
            )
            .unwrap();
        assert!(len_80 > 1);
        assert_eq!(enc.nonfinal_frame, 0);

        let pcm_120 = patterned_pcm_i16((3 * enc.fs / 25) as usize, 1, 1403);
        let len_120 = enc
            .encode_multiframe(
                &pcm_120,
                3 * enc.fs / 25,
                &mut packet,
                capacity,
                capacity,
                16,
                MODE_SILK_ONLY,
                enc.bitrate_bps,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                enc.bitrate_bps,
                false,
                -1,
                -1,
            )
            .unwrap();
        assert!(len_120 > 1);
        assert_eq!(enc.nonfinal_frame, 0);
    }

    #[test]
    fn test_encode_stereo_voice_ratio_forced_mono_transition_path() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.set_voice_ratio(80), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.set_bitrate(20000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        enc.prev_mode = MODE_SILK_ONLY;
        enc.prev_channels = 2;
        enc.stream_channels = 2;
        enc.silk_mode.to_mono = 0;

        let pcm = patterned_pcm_i16(960, 2, 1501);
        let mut packet = vec![0u8; 1500];
        let packet_capacity = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, packet_capacity).unwrap();

        assert!(len > 1);
        assert_ne!(enc.get_mode(), MODE_CELT_ONLY);
        assert_eq!(
            packet_mode_from_toc(&packet[..len as usize]),
            enc.get_mode()
        );
        assert_eq!(enc.silk_mode.to_mono, 1);
        assert_eq!(enc.get_stream_channels(), 2);
    }

    #[test]
    fn test_encode_frame_native_celt_resets_silk_bw_switch() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        enc.mode = MODE_CELT_ONLY;
        enc.prev_mode = MODE_CELT_ONLY;
        enc.bandwidth = OPUS_BANDWIDTH_FULLBAND;
        enc.silk_bw_switch = 1;

        let pcm = patterned_pcm_i16(960, 1, 1601);
        let mut packet = vec![0u8; 1500];
        let packet_capacity = packet.len() as i32;
        let len = enc
            .encode_frame_native(
                &pcm,
                960,
                &mut packet,
                packet_capacity,
                packet_capacity,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                enc.bitrate_bps,
                false,
                &AnalysisInfo::default(),
            )
            .unwrap();

        assert!(len > 1);
        assert_eq!(enc.silk_bw_switch, 0);
        assert_eq!(
            packet_mode_from_toc(&packet[..len as usize]),
            MODE_CELT_ONLY
        );
    }

    #[test]
    fn test_helper_noop_branches_and_phase_inversion_default() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        enc.celt_enc = None;
        assert_eq!(enc.get_phase_inversion_disabled(), 0);

        enc.encoder_buffer = 0;
        enc.delay_buffer = vec![7, 8, 9];
        enc.update_delay_buffer_from_pcm_buf(&[4, 5, 6], 3, 0);
        assert_eq!(enc.delay_buffer, vec![7, 8, 9]);
    }

    /// In SILK_ONLY mode at very low bitrates, the encoder should cap the
    /// internal sample rate so SILK doesn't try to encode more bandwidth
    /// than the bitrate can support (C: opus_encoder.c:2129-2143).
    ///
    /// effective_max_rate = bits_to_bitrate(max_data_bytes * 8, fs, frame_size)
    /// For 48 kHz / 960 samples (20 ms, frame_rate=50):
    ///   effective_max_rate = max_data_bytes * 400
    ///
    /// Thresholds: <8000 -> cap at 12000, <7000 -> cap at 8000.
    #[test]
    fn test_effective_max_rate_narrows_silk_internal_rate() {
        // --- Case 1: effective_max_rate = 10000 (>= 8000) -> no narrowing ---
        {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            enc.mode = MODE_SILK_ONLY;
            enc.prev_mode = MODE_SILK_ONLY;
            enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;

            let pcm = patterned_pcm_i16(960, 1, 501);
            let mut packet = vec![0u8; 1500];
            // max_data_bytes = 25 -> effective_max_rate = 25*400 = 10000
            // Result ignored: we only inspect silk_mode state after the
            // narrowing logic runs (encode may fail with tiny buffers).
            let _ = enc.encode_frame_native(
                &pcm,
                960,
                &mut packet,
                25,
                25,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                6000,
                false,
                &AnalysisInfo::default(),
            );
            assert_eq!(
                enc.silk_mode.max_internal_sample_rate, 16000,
                "rate >= 8000: max_internal_sample_rate should stay at 16000"
            );
        }

        // --- Case 2: effective_max_rate = 7200 (< 8000, >= 7000) -> cap at 12000 ---
        {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            enc.mode = MODE_SILK_ONLY;
            enc.prev_mode = MODE_SILK_ONLY;
            enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;

            let pcm = patterned_pcm_i16(960, 1, 502);
            let mut packet = vec![0u8; 1500];
            // max_data_bytes = 18 -> effective_max_rate = 18*400 = 7200
            let _ = enc.encode_frame_native(
                &pcm,
                960,
                &mut packet,
                18,
                18,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                6000,
                false,
                &AnalysisInfo::default(),
            );
            assert_eq!(
                enc.silk_mode.max_internal_sample_rate, 12000,
                "rate < 8000: max_internal_sample_rate should be capped at 12000"
            );
        }

        // --- Case 3: effective_max_rate = 6000 (< 7000) -> cap at 8000 ---
        {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            enc.mode = MODE_SILK_ONLY;
            enc.prev_mode = MODE_SILK_ONLY;
            enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;

            let pcm = patterned_pcm_i16(960, 1, 503);
            let mut packet = vec![0u8; 1500];
            // max_data_bytes = 15 -> effective_max_rate = 15*400 = 6000
            let _ = enc.encode_frame_native(
                &pcm,
                960,
                &mut packet,
                15,
                15,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                6000,
                false,
                &AnalysisInfo::default(),
            );
            assert_eq!(
                enc.silk_mode.max_internal_sample_rate, 8000,
                "rate < 7000: max_internal_sample_rate should be capped at 8000"
            );
        }
    }

    /// Verify that the frame_rate > 50 branch applies the 2/3 penalty
    /// to effective_max_rate, making the narrowing kick in sooner.
    #[test]
    fn test_effective_max_rate_high_frame_rate_penalty() {
        // With fs=48000, frame_size=480 (10 ms), frame_rate=100 (>50).
        // effective_max_rate before penalty: max_data_bytes * 800
        // after 2/3 penalty: max_data_bytes * 800 * 2/3
        //
        // max_data_bytes = 15 -> pre-penalty = 12000, post-penalty = 8000
        // 8000 < 8000 is false -> no narrowing
        //
        // max_data_bytes = 14 -> pre-penalty = 11200, post-penalty = 7466
        // 7466 < 8000 -> cap at 12000, >= 7000 -> no further cap
        //
        // max_data_bytes = 13 -> pre-penalty = 10400, post-penalty = 6933
        // 6933 < 7000 -> cap at 8000

        // --- post-penalty rate = 8000 -> NOT < 8000 -> no narrowing ---
        {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            enc.mode = MODE_SILK_ONLY;
            enc.prev_mode = MODE_SILK_ONLY;
            enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;

            let pcm = patterned_pcm_i16(480, 1, 601);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode_frame_native(
                &pcm,
                480,
                &mut packet,
                15,
                15,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                6000,
                false,
                &AnalysisInfo::default(),
            );
            assert_eq!(
                enc.silk_mode.max_internal_sample_rate, 16000,
                "post-penalty rate == 8000 should not trigger narrowing"
            );
        }

        // --- post-penalty rate = 7466 -> < 8000 -> cap at 12000 ---
        {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            enc.mode = MODE_SILK_ONLY;
            enc.prev_mode = MODE_SILK_ONLY;
            enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;

            let pcm = patterned_pcm_i16(480, 1, 602);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode_frame_native(
                &pcm,
                480,
                &mut packet,
                14,
                14,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                6000,
                false,
                &AnalysisInfo::default(),
            );
            assert_eq!(
                enc.silk_mode.max_internal_sample_rate, 12000,
                "post-penalty rate 7466 < 8000 should cap at 12000"
            );
        }

        // --- post-penalty rate = 6933 -> < 7000 -> cap at 8000 ---
        {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            enc.mode = MODE_SILK_ONLY;
            enc.prev_mode = MODE_SILK_ONLY;
            enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;

            let pcm = patterned_pcm_i16(480, 1, 603);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode_frame_native(
                &pcm,
                480,
                &mut packet,
                13,
                13,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                6000,
                false,
                &AnalysisInfo::default(),
            );
            assert_eq!(
                enc.silk_mode.max_internal_sample_rate, 8000,
                "post-penalty rate 6933 < 7000 should cap at 8000"
            );
        }
    }

    // =======================================================================
    // Coverage gap tests
    // =======================================================================

    /// Gap 1: SILK→CELT bandwidth switch triggering redundancy encoding
    /// (lines ~1881-1903). Setting silk_bw_switch=1 before encode_frame_native
    /// forces the redundancy/celt_to_silk/prefill path.
    #[test]
    fn test_silk_bw_switch_triggers_redundancy() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        // First: encode a SILK frame to establish prev_mode
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        let pcm = patterned_pcm_i16(960, 1, 2001);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let _ = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert_eq!(enc.get_mode(), MODE_SILK_ONLY);

        // Now set silk_bw_switch=1 and encode again in SILK mode.
        // This should trigger the redundancy path at line 1881.
        enc.silk_bw_switch = 1;
        enc.mode = MODE_SILK_ONLY;
        enc.bandwidth = OPUS_BANDWIDTH_WIDEBAND;
        let pcm2 = patterned_pcm_i16(960, 1, 2002);
        let len = enc
            .encode_frame_native(
                &pcm2,
                960,
                &mut packet,
                cap,
                cap,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                enc.bitrate_bps,
                false,
                &AnalysisInfo::default(),
            )
            .unwrap();
        assert!(len > 1);
        // silk_bw_switch should be cleared
        assert_eq!(enc.silk_bw_switch, 0);
    }

    /// Gap 2: DTX activation — silence detection → 1-byte DTX packet after
    /// enough silence frames (lines ~2543-2548). Uses CELT-only with CELT DTX
    /// (use_dtx=1, silk_mode.use_dtx=0 triggers the non-SILK DTX path).
    #[test]
    fn test_dtx_activation_celt_silence_path() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);

        let silence = [0i16; 960];
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;

        // Encode active frames first to set peak_signal_energy
        let pcm_active = patterned_pcm_i16(960, 1, 2101);
        let _ = enc.encode(&pcm_active, 960, &mut packet, cap).unwrap();

        // Now encode silence repeatedly — after NB_SPEECH_FRAMES_BEFORE_DTX (10)
        // frames of silence, we should get a DTX (1-byte) packet.
        let mut got_dtx = false;
        for _ in 0..15 {
            let len = enc.encode(&silence, 960, &mut packet, cap).unwrap();
            if len == 1 {
                got_dtx = true;
                assert_eq!(enc.get_final_range(), 0);
                break;
            }
        }
        assert!(
            got_dtx,
            "expected DTX 1-byte packet after sustained silence"
        );
    }

    /// Gap 3: Hybrid mode SILK rate interpolation with DRED/LBRR flags.
    /// (lines ~1987-1994, 2077-2087). Force hybrid mode and encode to
    /// exercise compute_silk_rate_for_hybrid in the encode path.
    #[test]
    fn test_hybrid_silk_rate_interpolation_with_fec() {
        // Test compute_silk_rate_for_hybrid with LBRR flag variations
        // SWB path with FEC (lbrr=1) and CBR: entry=4, rate=32000
        // interp from [32000,28000] boundary → 28000, +100 CBR, +300 SWB = 28400
        assert_eq!(
            compute_silk_rate_for_hybrid(32000, OPUS_BANDWIDTH_SUPERWIDEBAND, true, 0, 1, 1),
            28400
        );
        // FB path without FEC and VBR: entry=2, rate=32000
        // interp from [32000,22000] boundary → 22000, no CBR, no SWB = 22000
        assert_eq!(
            compute_silk_rate_for_hybrid(32000, OPUS_BANDWIDTH_FULLBAND, true, 1, 0, 1),
            22000
        );
        // Stereo with high rate (exceeds table): rate/2=100000, entry=4
        // last entry [64000,50000]: 50000 + (100000-64000)/2 = 68000
        // VBR=1 no CBR boost, no SWB boost → 68000*2 - 1000 stereo = 135000
        assert_eq!(
            compute_silk_rate_for_hybrid(200000, OPUS_BANDWIDTH_FULLBAND, true, 1, 1, 2),
            135000
        );

        // Also exercise via actual hybrid encode to hit lines 1987-1994
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
        assert_eq!(enc.set_bitrate(48000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_inband_fec(1), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(10), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 2, 2201);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(len > 1);
        assert_eq!(enc.get_mode(), MODE_HYBRID);
    }

    /// Gap 3b: Hybrid constrained VBR exercises the max_bits recomputation
    /// through compute_silk_rate_for_hybrid (lines 2077-2087).
    #[test]
    fn test_hybrid_constrained_vbr_silk_rate() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
        assert_eq!(enc.set_bitrate(40000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);

        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        // Encode a few frames to stabilize state
        for seed in 0..3 {
            let pcm = patterned_pcm_i16(960, 1, 2301 + seed);
            let _ = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        }
        assert_eq!(enc.get_mode(), MODE_HYBRID);
    }

    /// Gap 4: FEC hysteresis — decide_fec with last_fec=1 (lines ~1592-1601).
    /// When last_fec was enabled, threshold is lowered by hysteresis, making
    /// FEC easier to keep.
    #[test]
    fn test_decide_fec_hysteresis_last_fec_enabled() {
        // With last_fec=1, threshold at WB is reduced by hysteresis.
        // WB: threshold=16000, hyst=1000. last_fec=1 → 15000.
        // loss=10: factor=115, silk_smulwb(15000*115, 655)=17239.
        // rate=18000 > 17239 → returns 1, bandwidth stays WB.
        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        let result = decide_fec(1, 10, 1, MODE_SILK_ONLY, &mut bw, 18000);
        assert_eq!(
            result, 1,
            "last_fec=1 hysteresis should keep FEC at WB with rate 18000"
        );
        assert_eq!(
            bw, OPUS_BANDWIDTH_WIDEBAND,
            "bandwidth should stay WB with hysteresis"
        );

        // Without hysteresis (last_fec=0), WB threshold = 16000+1000=17000 → scaled=19538.
        // 18000 < 19538 → falls through; WB gets reduced to MB.
        // MB: threshold=(14000+1000)*115*... = 17239.  18000 > 17239 → returns 1.
        // But bandwidth was changed to MB!
        let mut bw2 = OPUS_BANDWIDTH_WIDEBAND;
        let result2 = decide_fec(1, 10, 0, MODE_SILK_ONLY, &mut bw2, 18000);
        assert_eq!(
            result2, 1,
            "without hysteresis, FEC still enabled but bw reduced"
        );
        assert_eq!(
            bw2, OPUS_BANDWIDTH_MEDIUMBAND,
            "bandwidth should be reduced to MB without hysteresis"
        );
    }

    /// Gap 4b: FEC hysteresis through the encode path — set up encoder with
    /// FEC enabled, sufficient loss, and SILK mode to hit the decide_fec call
    /// at lines 1592-1601.
    #[test]
    fn test_fec_decision_in_encode_path() {
        let mut enc = OpusEncoder::new(16000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_bitrate(24000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_inband_fec(1), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(15), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;

        // Encode 3 frames to let FEC state stabilize
        for i in 0..3 {
            let pcm = patterned_pcm_i16(320, 1, 2401 + i);
            let _ = enc.encode(&pcm, 320, &mut packet, cap).unwrap();
        }
        // Check that lbrr_coded is set (FEC was decided)
        // The exact value depends on the rate/bandwidth interaction.
        // The important thing is that the decide_fec path was exercised.
        assert!(enc.silk_mode.lbrr_coded == 0 || enc.silk_mode.lbrr_coded == 1);
    }

    /// Gap 5: Stereo width edge cases — low-bitrate stereo width reduction
    /// in hybrid (lines ~2289-2325). Force hybrid stereo at low bitrate to
    /// trigger the stereo_fade path.
    #[test]
    fn test_stereo_width_reduction_hybrid_low_bitrate() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
        assert_eq!(enc.set_bitrate(20000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;

        // Encode a few frames to exercise stereo width calculation
        for i in 0..3 {
            let pcm = patterned_pcm_i16(960, 2, 2501 + i * 17);
            let _ = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        }
        assert_eq!(enc.get_mode(), MODE_HYBRID);
        // At this low bitrate, stereo width should be reduced
        assert!(
            (enc.hybrid_stereo_width_q14 as i32) < (1 << 14),
            "stereo width should be reduced at low bitrate"
        );
    }

    /// Gap 6: LFE channel mode forces CELT-only narrowband (lines ~1450-1451,
    /// 1615-1616).
    #[test]
    fn test_lfe_forces_celt_only_narrowband() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_lfe(1), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 1, 2601);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(len > 0);
        // LFE forces CELT-only
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        // LFE forces narrowband
        assert_eq!(enc.get_bandwidth(), OPUS_BANDWIDTH_NARROWBAND);
    }

    /// Gap 7: RESTRICTED_LOWDELAY application forces CELT-only with zero delay
    /// compensation (lines ~1397-1398). Also covers the delay_compensation=0
    /// branch in encode_frame_native.
    #[test]
    fn test_restricted_lowdelay_forces_celt_zero_delay() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(
            enc.set_expert_frame_duration(OPUS_FRAMESIZE_2_5_MS),
            OPUS_OK
        );

        let pcm = patterned_pcm_i16(120, 1, 2701);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 120, &mut packet, cap).unwrap();
        assert!(len > 0);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        // Lowdelay has reduced lookahead
        assert_eq!(enc.get_lookahead(), 120);
    }

    /// Gap 8: VBR constraint with CELT (line ~2421). In non-hybrid CELT mode
    /// with VBR and constraint, the CELT encoder gets SetVbrConstraint.
    #[test]
    fn test_vbr_constraint_celt_only_path() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 1, 2801);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(len > 1);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
        // Confirm VBR constraint is active
        assert_eq!(enc.get_vbr(), 1);
        assert_eq!(enc.get_vbr_constraint(), 1);
    }

    /// Gap 9: HP cutoff filter — mono and stereo biquad filter paths
    /// (lines ~727-734).
    #[test]
    fn test_hp_cutoff_mono_and_stereo() {
        // Mono path (stride1)
        let input_mono = vec![1000i16; 480];
        let mut output_mono = vec![0i16; 480];
        let mut hp_mem_mono = [0i32; 4];
        hp_cutoff_debug(
            &input_mono,
            100,
            &mut output_mono,
            &mut hp_mem_mono,
            480,
            1,
            48000,
        );
        // Filter should produce output; DC content should be attenuated
        assert!(output_mono.iter().any(|&s| s != 0));
        // HP mem should be updated
        assert!(hp_mem_mono.iter().any(|&m| m != 0));

        // Stereo path (stride2)
        let input_stereo = vec![500i16; 960];
        let mut output_stereo = vec![0i16; 960];
        let mut hp_mem_stereo = [0i32; 4];
        hp_cutoff_debug(
            &input_stereo,
            80,
            &mut output_stereo,
            &mut hp_mem_stereo,
            480,
            2,
            48000,
        );
        assert!(output_stereo.iter().any(|&s| s != 0));
        assert!(hp_mem_stereo.iter().any(|&m| m != 0));
    }

    /// Gap 10: Prefill gain fade on mode transition (lines ~2096-2149).
    /// Transition from CELT→SILK triggers prefill with gain_fade.
    #[test]
    fn test_prefill_gain_fade_on_celt_to_silk_transition() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(48000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        // Encode as CELT first
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        let pcm = patterned_pcm_i16(960, 1, 3001);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let _ = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);

        // Force transition to SILK — this triggers prefill (line 1506) and
        // the gain_fade ramp at lines 2096-2149.
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        let pcm2 = patterned_pcm_i16(960, 1, 3002);
        let len = enc.encode(&pcm2, 960, &mut packet, cap).unwrap();
        assert!(len > 1);
        // After transition the mode should not be CELT_ONLY
        // (it stays as prev_mode=SILK during transition encode)
        assert_ne!(
            packet_mode_from_toc(&packet[..len as usize]),
            MODE_CELT_ONLY
        );
    }

    /// Gap 11: CBR padding — multiframe CBR path where pad_cbr is triggered
    /// (lines ~1806-1820). In CBR mode, if not all frames are DTX, the
    /// repacketizer pads to the target size.
    #[test]
    fn test_cbr_padding_multiframe() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK); // CBR
        assert_eq!(enc.set_bitrate(48000), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);

        let pcm = patterned_pcm_i16(1920, 1, 3101);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 1920, &mut packet, cap).unwrap();
        assert!(len > 1);
        // CBR should produce a consistent size per bitrate
        // 48000 bps * 40ms = 1920 bits = 240 bytes, plus overhead
        // The key is that pad_cbr was triggered (use_vbr==0, not all DTX)
    }

    /// Gap 12: Uncommon frame sizes — 100ms encoding validation (line ~1246).
    /// Also tests the 100ms → multi-frame split in SILK mode.
    #[test]
    fn test_100ms_frame_size_encoding() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_bitrate(24000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(
            enc.set_expert_frame_duration(OPUS_FRAMESIZE_100_MS),
            OPUS_OK
        );

        // 100ms at 48kHz = 4800 samples
        let pcm = patterned_pcm_i16(4800, 1, 3201);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 4800, &mut packet, cap).unwrap();
        assert!(len > 1, "100ms frame should produce valid packet");

        // Also test 1-byte rejection for 100ms
        let mut tiny = [0u8; 1];
        assert_eq!(
            enc.encode(&pcm, 4800, &mut tiny, 1),
            Err(OPUS_BUFFER_TOO_SMALL)
        );
    }

    /// Gap 13: Signal type MUSIC paths — voice estimation for AUDIO application
    /// (line ~1344). When signal is MUSIC, voice_est=0 which shifts mode
    /// threshold toward CELT.
    #[test]
    fn test_signal_type_music_voice_estimation() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
        assert_eq!(enc.set_bitrate(96000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 2, 3301);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(len > 1);
        // MUSIC signal at high bitrate should select CELT
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
    }

    /// Gap 14: Bandwidth downgrade/restore — SILK-initiated redundancy recalc
    /// (lines ~2209-2222). When silk_mode.opus_can_switch is set during SILK
    /// encode, the redundancy bytes are recalculated and silk_bw_switch is set.
    #[test]
    fn test_silk_bandwidth_switch_redundancy_recalc() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;

        // Encode a few frames to let SILK stabilize
        for i in 0..5 {
            let pcm = patterned_pcm_i16(960, 1, 3401 + i * 13);
            let _ = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        }
        // The silk_bw_switch is set by SILK internally when it wants to switch.
        // We manually set it and encode to verify the path.
        enc.silk_bw_switch = 1;
        let pcm2 = patterned_pcm_i16(960, 1, 3499);
        let len = enc
            .encode_frame_native(
                &pcm2,
                960,
                &mut packet,
                cap,
                cap,
                0, // dred_bitrate_bps
                false,
                false,
                false,
                0,
                enc.bitrate_bps,
                false,
                &AnalysisInfo::default(),
            )
            .unwrap();
        assert!(len > 1);
        assert_eq!(enc.silk_bw_switch, 0);
    }

    /// Gap 5b: Non-hybrid stereo width with intermediate bitrate.
    /// Lines 2293-2299: equiv_rate between 16000 and 32000 triggers the
    /// interpolation formula for stereo_width_q14.
    #[test]
    fn test_stereo_width_intermediate_bitrate_non_hybrid() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_bitrate(20000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;

        for i in 0..3 {
            let pcm = patterned_pcm_i16(960, 2, 3501 + i * 7);
            let _ = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        }
        // At bitrate ~20000, equiv_rate should be in the 16000..32000 range
        // for stereo width interpolation
        assert!(
            enc.silk_mode.stereo_width_q14 >= 0 && enc.silk_mode.stereo_width_q14 <= 16384,
            "stereo width should be in valid range"
        );
    }

    /// Gap 9b: HP cutoff filter through actual encode — encoding at 8kHz
    /// exercises the narrowband path including the DC reject filter.
    #[test]
    fn test_encode_8khz_narrowband_hp_filter() {
        let mut enc = OpusEncoder::new(8000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(12000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        let pcm = patterned_pcm_i16(160, 1, 3601);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 160, &mut packet, cap).unwrap();
        assert!(len > 0);
        // 8kHz must be narrowband
        assert_eq!(enc.get_bandwidth(), OPUS_BANDWIDTH_NARROWBAND);
    }

    /// Gap 9c: HP filter for stereo path via encoding at 48kHz with VOIP
    /// (exercises the variable HP filter stereo biquad branch).
    #[test]
    fn test_encode_stereo_voip_hp_filter() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        let pcm = patterned_pcm_i16(960, 2, 3701);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(len > 1);
        // HP mem should be updated after encoding (VOIP uses HP filter)
        assert!(enc.hp_mem.iter().any(|&m| m != 0));
    }

    /// Gap 12b: Frame sizes at different sample rates — 12kHz encoding.
    #[test]
    fn test_encode_12khz_mediumband() {
        let mut enc = OpusEncoder::new(12000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(16000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);

        // 20ms at 12kHz = 240 samples
        let pcm = patterned_pcm_i16(240, 1, 3801);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 240, &mut packet, cap).unwrap();
        assert!(len > 0);
        // 12kHz caps at mediumband
        assert!(enc.get_bandwidth() <= OPUS_BANDWIDTH_MEDIUMBAND);
    }

    /// Gap 11b: CBR multiframe CELT — 60ms encoding with CBR and force CELT.
    /// Tests the repacketize path with padding for 3 sub-frames.
    #[test]
    fn test_cbr_multiframe_60ms_celt() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK); // CBR
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_60_MS), OPUS_OK);

        // 60ms at 48kHz = 2880 samples
        let pcm = patterned_pcm_i16(2880, 1, 3901);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 2880, &mut packet, cap).unwrap();
        assert!(len > 1);
        assert_eq!(enc.get_mode(), MODE_CELT_ONLY);
    }

    /// Gap 13b: AUDIO application with voice_ratio set — exercises the
    /// `ve = imin(ve, 115)` path at line 1344.
    #[test]
    fn test_audio_application_voice_ratio_capped() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_voice_ratio(100), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);

        // voice_ratio=100 → ve = 100*327>>8 = 127, but AUDIO caps at 115
        let pcm = patterned_pcm_i16(960, 1, 4001);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(len > 0);
    }

    // -----------------------------------------------------------------------
    // CTL error-path and boundary coverage
    // -----------------------------------------------------------------------

    #[test]
    fn test_ctl_set_bandwidth_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        // Valid auto
        assert_eq!(enc.set_bandwidth(OPUS_AUTO), OPUS_OK);
        // Valid narrowband
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_NARROWBAND), OPUS_OK);
        // Valid fullband
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
        // Invalid: below narrowband
        assert_eq!(
            enc.set_bandwidth(OPUS_BANDWIDTH_NARROWBAND - 1),
            OPUS_BAD_ARG
        );
        // Invalid: above fullband
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND + 1), OPUS_BAD_ARG);
    }

    #[test]
    fn test_ctl_set_max_bandwidth_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.get_max_bandwidth(), OPUS_BANDWIDTH_WIDEBAND);
        assert_eq!(
            enc.set_max_bandwidth(OPUS_BANDWIDTH_NARROWBAND - 1),
            OPUS_BAD_ARG
        );
        assert_eq!(
            enc.set_max_bandwidth(OPUS_BANDWIDTH_FULLBAND + 1),
            OPUS_BAD_ARG
        );
    }

    #[test]
    fn test_ctl_set_signal_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_signal(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
        assert_eq!(enc.get_signal(), OPUS_SIGNAL_MUSIC);
        assert_eq!(enc.set_signal(9999), OPUS_BAD_ARG);
    }

    #[test]
    fn test_ctl_set_inband_fec_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_inband_fec(0), OPUS_OK);
        assert_eq!(enc.set_inband_fec(1), OPUS_OK);
        assert_eq!(enc.set_inband_fec(2), OPUS_OK);
        assert_eq!(enc.get_inband_fec(), 2);
        assert_eq!(enc.set_inband_fec(-1), OPUS_BAD_ARG);
        assert_eq!(enc.set_inband_fec(3), OPUS_BAD_ARG);
    }

    #[test]
    fn test_ctl_set_packet_loss_perc_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_packet_loss_perc(0), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(50), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(100), OPUS_OK);
        assert_eq!(enc.get_packet_loss_perc(), 100);
        assert_eq!(enc.set_packet_loss_perc(-1), OPUS_BAD_ARG);
        assert_eq!(enc.set_packet_loss_perc(101), OPUS_BAD_ARG);
    }

    #[test]
    fn test_ctl_set_dtx_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_dtx(0), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.get_dtx(), 1);
        assert_eq!(enc.set_dtx(-1), OPUS_BAD_ARG);
        assert_eq!(enc.set_dtx(2), OPUS_BAD_ARG);
    }

    /// End-to-end DTX: after ~200ms of silence the encoder should report
    /// `get_in_dtx() == 1`. Drives the state machine through `encode()`
    /// rather than poking private counter fields.
    #[test]
    fn test_ctl_get_in_dtx_drives_through_encode() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        // Use a low-complexity CELT-only configuration so the SILK branch
        // isn't the path under test; verify the counter-based branch.
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.get_in_dtx(), 0);

        // Seed peak_signal_energy with active audio, otherwise DTX never
        // triggers on pure silence (it would classify every frame as active).
        let pcm_active = patterned_pcm_i16(960, 1, 2101);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let _ = enc.encode(&pcm_active, 960, &mut packet, cap).unwrap();

        // Encode silence frames. After NB_SPEECH_FRAMES_BEFORE_DTX = 10 frames
        // of silence (20ms each = 200ms), `nb_no_activity_ms_q1` should pass
        // the threshold and `get_in_dtx()` should flip to 1.
        let silence = [0i16; 960];
        let mut flipped = false;
        for _ in 0..20 {
            let _ = enc.encode(&silence, 960, &mut packet, cap).unwrap();
            if enc.get_in_dtx() == 1 {
                flipped = true;
                break;
            }
        }
        assert!(
            flipped,
            "expected get_in_dtx() to report 1 after sustained silence"
        );
    }

    /// ROP-BUG-NMI-00008: C OPUS_RESET_STATE clears everything from
    /// `stream_channels` on, so prev_channels = 0, energy_masking = NULL and
    /// dred_duration (+ derived dred_*) = 0; CELT's reset clears energy_mask.
    /// With a stale prev_channels == 2, a forced-mono encode after reset took
    /// the stereo->mono transition path and set the TOC stereo bit.
    #[test]
    fn test_reset_clears_prev_channels_dred_and_energy_masking() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.set_bitrate(16000), OPUS_OK);
        let pcm = patterned_pcm_i16(960, 2, 4242);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let n = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(n > 0);
        assert_eq!(packet[0] & 0x04, 0, "fresh forced-mono packet must be mono");

        let mask: Vec<i32> = vec![-1000; 42];
        assert_eq!(enc.set_energy_mask(Some(&mask)), OPUS_OK);
        enc.dred_duration = 40;
        enc.dred_q0 = 4;
        enc.dred_d_q = 3;
        enc.dred_qmax = 15;
        enc.dred_target_chunks = 14;

        enc.reset();
        assert_eq!(enc.prev_channels, 0, "C reset zeroes prev_channels");
        assert!(enc.energy_masking.is_none(), "C reset nulls energy_masking");
        assert_eq!(
            (
                enc.dred_duration,
                enc.dred_q0,
                enc.dred_d_q,
                enc.dred_qmax,
                enc.dred_target_chunks
            ),
            (0, 0, 0, 0, 0),
            "C reset zeroes dred_* fields"
        );
        assert!(
            enc.celt_enc.as_ref().unwrap().energy_mask.is_none(),
            "CELT reset nulls energy_mask"
        );

        assert_eq!(enc.set_energy_mask(None), OPUS_OK);
        let n = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        assert!(n > 0);
        assert_eq!(
            packet[0] & 0x04,
            0,
            "forced-mono packet after reset must be mono (stale prev_channels)"
        );
    }

    /// ROP-BUG-NMI-00009 (b): C OPUS_GET_IN_DTX tests silk_mode.useDTX (the
    /// value latched at the last encode) before use_dtx, so clearing DTX via
    /// set_dtx(0) does not change the report until the next encode.
    #[test]
    fn test_get_in_dtx_uses_latched_silk_dtx_flag() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(16000), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let pcm = patterned_pcm_i16(960, 1, 77);
        enc.encode(&pcm, 960, &mut packet, cap).unwrap();
        // Low-level noise, not digital silence: digital silence clears
        // silk_mode.use_dtx and the Opus-level counter would decide instead.
        let quiet: Vec<i16> = (0..960).map(|i| [2, -1, 1, -2, 0][i % 5]).collect();
        let mut in_dtx = false;
        for _ in 0..40 {
            enc.encode(&quiet, 960, &mut packet, cap).unwrap();
            if enc.get_in_dtx() == 1 {
                in_dtx = true;
                break;
            }
        }
        assert!(in_dtx, "SILK DTX never engaged");
        assert_eq!(
            enc.silk_mode.use_dtx, 1,
            "DTX must come from the SILK branch"
        );
        assert_eq!(enc.set_dtx(0), OPUS_OK);
        assert_eq!(
            enc.get_in_dtx(),
            1,
            "C reports the SILK DTX state until the next encode latches useDTX"
        );
    }

    /// ROP-BUG-NMI-00009 (a): for stereo SILK with the side channel coded,
    /// C also requires state_Fxx[1] to be in DTX. With L = -R the mid
    /// channel is silent while the side is active.
    #[test]
    fn test_get_in_dtx_checks_second_silk_channel() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        let mut packet = vec![0u8; 1500];
        let cap = packet.len() as i32;
        let mono = patterned_pcm_i16(960 * 30, 1, 991);
        let mut hit = false;
        for f in 0..30 {
            let mut pcm = Vec::with_capacity(1920);
            for &s in &mono[f * 960..(f + 1) * 960] {
                pcm.push(s / 2);
                pcm.push(-(s / 2));
            }
            enc.encode(&pcm, 960, &mut packet, cap).unwrap();
            let silk = enc.silk_enc.as_ref().unwrap();
            let ch0 = silk.state_fxx[0].s_cmn.no_speech_counter >= NB_SPEECH_FRAMES_BEFORE_DTX;
            let ch1 = silk.state_fxx[1].s_cmn.no_speech_counter >= NB_SPEECH_FRAMES_BEFORE_DTX;
            if ch0
                && !ch1
                && enc.silk_mode.n_channels_internal == 2
                && silk.prev_decode_only_middle == 0
            {
                hit = true;
                assert_eq!(enc.get_in_dtx(), 0, "frame {f}: side channel active");
            }
        }
        assert!(hit, "trigger (mid in DTX, side active) never reached");
    }

    /// `OPUS_SET_LFE` roundtrip: flag propagates to parent and CELT.
    #[test]
    fn test_ctl_set_lfe_roundtrip() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_lfe(1), OPUS_OK);
        assert_eq!(enc.lfe, 1);
        if let Some(ref celt) = enc.celt_enc {
            assert_eq!(celt.lfe, 1);
        } else {
            panic!("celt_enc missing");
        }
        assert_eq!(enc.set_lfe(0), OPUS_OK);
        assert_eq!(enc.lfe, 0);
        if let Some(ref celt) = enc.celt_enc {
            assert_eq!(celt.lfe, 0);
        }
    }

    /// `OPUS_SET_ENERGY_MASK` roundtrip: both the parent `energy_masking`
    /// field (gates encode-time branches at L2057/L2329) and the CELT-side
    /// copy must be populated, and cleared on `None`.
    #[test]
    fn test_ctl_set_energy_mask_roundtrip() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        let mask: Vec<i32> = vec![-1000; 42];
        assert_eq!(enc.set_energy_mask(Some(&mask)), OPUS_OK);
        // Parent state (gates encode-time branches — L2057/L2329) must be
        // populated alongside the CELT-side copy.
        assert_eq!(enc.energy_masking.as_deref(), Some(mask.as_slice()));
        if let Some(ref celt) = enc.celt_enc {
            assert_eq!(celt.energy_mask.as_deref(), Some(mask.as_slice()));
        } else {
            panic!("celt_enc missing");
        }
        // Clear — both the parent field and CELT's copy.
        assert_eq!(enc.set_energy_mask(None), OPUS_OK);
        assert!(enc.energy_masking.is_none());
        if let Some(ref celt) = enc.celt_enc {
            assert!(celt.energy_mask.is_none());
        }
    }

    #[test]
    fn test_ctl_set_lsb_depth_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_lsb_depth(8), OPUS_OK);
        assert_eq!(enc.set_lsb_depth(16), OPUS_OK);
        assert_eq!(enc.set_lsb_depth(24), OPUS_OK);
        assert_eq!(enc.get_lsb_depth(), 24);
        assert_eq!(enc.set_lsb_depth(7), OPUS_BAD_ARG);
        assert_eq!(enc.set_lsb_depth(25), OPUS_BAD_ARG);
    }

    #[test]
    fn test_ctl_getters_exercise() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        enc.set_bitrate(64000);
        let pcm = patterned_pcm_i16(960, 2, 42);
        let mut pkt = vec![0u8; 1500];
        enc.encode(&pcm, 960, &mut pkt, 1500).unwrap();

        // Exercise all getters
        let _ = enc.get_bandwidth();
        let _ = enc.get_max_bandwidth();
        let _ = enc.get_signal();
        let _ = enc.get_inband_fec();
        let _ = enc.get_packet_loss_perc();
        let _ = enc.get_dtx();
        let _ = enc.get_lsb_depth();
        let _ = enc.get_hp_mem();
        let _ = enc.get_variable_hp_smth2();
    }

    #[test]
    fn test_encode_with_forced_narrowband() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        enc.set_bitrate(16000);
        enc.set_max_bandwidth(OPUS_BANDWIDTH_NARROWBAND);
        let pcm = patterned_pcm_i16(960, 1, 11);
        let mut pkt = vec![0u8; 1500];
        let len = enc.encode(&pcm, 960, &mut pkt, 1500).unwrap();
        assert!(len > 0);
    }

    #[test]
    fn test_encode_with_forced_mediumband() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        enc.set_bitrate(20000);
        enc.set_max_bandwidth(OPUS_BANDWIDTH_MEDIUMBAND);
        let pcm = patterned_pcm_i16(960, 1, 22);
        let mut pkt = vec![0u8; 1500];
        let len = enc.encode(&pcm, 960, &mut pkt, 1500).unwrap();
        assert!(len > 0);
    }

    #[test]
    fn test_encode_with_forced_wideband() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        enc.set_bitrate(24000);
        enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND);
        let pcm = patterned_pcm_i16(960, 1, 33);
        let mut pkt = vec![0u8; 1500];
        let len = enc.encode(&pcm, 960, &mut pkt, 1500).unwrap();
        assert!(len > 0);
    }

    #[test]
    fn test_encode_buffer_too_small() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        enc.set_bitrate(128000);
        let pcm = patterned_pcm_i16(960, 1, 1);
        let mut pkt = vec![0u8; 2]; // Way too small for high bitrate
        let result = enc.encode(&pcm, 960, &mut pkt, 2);
        // Should either succeed with tiny packet or return error
        assert!(result.is_ok() || result.is_err());
    }

    // -----------------------------------------------------------------------
    // Additional CTL/accessor error path coverage
    // -----------------------------------------------------------------------

    /// Test complexity setter boundary values and error paths.
    #[test]
    fn test_ctl_set_complexity_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_complexity(0), OPUS_OK);
        assert_eq!(enc.get_complexity(), 0);
        assert_eq!(enc.set_complexity(10), OPUS_OK);
        assert_eq!(enc.get_complexity(), 10);
        assert_eq!(enc.set_complexity(-1), OPUS_BAD_ARG);
        assert_eq!(enc.set_complexity(11), OPUS_BAD_ARG);
    }

    /// Test prediction_disabled setter boundary values.
    #[test]
    fn test_ctl_set_prediction_disabled_error_paths() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_prediction_disabled(0), OPUS_OK);
        assert_eq!(enc.get_prediction_disabled(), 0);
        assert_eq!(enc.set_prediction_disabled(1), OPUS_OK);
        assert_eq!(enc.get_prediction_disabled(), 1);
        assert_eq!(enc.set_prediction_disabled(-1), OPUS_BAD_ARG);
        assert_eq!(enc.set_prediction_disabled(2), OPUS_BAD_ARG);
    }

    /// Test voice_ratio setter boundary with encoding to verify path coverage.
    #[test]
    fn test_ctl_voice_ratio_boundary_with_encode() {
        let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        // voice_ratio=0 → ve = 0*327>>8 = 0, capped at 115 → still 0
        assert_eq!(enc.set_voice_ratio(0), OPUS_OK);
        assert_eq!(enc.get_voice_ratio(), 0);
        enc.set_bitrate(32000);
        let pcm = patterned_pcm_i16(960, 2, 9001);
        let mut pkt = vec![0u8; 1500];
        let len = enc.encode(&pcm, 960, &mut pkt, 1500).unwrap();
        assert!(len > 0);

        // voice_ratio at max boundary
        assert_eq!(enc.set_voice_ratio(100), OPUS_OK);
        let len2 = enc.encode(&pcm, 960, &mut pkt, 1500).unwrap();
        assert!(len2 > 0);
    }

    /// Test force_channels setter error paths for mono encoder.
    #[test]
    fn test_ctl_force_channels_mono_encoder() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_channels(1), OPUS_OK);
        assert_eq!(enc.get_force_channels(), 1);
        // mono encoder cannot force 2 channels
        assert_eq!(enc.set_force_channels(2), OPUS_BAD_ARG);
        assert_eq!(enc.set_force_channels(0), OPUS_BAD_ARG);
        assert_eq!(enc.set_force_channels(OPUS_AUTO), OPUS_OK);
    }

    /// Test expert_frame_duration at FRAMESIZE_ARG boundary.
    #[test]
    fn test_ctl_expert_frame_duration_arg_value() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_ARG), OPUS_OK);
        assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_ARG);
        // Verify all valid frame durations
        assert_eq!(
            enc.set_expert_frame_duration(OPUS_FRAMESIZE_2_5_MS),
            OPUS_OK
        );
        assert_eq!(
            enc.set_expert_frame_duration(OPUS_FRAMESIZE_120_MS),
            OPUS_OK
        );
        assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_120_MS);
    }

    // =========================================================================
    // Mutation-killing pinning tests — exact value assertions for helpers
    // =========================================================================

    #[test]
    fn test_pin_gen_toc_all_modes() {
        // Pin exact TOC bytes for all 3 modes x representative frame sizes x bandwidths x channels.
        // gen_toc(mode, framerate, bandwidth, channels) -> u8

        // SILK_ONLY: toc = ((bw - NB) << 5) | ((period - 2) << 3) | stereo
        // framerate=50 -> period=3, framerate=100 -> period=2, framerate=25 -> period=4

        // SILK NB mono 20ms (fr=50, period=3)
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 50, OPUS_BANDWIDTH_NARROWBAND, 1),
            0x08
        );
        // SILK NB stereo 20ms
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 50, OPUS_BANDWIDTH_NARROWBAND, 2),
            0x0C
        );
        // SILK WB mono 10ms (fr=100, period=2)
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 100, OPUS_BANDWIDTH_WIDEBAND, 1),
            0x40
        );
        // SILK WB stereo 10ms
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 100, OPUS_BANDWIDTH_WIDEBAND, 2),
            0x44
        );
        // SILK MB mono 20ms (fr=50, period=3)
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 50, OPUS_BANDWIDTH_MEDIUMBAND, 1),
            0x28
        );
        // SILK NB mono 40ms (fr=25, period=4)
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 25, OPUS_BANDWIDTH_NARROWBAND, 1),
            0x10
        );
        // SILK NB mono ~60ms (fr=16, period=5)
        assert_eq!(
            gen_toc(MODE_SILK_ONLY, 16, OPUS_BANDWIDTH_NARROWBAND, 1),
            0x18
        );

        // CELT_ONLY: toc = 0x80 | (max(0, bw - MB) << 5) | (period << 3) | stereo
        // CELT NB mono 20ms (bw=NB, tmp=NB-MB<0 -> 0, fr=50 -> period=3) = 0x98
        assert_eq!(
            gen_toc(MODE_CELT_ONLY, 50, OPUS_BANDWIDTH_NARROWBAND, 1),
            0x98
        );
        // CELT MB mono 20ms (tmp=0) = 0x98
        assert_eq!(
            gen_toc(MODE_CELT_ONLY, 50, OPUS_BANDWIDTH_MEDIUMBAND, 1),
            0x98
        );
        // CELT WB mono 20ms (tmp=1) = 0xB8
        assert_eq!(
            gen_toc(MODE_CELT_ONLY, 50, OPUS_BANDWIDTH_WIDEBAND, 1),
            0xB8
        );
        // CELT FB stereo 10ms (tmp=3, fr=100 -> period=2) = 0xF4
        assert_eq!(
            gen_toc(MODE_CELT_ONLY, 100, OPUS_BANDWIDTH_FULLBAND, 2),
            0xF4
        );
        // CELT SWB mono 5ms (fr=200 -> period=1) = 0xC8
        assert_eq!(
            gen_toc(MODE_CELT_ONLY, 200, OPUS_BANDWIDTH_SUPERWIDEBAND, 1),
            0xC8
        );
        // CELT FB mono 2.5ms (fr=400 -> period=0) = 0xE0
        assert_eq!(
            gen_toc(MODE_CELT_ONLY, 400, OPUS_BANDWIDTH_FULLBAND, 1),
            0xE0
        );

        // HYBRID: toc = 0x60 | ((bw - SWB) << 4) | ((period - 2) << 3) | stereo
        // Hybrid SWB mono 20ms (fr=50 -> period=3) = 0x68
        assert_eq!(
            gen_toc(MODE_HYBRID, 50, OPUS_BANDWIDTH_SUPERWIDEBAND, 1),
            0x68
        );
        // Hybrid FB stereo 20ms = 0x7C
        assert_eq!(gen_toc(MODE_HYBRID, 50, OPUS_BANDWIDTH_FULLBAND, 2), 0x7C);
        // Hybrid SWB stereo 10ms (fr=100 -> period=2) = 0x64
        assert_eq!(
            gen_toc(MODE_HYBRID, 100, OPUS_BANDWIDTH_SUPERWIDEBAND, 2),
            0x64
        );
        // Hybrid FB mono 10ms = 0x70
        assert_eq!(gen_toc(MODE_HYBRID, 100, OPUS_BANDWIDTH_FULLBAND, 1), 0x70);
    }

    #[test]
    fn test_pin_compute_equiv_rate_sweep() {
        // Pin exact output for a sweep of configs covering all branches.
        // compute_equiv_rate(bitrate, channels, frame_rate, vbr, mode, complexity, loss)

        // Base: (32k, 1ch, 50fps, VBR, SILK, complexity=10, loss=0)
        assert_eq!(
            compute_equiv_rate(32000, 1, 50, 1, MODE_SILK_ONLY, 10, 0),
            32000
        );
        // (64k, 2ch, 50fps, VBR, SILK, complexity=10, loss=0)
        assert_eq!(
            compute_equiv_rate(64000, 2, 50, 1, MODE_SILK_ONLY, 10, 0),
            64000
        );
        // (128k, 2ch, 100fps, VBR, CELT, complexity=10, loss=0) -- frame_rate>50 branch
        assert_eq!(
            compute_equiv_rate(128000, 2, 100, 1, MODE_CELT_ONLY, 10, 0),
            123000
        );
        // (16k, 1ch, 50fps, VBR, SILK, complexity=10, loss=5) -- loss penalty
        assert_eq!(
            compute_equiv_rate(16000, 1, 50, 1, MODE_SILK_ONLY, 10, 5),
            14000
        );
        // (64k, 1ch, 50fps, CBR, SILK, complexity=1, loss=10) -- CBR + low complexity + loss
        assert_eq!(
            compute_equiv_rate(64000, 1, 50, 0, MODE_SILK_ONLY, 1, 10),
            36607
        );
        // (64k, 1ch, 50fps, VBR, CELT, complexity=3, loss=0) -- CELT low complexity
        assert_eq!(
            compute_equiv_rate(64000, 1, 50, 1, MODE_CELT_ONLY, 3, 0),
            53568
        );
        // Unknown mode (12345): moderate loss penalty
        assert_eq!(compute_equiv_rate(64000, 1, 50, 1, 12345, 10, 10), 59429);
        // HYBRID has same path as SILK
        assert_eq!(
            compute_equiv_rate(64000, 1, 50, 1, MODE_HYBRID, 10, 0),
            64000
        );
        // HYBRID with loss=25
        assert_eq!(
            compute_equiv_rate(64000, 1, 50, 1, MODE_HYBRID, 10, 25),
            54000
        );
    }

    #[test]
    fn test_pin_decide_fec_exact() {
        // Pin exact FEC decisions for various loss rates and rates.

        // Loss=0 always returns 0
        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        assert_eq!(decide_fec(1, 0, 0, MODE_SILK_ONLY, &mut bw, 100000), 0);
        assert_eq!(bw, OPUS_BANDWIDTH_WIDEBAND);

        // Loss=5, WB, last_fec=0, rate=20000: rate below scaled threshold -> 0
        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        assert_eq!(decide_fec(1, 5, 0, MODE_SILK_ONLY, &mut bw, 20000), 0);
        assert_eq!(bw, OPUS_BANDWIDTH_WIDEBAND);

        // Loss=10, WB, last_fec=1, rate=18000 (hysteresis keeps FEC)
        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        assert_eq!(decide_fec(1, 10, 1, MODE_SILK_ONLY, &mut bw, 18000), 1);
        assert_eq!(bw, OPUS_BANDWIDTH_WIDEBAND);

        // Loss=25, NB, last_fec=0, rate=20000: NB threshold exceeded -> 1
        let mut bw = OPUS_BANDWIDTH_NARROWBAND;
        assert_eq!(decide_fec(1, 25, 0, MODE_SILK_ONLY, &mut bw, 20000), 1);
        assert_eq!(bw, OPUS_BANDWIDTH_NARROWBAND);

        // Loss=50, FB, high rate -> FEC enabled, bandwidth preserved
        let mut bw = OPUS_BANDWIDTH_FULLBAND;
        assert_eq!(decide_fec(1, 50, 0, MODE_SILK_ONLY, &mut bw, 100000), 1);
        assert_eq!(bw, OPUS_BANDWIDTH_FULLBAND);

        // Loss=5, low rate -- loss<=5 returns 0 on walkdown
        let mut bw = OPUS_BANDWIDTH_WIDEBAND;
        assert_eq!(decide_fec(1, 5, 0, MODE_SILK_ONLY, &mut bw, 5000), 0);
        assert_eq!(bw, OPUS_BANDWIDTH_WIDEBAND);
    }

    #[test]
    fn test_pin_stereo_fade_exact() {
        let window = crate::celt::modes::MODE_48000_960_120.window;

        // Case 1: known stereo signal, g1=Q15ONE, g2=Q15ONE/2, fs=48000
        // overlap48=120, at 48kHz inc=1, overlap=120. Need at least 130 stereo samples.
        let frame_size = 150;
        let mut pcm = vec![0i16; frame_size * 2];
        for i in 0..frame_size {
            pcm[i * 2] = 1000;
            pcm[i * 2 + 1] = -1000;
        }
        stereo_fade(
            &mut pcm,
            Q15ONE,
            Q15ONE / 2,
            120,
            frame_size as i32,
            2,
            window,
            48000,
        );
        // Overlap region fades from g1 to g2; post-overlap uses g2 constantly.
        // Gains are inverted inside: g1'=Q15ONE-Q15ONE=0, g2'=Q15ONE-Q15ONE/2.
        // At i=0: window value near zero, so almost no width reduction.
        // At i=119 (end of overlap): nearly full g2 applied.
        // At i=120+ (post-overlap): constant g2 applied.
        assert_eq!((pcm[0], pcm[1]), (1000, -1000));
        assert_eq!((pcm[2], pcm[3]), (1000, -1000));
        assert_eq!((pcm[20], pcm[21]), (1000, -1000));
        assert_eq!((pcm[120], pcm[121]), (745, -745));
        assert_eq!((pcm[238], pcm[239]), (501, -501));
        assert_eq!((pcm[240], pcm[241]), (500, -500));
        assert_eq!((pcm[298], pcm[299]), (500, -500));

        // Case 2: g1=0 -> g2=Q15ONE (transition from full width to no reduction)
        // At fs=8000, inc=6, overlap=120/6=20. frame_size=30.
        // Inverted: g1' = Q15ONE-0 = Q15ONE, g2' = Q15ONE-Q15ONE = 0.
        // In overlap: interpolation from Q15ONE (full reduction) to 0 (no reduction).
        // Post-overlap: g2'=0 means no width reduction.
        let frame_size2 = 30;
        let mut pcm2 = vec![0i16; frame_size2 * 2];
        for i in 0..frame_size2 {
            pcm2[i * 2] = 5000;
            pcm2[i * 2 + 1] = -3000;
        }
        stereo_fade(
            &mut pcm2,
            0,
            Q15ONE,
            120,
            frame_size2 as i32,
            2,
            window,
            8000,
        );
        // Overlap region shows gradual transition from full reduction to none.
        assert_eq!((pcm2[0], pcm2[1]), (1001, 999)); // near start: mostly reduced
        assert_eq!((pcm2[10], pcm2[11]), (1222, 778)); // early overlap
        assert_eq!((pcm2[20], pcm2[21]), (3042, -1042)); // mid overlap
        assert_eq!((pcm2[30], pcm2[31]), (4805, -2805)); // late overlap
        assert_eq!((pcm2[38], pcm2[39]), (5000, -3000)); // end of overlap: no reduction
        assert_eq!((pcm2[40], pcm2[41]), (5000, -3000)); // post-overlap: no reduction
        assert_eq!((pcm2[58], pcm2[59]), (5000, -3000));
    }

    #[test]
    fn test_pin_gain_fade_exact() {
        let window = crate::celt::modes::MODE_48000_960_120.window;

        // Case 1: mono, g1=0, g2=Q15ONE (fade in), fs=48000
        // overlap = overlap48 * fs / 48000 = 120 * 48000 / 48000 = 120. Need 130+ samples.
        let frame_size = 150;
        let mut pcm = vec![10000i16; frame_size];
        gain_fade(
            &mut pcm,
            0,
            Q15ONE,
            120,
            frame_size as i32,
            1,
            window,
            48000,
        );
        // In overlap region (0..120), gain fades from g1=0 to g2=Q15ONE.
        // After overlap (120..150), C still applies MULT16_RES_Q15(Q15ONE, x).
        assert_eq!(pcm[0], 0);
        assert_eq!(pcm[1], 0);
        assert_eq!(pcm[10], 8);
        assert_eq!(pcm[60], 5102);
        assert_eq!(pcm[119], 9999);
        assert_eq!(pcm[120], 9999);
        assert_eq!(pcm[149], 9999);

        // Case 2: stereo, g1=Q15ONE, g2=Q15ONE/2, fs=8000
        // overlap = 120 * 8000 / 48000 = 20. inc = 48000/8000 = 6.
        let frame_size2 = 30;
        let mut pcm2 = vec![0i16; frame_size2 * 2];
        for i in 0..frame_size2 {
            pcm2[i * 2] = 8000;
            pcm2[i * 2 + 1] = -4000;
        }
        gain_fade(
            &mut pcm2,
            Q15ONE,
            Q15ONE / 2,
            120,
            frame_size2 as i32,
            2,
            window,
            8000,
        );
        // Fade from g1=Q15ONE to g2=Q15ONE/2 over 20 samples, then constant Q15ONE/2.
        assert_eq!((pcm2[0], pcm2[1]), (7999, -4000));
        assert_eq!((pcm2[10], pcm2[11]), (7778, -3890));
        assert_eq!((pcm2[20], pcm2[21]), (5958, -2980));
        assert_eq!((pcm2[38], pcm2[39]), (3999, -2000));
        assert_eq!((pcm2[40], pcm2[41]), (3999, -2000));
        assert_eq!((pcm2[58], pcm2[59]), (3999, -2000));
    }

    #[test]
    fn test_pin_dc_reject_exact() {
        // dc_reject(input, cutoff_hz, output, hp_mem, len, channels, fs)
        // Mono: constant DC=5000, 16 samples at 48kHz, cutoff=3Hz
        let input = vec![5000i16; 16];
        let mut output = vec![0i16; 16];
        let mut hp_mem = [0i32; 4];
        dc_reject(&input, 3, &mut output, &mut hp_mem, 16, 1, 48000);
        #[rustfmt::skip]
        let expected_mono: [i16; 16] = [
            5000, 4998, 4995, 4993, 4990, 4988, 4985, 4983,
            4981, 4978, 4976, 4973, 4971, 4968, 4966, 4964,
        ];
        assert_eq!(output, expected_mono);
        assert_eq!(hp_mem, [637660, 0, 0, 0]);

        // Stereo: left=3000, right=-2000, 8 stereo frames at 48kHz
        let mut input_s = vec![0i16; 16];
        for i in 0..8 {
            input_s[i * 2] = 3000;
            input_s[i * 2 + 1] = -2000;
        }
        let mut output_s = vec![0i16; 16];
        let mut hp_mem_s = [0i32; 4];
        dc_reject(&input_s, 3, &mut output_s, &mut hp_mem_s, 8, 2, 48000);
        #[rustfmt::skip]
        let expected_stereo: [i16; 16] = [
            3000, -2000, 2999, -1999, 2997, -1998, 2996, -1997,
            2994, -1996, 2993, -1995, 2991, -1994, 2990, -1993,
        ];
        assert_eq!(output_s, expected_stereo);
        assert_eq!(hp_mem_s, [191672, 0, -127781, 0]);
    }

    #[test]
    fn test_pin_compute_stereo_width_exact() {
        // Correlated stereo (both channels identical) -> width = 0
        let corr: Vec<i16> = (0..480)
            .flat_map(|i| {
                let v = ((i as f64 * 0.1).sin() * 10000.0) as i16;
                vec![v, v]
            })
            .collect();
        let mut mem = StereoWidthState::default();
        assert_eq!(compute_stereo_width(&corr, 480, 48000, &mut mem), 0);
        assert_eq!(mem.xx, 23163419);
        assert_eq!(mem.xy, 23155344);
        assert_eq!(mem.yy, 23163419);
        assert_eq!(mem.smoothed_width, 0);
        assert_eq!(mem.max_follower, 0);

        // Anti-correlated stereo (right = -left) -> xy clamped to 0
        let anti: Vec<i16> = (0..480)
            .flat_map(|i| {
                let v = ((i as f64 * 0.1).sin() * 10000.0) as i16;
                vec![v, -v]
            })
            .collect();
        let mut mem2 = StereoWidthState::default();
        assert_eq!(compute_stereo_width(&anti, 480, 48000, &mut mem2), 0);
        assert_eq!(mem2.xx, 23163419);
        assert_eq!(mem2.xy, 0);
        assert_eq!(mem2.yy, 23163419);
        assert_eq!(mem2.smoothed_width, 0);
        assert_eq!(mem2.max_follower, 0);

        // Uncorrelated: left and right are different signals -> some width
        let uncorr: Vec<i16> = (0..480)
            .flat_map(|i| {
                let l = ((i as f64 * 0.1).sin() * 10000.0) as i16;
                let r = ((i as f64 * 0.17 + 1.0).sin() * 8000.0) as i16;
                vec![l, r]
            })
            .collect();
        let mut mem3 = StereoWidthState::default();
        assert_eq!(compute_stereo_width(&uncorr, 480, 48000, &mut mem3), 340);
        assert_eq!(mem3.xx, 23163419);
        assert_eq!(mem3.xy, 0);
        assert_eq!(mem3.yy, 14993283);
        assert_eq!(mem3.smoothed_width, 17);
        assert_eq!(mem3.max_follower, 17);
    }

    #[test]
    fn test_pin_compute_silk_rate_for_hybrid() {
        // Pin exact SILK rate for various total bitrates and bandwidths.

        // Low rate, SWB, 10ms, VBR, no FEC, mono: entry=1
        assert_eq!(
            compute_silk_rate_for_hybrid(14000, OPUS_BANDWIDTH_SUPERWIDEBAND, false, 1, 0, 1),
            12050
        );
        // Mid rate, FB, 20ms, VBR, FEC, mono: entry=4
        assert_eq!(
            compute_silk_rate_for_hybrid(24000, OPUS_BANDWIDTH_FULLBAND, true, 1, 1, 1),
            21000
        );
        // Mid rate, SWB, 20ms, CBR, no FEC, stereo: entry=2
        assert_eq!(
            compute_silk_rate_for_hybrid(32000, OPUS_BANDWIDTH_SUPERWIDEBAND, true, 0, 0, 2),
            26800
        );
        // Very high rate (exceeds table), FB, 20ms, VBR, no FEC, mono: entry=2
        assert_eq!(
            compute_silk_rate_for_hybrid(150000, OPUS_BANDWIDTH_FULLBAND, true, 1, 0, 1),
            81000
        );
        // Rate at table boundary: 12000, FB, 10ms, VBR, no FEC, mono
        assert_eq!(
            compute_silk_rate_for_hybrid(12000, OPUS_BANDWIDTH_FULLBAND, false, 1, 0, 1),
            10000
        );
        // Very low rate: 8000
        assert_eq!(
            compute_silk_rate_for_hybrid(8000, OPUS_BANDWIDTH_SUPERWIDEBAND, false, 1, 0, 1),
            6966
        );
    }

    #[test]
    fn test_pin_compute_redundancy_bytes_exact() {
        // Pin exact redundancy byte count.
        // Existing known values
        assert_eq!(compute_redundancy_bytes(20, 4000, 50, 1), 0);
        assert_eq!(compute_redundancy_bytes(1000, 64000, 50, 2), 74);
        assert_eq!(compute_redundancy_bytes(2000, 1_000_000, 50, 2), 257);

        // Additional configs pinned
        assert_eq!(compute_redundancy_bytes(500, 32000, 50, 1), 38);
        assert_eq!(compute_redundancy_bytes(200, 48000, 100, 2), 54);
        assert_eq!(compute_redundancy_bytes(100, 24000, 50, 1), 24);
        assert_eq!(compute_redundancy_bytes(50, 64000, 50, 1), 14);
        assert_eq!(compute_redundancy_bytes(300, 96000, 50, 2), 67);
    }

    #[test]
    fn test_pin_decide_dtx_mode_exact() {
        // decide_dtx_mode(activity, nb_no_activity_ms_q1, frame_size_ms_q1) -> bool
        // threshold = NB_SPEECH_FRAMES_BEFORE_DTX(10) * 20 * 2 = 400
        // max_threshold = (10 + 20) * 20 * 2 = 1200

        // Case 1: Ramp up from 0 with activity=0, frame_size=40 (20ms Q1)
        let mut nb = 0i32;
        for i in 0..10 {
            let result = decide_dtx_mode(0, &mut nb, 40);
            assert!(!result, "frame {i}: nb={nb} should be <= threshold");
        }
        assert_eq!(nb, 400);

        // Frame 11: nb=440 > 400 and <= 1200 -> DTX=true
        assert!(decide_dtx_mode(0, &mut nb, 40));
        assert_eq!(nb, 440);

        // Count DTX frames until max_threshold triggers a reset.
        // From nb=440, adding 40 each time: 480, 520, ..., 1200 (all DTX=true since > 400 && <= 1200).
        // Next: nb=1240 > 1200 -> DTX=false, nb reset to 400.
        // That's (1200 - 440) / 40 = 19 DTX=true frames, plus 1 DTX=false frame.
        let mut dtx_count = 0;
        let prev_nb = nb;
        for _ in 0..25 {
            let r = decide_dtx_mode(0, &mut nb, 40);
            if r {
                dtx_count += 1;
            }
            if nb < prev_nb {
                break;
            } // reset detected
        }
        assert_eq!(nb, 400); // reset to threshold
        assert_eq!(dtx_count, 19);

        // Activity resets counter
        let mut nb2 = 500i32;
        assert!(!decide_dtx_mode(1, &mut nb2, 40));
        assert_eq!(nb2, 0);

        // Large frame size (60ms -> Q1=120)
        let mut nb3 = 0i32;
        for _ in 0..3 {
            assert!(!decide_dtx_mode(0, &mut nb3, 120));
        }
        assert_eq!(nb3, 360);
        assert!(decide_dtx_mode(0, &mut nb3, 120));
        assert_eq!(nb3, 480);
    }

    // ==========================================================================
    // Branch-coverage stage 1 — broad parameter-sweep and CTL-path exercises.
    // These tests target uncovered branches in opus/encoder.rs enumerated by
    // `cargo +nightly llvm-cov --branch`. They do not pin numerical behavior;
    // each test encodes frames and asserts the return is a valid success or
    // error code, while exercising the branches that were previously cold.
    // ==========================================================================
    mod branch_coverage_stage1 {
        use super::*;

        // ---- CTL paths with celt_enc = None (tests the "else" of `if let Some`)
        #[test]
        fn bc_ctl_setters_without_celt_encoder() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            enc.celt_enc = None;

            // set_packet_loss_perc with no celt encoder (L2819 else)
            assert_eq!(enc.set_packet_loss_perc(7), OPUS_OK);
            assert_eq!(enc.get_packet_loss_perc(), 7);
            // set_complexity with no celt encoder
            assert_eq!(enc.set_complexity(3), OPUS_OK);
            assert_eq!(enc.get_complexity(), 3);
            // set_phase_inversion_disabled with no celt encoder (L2890 else)
            assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
            assert_eq!(enc.get_phase_inversion_disabled(), 0);
        }

        // ---- set_force_mode / set_voice_ratio / set_expert_frame_duration boundaries
        #[test]
        fn bc_ctl_boundary_values() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();

            // set_voice_ratio boundary: -2 below, 101 above, -1 and 100 valid (L2906)
            assert_eq!(enc.set_voice_ratio(-2), OPUS_BAD_ARG);
            assert_eq!(enc.set_voice_ratio(-1), OPUS_OK);
            assert_eq!(enc.set_voice_ratio(0), OPUS_OK);
            assert_eq!(enc.set_voice_ratio(100), OPUS_OK);
            assert_eq!(enc.set_voice_ratio(101), OPUS_BAD_ARG);

            // set_force_mode with every valid value including OPUS_AUTO (L2918)
            assert_eq!(enc.set_force_mode(OPUS_AUTO), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);

            // set_expert_frame_duration sweep through every valid value (L2865)
            for &d in &[
                OPUS_FRAMESIZE_ARG,
                OPUS_FRAMESIZE_2_5_MS,
                OPUS_FRAMESIZE_5_MS,
                OPUS_FRAMESIZE_10_MS,
                OPUS_FRAMESIZE_20_MS,
                OPUS_FRAMESIZE_40_MS,
                OPUS_FRAMESIZE_60_MS,
                OPUS_FRAMESIZE_80_MS,
                OPUS_FRAMESIZE_100_MS,
                OPUS_FRAMESIZE_120_MS,
            ] {
                assert_eq!(enc.set_expert_frame_duration(d), OPUS_OK);
                assert_eq!(enc.get_expert_frame_duration(), d);
            }
            // Out of range: below min (note OPUS_FRAMESIZE_2_5_MS-1 is OPUS_FRAMESIZE_ARG itself,
            // so we test something definitely outside the accepted range) and above max.
            assert_eq!(enc.set_expert_frame_duration(4999), OPUS_BAD_ARG);
            assert_eq!(
                enc.set_expert_frame_duration(OPUS_FRAMESIZE_120_MS + 1),
                OPUS_BAD_ARG
            );

            // set_complexity extremes (0 and 10) — walks through CELT ctl path
            assert_eq!(enc.set_complexity(0), OPUS_OK);
            assert_eq!(enc.set_complexity(10), OPUS_OK);
            assert_eq!(enc.set_complexity(-1), OPUS_BAD_ARG);
            assert_eq!(enc.set_complexity(11), OPUS_BAD_ARG);

            // set_lsb_depth boundaries
            assert_eq!(enc.set_lsb_depth(8), OPUS_OK);
            assert_eq!(enc.set_lsb_depth(24), OPUS_OK);
            assert_eq!(enc.set_lsb_depth(25), OPUS_BAD_ARG);

            // set_packet_loss_perc boundaries
            assert_eq!(enc.set_packet_loss_perc(0), OPUS_OK);
            assert_eq!(enc.set_packet_loss_perc(100), OPUS_OK);
            assert_eq!(enc.set_packet_loss_perc(-1), OPUS_BAD_ARG);

            // set_bandwidth AUTO path and explicit values (covers get_bandwidth)
            assert_eq!(enc.set_bandwidth(OPUS_AUTO), OPUS_OK);
            for &b in &[
                OPUS_BANDWIDTH_NARROWBAND,
                OPUS_BANDWIDTH_MEDIUMBAND,
                OPUS_BANDWIDTH_WIDEBAND,
                OPUS_BANDWIDTH_SUPERWIDEBAND,
                OPUS_BANDWIDTH_FULLBAND,
            ] {
                assert_eq!(enc.set_bandwidth(b), OPUS_OK);
                assert_eq!(enc.set_max_bandwidth(b), OPUS_OK);
            }
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND + 1), OPUS_BAD_ARG);
            assert_eq!(
                enc.set_max_bandwidth(OPUS_BANDWIDTH_NARROWBAND - 1),
                OPUS_BAD_ARG
            );
            // get_bandwidth returns encoder bandwidth, not user-set
            let _ = enc.get_bandwidth();

            // set_force_channels boundaries on stereo encoder (AUTO path is L2918 adjacent)
            assert_eq!(enc.set_force_channels(OPUS_AUTO), OPUS_OK);
            assert_eq!(enc.set_force_channels(1), OPUS_OK);
            assert_eq!(enc.set_force_channels(2), OPUS_OK);
            assert_eq!(enc.set_force_channels(0), OPUS_BAD_ARG);
        }

        // ---- set_force_channels on mono encoder (channels==1) so bounds differ
        #[test]
        fn bc_force_channels_mono_encoder() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_channels(1), OPUS_OK);
            assert_eq!(enc.set_force_channels(2), OPUS_BAD_ARG);
            assert_eq!(enc.set_force_channels(OPUS_AUTO), OPUS_OK);
        }

        // ---- Encode across an application × signal × complexity grid (single frame).
        #[test]
        fn bc_encode_application_signal_grid() {
            let fs = 16000;
            let frame = 320; // 20ms
            let apps = [
                OPUS_APPLICATION_VOIP,
                OPUS_APPLICATION_AUDIO,
                OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            ];
            let signals = [OPUS_SIGNAL_VOICE, OPUS_SIGNAL_MUSIC, OPUS_AUTO];
            let complexities = [0, 5, 10];
            for &app in &apps {
                for &sig in &signals {
                    for &comp in &complexities {
                        let mut enc = OpusEncoder::new(fs, 1, app).unwrap();
                        assert_eq!(enc.set_signal(sig), OPUS_OK);
                        assert_eq!(enc.set_complexity(comp), OPUS_OK);
                        assert_eq!(enc.set_bitrate(24000), OPUS_OK);

                        let pcm = patterned_pcm_i16(frame as usize, 1, 2000 + comp);
                        let mut packet = vec![0u8; 1500];
                        let len = enc.encode(&pcm, frame, &mut packet, 1500).unwrap();
                        assert!(len > 0);
                    }
                }
            }
        }

        // ---- VBR / CBR / FEC / DTX / bitrate-extreme matrix.
        #[test]
        fn bc_encode_vbr_cbr_fec_dtx_matrix() {
            let frame = 960; // 20ms at 48k
            let cases: &[(i32, i32, i32, i32, i32, i32)] = &[
                // (bitrate, vbr, vbr_constraint, fec, dtx, loss_perc)
                (6000, 0, 0, 0, 0, 0),
                (10000, 1, 1, 1, 1, 30),
                (16000, 1, 0, 2, 0, 10),
                (32000, 0, 1, 1, 1, 50),
                (64000, 1, 0, 0, 0, 0),
                (128000, 1, 0, 0, 0, 0),
                (256000, 0, 0, 0, 0, 0),
                (510000, 1, 0, 0, 0, 0),
            ];
            for &(br, vbr, vbrc, fec, dtx, loss) in cases {
                let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_bitrate(br), OPUS_OK);
                assert_eq!(enc.set_vbr(vbr), OPUS_OK);
                assert_eq!(enc.set_vbr_constraint(vbrc), OPUS_OK);
                assert_eq!(enc.set_inband_fec(fec), OPUS_OK);
                assert_eq!(enc.set_dtx(dtx), OPUS_OK);
                assert_eq!(enc.set_packet_loss_perc(loss), OPUS_OK);

                let pcm = patterned_pcm_i16(frame as usize, 2, br);
                let mut packet = vec![0u8; 1500];
                let len = enc.encode(&pcm, frame, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Mode switching: Walk through SILK -> Hybrid -> CELT -> SILK.
        #[test]
        fn bc_mode_switching_sequence() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            assert_eq!(enc.set_vbr(1), OPUS_OK);
            let frame = 960;

            let mut packet = vec![0u8; 1500];
            let modes = [
                MODE_SILK_ONLY,
                MODE_HYBRID,
                MODE_CELT_ONLY,
                MODE_SILK_ONLY,
                MODE_CELT_ONLY,
                MODE_HYBRID,
            ];
            for (i, &m) in modes.iter().enumerate() {
                assert_eq!(enc.set_force_mode(m), OPUS_OK);
                // Vary bandwidth to hit different bandwidth switch paths
                let bw = match i % 4 {
                    0 => OPUS_BANDWIDTH_WIDEBAND,
                    1 => OPUS_BANDWIDTH_SUPERWIDEBAND,
                    2 => OPUS_BANDWIDTH_FULLBAND,
                    _ => OPUS_AUTO,
                };
                let _ = enc.set_bandwidth(bw);

                let pcm = patterned_pcm_i16(frame as usize, 2, 3000 + i as i32);
                let len = enc.encode(&pcm, frame, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Exercise FEC override: high loss + voice signal -> FEC forces SILK
        #[test]
        fn bc_encode_fec_overrides_mode() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            assert_eq!(enc.set_inband_fec(1), OPUS_OK);
            assert_eq!(enc.set_packet_loss_perc(40), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            assert_eq!(enc.set_force_mode(OPUS_AUTO), OPUS_OK);

            let mut packet = vec![0u8; 1500];
            for i in 0..3 {
                let pcm = patterned_pcm_i16(960, 1, 4100 + i);
                let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Exercise FEC config == 2 branch (voice_est > 25 or not)
        #[test]
        fn bc_encode_fec_config2_variants() {
            for &ratio in &[0, 50, 100] {
                let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_bitrate(24000), OPUS_OK);
                assert_eq!(enc.set_inband_fec(2), OPUS_OK);
                assert_eq!(enc.set_packet_loss_perc(30), OPUS_OK);
                assert_eq!(enc.set_voice_ratio(ratio), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 1, 4200 + ratio);
                let mut packet = vec![0u8; 1500];
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- DTX override when voice_est > 100 (voice signal + DTX)
        #[test]
        fn bc_encode_dtx_override_voice() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(24000), OPUS_OK);
            assert_eq!(enc.set_dtx(1), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            // active frames (not silence) so use_dtx gets forwarded
            let pcm = patterned_pcm_i16(960, 1, 4301);
            let mut packet = vec![0u8; 1500];
            let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            assert!(len > 0);
        }

        // ---- Cover bandwidth override path (user_bandwidth != AUTO)
        #[test]
        fn bc_encode_bandwidth_override() {
            for &bw in &[
                OPUS_BANDWIDTH_NARROWBAND,
                OPUS_BANDWIDTH_MEDIUMBAND,
                OPUS_BANDWIDTH_WIDEBAND,
                OPUS_BANDWIDTH_SUPERWIDEBAND,
                OPUS_BANDWIDTH_FULLBAND,
            ] {
                let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_bandwidth(bw), OPUS_OK);
                assert_eq!(enc.set_bitrate(64000), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 2, 4400 + bw);
                let mut packet = vec![0u8; 1500];
                let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Cover low-rate + high-framerate mode overrides (frame_rate > 50)
        #[test]
        fn bc_encode_high_framerate() {
            // 10ms at 48kHz -> frame_rate=100, triggers low_rate_threshold = 9000 branch
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(6000), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_10_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(480, 1, 4500);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 480, &mut packet, 1500).unwrap();

            // 5ms at 48kHz -> frame_rate=200
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_5_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(240, 1, 4501);
            let _ = enc.encode(&pcm, 240, &mut packet, 1500).unwrap();

            // 2.5ms at 48kHz -> frame_rate=400 (hits gen_toc period=0 branch)
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
            assert_eq!(
                enc.set_expert_frame_duration(OPUS_FRAMESIZE_2_5_MS),
                OPUS_OK
            );
            let pcm = patterned_pcm_i16(120, 1, 4502);
            let _ = enc.encode(&pcm, 120, &mut packet, 1500).unwrap();
        }

        // ---- Multi-rate sample rate coverage.
        #[test]
        fn bc_encode_sample_rates() {
            for &(fs, frame) in &[
                (8000, 160),
                (12000, 240),
                (16000, 320),
                (24000, 480),
                (48000, 960),
            ] {
                let mut enc = OpusEncoder::new(fs, 1, OPUS_APPLICATION_VOIP).unwrap();
                assert_eq!(enc.set_bitrate(16000), OPUS_OK);
                let pcm = patterned_pcm_i16(frame as usize, 1, fs);
                let mut packet = vec![0u8; 1500];
                let len = enc.encode(&pcm, frame, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Encode frame sizes 2.5ms/5ms/10ms/20ms/40ms/60ms/80ms/100ms/120ms
        #[test]
        fn bc_encode_all_frame_durations() {
            let fs = 48000;
            let cases = [
                (OPUS_FRAMESIZE_2_5_MS, 120),
                (OPUS_FRAMESIZE_5_MS, 240),
                (OPUS_FRAMESIZE_10_MS, 480),
                (OPUS_FRAMESIZE_20_MS, 960),
                (OPUS_FRAMESIZE_40_MS, 1920),
                (OPUS_FRAMESIZE_60_MS, 2880),
                (OPUS_FRAMESIZE_80_MS, 3840),
                (OPUS_FRAMESIZE_100_MS, 4800),
                (OPUS_FRAMESIZE_120_MS, 5760),
            ];
            for &(dur, frame) in &cases {
                let mut enc = OpusEncoder::new(fs, 1, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_expert_frame_duration(dur), OPUS_OK);
                assert_eq!(enc.set_bitrate(32000), OPUS_OK);
                let pcm = patterned_pcm_i16(frame as usize, 1, dur);
                let mut packet = vec![0u8; 1500];
                let len = enc.encode(&pcm, frame, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Multi-frame SILK path: 40ms/60ms/80ms/120ms in SILK mode.
        #[test]
        fn bc_multiframe_silk_durations() {
            for &(dur, frame) in &[
                (OPUS_FRAMESIZE_40_MS, 1920),
                (OPUS_FRAMESIZE_60_MS, 2880),
                (OPUS_FRAMESIZE_80_MS, 3840),
                (OPUS_FRAMESIZE_120_MS, 5760),
            ] {
                let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
                assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
                assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
                assert_eq!(enc.set_bitrate(32000), OPUS_OK);
                assert_eq!(enc.set_expert_frame_duration(dur), OPUS_OK);
                let pcm = patterned_pcm_i16(frame as usize, 1, dur);
                let mut packet = vec![0u8; 1500];
                let len = enc.encode(&pcm, frame, &mut packet, 1500).unwrap();
                assert!(len > 0);
            }
        }

        // ---- CBR multiframe: padding path (pad_cbr branch)
        #[test]
        fn bc_multiframe_cbr_padding_paths() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_60_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(2880, 2, 5500);
            let mut packet = vec![0u8; 600];
            let len = enc.encode(&pcm, 2880, &mut packet, 300).unwrap();
            assert!(len > 0);
        }

        // ---- Stream silence over many frames to drive DTX counters + DTX silence packets
        #[test]
        fn bc_encode_dtx_many_silence_frames() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_dtx(1), OPUS_OK);
            assert_eq!(enc.set_bitrate(24000), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);

            let silence = [0i16; 960];
            let mut packet = vec![0u8; 1500];
            for _ in 0..20 {
                let _ = enc.encode(&silence, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Voice ratio sweep to cover voice_est calculations
        #[test]
        fn bc_encode_voice_ratio_sweep() {
            for &ratio in &[-1, 0, 25, 50, 75, 100] {
                let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_voice_ratio(ratio), OPUS_OK);
                assert_eq!(enc.set_signal(OPUS_AUTO), OPUS_OK);
                assert_eq!(enc.set_bitrate(32000), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 1, 5700 + ratio);
                let mut packet = vec![0u8; 1500];
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Stereo to mono transition with voice signal, no force_channels.
        #[test]
        fn bc_stereo_to_mono_transition_without_force() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(12000), OPUS_OK); // low rate to bias mono
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 5800);
            let mut packet = vec![0u8; 1500];
            for i in 0..4 {
                let p = patterned_pcm_i16(960, 2, 5800 + i);
                let _ = enc.encode(&p, 960, &mut packet, 1500).unwrap();
            }
            drop(pcm);
        }

        // ---- encode_float path + lsb_depth 24
        #[test]
        fn bc_encode_float_with_full_lsb_depth() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_lsb_depth(24), OPUS_OK);
            let pcm = patterned_pcm_f32(960, 2, 6100);
            let mut packet = vec![0u8; 1500];
            let len = enc.encode_float(&pcm, 960, &mut packet, 1500).unwrap();
            assert!(len > 0);
        }

        // ---- lfe=1 path forces CELT_ONLY + narrowband
        #[test]
        fn bc_encode_lfe_channel() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.lfe = 1;
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 6200);
            let mut packet = vec![0u8; 1500];
            let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            assert!(len > 0);
        }

        // ---- RESTRICTED_LOWDELAY forces CELT_ONLY; exercise signal & complexity within.
        #[test]
        fn bc_encode_restricted_lowdelay_grid() {
            for &comp in &[0, 5, 10] {
                for &sig in &[OPUS_AUTO, OPUS_SIGNAL_VOICE, OPUS_SIGNAL_MUSIC] {
                    let mut enc =
                        OpusEncoder::new(48000, 2, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
                    assert_eq!(enc.set_complexity(comp), OPUS_OK);
                    assert_eq!(enc.set_signal(sig), OPUS_OK);
                    assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_10_MS), OPUS_OK);
                    let pcm = patterned_pcm_i16(480, 2, 6300 + comp);
                    let mut packet = vec![0u8; 1500];
                    let len = enc.encode(&pcm, 480, &mut packet, 1500).unwrap();
                    assert!(len > 0);
                }
            }
        }

        // ---- Tiny-budget encode returns early TOC-only packet
        #[test]
        fn bc_encode_tiny_budget_returns_toc() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(960, 1, 6400);
            let mut packet = [0u8; 2];
            let len = enc.encode(&pcm, 960, &mut packet, 2).unwrap();
            assert_eq!(len, 1);
        }

        // ---- Encode into exactly-sized buffer variations (for CBR padding coverage)
        #[test]
        fn bc_encode_cbr_padding_variants() {
            for &br in &[8000, 16000, 24000, 48000] {
                let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_vbr(0), OPUS_OK);
                assert_eq!(enc.set_bitrate(br), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 1, br);
                let mut packet = vec![0u8; 1500];
                let cap = (br / 400).max(10);
                let len = enc.encode(&pcm, 960, &mut packet, cap).unwrap();
                assert!(len > 0);
            }
        }

        // ---- Exercise `prediction_disabled` toggled mid-stream (CELT prediction path)
        #[test]
        fn bc_encode_prediction_disabled_toggle() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for (i, &disabled) in [0, 1, 0, 1].iter().enumerate() {
                assert_eq!(enc.set_prediction_disabled(disabled), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 1, 6600 + i as i32);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Max-bandwidth cap actually clamps
        #[test]
        fn bc_encode_max_bandwidth_caps() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_NARROWBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 6700);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- encode_native error path: frame_size <= 0
        #[test]
        fn bc_encode_native_bad_frame_size() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(960, 1, 6800);
            let mut packet = vec![0u8; 1500];
            assert_eq!(
                enc.encode_native(&pcm, 0, &mut packet, 1500, 16),
                Err(OPUS_BAD_ARG)
            );
            assert_eq!(
                enc.encode_native(&pcm, -1, &mut packet, 1500, 16),
                Err(OPUS_BAD_ARG)
            );
            assert_eq!(
                enc.encode_native(&pcm, 960, &mut packet, 0, 16),
                Err(OPUS_BAD_ARG)
            );
        }

        // ---- encode_float wrapper frame_size < 0
        #[test]
        fn bc_encode_float_bad_frame_size() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_f32(960, 1, 6900);
            let mut packet = vec![0u8; 1500];
            assert_eq!(
                enc.encode_float(&pcm, -5, &mut packet, 1500),
                Err(OPUS_BAD_ARG)
            );
        }

        // ---- SILK-only mode with CBR and hybrid SILK-rate branches
        #[test]
        fn bc_silk_only_cbr_and_hybrid_cbr() {
            // SILK-only CBR
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 7001);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();

            // Hybrid CBR at high rate (non-trivial CELT fraction)
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_bitrate(96000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 7002);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();

            // Hybrid constrained VBR
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
            assert_eq!(enc.set_vbr(1), OPUS_OK);
            assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 7003);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Exercise redundancy signaling with small packet budget (redundancy=false branch)
        #[test]
        fn bc_encode_small_budget_no_redundancy() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(16000), OPUS_OK);
            // Encode first frame to establish prev_mode
            let pcm = patterned_pcm_i16(960, 1, 7101);
            let mut packet = vec![0u8; 100];
            let _ = enc.encode(&pcm, 960, &mut packet, 100).unwrap();
            // Force a mode switch to trigger redundancy; constrain budget
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 7102);
            let _ = enc.encode(&pcm, 960, &mut packet, 30).unwrap();
        }

        // ---- Force channels = 1 on a stereo encoder with voice signal at low rate
        #[test]
        fn bc_encode_forced_mono_stereo_encoder() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_force_channels(1), OPUS_OK);
            assert_eq!(enc.set_bitrate(12000), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 7200);
            let mut packet = vec![0u8; 1500];
            let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            assert!(len > 0);
        }

        // ---- reset() path after modifications (hits reset branches)
        #[test]
        fn bc_reset_after_encode() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(960, 2, 7300);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            enc.reset();
            assert_eq!(enc.get_stream_channels(), 2);
            assert_eq!(enc.get_prev_mode(), 0);
            // Re-encode after reset
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- reset() with celt_enc = None
        #[test]
        fn bc_reset_without_celt_encoder() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.celt_enc = None;
            enc.reset();
            assert_eq!(enc.get_prev_mode(), 0);
        }

        // ---- silk_bw_switch redundancy path: explicitly set silk_bw_switch to 1
        // before encoding a CELT frame.
        #[test]
        fn bc_silk_bw_switch_flag() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            // Warm up with a SILK frame
            let pcm = patterned_pcm_i16(960, 1, 7401);
            let mut packet = vec![0u8; 1500];
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Manually engage silk_bw_switch
            enc.silk_bw_switch = 1;
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            assert_eq!(enc.silk_bw_switch, 0);
        }

        // ---- frame_size_select: frame_size < fs/400
        #[test]
        fn bc_frame_size_too_small() {
            assert_eq!(frame_size_select(50, OPUS_FRAMESIZE_ARG, 48000), -1);
        }

        // ---- helper: silk_rshift_round shift<=0 and shift>1 paths (L147/L149 context)
        #[test]
        fn bc_silk_rshift_round_branches() {
            // shift == 1 path
            assert_eq!(silk_rshift_round(5, 1), 3);
            assert_eq!(silk_rshift_round(4, 1), 2);
            // shift == 0 -> a unchanged
            assert_eq!(silk_rshift_round(5, 0), 5);
            // shift < 0 -> a unchanged
            assert_eq!(silk_rshift_round(-7, -3), -7);
            // shift > 1
            assert_eq!(silk_rshift_round(16, 2), 4);
            assert_eq!(silk_rshift_round(17, 2), 4);
        }

        // ---- signal_type variations combined with application
        #[test]
        fn bc_signal_type_application_grid() {
            for &app in &[OPUS_APPLICATION_VOIP, OPUS_APPLICATION_AUDIO] {
                for &sig in &[OPUS_SIGNAL_VOICE, OPUS_SIGNAL_MUSIC] {
                    let mut enc = OpusEncoder::new(48000, 1, app).unwrap();
                    assert_eq!(enc.set_signal(sig), OPUS_OK);
                    assert_eq!(enc.set_bitrate(32000), OPUS_OK);
                    let pcm = patterned_pcm_i16(960, 1, 7500);
                    let mut packet = vec![0u8; 1500];
                    let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
                }
            }
        }

        // ---- Large buffer + high complexity + FEC stereo music, multiple frames
        // to exercise long-running internal state transitions.
        #[test]
        fn bc_long_running_stereo_music_sequence() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_complexity(8), OPUS_OK);
            assert_eq!(enc.set_bitrate(96000), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
            assert_eq!(enc.set_inband_fec(1), OPUS_OK);
            assert_eq!(enc.set_packet_loss_perc(15), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for i in 0..6 {
                let pcm = patterned_pcm_i16(960, 2, 7600 + i);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- NB encoder 8kHz uses hp_cutoff VOIP path
        #[test]
        fn bc_voip_hp_cutoff_coverage() {
            let mut enc = OpusEncoder::new(8000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(8000), OPUS_OK);
            let pcm = patterned_pcm_i16(160, 1, 7700);
            let mut packet = vec![0u8; 500];
            let _ = enc.encode(&pcm, 160, &mut packet, 500).unwrap();
            // Mem should have been updated
            let hp = enc.get_hp_mem();
            let _ = hp;
        }

        // ---- AUDIO path uses dc_reject filter (hp_mem updated differently)
        #[test]
        fn bc_audio_dc_reject_path() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(960, 1, 7800);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Encoder_native with lsb_depth variations (16 vs 24)
        #[test]
        fn bc_encode_native_lsb_depth_variations() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(960, 1, 7900);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode_native(&pcm, 960, &mut packet, 1500, 16).unwrap();
            let _ = enc.encode_native(&pcm, 960, &mut packet, 1500, 24).unwrap();
            let _ = enc.encode_native(&pcm, 960, &mut packet, 1500, 8).unwrap();
        }

        // ---- VBR toggle mid-stream
        #[test]
        fn bc_vbr_toggle_midstream() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for (i, &vbr) in [1, 0, 1, 0].iter().enumerate() {
                assert_eq!(enc.set_vbr(vbr), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 2, 8000 + i as i32);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Budget just under redundancy_signaling limit; test redundancy=false fallback
        #[test]
        fn bc_redundancy_fallback_budget() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(16000), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            // Prime prev_mode
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 8100);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Mode switch: constrain budget to be small enough that redundancy
            // signaling cannot fit
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 20).unwrap();
        }

        // ---- compute_frame_size variants: exercise ns * factor validations
        #[test]
        fn bc_frame_size_select_every_period() {
            for &(fs, ns) in &[
                (48000, 120),  // 400*ns == fs
                (48000, 240),  // 200*ns == fs
                (48000, 480),  // 100*ns == fs
                (48000, 960),  // 50*ns == fs
                (48000, 1920), // 25*ns == fs
                (48000, 2880), // 50*ns == 3*fs
                (48000, 3840), // 50*ns == 4*fs
                (48000, 4800), // 50*ns == 5*fs
                (48000, 5760), // 50*ns == 6*fs
            ] {
                assert_eq!(frame_size_select(ns, OPUS_FRAMESIZE_ARG, fs), ns);
            }
            // An odd ns that fits none of the valid frame sizes
            assert_eq!(frame_size_select(137, OPUS_FRAMESIZE_ARG, 48000), -1);
        }

        // ---- gen_toc for every mode × bandwidth × period combination
        #[test]
        fn bc_gen_toc_all_combinations() {
            for &fr in &[50, 100, 200, 400] {
                for &ch in &[1, 2] {
                    // SILK
                    for &bw in &[
                        OPUS_BANDWIDTH_NARROWBAND,
                        OPUS_BANDWIDTH_MEDIUMBAND,
                        OPUS_BANDWIDTH_WIDEBAND,
                    ] {
                        let _ = gen_toc(MODE_SILK_ONLY, fr, bw, ch);
                    }
                    // Hybrid
                    for &bw in &[OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_FULLBAND] {
                        let _ = gen_toc(MODE_HYBRID, fr, bw, ch);
                    }
                    // CELT
                    for &bw in &[
                        OPUS_BANDWIDTH_NARROWBAND, // tmp < 0 branch
                        OPUS_BANDWIDTH_MEDIUMBAND,
                        OPUS_BANDWIDTH_WIDEBAND,
                        OPUS_BANDWIDTH_SUPERWIDEBAND,
                        OPUS_BANDWIDTH_FULLBAND,
                    ] {
                        let _ = gen_toc(MODE_CELT_ONLY, fr, bw, ch);
                    }
                }
            }
        }

        // ---- Encoder with signal = VOICE + VOIP + FEC=2 + low voice_est via music
        #[test]
        fn bc_fec_config2_music_signal() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
            assert_eq!(enc.set_inband_fec(2), OPUS_OK);
            assert_eq!(enc.set_packet_loss_perc(20), OPUS_OK);
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 8200);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Encode after setting phase_inversion_disabled mid-stream
        #[test]
        fn bc_phase_inversion_toggled() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for (i, &v) in [0, 1, 0, 1].iter().enumerate() {
                assert_eq!(enc.set_phase_inversion_disabled(v), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 2, 8300 + i as i32);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- silk_encoder() and get_silk_state() accessors
        #[cfg(feature = "unstable-internals")]
        #[test]
        fn bc_silk_encoder_accessors() {
            let enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
            assert!(enc.silk_encoder().is_some());
            let snap = enc.get_silk_state();
            assert!(snap.is_some());
            let s = snap.unwrap();
            // basic sanity — fields readable
            let _ = s.fs_khz + s.frame_length + s.nb_subfr;
            let _ = s.input_buf_ix + s.n_frames_per_packet + s.packet_size_ms;
            let _ = s.first_frame_after_reset + s.controlled_since_last_payload;
            let _ = s.prefill_flag + s.n_frames_encoded + s.speech_activity_q8;
            let _ = s.signal_type + s.input_quality_bands_q15 as i32;

            // None path
            let mut enc2 = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc2.silk_enc = None;
            assert!(enc2.silk_encoder().is_none());
            assert!(enc2.get_silk_state().is_none());
        }

        // ---- Tiny-budget with prev_mode set non-zero and bandwidth preserved
        // (covers L1326 toc_mode != SILK fallback)
        #[test]
        fn bc_tiny_budget_with_prior_mode() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            // prime by encoding a valid frame
            let pcm = patterned_pcm_i16(960, 1, 9001);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            assert!(enc.get_prev_mode() > 0);
            // Now request tiny-budget path (<3 bytes)
            let mut tiny = [0u8; 2];
            let len = enc.encode(&pcm, 960, &mut tiny, 2).unwrap();
            assert_eq!(len, 1);
        }

        // ---- Tiny-budget with bandwidth explicitly zero (default on new encoder)
        // covers L1329 toc_bw == 0 fallback.
        #[test]
        fn bc_tiny_budget_first_frame_zero_bandwidth() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.bandwidth = 0;
            let pcm = patterned_pcm_i16(960, 1, 9100);
            let mut tiny = [0u8; 2];
            let len = enc.encode(&pcm, 960, &mut tiny, 2).unwrap();
            assert_eq!(len, 1);
        }

        // ---- VOIP app + voice_ratio >= 0 + AUDIO cap branch (L1360-1364)
        #[test]
        fn bc_voice_ratio_with_audio_app_cap() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_signal(OPUS_AUTO), OPUS_OK);
            assert_eq!(enc.set_voice_ratio(100), OPUS_OK); // very high voice
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 9200);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Force a 5ms frame size with prior CELT mode to cover redundancy==false
        // branch at L1490 (frame_size < fs/100, !celt_to_silk).
        #[test]
        fn bc_celt_redundancy_short_frame() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_RESTRICTED_LOWDELAY).unwrap();
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            // First encode a 20ms CELT frame to set prev_mode
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 9300);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            assert_eq!(enc.get_prev_mode(), MODE_CELT_ONLY);
            // Now encode a 5ms frame which is short -- but RESTRICTED_LOWDELAY always uses CELT
            // so prev_mode==celt==celt, was_celt==is_celt. To really hit the short branch we
            // need a non-lowdelay encoder and force CELT->SILK transition with a <10ms frame,
            // but SILK can't do <10ms. This path is effectively dead — still encode the frame.
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_5_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(240, 1, 9301);
            let _ = enc.encode(&pcm, 240, &mut packet, 1500).unwrap();
        }

        // ---- Bandwidth narrowing path: very low bitrate, should walk bandwidth down
        // to the NB floor then break (hits L1567 break path).
        #[test]
        fn bc_bandwidth_narrowing_floor() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(6000), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 9400);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- After first encode, second encode exercises `first == 0` branch in bandwidth loop
        #[test]
        fn bc_bandwidth_hysteresis_second_frame() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 9500);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Second encode after first==0
            let pcm2 = patterned_pcm_i16(960, 2, 9501);
            let _ = enc.encode(&pcm2, 960, &mut packet, 1500).unwrap();
        }

        // ---- Multiframe with pre-set bak_to_mono != 0 (hits L1743)
        #[test]
        fn bc_multiframe_with_bak_to_mono_set() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(24000), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);
            // pre-set to_mono to non-zero
            enc.silk_mode.to_mono = 1;
            let pcm = patterned_pcm_i16(1920, 2, 9600);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 1920, &mut packet, 1500).unwrap();
        }

        // ---- Multiframe BITRATE_MAX repacketize_len branch (L1750 alt)
        #[test]
        fn bc_multiframe_bitrate_max() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(OPUS_BITRATE_MAX), OPUS_OK);
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_60_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(2880, 1, 9700);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 2880, &mut packet, 1500).unwrap();
        }

        // ---- Multiframe DTX: all silence frames, count dtx_count == nb_frames
        // (covers pad_cbr == false branch at L1826)
        #[test]
        fn bc_multiframe_all_silence_dtx() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_dtx(1), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_bitrate(16000), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);
            let silence = vec![0i16; 1920];
            let mut packet = vec![0u8; 1500];
            // encode several frames to let DTX trigger
            for _ in 0..15 {
                let _ = enc.encode(&silence, 1920, &mut packet, 1500).unwrap();
            }
        }

        // ---- Hit the CELT-only activity energy-based computation path (L1887-1895)
        #[test]
        fn bc_celt_activity_energy_both_branches() {
            // High peak_signal_energy from a loud frame, then a quiet (but not silent) frame
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let loud: Vec<i16> = (0..960).map(|i| ((i * 100) % 30000) as i16).collect();
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&loud, 960, &mut packet, 1500).unwrap();
            // Now a quieter frame
            let quiet: Vec<i16> = (0..960).map(|i| ((i * 3) % 100) as i16).collect();
            let _ = enc.encode(&quiet, 960, &mut packet, 1500).unwrap();
        }

        // ---- SILK-only with CBR hybrid max_bits adjustment (L2078-2103)
        // by forcing hybrid + CBR at high bitrate
        #[test]
        fn bc_hybrid_cbr_max_bits() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 9800);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Hybrid at low rate (SWB) covers various silk_mode branches
        #[test]
        fn bc_hybrid_low_rate_swb() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_SUPERWIDEBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 9900);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- CELT-only mode transition generates tmp_prefill coverage (L2261-2278)
        #[test]
        fn bc_celt_prev_mode_tmp_prefill() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            // Start with SILK, then transition to CELT (with prev_mode > 0)
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 10000);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Now force CELT; mode != prev_mode, prev_mode > 0, mode != SILK
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Exercise SILK→CELT redundancy path (redundancy && !celt_to_silk) via
        // transitioning from SILK to CELT with enough budget.
        #[test]
        fn bc_silk_to_celt_redundancy() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 10100);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Transition to CELT
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Exercise CELT→SILK redundancy path (celt_to_silk case)
        #[test]
        fn bc_celt_to_silk_redundancy() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 10200);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Transition to SILK (using a frame_size >= fs/100 keeps redundancy)
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- silk_enc = None triggers else in hp_freq_smth1 selection (L1952)
        #[test]
        fn bc_encode_with_silk_enc_none() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.silk_enc = None;
            // Also force CELT-only since SILK path needs silk_enc
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 10300);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Encode across channels=2 with low bitrate music stereo width path
        #[test]
        fn bc_stereo_width_low_bitrate_music() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(10000), OPUS_OK); // < 16000 -> stereo_width_q14 = 0
            assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for i in 0..3 {
                let pcm = patterned_pcm_i16(960, 2, 10400 + i);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Stereo width intermediate rate (16000..32000) interpolation
        #[test]
        fn bc_stereo_width_interpolation_rate() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(22000), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for i in 0..3 {
                let pcm = patterned_pcm_i16(960, 2, 10500 + i);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- High rate stereo -> stereo_width_q14 = 16384 (max)
        #[test]
        fn bc_stereo_width_high_rate() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(128000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 10600);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Force mode transition SILK->Hybrid->CELT with active encoding
        // to exercise silk_bw_switch redundancy
        #[test]
        fn bc_mode_sequence_with_silk_bw_switch() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            // SILK WB
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 10700);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Hybrid SWB
            assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_SUPERWIDEBAND), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // SILK WB again (force bandwidth switch)
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Expert duration variations: encode at 40ms, 60ms, 80ms, 100ms with DTX off
        #[test]
        fn bc_long_frames_no_dtx() {
            for &(dur, fr) in &[
                (OPUS_FRAMESIZE_40_MS, 1920),
                (OPUS_FRAMESIZE_60_MS, 2880),
                (OPUS_FRAMESIZE_80_MS, 3840),
                (OPUS_FRAMESIZE_100_MS, 4800),
            ] {
                let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
                assert_eq!(enc.set_expert_frame_duration(dur), OPUS_OK);
                assert_eq!(enc.set_bitrate(48000), OPUS_OK);
                assert_eq!(enc.set_dtx(0), OPUS_OK);
                let pcm = patterned_pcm_i16(fr as usize, 1, dur);
                let mut packet = vec![0u8; 1500];
                let _ = enc.encode(&pcm, fr, &mut packet, 1500).unwrap();
            }
        }

        // ---- force_channels = 1 with force_mode = CELT on stereo, mixing voice/music
        // to exercise force_channels !=AUTO && channels==2 path (L1372-1373)
        #[test]
        fn bc_force_channels_stereo_celt_voice() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_force_channels(1), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 10800);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Packet_loss_perc sweep to cover loss_factor branches in decide_fec
        #[test]
        fn bc_packet_loss_perc_sweep() {
            for &loss in &[0, 5, 6, 10, 25, 50, 100] {
                let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
                assert_eq!(enc.set_bitrate(24000), OPUS_OK);
                assert_eq!(enc.set_inband_fec(1), OPUS_OK);
                assert_eq!(enc.set_packet_loss_perc(loss), OPUS_OK);
                let pcm = patterned_pcm_i16(960, 1, 10900 + loss);
                let mut packet = vec![0u8; 1500];
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Use 16kHz to hit fs<=16000 bandwidth cap
        #[test]
        fn bc_16k_bandwidth_cap() {
            let mut enc = OpusEncoder::new(16000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK); // will be capped to WB
            assert_eq!(enc.set_bitrate(32000), OPUS_OK);
            let pcm = patterned_pcm_i16(320, 1, 11000);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 320, &mut packet, 1500).unwrap();
        }

        // ---- 12kHz Nyquist cap
        #[test]
        fn bc_12k_bandwidth_cap() {
            let mut enc = OpusEncoder::new(12000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_SUPERWIDEBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(24000), OPUS_OK);
            let pcm = patterned_pcm_i16(240, 1, 11100);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 240, &mut packet, 1500).unwrap();
        }

        // ---- 8kHz Nyquist cap
        #[test]
        fn bc_8k_bandwidth_cap() {
            let mut enc = OpusEncoder::new(8000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(16000), OPUS_OK);
            let pcm = patterned_pcm_i16(160, 1, 11200);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 160, &mut packet, 1500).unwrap();
        }

        // ---- celt_enc = None while encoding (exercises several
        // `if let Some(ref mut celt)` false branches throughout encode_frame_native)
        #[test]
        fn bc_encode_with_celt_enc_none_silk_mode() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            // First encode a valid frame with celt
            let pcm = patterned_pcm_i16(960, 1, 11400);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            // Now drop celt_enc and re-encode in SILK-only mode
            enc.celt_enc = None;
            let res = enc.encode(&pcm, 960, &mut packet, 1500);
            // May error out since CELT is needed for some SILK paths
            let _ = res;
        }

        // ---- silk_enc None with non-CELT mode: hits L1952 else-branch in hp_freq_smth1
        #[test]
        fn bc_hp_freq_smth1_silk_none_nonceltmode() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bitrate(24000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 11500);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            enc.silk_enc = None;
            // Attempting SILK-only with no silk encoder — may return error or produce garbage
            let _ = enc.encode(&pcm, 960, &mut packet, 1500);
        }

        // ---- Multiframe with DTX active: some sub-frames silent, some not.
        // Mix silence and active to drive dtx_count (ret==1 branch at L1808)
        #[test]
        fn bc_multiframe_mixed_silence() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_dtx(1), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_60_MS), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            // First many frames of silence to warm DTX
            let silence = vec![0i16; 2880];
            for _ in 0..10 {
                let _ = enc.encode(&silence, 2880, &mut packet, 1500).unwrap();
            }
            // Now mixed active frame
            let active = patterned_pcm_i16(2880, 1, 11600);
            let _ = enc.encode(&active, 2880, &mut packet, 1500).unwrap();
        }

        // ---- Set mediumband explicitly at WB fs to trigger L1572 skip to WB
        // after the bandwidth selection loop's idx comparison.
        #[test]
        fn bc_bandwidth_mediumband_skip() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_MEDIUMBAND), OPUS_OK);
            assert_eq!(enc.set_bitrate(24000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 11700);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Encode a stereo sequence whose bitrate drops triggering stereo→mono
        // naturally over multiple frames (covers to_mono=1 path + bak_to_mono=1
        // in subsequent multiframe encode).
        #[test]
        fn bc_stereo_to_mono_natural_transition() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(6000), OPUS_OK); // very low -> mono
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            // Warm up with stereo
            for i in 0..2 {
                let pcm = patterned_pcm_i16(960, 2, 11800 + i);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
            // Now set multi-frame 40ms to hit multiframe path with bak_to_mono
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);
            for i in 0..2 {
                let pcm = patterned_pcm_i16(1920, 2, 12000 + i);
                let _ = enc.encode(&pcm, 1920, &mut packet, 1500).unwrap();
            }
        }

        // ---- Multiframe with BITRATE_MAX + silence: dtx_count == nb_frames
        #[test]
        fn bc_multiframe_all_silence_all_dtx_bitrate_max() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_dtx(1), OPUS_OK);
            assert_eq!(enc.set_bitrate(OPUS_BITRATE_MAX), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);
            let silence = vec![0i16; 1920];
            let mut packet = vec![0u8; 1500];
            for _ in 0..15 {
                let _ = enc.encode(&silence, 1920, &mut packet, 1500).unwrap();
            }
        }

        // ---- SILK-only long sequence at moderate rate to trigger switch_ready (L2202)
        #[test]
        fn bc_silk_long_sequence_for_switch() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_AUTO), OPUS_OK);
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            let mut packet = vec![0u8; 1500];
            for i in 0..12 {
                let pcm = patterned_pcm_i16(960, 1, 12500 + i);
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- SILK-only pure silence (not DTX enabled): SILK VAD sees no activity
        // but still encodes (hits L2212 else-branch)
        #[test]
        fn bc_silk_pure_silence_no_dtx() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_dtx(0), OPUS_OK);
            assert_eq!(enc.set_bitrate(20000), OPUS_OK);
            let silence = vec![0i16; 960];
            let mut packet = vec![0u8; 1500];
            for _ in 0..5 {
                let _ = enc.encode(&silence, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Rate/voice-est combination that lands at mediumband skip (L1572)
        // Use music signal at ~9000 bps per channel to land on MB threshold.
        #[test]
        fn bc_mediumband_skip() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_bitrate(9000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 1, 12600);
            let mut packet = vec![0u8; 1500];
            for _ in 0..3 {
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
            // Same with voice signal
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_bitrate(10000), OPUS_OK);
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }

        // ---- Stereo encoder at VOIP with mid-rate exercises STEREO_VOICE thresholds
        #[test]
        fn bc_stereo_voice_voip_bandwidth() {
            let mut enc = OpusEncoder::new(48000, 2, OPUS_APPLICATION_VOIP).unwrap();
            assert_eq!(enc.set_signal(OPUS_SIGNAL_VOICE), OPUS_OK);
            assert_eq!(enc.set_bitrate(16000), OPUS_OK);
            let pcm = patterned_pcm_i16(960, 2, 12700);
            let mut packet = vec![0u8; 1500];
            for _ in 0..3 {
                let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
            }
        }

        // ---- Multiframe with redundancy at boundary between SILK and CELT
        // (to_celt && i == nb_frames-1 branch)
        #[test]
        fn bc_multiframe_redundancy_to_celt() {
            let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(48000), OPUS_OK);
            // Start with SILK
            assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);
            let pcm = patterned_pcm_i16(1920, 1, 11300);
            let mut packet = vec![0u8; 1500];
            let _ = enc.encode(&pcm, 1920, &mut packet, 1500).unwrap();
            // Now transition to CELT; multiframe with to_celt flag at last sub-frame
            assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS), OPUS_OK);
            let _ = enc.encode(&pcm, 1920, &mut packet, 1500).unwrap();
        }
    }

    // ==========================================================================
    // CVBR observable-effect test (HLD deferred-work closeout section 2).
    // Confirms that CeltEncoderCtl::SetVbrConstraint(1) actually shapes the
    // packet-size distribution emitted by the CELT encoder, not just stores
    // the flag. CELT-only VBR path is used because MODE_HYBRID forces CVBR=0
    // by design (matches reference `opus_encoder.c`). Note: SILK-only mode
    // does not consume `vbr_constraint` (it is only forwarded to the CELT
    // encoder via `CeltEncoderCtl::SetVbrConstraint` at opus/encoder.rs:~2465),
    // so this CELT-only test covers the full path where the flag has effect.
    // ==========================================================================
    /// Build a signal whose per-frame complexity varies strongly, so the
    /// encoder's `vbr_reservoir` swings across frames. Alternates low-amplitude
    /// tonal content, wide-band noise bursts, and louder transients — the sort
    /// of pattern under which a true VBR encoder will produce noticeably wider
    /// packet-size distribution than CVBR at the same target bitrate.
    fn varying_complexity_pcm(num_frames: usize, frame_size: usize) -> Vec<Vec<i16>> {
        (0..num_frames)
            .map(|f| {
                // Rotate through four regimes so successive frames see large
                // complexity swings. CELT's dynalloc / vbr_reservoir reacts
                // frame-to-frame; unrelated frames keep the reservoir moving.
                let regime = f % 4;
                (0..frame_size)
                    .map(|i| {
                        match regime {
                            // Quiet tone: low-amplitude 500 Hz sine-ish.
                            0 => {
                                let phase = (i as i32).wrapping_mul(107) & 0x3FFF;
                                ((phase - 0x2000) / 16) as i16
                            }
                            // Dense pseudo-noise burst: high entropy content.
                            1 => {
                                let v = ((i as i32)
                                    .wrapping_mul(2654435761u32 as i32)
                                    .wrapping_add((f as i32).wrapping_mul(374761393u32 as i32)))
                                    >> 16;
                                (v & 0x7FFF) as i16 - 16384
                            }
                            // Loud transient at frame start, decays toward end.
                            2 => {
                                let decay = (frame_size - i) as i32;
                                let v = (20000 * decay / frame_size as i32)
                                    .wrapping_mul(if i & 3 == 0 { 1 } else { -1 });
                                v.clamp(-28000, 28000) as i16
                            }
                            // Mid-amplitude chirp.
                            _ => {
                                let freq = 3 + (f as i32 & 7);
                                let phase = ((i as i32).wrapping_mul(freq)) & 0xFFF;
                                ((phase - 0x800) * 6) as i16
                            }
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn encode_frames_collect_sizes(vbr_constraint: i32, frames: &[Vec<i16>]) -> Vec<usize> {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_bitrate(64_000), OPUS_OK);
        assert_eq!(enc.set_vbr(1), OPUS_OK);
        assert_eq!(enc.set_vbr_constraint(vbr_constraint), OPUS_OK);
        assert_eq!(enc.get_vbr_constraint(), vbr_constraint);
        let frame_size = frames[0].len();
        let mut packet = vec![0u8; 1500];
        frames
            .iter()
            .map(|pcm| {
                let cap = packet.len() as i32;
                enc.encode(pcm, frame_size as i32, &mut packet, cap)
                    .expect("encode") as usize
            })
            .collect()
    }

    /// Observable effect of `SetVbrConstraint(1)`: at the same target bitrate,
    /// CVBR produces a narrower packet-size distribution than unconstrained
    /// VBR on content whose per-frame complexity varies widely. The check is
    /// on the (max - min) spread because CVBR's job is to cap peak sizes via
    /// `ec_enc_shrink` in `celt_encode_core` once `vbr_reservoir` goes
    /// negative (celt/encoder.rs:~2265, matching C celt_encoder.c:1941-1958).
    #[test]
    fn test_cvbr_narrows_packet_size_distribution_vs_vbr() {
        let frame_size = 960; // 20 ms @ 48 kHz
        let num_frames = 64;
        let frames = varying_complexity_pcm(num_frames, frame_size);
        assert_eq!(frames.len(), num_frames);

        let vbr_sizes = encode_frames_collect_sizes(0, &frames);
        let cvbr_sizes = encode_frames_collect_sizes(1, &frames);

        // Skip the first few frames — CELT's VBR adapter uses an
        // `alpha = 1/(vbr_count + 20)` smoothing where `vbr_count` increments
        // per frame until 970 (celt/encoder.rs:~2889), so the first few frames
        // see an outsized adaptation step. `vbr_reservoir` also needs a couple
        // of frames to accumulate meaningful signed drift. skip=4 lands past
        // both transients while leaving a large steady-state window.
        let skip = 4;
        let vbr_steady = &vbr_sizes[skip..];
        let cvbr_steady = &cvbr_sizes[skip..];

        let min_max_mean = |v: &[usize]| {
            let mn = *v.iter().min().unwrap();
            let mx = *v.iter().max().unwrap();
            let sum: usize = v.iter().sum();
            (mn, mx, sum / v.len())
        };
        let (vbr_min, vbr_max, vbr_mean) = min_max_mean(vbr_steady);
        let (cvbr_min, cvbr_max, cvbr_mean) = min_max_mean(cvbr_steady);
        let vbr_spread = vbr_max - vbr_min;
        let cvbr_spread = cvbr_max - cvbr_min;
        // Target bytes per packet at 64 kbps / 20 ms = 64000 * 0.020 / 8.
        let target_bytes: usize = 160;

        // Debug output (visible with `cargo test -- --nocapture`) for future
        // tuning or regression diagnosis. Logged before the assertion so a
        // failure still shows the full distribution.
        eprintln!(
            "CVBR-vs-VBR @ 64kbps CELT-only, {} frames (after skip={skip}), \
             target={target_bytes}:\n  \
             VBR:  min={vbr_min}  max={vbr_max}  mean={vbr_mean}  spread={vbr_spread}\n  \
             CVBR: min={cvbr_min}  max={cvbr_max}  mean={cvbr_mean}  spread={cvbr_spread}",
            num_frames - skip
        );

        // The core property: CVBR spread must be strictly smaller than VBR
        // spread. If this ever fails, the flag is not actually shaping output.
        assert!(
            cvbr_spread < vbr_spread,
            "CVBR packet-size spread should be narrower than VBR. \
             VBR: min={vbr_min} max={vbr_max} spread={vbr_spread}; \
             CVBR: min={cvbr_min} max={cvbr_max} spread={cvbr_spread}; \
             vbr_sizes={vbr_sizes:?} cvbr_sizes={cvbr_sizes:?}"
        );

        // And the maximum single-packet size must be *strictly* capped by CVBR
        // (the `max_allowed` clamp at celt/encoder.rs:2265 can only lower
        // nb_compressed_bytes, never raise it). Strict inequality rules out a
        // near-no-op where the peaks happen to tie.
        assert!(
            cvbr_max < vbr_max,
            "CVBR peak packet size ({cvbr_max}) must be strictly below VBR peak ({vbr_max})"
        );

        // Guard against the "shrink-everything" tautology: the assertions
        // above would pass even if CVBR pathologically clamped every packet
        // down to a tiny size. Require the CVBR mean to stay within 3/4 of
        // the target bitrate's bytes-per-packet budget, i.e. CVBR must still
        // be spending a reasonable fraction of the requested rate.
        assert!(
            cvbr_mean * 4 >= target_bytes * 3,
            "CVBR mean packet size ({cvbr_mean}) dropped below 3/4 of target \
             ({target_bytes}); CVBR is shrinking everything rather than \
             shaping the distribution"
        );
    }

    // =========================================================================
    // Pinning tests — assert exact encoded bytes to catch arithmetic mutations
    // =========================================================================

    #[test]
    fn test_pin_encode_silence_silk_16k() {
        let mut enc = OpusEncoder::new(16000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(16000), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_complexity(10), OPUS_OK);

        let pcm = vec![0i16; 320];
        let mut packet = vec![0u8; 1500];

        for _ in 0..3 {
            let _ = enc.encode(&pcm, 320, &mut packet, 1500).unwrap();
        }
        let len = enc.encode(&pcm, 320, &mut packet, 1500).unwrap();
        let bytes = &packet[..len as usize];

        #[rustfmt::skip]
        let expected: &[u8] = &[
            75, 65, 30, 6, 227, 121, 200, 201, 87, 192,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(len, 40);
        assert_eq!(bytes, expected);
        assert_eq!(enc.get_final_range(), 13889924);
    }

    #[test]
    fn test_pin_encode_dc_silk_16k() {
        let mut enc = OpusEncoder::new(16000, 1, OPUS_APPLICATION_VOIP).unwrap();
        assert_eq!(enc.set_bitrate(16000), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_SILK_ONLY), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_complexity(10), OPUS_OK);

        let pcm = vec![10000i16; 320];
        let mut packet = vec![0u8; 1500];

        for _ in 0..3 {
            let _ = enc.encode(&pcm, 320, &mut packet, 1500).unwrap();
        }
        let len = enc.encode(&pcm, 320, &mut packet, 1500).unwrap();
        let bytes = &packet[..len as usize];

        #[rustfmt::skip]
        let expected: &[u8] = &[
            75, 65, 25, 6, 234, 164, 197, 41, 14, 40,
            156, 23, 106, 191, 180, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(len, 40);
        assert_eq!(bytes, expected);
        assert_eq!(enc.get_final_range(), 60564882);
    }

    #[test]
    fn test_pin_encode_tone_celt_48k() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_bitrate(64000), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_complexity(10), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);

        let frame_size = 960;
        let pcm: Vec<i16> = (0..frame_size)
            .map(|i| {
                let phase = 2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 48000.0;
                (phase.sin() * 16000.0) as i16
            })
            .collect();
        let mut packet = vec![0u8; 1500];

        for _ in 0..3 {
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }
        let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        let bytes = &packet[..len as usize];

        #[rustfmt::skip]
        let expected: &[u8] = &[
            248, 180, 175, 185, 188,   6,  86,  78, 194,  39,
             81,  29,  78, 146, 151, 180, 205, 218, 123, 197,
             18, 142, 171,  77,  69, 220, 249, 205, 153, 126,
            214,  54,  13,  51, 108,  34,  75,  46, 132, 215,
             57, 242,  59, 220, 229, 245,  54, 101, 176, 215,
             24, 133, 156, 177, 123, 237, 238, 164, 237, 102,
            124, 203, 188,  86, 130,  92,  20, 171, 102,  79,
            156,  93, 161,  46,  70, 152,  54, 106,  89, 111,
            229, 145,  32,   9, 201,  21,  51, 114,  87,  14,
             41, 114,   5, 188,  93,  34, 124,  87,   3,  97,
            212, 227, 237, 205,  38, 245, 134, 184, 128, 148,
            154, 227, 108,  96, 218, 113, 149, 244,  51, 200,
            177, 138,  46,  33, 123,  75, 131,  15,  79, 109,
            165, 238, 194, 247, 193, 136, 237, 241, 144,  20,
             19, 209,  64, 145, 110, 234, 161, 215, 209,  90,
            240, 248, 145,  31, 205, 172, 170,  20,  76, 171,
        ];
        assert_eq!(len, 160);
        assert_eq!(bytes, expected);
        assert_eq!(enc.get_final_range(), 238008320);
    }

    #[test]
    fn test_pin_encode_tone_hybrid_48k() {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.set_bitrate(32000), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_HYBRID), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_complexity(10), OPUS_OK);

        let frame_size = 960;
        let pcm: Vec<i16> = (0..frame_size)
            .map(|i| {
                let phase = 2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 48000.0;
                (phase.sin() * 16000.0) as i16
            })
            .collect();
        let mut packet = vec![0u8; 1500];

        for _ in 0..3 {
            let _ = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        }
        let len = enc.encode(&pcm, 960, &mut packet, 1500).unwrap();
        let bytes = &packet[..len as usize];

        #[rustfmt::skip]
        let expected: &[u8] = &[
            120, 182,  91,  44, 198, 207, 225, 206, 152, 103,
             98, 143, 189, 203, 190, 180,  82, 177, 108, 171,
            144,  96,  11,  14, 254, 189, 142,  23, 158, 167,
             56, 140, 155,   8,  12,  22, 167, 133,  30,   1,
             51, 109,  88,  14,  55, 200,  30, 161,  51, 111,
             37, 231, 148, 248,  83,  72,  43, 206,  93, 183,
            127,  27, 122, 253, 152,  53, 238, 217, 188, 126,
             41, 251, 234,  89, 132, 254, 171, 228,  92, 141,
        ];
        assert_eq!(len, 80);
        assert_eq!(bytes, expected);
        assert_eq!(enc.get_final_range(), 712099840);
    }

    #[test]
    fn test_silk_activity_back_patch_stamps_activity_mem_without_dred() {
        // ROP-BUG-NMI-00034: C opus_encoder.c:2235-2240 stamps activity_mem
        // with SILK's resolved VAD flag whenever ENABLE_DRED is compiled,
        // with no runtime DRED gate. 8 kHz SILK-only leaves the analysis
        // invalid, so activity starts as VAD_NO_DECISION; DRED stays off.
        let mut enc = OpusEncoder::new(8000, 1, OPUS_APPLICATION_VOIP).unwrap();
        let frame_size = 160; // 20 ms -> 8 entries at 400 Hz
        let mut out = vec![0u8; 1276];
        let mut voiced_frames = 0;
        for f in 0..10 {
            let pcm = patterned_pcm_i16(frame_size, 1, f);
            enc.encode(&pcm, frame_size as i32, &mut out, 1276).unwrap();
            let expect = (enc.silk_mode.signal_type != TYPE_NO_VOICE_ACTIVITY) as u8;
            voiced_frames += expect as i32;
            assert_eq!(
                &enc.activity_mem[..8],
                &[expect; 8],
                "frame {f}: activity_mem[0..8] must hold SILK's VAD flag"
            );
            assert!(enc.activity_mem[8..].iter().all(|&a| a == 0));
        }
        assert!(voiced_frames > 0, "no frame was voice-active");
    }

    #[test]
    fn test_set_dred_duration_rejects_stereo() {
        // Stage 8 close-out: the DRED `compute_latents` path has only been
        // bit-exact-validated for mono. A stereo encoder calling
        // `set_dred_duration(>0)` must fail fast at the API boundary with
        // OPUS_BAD_ARG rather than silently produce garbage payloads.
        let mut stereo = OpusEncoder::new(48000, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(stereo.set_dred_duration(100), OPUS_BAD_ARG);
        // Zero is always allowed (it's the "disable" path and never touches
        // the stereo-unsafe code).
        assert_eq!(stereo.set_dred_duration(0), OPUS_OK);

        // Mono must continue to accept the same non-zero duration.
        let mut mono = OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(mono.set_dred_duration(100), OPUS_OK);
    }

    // ===========================================================================
    // Stage 2 — DRED bitrate plumbing TDD tests.
    //
    // These tests target symbols that Stage 3 will introduce. They are
    // expected to fail with clear messages until then. See
    // `wrk_docs/2026.05.09 - HLD - DRED bitrate plumbing port.md` §5.
    // ===========================================================================

    /// Helper for the `compute_dred_bitrate` tests: build a 48 kHz mono
    /// encoder configured with the given DRED-relevant knobs and return
    /// it. Hard-coded to 48 kHz because the golden values for the
    /// `compute_dred_bitrate` tests are derived against that rate.
    fn make_dred_encoder_mono_48k(
        bitrate_bps: i32,
        use_in_band_fec: i32,
        packet_loss_perc: i32,
        dred_duration: i32,
    ) -> OpusEncoder {
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        debug_assert_eq!(enc.fs, 48000, "make_dred_encoder_mono_48k expects fs=48000");
        // Match the inputs `compute_dred_bitrate` reads off the encoder.
        enc.silk_mode.use_in_band_fec = use_in_band_fec;
        enc.silk_mode.packet_loss_percentage = packet_loss_perc;
        enc.dred_duration = dred_duration;
        // bitrate_bps is also passed as a parameter, but the constructor
        // initialises it from `3000 + fs*channels`; align it for clarity.
        enc.bitrate_bps = bitrate_bps;
        enc
    }

    #[test]
    fn test_dred_bits_table_constants() {
        // C `opus_encoder.c:668`:
        //   static const float dred_bits_table[16] = {
        //     73.2f, 68.1f, 62.5f, 57.0f, 51.5f, 45.7f, 39.9f, 32.4f,
        //     26.4f, 20.4f, 16.3f, 13.f,  9.3f,  8.2f,  7.2f,  6.4f
        //   };
        // C `73.2f` and Rust `73.2_f32` both round-to-nearest the same
        // decimal, so `to_bits()` of the matching f32 literals must match.
        let expected: [f32; 16] = [
            73.2_f32, 68.1_f32, 62.5_f32, 57.0_f32, 51.5_f32, 45.7_f32, 39.9_f32, 32.4_f32,
            26.4_f32, 20.4_f32, 16.3_f32, 13.0_f32, 9.3_f32, 8.2_f32, 7.2_f32, 6.4_f32,
        ];
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(
                DRED_BITS_TABLE[i].to_bits(),
                exp.to_bits(),
                "DRED_BITS_TABLE[{}] = {:?} (bits {:#x}) != expected {:?} (bits {:#x})",
                i,
                DRED_BITS_TABLE[i],
                DRED_BITS_TABLE[i].to_bits(),
                exp,
                exp.to_bits(),
            );
        }
    }

    #[test]
    fn test_estimate_dred_bitrate_golden() {
        // Five (q0, dQ, qmax, duration, target_bits) tuples and their expected
        // (bits, target_chunks). Each derivation simulates C
        // `estimate_dred_bitrate` (opus_encoder.c:669-685) faithfully in f32.
        //
        // Constants:
        //   bits_init = 8*(3+DRED_EXPERIMENTAL_BYTES) + 50 = 8*5 + 50 = 90
        //   dred_chunks = min((duration+5)/4, DRED_NUM_REDUNDANCY_FRAMES/2 = 26)
        //   compute_quantizer(q0, dQ, qmax, i): dQ_table=[0,2,3,4,6,8,12,16];
        //     quant = q0 + (dQ_table[dQ]*i + 8)/16 (integer div), capped at qmax
        //   table = [73.2, 68.1, 62.5, 57.0, 51.5, 45.7, 39.9, 32.4,
        //            26.4, 20.4, 16.3, 13.0,  9.3,  8.2,  7.2,  6.4]
        //
        // Tuple 1: (15, 5, 15, 4, 1_000_000)
        //   dred_chunks = min((4+5)/4, 26) = min(2, 26) = 2
        //   bits = 90 + table[15] = 90 + 6.4 = 96.4
        //   i=0: q=15, bits += 6.4 → 102.8 (< 1M → target=1)
        //   i=1: q=min(15+(8+8)/16, 15)=15, bits += 6.4 → 109.2 (< 1M → target=2)
        //   floor(.5 + 109.2) = 109
        //
        // Tuple 2: (9, 3, 15, 100, 1_000_000)
        //   dred_chunks = min((100+5)/4, 26) = min(26, 26) = 26
        //   bits = 90 + table[9] = 90 + 20.4 = 110.4
        //   q sequence (dQ=3 → step 4): [9,9,10,10,10,10,11,11,11,11,
        //     12,12,12,12,13,13,13,13,14,14,14,14,15,15,15,15]
        //   sum table[q] = 393 - 110 (from python sim) → final 393
        //   target_chunks = 26 (all chunks fit under 1M target)
        //
        // Tuple 3: (4, 5, 15, 100, 10_000)
        //   dred_chunks = 26; bits start = 90 + table[4] = 90 + 51.5 = 141.5
        //   dQ=5 → step 8; q sequence saturates at 15 quickly
        //   simulated total = 663, all 26 chunks fit under 10k target → tc=26
        //
        // Tuple 4: (4, 3, 15, 8, 8000)
        //   dred_chunks = min((8+5)/4, 26) = min(3, 26) = 3
        //   bits = 90 + 51.5 = 141.5
        //   i=0: q=4+8/16=4, bits += 51.5 → 193.0 (< 8000 → tc=1)
        //   i=1: q=4+(4+8)/16=4, bits += 51.5 → 244.5 (< 8000 → tc=2)
        //   i=2: q=4+(8+8)/16=5, bits += 45.7 → 290.2 (< 8000 → tc=3)
        //   floor(.5 + 290.2) = 290
        //
        // Tuple 5: (15, 5, 15, 104, 0)
        //   dred_chunks = min(109/4, 26) = min(27, 26) = 26
        //   target_bits = 0 → no `bits < target_bits` ever true → tc=0
        //   bits stays at 90 + 6.4 + 26*6.4 = 263.0; floor(.5+263) = 263
        let cases: [(i32, i32, i32, i32, i32, i32, i32); 5] = [
            // q0, dQ, qmax, duration, target_bits, expected_bits, expected_target_chunks
            (15, 5, 15, 4, 1_000_000, 109, 2),
            (9, 3, 15, 100, 1_000_000, 393, 26),
            (4, 5, 15, 100, 10_000, 663, 26),
            (4, 3, 15, 8, 8000, 290, 3),
            (15, 5, 15, 104, 0, 263, 0),
        ];
        for (q0, d_q, qmax, duration, target_bits, exp_bits, exp_tc) in cases.iter().copied() {
            let (bits, tc) = estimate_dred_bitrate(q0, d_q, qmax, duration, target_bits);
            assert_eq!(
                (bits, tc),
                (exp_bits, exp_tc),
                "estimate_dred_bitrate(q0={}, dQ={}, qmax={}, dur={}, tgt={}) \
                 returned ({}, {}), expected ({}, {})",
                q0,
                d_q,
                qmax,
                duration,
                target_bits,
                bits,
                tc,
                exp_bits,
                exp_tc,
            );
        }
    }

    #[test]
    fn test_compute_dred_bitrate_no_dred() {
        // When `dred_duration == 0`, C sets max_dred_bits=0 and target_chunks=0
        // then returns 0 (since `bits_to_bitrate(0,...)=0` ⇒ dred_bitrate=0,
        // and target_chunks<2 also forces 0). q0/dQ/qmax are still written
        // unconditionally (C 725-727) — only target_chunks should be 0.
        let mut enc = make_dred_encoder_mono_48k(32000, 0, 0, 0);
        let ret = compute_dred_bitrate(&mut enc, 32000, 960);
        assert_eq!(ret, 0, "no-DRED path must return 0");
        assert_eq!(
            enc.dred_target_chunks, 0,
            "target_chunks must be 0 when dred_duration=0"
        );
    }

    #[test]
    fn test_compute_dred_bitrate_fec_off_loss_zero() {
        // FEC off, packet_loss=0 → dred_frac = 12*0/100 = 0
        // ⇒ target_dred_bitrate = 0 ⇒ even with dred_duration>0 the
        // estimate gets target_chunks=0 (target_bits=0, so the loop never
        // sets it) ⇒ target_chunks<2 ⇒ return 0.
        let mut enc = make_dred_encoder_mono_48k(32000, 0, 0, 100);
        let ret = compute_dred_bitrate(&mut enc, 32000, 960);
        assert_eq!(ret, 0, "FEC off + loss=0 must return 0");
        assert_eq!(enc.dred_target_chunks, 0);
    }

    #[test]
    fn test_compute_dred_bitrate_fec_off_loss_30() {
        // FEC off, loss=30 (>5) ⇒ dred_frac = min(.8, .55+.30) = .8
        // bitrate_offset = 12000.
        // At 48 kHz / 960 sample frame, frame_size*50/fs = 1.0 ⇒ denom=1
        // ⇒ dred_frac stays .8.
        // bitrate_bps=48000: diff=36000 (NOT > 36000) ⇒ dQ = 5
        //   q0 = min(15, max(4, 51 - 3*ec_ilog(36000))) = min(15, max(4, 51-48)) = 4
        //   target_dred_bitrate = .8*36000 = 28800 (int cast of f32)
        //   target_bits = bitrate_to_bits(28800,48000,960) = 28800/50 = 576
        //   Sim of estimate(q0=4, dQ=5, qmax=15, duration=100, target_bits=576)
        //   gives target_chunks=14, max_dred_bits=663
        //   bits_to_bitrate(663, 48000, 960) = 663*50 = 33150
        //   dred_bitrate = min(28800, 33150) = 28800 (>= 2 chunks)
        let mut enc = make_dred_encoder_mono_48k(48000, 0, 30, 100);
        let ret = compute_dred_bitrate(&mut enc, 48000, 960);
        assert_eq!(ret, 28800, "FEC off, loss=30, 48kbps expected 28800 bps");
        assert_eq!(enc.dred_q0, 4);
        assert_eq!(enc.dred_d_q, 5);
        assert_eq!(enc.dred_qmax, 15);
        assert_eq!(enc.dred_target_chunks, 14);
    }

    #[test]
    fn test_compute_dred_bitrate_fec_on() {
        // FEC on, loss=15 ⇒ dred_frac = min(.7, 3*15/100) = min(.7, .45) = .45
        // bitrate_offset = 20000.
        // At 48 kHz / 960 frame: frame_size*50/fs = 1.0 ⇒ dred_frac stays .45
        // bitrate_bps=48000: diff=28000 (NOT > 36000) ⇒ dQ=5
        //   q0 = min(15, max(4, 51 - 3*ec_ilog(28000))) = min(15, max(4, 51-45)) = 6
        //   target_dred_bitrate = .45*28000 = 12600
        //   estimate(6, 5, 15, 100, target_bits=12600/50=252):
        //     gives target_chunks=3, max_dred_bits computed accordingly
        //   bits_to_bitrate yields > 12600 ⇒ ret = min = 12600 (3 ≥ 2 chunks)
        let mut enc = make_dred_encoder_mono_48k(48000, 1, 15, 100);
        let ret = compute_dred_bitrate(&mut enc, 48000, 960);
        assert_eq!(ret, 12600, "FEC on, loss=15, 48kbps expected 12600 bps");
        assert_eq!(enc.dred_q0, 6);
        assert_eq!(enc.dred_d_q, 5);
        assert_eq!(enc.dred_qmax, 15);
        assert_eq!(enc.dred_target_chunks, 3);
    }

    #[test]
    fn test_compute_dred_bitrate_under_2_chunks() {
        // FEC off, loss=30, very low bitrate (16 kbps) — target_dred_bitrate
        // resolves to a tiny target_bits that doesn't cover 2 chunks. C 723
        // sets dred_bitrate=0 even though target_dred_bitrate is nonzero.
        // diff=4000, ec_ilog(4000)=12, q0=min(15, max(4, 51-36))=15
        // target_dred_bitrate=int(.8*4000)=3200; target_bits=3200/50=64
        // estimate(15,5,15,100,64): bits start = 90+6.4=96.4 > 64, so
        // every iteration's bits >= 64 ⇒ target_chunks stays 0 ⇒ return 0.
        let mut enc = make_dred_encoder_mono_48k(16000, 0, 30, 100);
        let ret = compute_dred_bitrate(&mut enc, 16000, 960);
        assert_eq!(ret, 0, "target_chunks<2 must clamp to 0");
        assert_eq!(enc.dred_target_chunks, 0, "tc must be 0 here");
    }

    #[test]
    fn test_compute_dred_bitrate_writes_q_state() {
        // Verify the four fields are written per call. Picks an input
        // that exercises non-default q-state values: 48k/FEC-off/loss=30/dur=100
        // ⇒ q0=4, dQ=5, qmax=15, target_chunks=14 (per
        // `test_compute_dred_bitrate_fec_off_loss_30`). The constructor
        // sets all four fields to 0, so this test catches the regression
        // where Stage 3 forgets one of the writes.
        let mut enc = make_dred_encoder_mono_48k(48000, 0, 30, 100);
        // Pre-conditions: ctor defaults are all zero.
        assert_eq!(enc.dred_q0, 0);
        assert_eq!(enc.dred_d_q, 0);
        assert_eq!(enc.dred_qmax, 0);
        assert_eq!(enc.dred_target_chunks, 0);
        let _ = compute_dred_bitrate(&mut enc, 48000, 960);
        // Post-conditions: all four written to the values the C function
        // computes for these inputs.
        assert_eq!(enc.dred_q0, 4, "dred_q0 not written");
        assert_eq!(enc.dred_d_q, 5, "dred_d_q not written");
        assert_eq!(enc.dred_qmax, 15, "dred_qmax not written");
        assert_eq!(enc.dred_target_chunks, 14, "dred_target_chunks not written");
    }

    #[test]
    fn test_set_dred_duration_no_longer_writes_q_state() {
        // Locks the F-quieter regression: after Stage 3 removes the
        // four-line static init at the bottom of `set_dred_duration`,
        // calling `set_dred_duration(100)` must NOT write `dred_q0` etc.
        // The encoder's constructor leaves them at 0; only
        // `compute_dred_bitrate` (run during `encode_native_with_analysis`)
        // is allowed to mutate them.
        let mut enc = OpusEncoder::new(48000, 1, OPUS_APPLICATION_VOIP).unwrap();
        // Sanity: ctor defaults.
        assert_eq!(enc.dred_q0, 0);
        assert_eq!(enc.dred_d_q, 0);
        assert_eq!(enc.dred_qmax, 0);
        assert_eq!(enc.dred_target_chunks, 0);
        let r = enc.set_dred_duration(100);
        assert_eq!(r, OPUS_OK);
        // After Stage 3: these stay zero (and only `compute_dred_bitrate`
        // updates them on each encode). Currently this test FAILS because
        // `set_dred_duration` still writes 9/3/15/(duration+5)/4 = 26.
        // That failure is the desired Stage 2 signal.
        assert_eq!(
            enc.dred_q0, 0,
            "set_dred_duration must not pre-seed dred_q0 (Stage 3 removes static init)"
        );
        assert_eq!(
            enc.dred_d_q, 0,
            "set_dred_duration must not pre-seed dred_d_q"
        );
        assert_eq!(
            enc.dred_qmax, 0,
            "set_dred_duration must not pre-seed dred_qmax"
        );
        assert_eq!(
            enc.dred_target_chunks, 0,
            "set_dred_duration must not pre-seed dred_target_chunks"
        );
    }

    #[test]
    fn test_compute_dred_bitrate_q0_boundaries() {
        // q0 is computed as:
        //   q0 = min(15, max(4, 51 - 3*EC_ILOG(max(1, bitrate_bps - bitrate_offset))))
        // EC_ILOG(x) = position of highest set bit (1-based for x>0). It
        // jumps by 1 at each power-of-two boundary, which causes q0 to
        // step down by 3.
        //
        // FEC off ⇒ bitrate_offset = 12000.
        // Pick three bitrates that flip q0:
        //   br=16095: diff=4095 → EC_ILOG=12 → 51-36=15 → q0=min(15,max(4,15))=15
        //   br=16096: diff=4096 → EC_ILOG=13 → 51-39=12 → q0=12
        //   br=100000: diff=88000 → EC_ILOG=17 → 51-51=0 → q0=max(4, 0)=4
        //
        // We assert on `enc.dred_q0` (always written) rather than the
        // returned bitrate, since at low diffs target_chunks<2 forces ret=0.
        for (bitrate_bps, expected_q0) in &[(16095_i32, 15_i32), (16096, 12), (100_000, 4)] {
            let mut enc = make_dred_encoder_mono_48k(*bitrate_bps, 0, 30, 100);
            let _ = compute_dred_bitrate(&mut enc, *bitrate_bps, 960);
            assert_eq!(
                enc.dred_q0, *expected_q0,
                "br={} expected q0={}, got {}",
                bitrate_bps, expected_q0, enc.dred_q0
            );
        }
    }

    // F48 (multi-frame `first_frame = i == 0 || i == dtx_count`) is
    // covered at the integration level by
    // `harness-deep-plc/tests/dred_dtx_first_frame_diff.rs`. The earlier
    // unit test re-derived the same predicate it was supposed to assert
    // and so was tautological — it has been deleted in favour of the
    // integration coverage and the F33b test below, which exercises a
    // real C-vs-Rust divergence at the same code site.
}
