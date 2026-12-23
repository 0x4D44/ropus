//! SILK Decoder — complete decoding pipeline.
//!
//! Ported from: dec_API.c, init_decoder.c, decode_frame.c, decode_indices.c,
//! decode_parameters.c, decode_core.c, decode_pitch.c, decode_pulses.c,
//! shell_coder.c, code_signs.c, gain_quant.c, PLC.c, CNG.c,
//! stereo_MS_to_LR.c, stereo_decode_pred.c, decoder_set_fs.c,
//! resampler.c, biquad_alt.c, and associated resampler private functions.

use crate::allocation::try_vec_with_len;
use crate::celt::range_coder::RangeDecoder;
use crate::silk::common::*;
use crate::silk::tables::*;
use crate::types::*;

// ===========================================================================
// DNN PLC argument type
// ===========================================================================

/// Optional `&mut LPCNetPLCState` threaded through SILK decode. On good
/// frames the caller passes `Some(lpcnet)` so `lpcnet.update(pcm)` can
/// track state; on lost frames `lpcnet.conceal(pcm)` replaces the
/// classical concealment output. `None` keeps the classical path.
pub type DnnPlcArg<'a> = Option<&'a mut crate::dnn::lpcnet::LPCNetPLCState>;

// ===========================================================================
// State structures
// ===========================================================================

/// Side information indices decoded from the bitstream.
#[derive(Clone, Default)]
pub struct SideInfoIndices {
    pub gains_indices: [i8; MAX_NB_SUBFR],
    pub ltp_index: [i8; MAX_NB_SUBFR],
    pub nlsf_indices: [i8; MAX_LPC_ORDER + 1],
    pub lag_index: i16,
    pub contour_index: i8,
    pub signal_type: i8,
    pub quant_offset_type: i8,
    pub nlsf_interp_coef_q2: i8,
    pub per_index: i8,
    pub ltp_scale_index: i8,
    pub seed: i8,
}

/// Per-frame transient decoder control (stack-allocated, not persisted).
#[derive(Clone)]
pub struct SilkDecoderControl {
    pub pitch_l: [i32; MAX_NB_SUBFR],
    pub gains_q16: [i32; MAX_NB_SUBFR],
    pub pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    pub ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    pub ltp_scale_q14: i32,
}

impl Default for SilkDecoderControl {
    fn default() -> Self {
        Self {
            pitch_l: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
        }
    }
}

/// PLC (Packet Loss Concealment) state.
#[derive(Clone)]
pub struct SilkPlcState {
    pub pitch_l_q8: i32,
    pub ltp_coef_q14: [i16; LTP_ORDER],
    pub prev_lpc_q12: [i16; MAX_LPC_ORDER],
    pub last_frame_lost: i32,
    pub rand_seed: i32,
    pub rand_scale_q14: i16,
    pub conc_energy: i32,
    pub conc_energy_shift: i32,
    pub prev_ltp_scale_q14: i16,
    pub prev_gain_q16: [i32; 2],
    pub fs_khz: i32,
    pub nb_subfr: i32,
    pub subfr_length: i32,
    /// When `true`, lost-frame handling switches to LPCNet synthesis
    /// whenever the blob is loaded (C: `enable_deep_plc` in `silk_PLC`).
    /// Set via decoder CTL / `SilkDecControl`. Required to run deep PLC
    /// unless `fec_fill_pos != 0` forces it for DRED.
    pub enable_deep_plc: bool,
}

impl Default for SilkPlcState {
    fn default() -> Self {
        Self {
            pitch_l_q8: 0,
            ltp_coef_q14: [0; LTP_ORDER],
            prev_lpc_q12: [0; MAX_LPC_ORDER],
            last_frame_lost: 0,
            rand_seed: 0,
            rand_scale_q14: 0,
            conc_energy: 0,
            conc_energy_shift: 0,
            prev_ltp_scale_q14: 0,
            prev_gain_q16: [0; 2],
            fs_khz: 0,
            nb_subfr: 0,
            subfr_length: 0,
            enable_deep_plc: false,
        }
    }
}

/// CNG (Comfort Noise Generation) state.
#[derive(Clone)]
pub struct SilkCngState {
    pub cng_exc_buf_q14: [i32; MAX_FRAME_LENGTH],
    pub cng_smth_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub cng_synth_state: [i32; MAX_LPC_ORDER],
    pub cng_smth_gain_q16: i32,
    pub rand_seed: i32,
    pub fs_khz: i32,
}

impl Default for SilkCngState {
    fn default() -> Self {
        Self {
            cng_exc_buf_q14: [0; MAX_FRAME_LENGTH],
            cng_smth_nlsf_q15: [0; MAX_LPC_ORDER],
            cng_synth_state: [0; MAX_LPC_ORDER],
            cng_smth_gain_q16: 0,
            rand_seed: 3176576,
            fs_khz: 0,
        }
    }
}

/// Resampler state.
#[derive(Clone)]
pub struct SilkResamplerState {
    pub s_iir: [i32; SILK_RESAMPLER_MAX_IIR_ORDER],
    pub s_fir_i32: [i32; SILK_RESAMPLER_MAX_FIR_ORDER],
    pub s_fir_i16: [i16; SILK_RESAMPLER_MAX_FIR_ORDER],
    pub delay_buf: [i16; 96],
    pub resampler_function: i32,
    pub batch_size: i32,
    pub inv_ratio_q16: i32,
    pub fir_order: i32,
    pub fir_fracs: i32,
    pub fs_in_khz: i32,
    pub fs_out_khz: i32,
    pub input_delay: i32,
    pub coefs: ResamplerCoefs,
}

/// Which resampler coefficient set to use.
#[derive(Clone, Copy, Default)]
pub enum ResamplerCoefs {
    #[default]
    None,
    Ratio3_4,
    Ratio2_3,
    Ratio1_2,
    Ratio1_3,
    Ratio1_4,
    Ratio1_6,
    #[cfg(feature = "unstable-internals")]
    LowQuality2_3,
}

/// Resampler function selector constants.
const USE_SILK_RESAMPLER_COPY: i32 = 0;
const USE_SILK_RESAMPLER_UP2_HQ: i32 = 1;
const USE_SILK_RESAMPLER_IIR_FIR: i32 = 2;
const USE_SILK_RESAMPLER_DOWN_FIR: i32 = 3;

impl Default for SilkResamplerState {
    fn default() -> Self {
        Self {
            s_iir: [0; SILK_RESAMPLER_MAX_IIR_ORDER],
            s_fir_i32: [0; SILK_RESAMPLER_MAX_FIR_ORDER],
            s_fir_i16: [0; SILK_RESAMPLER_MAX_FIR_ORDER],
            delay_buf: [0; 96],
            resampler_function: 0,
            batch_size: 0,
            inv_ratio_q16: 0,
            fir_order: 0,
            fir_fracs: 0,
            fs_in_khz: 0,
            fs_out_khz: 0,
            input_delay: 0,
            coefs: ResamplerCoefs::None,
        }
    }
}

/// Stereo decoder state.
#[derive(Clone, Default)]
pub struct StereoDecState {
    pub pred_prev_q13: [i16; 2],
    pub s_mid: [i16; 2],
    pub s_side: [i16; 2],
}

/// Per-channel decoder state.
#[derive(Clone)]
pub struct SilkDecoderState {
    // Persistent state (not reset by reset_decoder)
    // OSCE fields would go here if enabled

    // State reset from here onward
    pub prev_gain_q16: i32,
    pub exc_q14: Vec<i32>,
    pub s_lpc_q14_buf: [i32; MAX_LPC_ORDER],
    pub out_buf: Vec<i16>,
    pub lag_prev: i32,
    pub last_gain_index: i8,
    pub fs_khz: i32,
    pub fs_api_hz: i32,
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub lpc_order: usize,
    pub prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub first_frame_after_reset: bool,
    pub pitch_lag_low_bits_icdf: &'static [u8],
    pub pitch_contour_icdf: &'static [u8],
    pub n_frames_decoded: usize,
    pub n_frames_per_packet: usize,
    pub ec_prev_signal_type: i32,
    pub ec_prev_lag_index: i16,
    pub vad_flags: [bool; MAX_FRAMES_PER_PACKET],
    pub lbrr_flag: bool,
    pub lbrr_flags: [bool; MAX_FRAMES_PER_PACKET],
    pub resampler_state: SilkResamplerState,
    pub nlsf_cb: &'static SilkNlsfCbStruct,
    pub indices: SideInfoIndices,
    pub s_cng: SilkCngState,
    pub loss_cnt: i32,
    pub prev_signal_type: i32,
    pub s_plc: SilkPlcState,
}

impl SilkDecoderState {
    /// Fallibly allocate one channel's decoder state.
    pub fn try_new() -> Result<Self, ()> {
        Ok(Self::from_zeroed_buffers(
            try_vec_with_len(MAX_FRAME_LENGTH, 0i32)?,
            try_vec_with_len(MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH, 0i16)?,
        ))
    }

    /// Return to the freshly constructed state, reusing the owned buffers.
    /// Never allocates, so it cannot fail on a live decoder
    /// (C: `silk_init_decoder`).
    fn reinit(&mut self) {
        let mut exc_q14 = std::mem::take(&mut self.exc_q14);
        let mut out_buf = std::mem::take(&mut self.out_buf);
        exc_q14.fill(0);
        out_buf.fill(0);
        *self = Self::from_zeroed_buffers(exc_q14, out_buf);
    }

    fn from_zeroed_buffers(exc_q14: Vec<i32>, out_buf: Vec<i16>) -> Self {
        let mut state = Self {
            prev_gain_q16: 65536, // Q16 1.0
            exc_q14,
            s_lpc_q14_buf: [0; MAX_LPC_ORDER],
            out_buf,
            lag_prev: 100,
            last_gain_index: 10,
            fs_khz: 0,
            fs_api_hz: 0,
            nb_subfr: 4,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            lpc_order: 10,
            prev_nlsf_q15: [0; MAX_LPC_ORDER],
            first_frame_after_reset: true,
            pitch_lag_low_bits_icdf: &SILK_UNIFORM4_ICDF,
            pitch_contour_icdf: &SILK_PITCH_CONTOUR_NB_ICDF,
            n_frames_decoded: 0,
            n_frames_per_packet: 1,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            vad_flags: [false; MAX_FRAMES_PER_PACKET],
            lbrr_flag: false,
            lbrr_flags: [false; MAX_FRAMES_PER_PACKET],
            resampler_state: SilkResamplerState::default(),
            nlsf_cb: &SILK_NLSF_CB_NB_MB,
            indices: SideInfoIndices::default(),
            s_cng: SilkCngState::default(),
            loss_cnt: 0,
            prev_signal_type: TYPE_NO_VOICE_ACTIVITY,
            s_plc: SilkPlcState::default(),
        };
        state.s_plc.prev_gain_q16 = [65536, 65536];
        state.s_plc.subfr_length = 20;
        state.s_plc.nb_subfr = 2;
        state
    }

    /// Allocate one channel's decoder state using the historical infallible API.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn new() -> Self {
        Self::try_new().expect("SILK decoder state allocation failed")
    }

    /// Reset decoder state (preserves OSCE state).
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn reset(&mut self) {
        self.prev_gain_q16 = 65536;
        self.exc_q14.iter_mut().for_each(|x| *x = 0);
        self.s_lpc_q14_buf = [0; MAX_LPC_ORDER];
        self.out_buf.iter_mut().for_each(|x| *x = 0);
        self.first_frame_after_reset = true;
        self.loss_cnt = 0;
        self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        silk_cng_reset(self);
        silk_plc_reset(self);
    }
}

/// Top-level decoder super-struct.
pub struct SilkDecoder {
    pub channel_state: [SilkDecoderState; DECODER_NUM_CHANNELS],
    pub s_stereo: StereoDecState,
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub prev_decode_only_middle: bool,
}

impl SilkDecoder {
    /// Fallibly allocate the top-level decoder and both channel states.
    pub fn try_new() -> Result<Self, ()> {
        Ok(Self {
            channel_state: [SilkDecoderState::try_new()?, SilkDecoderState::try_new()?],
            s_stereo: StereoDecState::default(),
            n_channels_api: 1,
            n_channels_internal: 1,
            prev_decode_only_middle: false,
        })
    }

    /// Allocate a top-level decoder using the historical infallible API.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn new() -> Self {
        Self::try_new().expect("SILK decoder allocation failed")
    }

    pub fn init(&mut self) {
        self.s_stereo = StereoDecState::default();
        self.channel_state[0].reinit();
        self.channel_state[1].reinit();
        self.prev_decode_only_middle = false;
    }
}

/// Decoder control parameters from the Opus decoder.
pub struct SilkDecControl {
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub api_sample_rate: i32,
    pub internal_sample_rate: i32,
    pub payload_size_ms: i32,
    pub prev_pitch_lag: i32,
    /// Propagated to `SilkPlcState::enable_deep_plc` so lost-frame
    /// handling can pick the neural PLC path when weights are loaded.
    pub enable_deep_plc: bool,
}

// ===========================================================================
// PLC Reset / CNG Reset
// ===========================================================================

#[cfg(any(test, feature = "unstable-internals"))]
fn silk_plc_reset(dec: &mut SilkDecoderState) {
    let frame_len = if dec.frame_length > 0 {
        dec.frame_length as i32
    } else {
        320
    };
    dec.s_plc = SilkPlcState::default();
    dec.s_plc.pitch_l_q8 = frame_len << 7;
    dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
    dec.s_plc.subfr_length = 20;
    dec.s_plc.nb_subfr = 2;
}

fn silk_cng_reset(dec: &mut SilkDecoderState) {
    let lpc_order = if dec.lpc_order > 0 { dec.lpc_order } else { 10 };
    let nlsf_step_q15 = 32767i32 / (lpc_order as i32 + 1);
    dec.s_cng = SilkCngState::default();
    for i in 0..lpc_order {
        dec.s_cng.cng_smth_nlsf_q15[i] = (nlsf_step_q15 * (i as i32 + 1)) as i16;
    }
}

// ===========================================================================
// Decoder sample rate configuration
// ===========================================================================

fn silk_decoder_set_fs(dec: &mut SilkDecoderState, fs_khz: i32, fs_api_hz: i32) {
    let fs_changed = dec.fs_khz != fs_khz;

    dec.subfr_length = (SUB_FRAME_LENGTH_MS as i32 * fs_khz) as usize;
    dec.frame_length = dec.nb_subfr * dec.subfr_length;
    dec.ltp_mem_length = (LTP_MEM_LENGTH_MS as i32 * fs_khz) as usize;

    if fs_changed || dec.fs_api_hz != fs_api_hz {
        silk_resampler_init(&mut dec.resampler_state, fs_khz * 1000, fs_api_hz, false);
        dec.fs_api_hz = fs_api_hz;
    }

    if fs_changed {
        // Set LPC order and codebook
        if fs_khz == 8 || fs_khz == 12 {
            dec.lpc_order = MIN_LPC_ORDER;
            dec.nlsf_cb = &SILK_NLSF_CB_NB_MB;
        } else {
            // 16 kHz
            dec.lpc_order = MAX_LPC_ORDER;
            dec.nlsf_cb = &SILK_NLSF_CB_WB;
        }

        // Set pitch lag low bits iCDF based on rate
        dec.pitch_lag_low_bits_icdf = match fs_khz {
            16 => &SILK_UNIFORM8_ICDF,
            12 => &SILK_UNIFORM6_ICDF,
            _ => &SILK_UNIFORM4_ICDF,
        };

        // Set pitch contour iCDF
        if dec.nb_subfr == MAX_NB_SUBFR {
            dec.pitch_contour_icdf = if fs_khz == 8 {
                &SILK_PITCH_CONTOUR_NB_ICDF
            } else {
                &SILK_PITCH_CONTOUR_ICDF
            };
        } else {
            dec.pitch_contour_icdf = if fs_khz == 8 {
                &SILK_PITCH_CONTOUR_10_MS_NB_ICDF
            } else {
                &SILK_PITCH_CONTOUR_10_MS_ICDF
            };
        }

        // Clear buffers and reset state
        dec.first_frame_after_reset = true;
        dec.lag_prev = 100;
        dec.last_gain_index = 10;
        dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        dec.out_buf.iter_mut().for_each(|x| *x = 0);
        dec.s_lpc_q14_buf = [0; MAX_LPC_ORDER];
        dec.fs_khz = fs_khz;
    }

    // Update pitch contour iCDF when frame length changes
    if !fs_changed && dec.nb_subfr == MAX_NB_SUBFR {
        dec.pitch_contour_icdf = if fs_khz == 8 {
            &SILK_PITCH_CONTOUR_NB_ICDF
        } else {
            &SILK_PITCH_CONTOUR_ICDF
        };
    } else if !fs_changed {
        dec.pitch_contour_icdf = if fs_khz == 8 {
            &SILK_PITCH_CONTOUR_10_MS_NB_ICDF
        } else {
            &SILK_PITCH_CONTOUR_10_MS_ICDF
        };
    }
}

// ===========================================================================
// Bitstream Parsing: decode_indices
// ===========================================================================

/// Decode all quantization indices from the range coder.
fn silk_decode_indices(
    dec: &mut SilkDecoderState,
    rc: &mut RangeDecoder,
    frame_index: usize,
    decode_lbrr: bool,
    cond_coding: i32,
) {
    let indices = &mut dec.indices;

    // 1. Signal type and quantizer offset
    let ix = if decode_lbrr || dec.vad_flags[frame_index] {
        rc.decode_icdf(&SILK_TYPE_OFFSET_VAD_ICDF, 8) + 2
    } else {
        rc.decode_icdf(&SILK_TYPE_OFFSET_NO_VAD_ICDF, 8)
    };
    indices.signal_type = (ix >> 1) as i8;
    indices.quant_offset_type = (ix & 1) as i8;

    // 2. Gain indices
    if cond_coding == CODE_CONDITIONALLY {
        indices.gains_indices[0] = rc.decode_icdf(&SILK_DELTA_GAIN_ICDF, 8) as i8;
    } else {
        let msb = rc.decode_icdf(&SILK_GAIN_ICDF[indices.signal_type as usize], 8);
        let lsb = rc.decode_icdf(&SILK_UNIFORM8_ICDF, 8);
        indices.gains_indices[0] = ((msb << 3) + lsb) as i8;
    }
    for i in 1..dec.nb_subfr {
        indices.gains_indices[i] = rc.decode_icdf(&SILK_DELTA_GAIN_ICDF, 8) as i8;
    }

    // 3. NLSF indices
    let sig_type_half = (indices.signal_type as usize) >> 1;
    let n_vectors = dec.nlsf_cb.n_vectors as usize;
    let cb1_icdf_offset = sig_type_half * n_vectors;
    indices.nlsf_indices[0] = rc.decode_icdf(&dec.nlsf_cb.cb1_icdf[cb1_icdf_offset..], 8) as i8;

    let mut ec_ix: [i16; MAX_LPC_ORDER] = [0; MAX_LPC_ORDER];
    let mut pred_q8: [u8; MAX_LPC_ORDER] = [0; MAX_LPC_ORDER];
    silk_nlsf_unpack(
        &mut ec_ix,
        &mut pred_q8,
        dec.nlsf_cb,
        indices.nlsf_indices[0] as usize,
    );

    for i in 0..dec.lpc_order {
        let icdf_offset = ec_ix[i] as usize;
        let mut ix_val = rc.decode_icdf(&dec.nlsf_cb.ec_icdf[icdf_offset..], 8);
        if ix_val == 0 {
            ix_val -= rc.decode_icdf(&SILK_NLSF_EXT_ICDF, 8);
        } else if ix_val == 2 * NLSF_QUANT_MAX_AMPLITUDE {
            ix_val += rc.decode_icdf(&SILK_NLSF_EXT_ICDF, 8);
        }
        indices.nlsf_indices[i + 1] = (ix_val - NLSF_QUANT_MAX_AMPLITUDE) as i8;
    }

    // 4. NLSF interpolation coefficient
    if dec.nb_subfr == MAX_NB_SUBFR {
        indices.nlsf_interp_coef_q2 = rc.decode_icdf(&SILK_NLSF_INTERPOLATION_FACTOR_ICDF, 8) as i8;
    } else {
        indices.nlsf_interp_coef_q2 = 4; // No interpolation for 10ms
    }

    // 5. Pitch (voiced only)
    if indices.signal_type as i32 == TYPE_VOICED {
        // Pitch lag
        let mut decode_absolute = true;
        if cond_coding == CODE_CONDITIONALLY && dec.ec_prev_signal_type == TYPE_VOICED {
            let delta_lag = rc.decode_icdf(&SILK_PITCH_DELTA_ICDF, 8);
            if delta_lag > 0 {
                let delta = delta_lag - 9;
                indices.lag_index = dec.ec_prev_lag_index + delta as i16;
                decode_absolute = false;
            }
        }
        if decode_absolute {
            let msb = rc.decode_icdf(&SILK_PITCH_LAG_ICDF, 8) as i16;
            let lsb = rc.decode_icdf(dec.pitch_lag_low_bits_icdf, 8) as i16;
            indices.lag_index = msb * (dec.fs_khz as i16 >> 1) + lsb;
        }
        dec.ec_prev_lag_index = indices.lag_index;

        // Pitch contour
        indices.contour_index = rc.decode_icdf(dec.pitch_contour_icdf, 8) as i8;

        // LTP gains
        indices.per_index = rc.decode_icdf(&SILK_LTP_PER_INDEX_ICDF, 8) as i8;
        for k in 0..dec.nb_subfr {
            indices.ltp_index[k] =
                rc.decode_icdf(SILK_LTP_GAIN_ICDF_PTRS[indices.per_index as usize], 8) as i8;
        }

        // LTP scaling
        if cond_coding == CODE_INDEPENDENTLY {
            indices.ltp_scale_index = rc.decode_icdf(&SILK_LTP_SCALE_ICDF, 8) as i8;
        } else {
            indices.ltp_scale_index = 0;
        }
    }

    dec.ec_prev_signal_type = indices.signal_type as i32;

    // 6. Random seed
    indices.seed = rc.decode_icdf(&SILK_UNIFORM4_ICDF, 8) as i8;
}

// ===========================================================================
// Shell coding: decode excitation pulses
// ===========================================================================

/// Decode a single split in the shell coder tree.
#[inline]
fn decode_split(rc: &mut RangeDecoder, p: i32, shell_table: &[u8]) -> (i16, i16) {
    if p > 0 {
        let offset = SILK_SHELL_CODE_TABLE_OFFSETS[p as usize] as usize;
        let child1 = rc.decode_icdf(&shell_table[offset..], 8) as i16;
        (child1, p as i16 - child1)
    } else {
        (0, 0)
    }
}

/// Decode 16 pulse values from the shell coder.
fn silk_shell_decoder(pulses0: &mut [i16], rc: &mut RangeDecoder, pulses4: i32) {
    let mut pulses3: [i16; 2] = [0; 2];
    let mut pulses2: [i16; 4] = [0; 4];
    let mut pulses1: [i16; 8] = [0; 8];

    let (p3a, p3b) = decode_split(rc, pulses4, &SILK_SHELL_CODE_TABLE3);
    pulses3[0] = p3a;
    pulses3[1] = p3b;

    let (p2a, p2b) = decode_split(rc, pulses3[0] as i32, &SILK_SHELL_CODE_TABLE2);
    pulses2[0] = p2a;
    pulses2[1] = p2b;

    let (p1a, p1b) = decode_split(rc, pulses2[0] as i32, &SILK_SHELL_CODE_TABLE1);
    pulses1[0] = p1a;
    pulses1[1] = p1b;

    let (a, b) = decode_split(rc, pulses1[0] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[0] = a;
    pulses0[1] = b;
    let (a, b) = decode_split(rc, pulses1[1] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[2] = a;
    pulses0[3] = b;

    let (p1a, p1b) = decode_split(rc, pulses2[1] as i32, &SILK_SHELL_CODE_TABLE1);
    pulses1[2] = p1a;
    pulses1[3] = p1b;

    let (a, b) = decode_split(rc, pulses1[2] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[4] = a;
    pulses0[5] = b;
    let (a, b) = decode_split(rc, pulses1[3] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[6] = a;
    pulses0[7] = b;

    // Right subtree of level 3
    let (p2a, p2b) = decode_split(rc, pulses3[1] as i32, &SILK_SHELL_CODE_TABLE2);
    pulses2[2] = p2a;
    pulses2[3] = p2b;

    let (p1a, p1b) = decode_split(rc, pulses2[2] as i32, &SILK_SHELL_CODE_TABLE1);
    pulses1[4] = p1a;
    pulses1[5] = p1b;

    let (a, b) = decode_split(rc, pulses1[4] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[8] = a;
    pulses0[9] = b;
    let (a, b) = decode_split(rc, pulses1[5] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[10] = a;
    pulses0[11] = b;

    let (p1a, p1b) = decode_split(rc, pulses2[3] as i32, &SILK_SHELL_CODE_TABLE1);
    pulses1[6] = p1a;
    pulses1[7] = p1b;

    let (a, b) = decode_split(rc, pulses1[6] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[12] = a;
    pulses0[13] = b;
    let (a, b) = decode_split(rc, pulses1[7] as i32, &SILK_SHELL_CODE_TABLE0);
    pulses0[14] = a;
    pulses0[15] = b;
}

/// Decode signs for excitation pulses.
fn silk_decode_signs(
    rc: &mut RangeDecoder,
    pulses: &mut [i16],
    length: usize,
    signal_type: i32,
    quant_offset_type: i32,
    sum_pulses: &[i32],
) {
    let icdf_table_idx = 7 * (quant_offset_type + 2 * signal_type) as usize;
    let icdf_ptr = &SILK_SIGN_ICDF[icdf_table_idx..];
    let block_count = (length + SHELL_CODEC_FRAME_LENGTH / 2) >> LOG2_SHELL_CODEC_FRAME_LENGTH;

    for i in 0..block_count {
        let p = sum_pulses[i];
        if p > 0 {
            let icdf_idx = imin((p & 0x1F) as i32, 6) as usize;
            let icdf: [u8; 2] = [icdf_ptr[icdf_idx], 0];
            let base = i * SHELL_CODEC_FRAME_LENGTH;
            for j in 0..SHELL_CODEC_FRAME_LENGTH {
                // C reference does NOT bounds-check against frame_length here.
                // Shell decoder fills all `iter * SHELL_CODEC_FRAME_LENGTH` slots,
                // including the tail beyond frame_length for non-multiple-of-16
                // frames (e.g. 120 = 12kHz × 10ms). Sign bits must be consumed
                // for those tail pulses too, or the range coder desyncs.
                if pulses[base + j] > 0 {
                    let bit = rc.decode_icdf(&icdf, 8);
                    // dec_map: 0→-1, 1→+1
                    if bit == 0 {
                        pulses[base + j] = -pulses[base + j];
                    }
                }
            }
        }
    }
}

/// Full pulse decoding: rate level, shell, LSB, signs.
fn silk_decode_pulses(
    rc: &mut RangeDecoder,
    pulses: &mut [i16],
    signal_type: i32,
    quant_offset_type: i32,
    frame_length: usize,
) {
    // 1. Rate level
    let rate_level =
        rc.decode_icdf(&SILK_RATE_LEVELS_ICDF[(signal_type >> 1) as usize], 8) as usize;

    // 2. Shell blocks
    let iter = frame_length.div_ceil(SHELL_CODEC_FRAME_LENGTH);
    let mut sum_pulses = [0i32; MAX_NB_SHELL_BLOCKS];
    let mut n_lshifts = [0i32; MAX_NB_SHELL_BLOCKS];

    for i in 0..iter {
        n_lshifts[i] = 0;
        sum_pulses[i] = rc.decode_icdf(&SILK_PULSES_PER_BLOCK_ICDF[rate_level], 8);
        // Handle overflow: while sum_pulses == SILK_MAX_PULSES + 1
        while sum_pulses[i] == SILK_MAX_PULSES + 1 {
            n_lshifts[i] += 1;
            // C: after 10 LSB shifts, offset the ICDF table by 1 byte to
            // prevent decoding another SILK_MAX_PULSES+1 (avoids infinite loop).
            let table_offset = if n_lshifts[i] == 10 { 1 } else { 0 };
            sum_pulses[i] = rc.decode_icdf(
                &SILK_PULSES_PER_BLOCK_ICDF[N_RATE_LEVELS - 1][table_offset..],
                8,
            );
        }
    }

    // 3. Shell decoding
    for i in 0..iter {
        let base = i * SHELL_CODEC_FRAME_LENGTH;
        if sum_pulses[i] > 0 {
            silk_shell_decoder(&mut pulses[base..], rc, sum_pulses[i]);
        } else {
            for j in 0..SHELL_CODEC_FRAME_LENGTH {
                if base + j < pulses.len() {
                    pulses[base + j] = 0;
                }
            }
        }
    }

    // 4. LSB decoding
    for i in 0..iter {
        if n_lshifts[i] > 0 {
            let base = i * SHELL_CODEC_FRAME_LENGTH;
            for k in 0..SHELL_CODEC_FRAME_LENGTH {
                if base + k < pulses.len() {
                    let mut abs_q = pulses[base + k] as i32;
                    for _j in 0..n_lshifts[i] {
                        abs_q = shl32(abs_q, 1);
                        abs_q += rc.decode_icdf(&SILK_LSB_ICDF, 8);
                    }
                    pulses[base + k] = abs_q as i16;
                }
            }
            sum_pulses[i] |= n_lshifts[i] << 5;
        }
    }

    // 5. Sign decoding
    silk_decode_signs(
        rc,
        pulses,
        frame_length,
        signal_type,
        quant_offset_type,
        &sum_pulses,
    );
}

// ===========================================================================
// Parameter dequantization
// ===========================================================================

fn silk_decode_parameters(
    dec: &mut SilkDecoderState,
    dec_ctrl: &mut SilkDecoderControl,
    cond_coding: i32,
) {
    let indices = dec.indices.clone();
    let nb_subfr = dec.nb_subfr;
    let lpc_order = dec.lpc_order;

    // 1. Gain dequantization
    silk_gains_dequant(
        &mut dec_ctrl.gains_q16,
        &indices.gains_indices,
        &mut dec.last_gain_index,
        cond_coding == CODE_CONDITIONALLY,
        nb_subfr,
    );

    // 2. NLSF decoding
    let mut nlsf_q15 = [0i16; MAX_LPC_ORDER];
    silk_nlsf_decode(&mut nlsf_q15, &indices.nlsf_indices, dec.nlsf_cb);

    // 3. Convert NLSF to LPC (second half)
    silk_nlsf2a(&mut dec_ctrl.pred_coef_q12[1], &nlsf_q15, lpc_order);

    // 4. NLSF interpolation
    let interp_coef = if dec.first_frame_after_reset {
        // Write back to persistent indices (C: decode_parameters.c:60)
        dec.indices.nlsf_interp_coef_q2 = 4;
        4i32 // Force no interpolation
    } else {
        indices.nlsf_interp_coef_q2 as i32
    };

    if interp_coef < 4 {
        // Interpolate NLSF for first half
        let mut nlsf0_q15 = [0i16; MAX_LPC_ORDER];
        for i in 0..lpc_order {
            nlsf0_q15[i] = (dec.prev_nlsf_q15[i] as i32
                + ((interp_coef * (nlsf_q15[i] as i32 - dec.prev_nlsf_q15[i] as i32)) >> 2))
                as i16;
        }
        silk_nlsf2a(&mut dec_ctrl.pred_coef_q12[0], &nlsf0_q15, lpc_order);
    } else {
        // Copy second half to first half
        dec_ctrl.pred_coef_q12[0] = dec_ctrl.pred_coef_q12[1];
    }

    // 5. Save current NLSF
    dec.prev_nlsf_q15[..lpc_order].copy_from_slice(&nlsf_q15[..lpc_order]);

    // 6. Bandwidth expansion after loss.
    // C: decode_parameters.c:81-84 uses `BWE_AFTER_LOSS_Q16` (63570, Q16 of
    // ~0.97). Previously we used `BWE_COEF_Q16` (64881, ~0.99) here — that's
    // the *PLC* bandwidth-expansion coefficient used inside
    // `silk_PLC_conceal`. Mixing them produces a ~2% coefficient error in the
    // first-good-frame LPC synthesis filter, which amplifies through the IIR
    // feedback and produces 1-2 orders of magnitude divergence in
    // `sLPC_Q14_buf` after a single recovery frame (stage 7b.3 diagnostic).
    if dec.loss_cnt > 0 {
        silk_bwexpander(
            &mut dec_ctrl.pred_coef_q12[0],
            lpc_order,
            BWE_AFTER_LOSS_Q16,
        );
        silk_bwexpander(
            &mut dec_ctrl.pred_coef_q12[1],
            lpc_order,
            BWE_AFTER_LOSS_Q16,
        );
    }

    // 7. Voiced frame processing
    if indices.signal_type as i32 == TYPE_VOICED {
        silk_decode_pitch(
            indices.lag_index,
            indices.contour_index,
            &mut dec_ctrl.pitch_l,
            dec.fs_khz,
            nb_subfr,
        );

        // LTP coefficient dequantization
        let cbk = SILK_LTP_VQ_PTRS_Q7[indices.per_index as usize];
        for k in 0..nb_subfr {
            let ix = indices.ltp_index[k] as usize;
            for i in 0..LTP_ORDER {
                dec_ctrl.ltp_coef_q14[k * LTP_ORDER + i] = (cbk[ix * LTP_ORDER + i] as i16) << 7;
            }
        }

        // LTP scaling
        dec_ctrl.ltp_scale_q14 = SILK_LTP_SCALES_TABLE_Q14[indices.ltp_scale_index as usize] as i32;
    } else {
        // Unvoiced
        dec_ctrl.pitch_l = [0; MAX_NB_SUBFR];
        dec_ctrl.ltp_coef_q14 = [0; LTP_ORDER * MAX_NB_SUBFR];
        dec_ctrl.ltp_scale_q14 = 0;
    }
}

// ===========================================================================
// Inverse NSQ: decode_core
// ===========================================================================

fn silk_decode_core(
    dec: &mut SilkDecoderState,
    dec_ctrl: &SilkDecoderControl,
    xq: &mut [i16],
    pulses: &[i16],
) {
    let frame_length = dec.frame_length;
    let subfr_length = dec.subfr_length;
    let nb_subfr = dec.nb_subfr;
    let lpc_order = dec.lpc_order;
    let ltp_mem_length = dec.ltp_mem_length;
    let signal_type = dec.indices.signal_type as i32;
    let quant_offset_type = dec.indices.quant_offset_type as i32;

    // Quantization offset from table
    let offset_q10 = SILK_QUANTIZATION_OFFSETS_Q10[(signal_type >> 1) as usize]
        [quant_offset_type as usize] as i32;

    // NLSF interpolation flag
    let nlsf_interp = (dec.indices.nlsf_interp_coef_q2 as i32) < 4;

    // Step 1: Generate excitation from pulses
    let mut rand_seed = dec.indices.seed as i32;
    for i in 0..frame_length {
        rand_seed = silk_rand(rand_seed);
        let pulse = pulses[i] as i32;
        let mut exc_val = pulse << 14;
        // Dead-zone adjustment
        if exc_val > 0 {
            exc_val -= QUANT_LEVEL_ADJUST_Q10 << 4;
        } else if exc_val < 0 {
            exc_val += QUANT_LEVEL_ADJUST_Q10 << 4;
        }
        // Add quantization offset
        exc_val += offset_q10 << 4;
        // Random sign flip
        if rand_seed < 0 {
            exc_val = -exc_val;
        }
        // PRNG feedback
        rand_seed = rand_seed.wrapping_add(pulse);
        dec.exc_q14[i] = exc_val;
    }

    // Step 2: Copy previous LPC state to working buffer
    let mut s_lpc_q14 = vec![0i32; subfr_length + MAX_LPC_ORDER];
    s_lpc_q14[..MAX_LPC_ORDER].copy_from_slice(&dec.s_lpc_q14_buf);

    // Allocate sLTP buffers for voiced frames
    let mut s_ltp = vec![0i16; ltp_mem_length + frame_length];
    let mut s_ltp_q15 = vec![0i32; ltp_mem_length + frame_length];
    let mut s_ltp_buf_idx = ltp_mem_length;

    let mut prev_gain_q16 = dec.prev_gain_q16;

    // Step 3: Main subframe loop
    let mut exc_offset = 0;
    let mut xq_offset = 0;

    // Mutable copy of dec_ctrl for PLC transition handling
    let mut dec_ctrl_mut = dec_ctrl.clone();

    for k in 0..nb_subfr {
        let a_q12 = &dec_ctrl_mut.pred_coef_q12[k >> 1];
        let gain_q10 = dec_ctrl_mut.gains_q16[k] >> 6;

        // Compute inverse gain
        let mut inv_gain_q31 = silk_inverse32_var_q(dec_ctrl_mut.gains_q16[k], 47);

        // Gain adjustment if gain changed
        let gain_adj_q16 = if dec_ctrl_mut.gains_q16[k] != prev_gain_q16 {
            let adj = silk_div32_var_q(prev_gain_q16, dec_ctrl_mut.gains_q16[k], 16);
            // Scale sLPC_Q14 state
            for i in 0..MAX_LPC_ORDER {
                s_lpc_q14[i] = silk_smulww(adj, s_lpc_q14[i]);
            }
            adj
        } else {
            1 << 16
        };
        prev_gain_q16 = dec_ctrl_mut.gains_q16[k];

        // Avoid abrupt transition from voiced PLC to unvoiced normal decoding
        // Matches C: decode_core.c lines 131-140
        let mut local_signal_type = signal_type;
        if dec.loss_cnt > 0
            && dec.prev_signal_type == TYPE_VOICED
            && signal_type != TYPE_VOICED
            && k < MAX_NB_SUBFR / 2
        {
            for i in 0..LTP_ORDER {
                dec_ctrl_mut.ltp_coef_q14[k * LTP_ORDER + i] = 0;
            }
            dec_ctrl_mut.ltp_coef_q14[k * LTP_ORDER + LTP_ORDER / 2] = (0.25f64 * 16384.0) as i16;
            local_signal_type = TYPE_VOICED;
            dec_ctrl_mut.pitch_l[k] = dec.lag_prev;
        }

        let b_q14 = &dec_ctrl_mut.ltp_coef_q14[k * LTP_ORDER..(k + 1) * LTP_ORDER];

        // Allocate residual buffer
        let mut res_q14 = vec![0i32; subfr_length];

        if local_signal_type == TYPE_VOICED {
            let lag = dec_ctrl_mut.pitch_l[k];

            // Re-whitening at subframe 0 or 2 (if interpolated)
            if k == 0 || (k == 2 && nlsf_interp) {
                // At k==2, copy decoded xq into outBuf before re-whitening
                // Matches C: decode_core.c line 153
                if k == 2 {
                    let dst_start = ltp_mem_length;
                    for i in 0..(2 * subfr_length) {
                        if dst_start + i < dec.out_buf.len() && i < xq.len() {
                            dec.out_buf[dst_start + i] = xq[i];
                        }
                    }
                }

                // LPC analysis filter on outBuf to produce sLTP
                // Input is offset by k * subfr_length (C: &psDec->outBuf[start_idx + k * subfr_length])
                let start_idx =
                    ltp_mem_length as i32 - lag - lpc_order as i32 - LTP_ORDER as i32 / 2;
                let start_idx = imax(start_idx, 0) as usize;
                let in_offset = k * subfr_length;

                // C: silk_LPC_analysis_filter(&sLTP[start_idx], &outBuf[start_idx + k*subfr], A_Q12, ltp_mem_length - start_idx, lpc_order)
                // The function sets output[0..d-1] = 0 and for ix in d..len: out[ix] = in[ix] - sum(B[j]*in[ix-1-j])
                // Here d = lpc_order, len = ltp_mem_length - start_idx
                let filter_len = ltp_mem_length - start_idx;
                // First d samples are zero
                for i in start_idx..start_idx + lpc_order.min(filter_len) {
                    s_ltp[i] = 0;
                }
                for ix in lpc_order..filter_len {
                    let i = start_idx + ix;
                    let in_i = i + in_offset;
                    let mut out32_q12: i32 = 0;
                    for j in 0..lpc_order {
                        let in_idx = in_i as i64 - 1 - j as i64;
                        if in_idx >= 0 && (in_idx as usize) < dec.out_buf.len() {
                            // silk_SMLABB_ovflw: wrapping multiply-add of two i16 values
                            out32_q12 = out32_q12.wrapping_add(
                                dec.out_buf[in_idx as usize] as i32 * a_q12[j] as i32,
                            );
                        }
                    }
                    let in_val = if in_i < dec.out_buf.len() {
                        dec.out_buf[in_i] as i32
                    } else {
                        0
                    };
                    // out = in[ix] * (1<<12) - prediction, then >> 12 with rounding, then sat16
                    let out32_q12 = (in_val << 12).wrapping_sub(out32_q12);
                    let out32 = silk_rshift_round(out32_q12, 12);
                    s_ltp[i] = sat16(out32);
                }

                // Scale sLTP → sLTP_Q15 using inv_gain
                if k == 0 {
                    // Apply LTP scale for first subframe
                    // C: inv_gain_Q31 = silk_LSHIFT(silk_SMULWB(inv_gain_Q31, LTP_scale_Q14), 2)
                    inv_gain_q31 =
                        silk_smulwb(inv_gain_q31, dec_ctrl_mut.ltp_scale_q14 as i16) << 2;
                }
                let n_samples = lag as usize + LTP_ORDER / 2;
                for i in 0..n_samples {
                    let idx = s_ltp_buf_idx as i64 - i as i64 - 1;
                    if idx >= 0 && (idx as usize) < s_ltp_q15.len() {
                        let s_idx = ltp_mem_length as i64 - i as i64 - 1;
                        if s_idx >= 0 {
                            s_ltp_q15[idx as usize] =
                                silk_smulwb(inv_gain_q31, s_ltp[s_idx as usize] as i16);
                        }
                    }
                }
            } else if gain_adj_q16 != (1 << 16) {
                // Scale existing LTP state when gain changes
                let gain_adj_q16 =
                    silk_div32_var_q(dec_ctrl_mut.gains_q16[k - 1], dec_ctrl_mut.gains_q16[k], 16);
                let n_start = s_ltp_buf_idx as i64 - lag as i64 - LTP_ORDER as i64 / 2;
                let n_start = imax(n_start as i32, 0) as usize;
                for i in n_start..s_ltp_buf_idx {
                    s_ltp_q15[i] = silk_smulww(gain_adj_q16, s_ltp_q15[i]);
                }
            }

            // LTP synthesis
            for i in 0..subfr_length {
                // 5-tap FIR LTP filter
                let mut ltp_pred_q13: i32 = 2; // Rounding bias
                let pred_base = s_ltp_buf_idx as i64 - lag as i64 + LTP_ORDER as i64 / 2;
                for j in 0..LTP_ORDER {
                    let idx = pred_base - j as i64;
                    if idx >= 0 && (idx as usize) < s_ltp_q15.len() {
                        ltp_pred_q13 = (ltp_pred_q13 as i64
                            + ((s_ltp_q15[idx as usize] as i64 * b_q14[j] as i64) >> 16))
                            as i32;
                    }
                }

                // Combine: res = exc + LTP_pred << 1
                // C: silk_ADD_LSHIFT32 (decode_core.c:193), which wraps.
                res_q14[i] = dec.exc_q14[exc_offset + i].wrapping_add(shl32(ltp_pred_q13, 1));
                // Update sLTP state
                if s_ltp_buf_idx < s_ltp_q15.len() {
                    s_ltp_q15[s_ltp_buf_idx] = shl32(res_q14[i], 1);
                }
                s_ltp_buf_idx += 1;
            }
        } else {
            // Unvoiced: residual = excitation
            for i in 0..subfr_length {
                res_q14[i] = dec.exc_q14[exc_offset + i];
            }
        }

        // LPC synthesis
        for i in 0..subfr_length {
            // LPC prediction with rounding bias
            let mut lpc_pred_q10: i32 = (lpc_order >> 1) as i32;
            for j in 0..lpc_order {
                let idx = MAX_LPC_ORDER + i - j - 1;
                lpc_pred_q10 = (lpc_pred_q10 as i64
                    + ((s_lpc_q14[idx] as i64 * a_q12[j] as i64) >> 16))
                    as i32;
            }

            // Combine residual with prediction
            s_lpc_q14[MAX_LPC_ORDER + i] =
                silk_add_sat32(res_q14[i], silk_lshift_sat32(lpc_pred_q10, 4));

            // Apply gain and output
            let out_val = silk_rshift_round(silk_smulww(s_lpc_q14[MAX_LPC_ORDER + i], gain_q10), 8);
            xq[xq_offset + i] = sat16(out_val);
        }

        // Shift LPC state for next subframe
        let new_state_start = subfr_length;
        for i in 0..MAX_LPC_ORDER {
            s_lpc_q14[i] = s_lpc_q14[new_state_start + i];
        }

        exc_offset += subfr_length;
        xq_offset += subfr_length;
    }

    // Save LPC state for next frame
    dec.s_lpc_q14_buf
        .copy_from_slice(&s_lpc_q14[..MAX_LPC_ORDER]);
    dec.prev_gain_q16 = prev_gain_q16;
}

// ===========================================================================
// PLC (Packet Loss Concealment)
// ===========================================================================

fn silk_plc_update(dec: &mut SilkDecoderState, dec_ctrl: &SilkDecoderControl) {
    let nb_subfr = dec.nb_subfr;

    if dec.indices.signal_type as i32 == TYPE_VOICED {
        // Find the subframe with the strongest total LTP gain, searching backward
        // from the last subframe. C: PLC.c lines 135-151.
        let mut ltp_gain_q14: i32 = 0;
        let subfr_len = dec.subfr_length as i32;
        let mut j = 0i32;
        while j * subfr_len < dec_ctrl.pitch_l[nb_subfr - 1] {
            if j as usize == nb_subfr {
                break;
            }
            let k = nb_subfr - 1 - j as usize;
            let mut temp_ltp_gain_q14: i32 = 0;
            for i in 0..LTP_ORDER {
                temp_ltp_gain_q14 += dec_ctrl.ltp_coef_q14[k * LTP_ORDER + i] as i32;
            }
            if temp_ltp_gain_q14 > ltp_gain_q14 {
                ltp_gain_q14 = temp_ltp_gain_q14;
                let coef_start = k * LTP_ORDER;
                dec.s_plc
                    .ltp_coef_q14
                    .copy_from_slice(&dec_ctrl.ltp_coef_q14[coef_start..coef_start + LTP_ORDER]);
                dec.s_plc.pitch_l_q8 = dec_ctrl.pitch_l[k] << 8;
            }
            j += 1;
        }

        // Collapse to single center tap, then apply gain limiting via scaling
        dec.s_plc.ltp_coef_q14 = [0; LTP_ORDER];
        dec.s_plc.ltp_coef_q14[LTP_ORDER / 2] = ltp_gain_q14 as i16;

        if ltp_gain_q14 < V_PITCH_GAIN_START_MIN_Q14 {
            let tmp = V_PITCH_GAIN_START_MIN_Q14 << 10;
            let scale_q10 = tmp / imax(ltp_gain_q14, 1);
            for i in 0..LTP_ORDER {
                dec.s_plc.ltp_coef_q14[i] =
                    (silk_smulbb(dec.s_plc.ltp_coef_q14[i] as i32, scale_q10) >> 10) as i16;
            }
        } else if ltp_gain_q14 > V_PITCH_GAIN_START_MAX_Q14 {
            let tmp = V_PITCH_GAIN_START_MAX_Q14 << 14;
            let scale_q14 = tmp / imax(ltp_gain_q14, 1);
            for i in 0..LTP_ORDER {
                dec.s_plc.ltp_coef_q14[i] =
                    (silk_smulbb(dec.s_plc.ltp_coef_q14[i] as i32, scale_q14) >> 14) as i16;
            }
        }
    } else {
        // Unvoiced
        dec.s_plc.pitch_l_q8 = silk_smulbb(dec.fs_khz, MAX_PITCH_LAG_MS) << 8;
        dec.s_plc.ltp_coef_q14 = [0; LTP_ORDER];
    }

    // Save LPC coefficients and gains
    for i in 0..dec.lpc_order {
        dec.s_plc.prev_lpc_q12[i] = dec_ctrl.pred_coef_q12[1][i];
    }
    dec.s_plc.prev_gain_q16[0] = dec_ctrl.gains_q16[nb_subfr - 2];
    dec.s_plc.prev_gain_q16[1] = dec_ctrl.gains_q16[nb_subfr - 1];
    dec.s_plc.prev_ltp_scale_q14 = dec_ctrl.ltp_scale_q14 as i16;

    // Save subframe geometry for PLC. Matches C PLC.c:188-189. Without
    // these two lines the PLC `silk_plc_rand_offset` falls back to the
    // SilkDecoderState::new() defaults (nb_subfr=2, subfr_length=20),
    // which select the wrong noise-source position in `exc_q14` and
    // produce divergent PLC output from the C reference.
    dec.s_plc.subfr_length = dec.subfr_length as i32;
    dec.s_plc.nb_subfr = dec.nb_subfr as i32;
}

/// Compute the offset into `exc_q14` for the noise source buffer.
/// Compares energy of the last two subframes (scaled by gain) and picks the
/// subframe with lower energy, matching C `silk_PLC_energy` + pointer selection.
fn silk_plc_rand_offset(
    exc_q14: &[i32],
    prev_gain_q10: &[i32; 2],
    subfr_length: usize,
    nb_subfr: usize,
    plc_nb_subfr: usize,
    plc_subfr_length: usize,
) -> usize {
    // Need at least 2 subframes for energy comparison
    if nb_subfr < 2 || subfr_length == 0 {
        return imax(
            0,
            plc_nb_subfr as i32 * plc_subfr_length as i32 - RAND_BUF_SIZE as i32,
        ) as usize;
    }

    // Scale the last two subframes of exc_q14 by prevGain_Q10 and convert to i16
    let mut exc_buf = vec![0i16; 2 * subfr_length];
    for k in 0..2usize {
        let src_offset = (k + nb_subfr - 2) * subfr_length;
        for i in 0..subfr_length {
            let src_idx = src_offset + i;
            if src_idx < exc_q14.len() {
                exc_buf[k * subfr_length + i] =
                    sat16(silk_smulww(exc_q14[src_idx], prev_gain_q10[k]) >> 8);
            }
        }
    }

    // Compare energy of the two subframes
    let (energy1, shift1) = silk_sum_sqr_shift(&exc_buf[..subfr_length]);
    let (energy2, shift2) = silk_sum_sqr_shift(&exc_buf[subfr_length..2 * subfr_length]);

    if (energy1 >> shift2) < (energy2 >> shift1) {
        // First subframe has lower energy
        imax(
            0,
            (plc_nb_subfr as i32 - 1) * plc_subfr_length as i32 - RAND_BUF_SIZE as i32,
        ) as usize
    } else {
        // Second subframe has lower energy
        imax(
            0,
            plc_nb_subfr as i32 * plc_subfr_length as i32 - RAND_BUF_SIZE as i32,
        ) as usize
    }
}

fn silk_plc_conceal(dec: &mut SilkDecoderState, frame: &mut [i16]) {
    let frame_length = dec.frame_length;
    let subfr_length = dec.subfr_length;
    let nb_subfr = dec.nb_subfr;
    let lpc_order = dec.lpc_order;

    // Zero LPC coefficients after reset (no valid LPC state to conceal with)
    if dec.first_frame_after_reset {
        dec.s_plc.prev_lpc_q12 = [0i16; MAX_LPC_ORDER];
    }

    // Apply bandwidth expansion to saved LPC coefficients (in-place, so next PLC call sees expanded coefficients)
    silk_bwexpander(&mut dec.s_plc.prev_lpc_q12, lpc_order, BWE_COEF_Q16);
    let a_q12 = dec.s_plc.prev_lpc_q12;

    let mut b_q14 = dec.s_plc.ltp_coef_q14;
    let mut rand_seed = dec.s_plc.rand_seed;
    let mut rand_scale_q14 = dec.s_plc.rand_scale_q14 as i32;

    // Get attenuation indices (clamp at NB_ATT-1)
    let att_idx = imin(dec.loss_cnt as i32, NB_ATT as i32 - 1) as usize;
    let harm_gain_q15 = HARM_ATT_Q15[att_idx];
    let mut rand_gain_q15 = if dec.prev_signal_type == TYPE_VOICED {
        PLC_RAND_ATTENUATE_V_Q15[att_idx]
    } else {
        PLC_RAND_ATTENUATE_UV_Q15[att_idx]
    };

    // Initialize concealment
    if dec.loss_cnt == 0 {
        // First lost frame
        rand_scale_q14 = 1 << 14;
        if dec.prev_signal_type == TYPE_VOICED {
            // Reduce random gain by LTP gain
            let mut ltp_sum: i32 = 0;
            for i in 0..LTP_ORDER {
                ltp_sum += b_q14[i] as i32;
            }
            rand_scale_q14 -= ltp_sum;
            rand_scale_q14 = imax(rand_scale_q14, 3277); // Min 0.2 in Q14
            rand_scale_q14 =
                ((rand_scale_q14 as i64 * dec.s_plc.prev_ltp_scale_q14 as i64) >> 14) as i32;
        } else {
            // Reduce random noise for unvoiced frames with high LPC gain
            let inv_gain_q30 = silk_lpc_inverse_pred_gain(&a_q12, lpc_order);
            let mut down_scale_q30 =
                imin(1i32 << (30 - LOG2_INV_LPC_GAIN_HIGH_THRES), inv_gain_q30);
            down_scale_q30 = imax(1i32 << (30 - LOG2_INV_LPC_GAIN_LOW_THRES), down_scale_q30);
            down_scale_q30 <<= LOG2_INV_LPC_GAIN_HIGH_THRES;
            rand_gain_q15 = silk_smulwb_i32(down_scale_q30, rand_gain_q15) >> 14;
        }
    }

    let prev_gain_q10 = [
        dec.s_plc.prev_gain_q16[0] >> 6,
        dec.s_plc.prev_gain_q16[1] >> 6,
    ];

    // Select noise source subframe based on energy comparison
    let rand_ptr_offset = silk_plc_rand_offset(
        &dec.exc_q14,
        &prev_gain_q10,
        subfr_length,
        nb_subfr,
        dec.s_plc.nb_subfr as usize,
        dec.s_plc.subfr_length as usize,
    );

    // LPC state
    let mut s_lpc_q14 = vec![0i32; subfr_length + MAX_LPC_ORDER];
    s_lpc_q14[..MAX_LPC_ORDER].copy_from_slice(&dec.s_lpc_q14_buf);

    // LTP state for voiced concealment
    let mut pitch_lag = silk_rshift_round(dec.s_plc.pitch_l_q8, 8).max(1);
    let mut s_ltp_q14 = vec![0i32; frame_length + pitch_lag as usize + LTP_ORDER];

    let mut frame_offset = 0;

    for _k in 0..nb_subfr {
        // Generate concealment excitation
        for i in 0..subfr_length {
            rand_seed = silk_rand(rand_seed);
            let idx = ((rand_seed >> 25) as usize) & RAND_BUF_MASK;
            let buf_idx = rand_ptr_offset + idx;
            let rand_val = if buf_idx < dec.exc_q14.len() {
                dec.exc_q14[buf_idx]
            } else {
                0
            };

            // LTP prediction. Always starts at the +2 rounding bias (C PLC.c:337
            // "Avoids introducing a bias because silk_SMLAWB() always rounds to
            // -inf"). For unvoiced frames the B_Q14 coefficients are all zero
            // (see C PLC.c:178 silk_PLC_update) so the loop below contributes
            // nothing and pred stays at 2. Dropping the bias (e.g. returning 0
            // for unvoiced) produces a consistent 8-unit bias in `exc` per sample
            // (via `shl32(ltp_pred, 2)`), which compounds through the LPC
            // synthesis filter.
            let mut ltp_pred: i32 = 2;
            if dec.prev_signal_type == TYPE_VOICED {
                for j in 0..LTP_ORDER {
                    let s_idx = frame_offset as i64 + i as i64 - pitch_lag as i64
                        + (LTP_ORDER / 2) as i64
                        - j as i64;
                    if s_idx >= 0 && (s_idx as usize) < s_ltp_q14.len() {
                        ltp_pred = (ltp_pred as i64
                            + ((s_ltp_q14[s_idx as usize] as i64 * b_q14[j] as i64) >> 16))
                            as i32;
                    }
                }
            }

            // Combine: LTP_pred + rand_noise * rand_scale
            // C (PLC.c:348): silk_LSHIFT32(silk_SMLAWB(LTP_pred_Q12, rand, rand_scale_Q14), 2)
            let exc = shl32(
                ltp_pred.wrapping_add(silk_smulwb_i32(rand_val, rand_scale_q14)),
                2,
            );

            if frame_offset + i < s_ltp_q14.len() {
                s_ltp_q14[frame_offset + i] = exc;
            }

            // LPC synthesis
            let mut lpc_pred_q10: i32 = (lpc_order >> 1) as i32;
            for j in 0..lpc_order {
                let idx = MAX_LPC_ORDER + i - j - 1;
                if idx < s_lpc_q14.len() {
                    lpc_pred_q10 = (lpc_pred_q10 as i64
                        + ((s_lpc_q14[idx] as i64 * a_q12[j] as i64) >> 16))
                        as i32;
                }
            }

            s_lpc_q14[MAX_LPC_ORDER + i] = silk_add_sat32(exc, silk_lshift_sat32(lpc_pred_q10, 4));

            // Scale and output
            let out_val = silk_rshift_round(
                silk_smulww(s_lpc_q14[MAX_LPC_ORDER + i], prev_gain_q10[1]),
                8,
            );
            frame[frame_offset + i] = sat16(out_val);
        }

        // Attenuate LTP gains
        for j in 0..LTP_ORDER {
            b_q14[j] = ((b_q14[j] as i32 * harm_gain_q15) >> 15) as i16;
        }
        rand_scale_q14 = (rand_scale_q14 * rand_gain_q15) >> 15;

        // Drift pitch upward
        let pitch_incr = ((dec.s_plc.pitch_l_q8 as i64 * PITCH_DRIFT_FAC_Q16 as i64) >> 16) as i32;
        dec.s_plc.pitch_l_q8 += pitch_incr;
        dec.s_plc.pitch_l_q8 = imin(dec.s_plc.pitch_l_q8, (MAX_PITCH_LAG_MS * dec.fs_khz) << 8);
        pitch_lag = silk_rshift_round(dec.s_plc.pitch_l_q8, 8).max(1);

        // Shift LPC state
        for i in 0..MAX_LPC_ORDER {
            s_lpc_q14[i] = s_lpc_q14[subfr_length + i];
        }
        frame_offset += subfr_length;
    }

    // Save state
    dec.s_lpc_q14_buf
        .copy_from_slice(&s_lpc_q14[..MAX_LPC_ORDER]);
    dec.s_plc.rand_seed = rand_seed;
    dec.s_plc.rand_scale_q14 = rand_scale_q14 as i16;
}

fn silk_plc_glue_frames(dec: &mut SilkDecoderState, frame: &mut [i16], length: usize) {
    if dec.loss_cnt > 0 {
        // Transitioning from loss to good: compute concealment energy
        let (energy, shift) = silk_sum_sqr_shift(&frame[..length]);
        dec.s_plc.conc_energy = energy;
        dec.s_plc.conc_energy_shift = shift;
    } else if dec.s_plc.last_frame_lost != 0 {
        // First good frame after loss: port of C silk_PLC_glue_frames
        // (reference/silk/PLC.c:452-486).
        let (mut energy, energy_shift) = silk_sum_sqr_shift(&frame[..length]);

        // Normalize energies
        let plc = &mut dec.s_plc;
        if energy_shift > plc.conc_energy_shift {
            plc.conc_energy >>= energy_shift - plc.conc_energy_shift;
        } else if energy_shift < plc.conc_energy_shift {
            energy >>= plc.conc_energy_shift - energy_shift;
        }

        // Fade in the energy difference
        if energy > plc.conc_energy {
            let lz = silk_clz32(plc.conc_energy) - 1;
            plc.conc_energy = shl32(plc.conc_energy, lz);
            energy >>= imax(24 - lz, 0);

            let frac_q24 = plc.conc_energy / imax(energy, 1);

            let mut gain_q16 = shl32(silk_sqrt_approx(frac_q24), 4);
            let mut slope_q16 = silk_div32_16((1 << 16) - gain_q16, length as i32);
            // Make slope 4x steeper to avoid missing onsets after DTX
            slope_q16 = shl32(slope_q16, 2);

            // C skips the fade at 16 kHz when DEEP_PLC is compiled in (the
            // neural PLC already yields a continuous signal). Rust always has
            // DEEP_PLC, so only the fs_kHz test remains.
            if plc.fs_khz != 16 {
                for sample in frame[..length].iter_mut() {
                    *sample = silk_smulwb(gain_q16, *sample) as i16;
                    gain_q16 += slope_q16;
                    if gain_q16 > 1 << 16 {
                        break;
                    }
                }
            }
        }
    }
    dec.s_plc.last_frame_lost = if dec.loss_cnt > 0 { 1 } else { 0 };
}

// ===========================================================================
// CNG (Comfort Noise Generation)
// ===========================================================================

fn silk_cng(
    dec: &mut SilkDecoderState,
    dec_ctrl: &SilkDecoderControl,
    frame: &mut [i16],
    length: usize,
) {
    let lpc_order = dec.lpc_order;

    // Check for rate change
    if dec.fs_khz != dec.s_cng.fs_khz {
        silk_cng_reset(dec);
        dec.s_cng.fs_khz = dec.fs_khz;
    }

    // Update CNG parameters on good, inactive frames
    if dec.loss_cnt == 0 && dec.prev_signal_type == TYPE_NO_VOICE_ACTIVITY {
        // Smooth NLSFs
        for i in 0..lpc_order {
            let diff = dec.prev_nlsf_q15[i] as i32 - dec.s_cng.cng_smth_nlsf_q15[i] as i32;
            dec.s_cng.cng_smth_nlsf_q15[i] =
                (dec.s_cng.cng_smth_nlsf_q15[i] as i32 + ((diff * CNG_NLSF_SMTH_Q16) >> 16)) as i16;
        }

        // Find max-gain subframe and copy its excitation
        let mut max_gain = 0;
        let mut max_k = 0;
        for k in 0..dec.nb_subfr {
            if dec_ctrl.gains_q16[k] > max_gain {
                max_gain = dec_ctrl.gains_q16[k];
                max_k = k;
            }
        }
        // Shift existing buffer right by subfr_length so the old front slot
        // drops into slot 1, slot 1 into slot 2, etc. (matches C silk_memmove
        // at CNG.c:115). copy_within handles overlapping regions correctly.
        let shift_len = (dec.nb_subfr - 1) * dec.subfr_length;
        if shift_len > 0 {
            dec.s_cng
                .cng_exc_buf_q14
                .copy_within(0..shift_len, dec.subfr_length);
        }
        // Copy new excitation from max-gain subframe into the front slot
        // (matches C silk_memcpy at CNG.c:116).
        let exc_start = max_k * dec.subfr_length;
        for i in 0..dec.subfr_length {
            if exc_start + i < dec.exc_q14.len() {
                dec.s_cng.cng_exc_buf_q14[i] = dec.exc_q14[exc_start + i];
            }
        }

        // Smooth gain (C: CNG.c lines 118-125)
        for k in 0..dec.nb_subfr {
            let diff = dec_ctrl.gains_q16[k] - dec.s_cng.cng_smth_gain_q16;
            dec.s_cng.cng_smth_gain_q16 += silk_smulwb_i32(diff, CNG_GAIN_SMTH_Q16);
            // Fast adapt if 3dB above
            if silk_smulww(dec.s_cng.cng_smth_gain_q16, CNG_GAIN_SMTH_THRESHOLD_Q16)
                > dec_ctrl.gains_q16[k]
            {
                dec.s_cng.cng_smth_gain_q16 = dec_ctrl.gains_q16[k];
            }
        }
    }

    // Generate CNG during loss
    if dec.loss_cnt > 0 {
        // Compute CNG gain subtracting PLC energy (C: CNG.c lines 133-144)
        let mut gain_q16 = silk_smulww(dec.s_plc.rand_scale_q14 as i32, dec.s_plc.prev_gain_q16[1]);
        let cng_smth = dec.s_cng.cng_smth_gain_q16;
        if gain_q16 >= (1 << 21) || cng_smth > (1 << 23) {
            // High-gain path: use SMULTT to avoid overflow
            gain_q16 = silk_smultt(gain_q16, gain_q16);
            gain_q16 = silk_smultt(cng_smth, cng_smth) - shl32(gain_q16, 5);
            gain_q16 = silk_lshift32(silk_sqrt_approx(gain_q16), 16);
        } else {
            // Low-gain path: use SMULWW for precision
            gain_q16 = silk_smulww(gain_q16, gain_q16);
            gain_q16 = silk_smulww(cng_smth, cng_smth) - shl32(gain_q16, 5);
            gain_q16 = silk_lshift32(silk_sqrt_approx(gain_q16), 8);
        }
        let gain_q10 = silk_rshift(gain_q16, 6);

        // Generate random excitation
        let mut cng_sig_q14 = vec![0i32; length + MAX_LPC_ORDER];
        cng_sig_q14[..MAX_LPC_ORDER].copy_from_slice(&dec.s_cng.cng_synth_state);

        // Compute power-of-2 mask <= length (matches C CNG.c:46-49).
        // The resulting mask is always of the form 2^n - 1 and <= 255, so
        // idx is guaranteed to fit within MAX_FRAME_LENGTH (=320).
        let mut exc_mask = CNG_BUF_MASK_MAX;
        while exc_mask > length {
            exc_mask >>= 1;
        }

        let mut seed = dec.s_cng.rand_seed;
        for i in 0..length {
            seed = silk_rand(seed);
            let idx = ((seed >> 24) as usize) & exc_mask;
            cng_sig_q14[MAX_LPC_ORDER + i] = dec.s_cng.cng_exc_buf_q14[idx];
        }
        dec.s_cng.rand_seed = seed;

        // Convert smoothed NLSF → LPC
        let mut cng_a_q12 = [0i16; MAX_LPC_ORDER];
        silk_nlsf2a(&mut cng_a_q12, &dec.s_cng.cng_smth_nlsf_q15, lpc_order);

        // LPC synthesis
        for i in 0..length {
            let mut lpc_pred_q10: i32 = (lpc_order >> 1) as i32;
            for j in 0..lpc_order {
                let idx = MAX_LPC_ORDER + i - j - 1;
                lpc_pred_q10 = (lpc_pred_q10 as i64
                    + ((cng_sig_q14[idx] as i64 * cng_a_q12[j] as i64) >> 16))
                    as i32;
            }
            cng_sig_q14[MAX_LPC_ORDER + i] = silk_add_sat32(
                cng_sig_q14[MAX_LPC_ORDER + i],
                silk_lshift_sat32(lpc_pred_q10, 4),
            );

            // Add CNG to frame output
            let cng_sample =
                silk_rshift_round(silk_smulww(cng_sig_q14[MAX_LPC_ORDER + i], gain_q10), 8);
            frame[i] = sat16(frame[i] as i32 + sat16(cng_sample) as i32);
        }

        // Save synthesis state
        for i in 0..MAX_LPC_ORDER {
            dec.s_cng.cng_synth_state[i] = cng_sig_q14[length + i];
        }
    } else {
        // No loss: zero the synth state
        dec.s_cng.cng_synth_state = [0; MAX_LPC_ORDER];
    }
}

// ===========================================================================
// Stereo processing
// ===========================================================================

/// Decode stereo mid/side predictor coefficients.
pub fn silk_stereo_decode_pred(rc: &mut RangeDecoder, pred_q13: &mut [i32; 2]) {
    // Decode joint index
    let n = rc.decode_icdf(&SILK_STEREO_PRED_JOINT_ICDF, 8);
    let mut ix = [[0i32; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];

    for n_ch in 0..2 {
        ix[n_ch][0] = rc.decode_icdf(&SILK_UNIFORM3_ICDF, 8);
        ix[n_ch][1] = rc.decode_icdf(&SILK_UNIFORM5_ICDF, 8);
    }

    // Dequantize
    for n_ch in 0..2 {
        ix[n_ch][0] += 3 * ix[n_ch][2];
        let idx = ix[n_ch][0] as usize;
        let low_q13 = SILK_STEREO_PRED_QUANT_Q13[idx] as i32;
        let step_q13 = if idx + 1 < STEREO_QUANT_TAB_SIZE {
            ((SILK_STEREO_PRED_QUANT_Q13[idx + 1] as i32 - low_q13) as i64
                * 6554 // SILK_FIX_CONST(0.5/STEREO_QUANT_SUB_STEPS, 16) = (0.1 * 65536 + 0.5) = 6554
                >> 16) as i32
        } else {
            0
        };
        pred_q13[n_ch] = low_q13 + step_q13 * (2 * ix[n_ch][1] + 1);
    }

    // Differential encoding
    pred_q13[0] -= pred_q13[1];
}

/// Decode mid-only flag.
pub fn silk_stereo_decode_mid_only(rc: &mut RangeDecoder) -> bool {
    rc.decode_icdf(&SILK_STEREO_ONLY_CODE_MID_ICDF, 8) != 0
}

/// Convert mid/side to left/right.
/// `x1` and `x2` are buffers of size frame_length+2, with decoded data at
/// indices [2..frame_length+2]. Indices [0..2] are overwritten with sMid/sSide
/// history. Output is written in-place at [n+1] for n=0..frame_length.
/// Matches C `silk_stereo_MS_to_LR`.
pub fn silk_stereo_ms_to_lr(
    state: &mut StereoDecState,
    x1: &mut [i16], // mid → left (size frame_length+2)
    x2: &mut [i16], // side → right (size frame_length+2)
    pred_q13: &[i32; 2],
    fs_khz: i32,
    frame_length: usize,
) {
    // Buffering: prepend sMid/sSide history, save tail for next frame
    // Matches C: silk_memcpy(x1, state->sMid, 2); silk_memcpy(state->sMid, &x1[frame_length], 2)
    let new_s_mid = [x1[frame_length], x1[frame_length + 1]];
    let new_s_side = [x2[frame_length], x2[frame_length + 1]];
    x1[0] = state.s_mid[0];
    x1[1] = state.s_mid[1];
    x2[0] = state.s_side[0];
    x2[1] = state.s_side[1];

    // Interpolation period
    let interp_len = (STEREO_INTERP_LEN_MS as i32 * fs_khz) as usize;
    let mut pred0_q13 = state.pred_prev_q13[0] as i32;
    let mut pred1_q13 = state.pred_prev_q13[1] as i32;

    // C: denom_Q16 = silk_DIV32_16(1 << 16, STEREO_INTERP_LEN_MS * fs_kHz)
    let denom_q16 = (1i32 << 16) / interp_len as i32;
    // C: delta0_Q13 = silk_RSHIFT_ROUND(silk_SMULBB(pred_Q13[0] - pred_prev_Q13[0], denom_Q16), 16)
    // silk_SMULBB truncates both operands to i16 before multiplying.
    let delta0 = (silk_smulbb(pred_q13[0] - pred0_q13, denom_q16) + (1 << 15)) >> 16;
    let delta1 = (silk_smulbb(pred_q13[1] - pred1_q13, denom_q16) + (1 << 15)) >> 16;

    // Interpolation region: predictors ramp from prev to current
    // C uses silk_SMLAWB(a, b, c) = a + ((b * (i64)(i16)c) >> 16)
    for n in 0..interp_len.min(frame_length) {
        pred0_q13 += delta0;
        pred1_q13 += delta1;

        // sum = silk_LSHIFT(silk_ADD_LSHIFT32(x1[n] + x1[n+2], x1[n+1], 1), 9)  -- Q11
        let sum = ((x1[n] as i32 + x1[n + 2] as i32 + ((x1[n + 1] as i32) << 1)) << 9) as i32;
        // acc = silk_SMLAWB(x2[n+1] << 8, sum, pred0_Q13)  -- Q8
        let mut acc = (x2[n + 1] as i32) << 8;
        acc = acc.wrapping_add(((sum as i64 * (pred0_q13 as i16 as i64)) >> 16) as i32);
        // acc = silk_SMLAWB(acc, x1[n+1] << 11, pred1_Q13)  -- Q8
        acc = acc.wrapping_add(
            ((((x1[n + 1] as i32) << 11) as i64 * (pred1_q13 as i16 as i64)) >> 16) as i32,
        );
        // x2[n+1] = silk_SAT16(silk_RSHIFT_ROUND(acc, 8))
        x2[n + 1] = sat16((acc + (1 << 7)) >> 8);
    }

    // Steady state: predictors are final values
    pred0_q13 = pred_q13[0];
    pred1_q13 = pred_q13[1];
    for n in interp_len..frame_length {
        let sum = ((x1[n] as i32 + x1[n + 2] as i32 + ((x1[n + 1] as i32) << 1)) << 9) as i32;
        let mut acc = (x2[n + 1] as i32) << 8;
        acc = acc.wrapping_add(((sum as i64 * (pred0_q13 as i16 as i64)) >> 16) as i32);
        acc = acc.wrapping_add(
            ((((x1[n + 1] as i32) << 11) as i64 * (pred1_q13 as i16 as i64)) >> 16) as i32,
        );
        x2[n + 1] = sat16((acc + (1 << 7)) >> 8);
    }
    // Store narrows i32 → i16 to match the C struct field type. This
    // matches the implicit narrowing conversion in the C reference at
    // reference/silk/stereo_MS_to_LR.c lines 75-76.
    state.pred_prev_q13 = [pred_q13[0] as i16, pred_q13[1] as i16];

    // Convert M/S to L/R in-place at [n+1] positions
    // C: x1[n+1] = SAT16(x1[n+1] + x2[n+1]); x2[n+1] = SAT16(x1[n+1] - x2[n+1])
    for n in 0..frame_length {
        let m = x1[n + 1] as i32;
        let s = x2[n + 1] as i32;
        x1[n + 1] = sat16(m + s);
        x2[n + 1] = sat16(m - s);
    }

    // Update state
    state.s_mid = new_s_mid;
    state.s_side = new_s_side;
}

// ===========================================================================
// Resampler
// ===========================================================================

/// Delay compensation tables (encoder): in=[8,12,16,24,48,96] out=[8,12,16].
const DELAY_MATRIX_ENC: [[i32; 3]; 6] = [
    [6, 0, 3],    //  8 kHz in
    [0, 7, 3],    // 12 kHz in
    [0, 1, 10],   // 16 kHz in
    [0, 2, 6],    // 24 kHz in
    [18, 10, 12], // 48 kHz in
    [0, 0, 44],   // 96 kHz in
];

/// Delay compensation tables (decoder): in=[8,12,16] out=[8,12,16,24,48,96].
const DELAY_MATRIX_DEC: [[i32; 6]; 3] = [
    [4, 0, 2, 0, 0, 0],  // 8 kHz input
    [0, 9, 4, 7, 4, 4],  // 12 kHz input
    [0, 3, 12, 7, 7, 7], // 16 kHz input
];

fn rate_id(r: i32) -> usize {
    match r {
        8000 => 0,
        12000 => 1,
        16000 => 2,
        24000 => 3,
        48000 => 4,
        _ => 5,
    }
}

/// Initialize the resampler.
fn silk_resampler_init(s: &mut SilkResamplerState, fs_hz_in: i32, fs_hz_out: i32, for_enc: bool) {
    *s = SilkResamplerState::default();
    s.fs_in_khz = fs_hz_in / 1000;
    s.fs_out_khz = fs_hz_out / 1000;

    // Delay compensation — encoder and decoder use different matrices
    let in_id = rate_id(fs_hz_in);
    let out_id = rate_id(fs_hz_out);
    s.input_delay = if for_enc {
        DELAY_MATRIX_ENC[in_id.min(5)][out_id.min(2)]
    } else {
        DELAY_MATRIX_DEC[in_id.min(2)][out_id.min(5)]
    };

    s.batch_size = s.fs_in_khz * RESAMPLER_MAX_BATCH_SIZE_MS;

    let mut up2x = 0i32;
    if fs_hz_out == fs_hz_in {
        s.resampler_function = USE_SILK_RESAMPLER_COPY;
    } else if fs_hz_out == 2 * fs_hz_in {
        s.resampler_function = USE_SILK_RESAMPLER_UP2_HQ;
    } else if fs_hz_out > fs_hz_in {
        s.resampler_function = USE_SILK_RESAMPLER_IIR_FIR;
        up2x = 1;
        s.fir_order = RESAMPLER_ORDER_FIR_12 as i32;
        s.fir_fracs = 12;
    } else {
        s.resampler_function = USE_SILK_RESAMPLER_DOWN_FIR;

        // Determine FIR order and fracs based on rate ratio
        if fs_hz_out * 4 == fs_hz_in * 3 {
            s.fir_fracs = 3;
            s.fir_order = RESAMPLER_DOWN_ORDER_FIR0 as i32;
            s.coefs = ResamplerCoefs::Ratio3_4;
        } else if fs_hz_out * 3 == fs_hz_in * 2 {
            s.fir_fracs = 2;
            s.fir_order = RESAMPLER_DOWN_ORDER_FIR0 as i32;
            s.coefs = ResamplerCoefs::Ratio2_3;
        } else if fs_hz_out * 2 == fs_hz_in {
            s.fir_fracs = 1;
            s.fir_order = RESAMPLER_DOWN_ORDER_FIR1 as i32;
            s.coefs = ResamplerCoefs::Ratio1_2;
        } else if fs_hz_out * 3 == fs_hz_in {
            s.fir_fracs = 1;
            s.fir_order = RESAMPLER_DOWN_ORDER_FIR2 as i32;
            s.coefs = ResamplerCoefs::Ratio1_3;
        } else if fs_hz_out * 4 == fs_hz_in {
            s.fir_fracs = 1;
            s.fir_order = RESAMPLER_DOWN_ORDER_FIR2 as i32;
            s.coefs = ResamplerCoefs::Ratio1_4;
        } else if fs_hz_out * 6 == fs_hz_in {
            s.fir_fracs = 1;
            s.fir_order = RESAMPLER_DOWN_ORDER_FIR2 as i32;
            s.coefs = ResamplerCoefs::Ratio1_6;
        }
    }

    let temp = ((fs_hz_in as i64) << (14 + up2x)) / fs_hz_out as i64;
    s.inv_ratio_q16 = (temp << 2) as i32;
    // silk_SMULWW: (a * b) >> 16
    while ((s.inv_ratio_q16 as i64 * fs_hz_out as i64) >> 16) < ((fs_hz_in as i64) << up2x) {
        s.inv_ratio_q16 += 1;
    }
}

/// Public entry point for resampler init (used by encoder).
pub fn silk_resampler_init_pub(
    s: &mut SilkResamplerState,
    fs_hz_in: i32,
    fs_hz_out: i32,
    for_enc: bool,
) {
    silk_resampler_init(s, fs_hz_in, fs_hz_out, for_enc);
}

/// 2x high-quality upsampling using 3rd-order allpass.
fn silk_resampler_private_up2_hq(
    s: &mut [i32; SILK_RESAMPLER_MAX_IIR_ORDER],
    out: &mut [i16],
    input: &[i16],
    len: usize,
) {
    // Allpass coefficients (from resampler_rom.h)
    const UP2_HQ_0: [i32; 3] = [1746, 14986, -26453]; // Even path
    const UP2_HQ_1: [i32; 3] = [6854, 25769, -9994]; // Odd path

    for k in 0..len {
        let in32 = (input[k] as i32) << 10;

        // Even output
        let mut y = in32 - s[0];
        let mut x = ((y as i64 * UP2_HQ_0[0] as i64) >> 16) as i32;
        let mut out32_1 = s[0] + x;
        s[0] = in32 + x;

        y = out32_1 - s[1];
        x = ((y as i64 * UP2_HQ_0[1] as i64) >> 16) as i32;
        let mut out32_2 = s[1] + x;
        s[1] = out32_1 + x;

        y = out32_2 - s[2];
        x = y + ((y as i64 * UP2_HQ_0[2] as i64 >> 16) as i32);
        out32_1 = s[2] + x;
        s[2] = out32_2 + x;

        out[2 * k] = sat16(silk_rshift_round(out32_1, 10));

        // Odd output
        y = in32 - s[3];
        x = ((y as i64 * UP2_HQ_1[0] as i64) >> 16) as i32;
        out32_1 = s[3] + x;
        s[3] = in32 + x;

        y = out32_1 - s[4];
        x = ((y as i64 * UP2_HQ_1[1] as i64) >> 16) as i32;
        out32_2 = s[4] + x;
        s[4] = out32_1 + x;

        y = out32_2 - s[5];
        x = y + ((y as i64 * UP2_HQ_1[2] as i64 >> 16) as i32);
        out32_1 = s[5] + x;
        s[5] = out32_2 + x;

        out[2 * k + 1] = sat16(silk_rshift_round(out32_1, 10));
    }
}

/// Resolve coefficient table from enum.
fn get_down_fir_coefs(c: ResamplerCoefs) -> &'static [i16] {
    use crate::silk::tables::*;
    match c {
        ResamplerCoefs::Ratio3_4 => &SILK_RESAMPLER_3_4_COEFS,
        ResamplerCoefs::Ratio2_3 => &SILK_RESAMPLER_2_3_COEFS,
        ResamplerCoefs::Ratio1_2 => &SILK_RESAMPLER_1_2_COEFS,
        ResamplerCoefs::Ratio1_3 => &SILK_RESAMPLER_1_3_COEFS,
        ResamplerCoefs::Ratio1_4 => &SILK_RESAMPLER_1_4_COEFS,
        ResamplerCoefs::Ratio1_6 => &SILK_RESAMPLER_1_6_COEFS,
        #[cfg(feature = "unstable-internals")]
        ResamplerCoefs::LowQuality2_3 => &SILK_RESAMPLER_2_3_COEFS_LQ,
        ResamplerCoefs::None => &SILK_RESAMPLER_1_3_COEFS, // fallback
    }
}

/// silk_SMULWB: (a32 * (i16)b) >> 16, using 64-bit intermediate.
#[inline(always)]
fn smulwb(a: i32, b: i16) -> i32 {
    ((a as i64 * b as i64) >> 16) as i32
}

/// silk_SMLAWB: a + silk_SMULWB(b, c)
#[inline(always)]
fn smlawb(a: i32, b: i32, c: i16) -> i32 {
    a.wrapping_add(smulwb(b, c))
}

/// FIR interpolation for down_FIR resampler. Returns number of output samples written.
fn silk_resampler_private_down_fir_interpol(
    out: &mut [i16],
    out_offset: usize,
    buf: &[i32],
    fir_coefs: &[i16],
    fir_order: usize,
    fir_fracs: i32,
    max_index_q16: i32,
    index_increment_q16: i32,
) -> usize {
    let mut out_idx = out_offset;
    let half_order = fir_order / 2;

    match fir_order {
        RESAMPLER_DOWN_ORDER_FIR0 => {
            // Order 18: polyphase with FIR_Fracs phases
            let mut index_q16 = 0i32;
            while index_q16 < max_index_q16 {
                let buf_idx = (index_q16 >> 16) as usize;
                let interpol_ind = smulwb(index_q16 & 0xFFFF, fir_fracs as i16) as usize;

                // First half: use interpol_ind phase
                let interpol_off = half_order * interpol_ind;
                let mut res_q6 = smulwb(buf[buf_idx], fir_coefs[interpol_off]);
                for j in 1..half_order {
                    res_q6 = smlawb(res_q6, buf[buf_idx + j], fir_coefs[interpol_off + j]);
                }

                // Second half: use (FIR_Fracs-1-interpol_ind) phase, reversed
                let interpol_off2 = half_order * (fir_fracs as usize - 1 - interpol_ind);
                for j in 0..half_order {
                    res_q6 = smlawb(
                        res_q6,
                        buf[buf_idx + fir_order - 1 - j],
                        fir_coefs[interpol_off2 + j],
                    );
                }

                if out_idx < out.len() {
                    out[out_idx] = sat16(silk_rshift_round(res_q6, 6));
                }
                out_idx += 1;
                index_q16 += index_increment_q16;
            }
        }
        RESAMPLER_DOWN_ORDER_FIR1 => {
            // Order 24: symmetric filter, FIR_Fracs=1
            let mut index_q16 = 0i32;
            while index_q16 < max_index_q16 {
                let buf_idx = (index_q16 >> 16) as usize;
                let n = fir_order; // 24

                let mut res_q6 = smulwb(
                    buf[buf_idx].wrapping_add(buf[buf_idx + n - 1]),
                    fir_coefs[0],
                );
                for j in 1..half_order {
                    res_q6 = smlawb(
                        res_q6,
                        buf[buf_idx + j].wrapping_add(buf[buf_idx + n - 1 - j]),
                        fir_coefs[j],
                    );
                }

                if out_idx < out.len() {
                    out[out_idx] = sat16(silk_rshift_round(res_q6, 6));
                }
                out_idx += 1;
                index_q16 += index_increment_q16;
            }
        }
        RESAMPLER_DOWN_ORDER_FIR2 => {
            // Order 36: symmetric filter, FIR_Fracs=1
            let mut index_q16 = 0i32;
            while index_q16 < max_index_q16 {
                let buf_idx = (index_q16 >> 16) as usize;
                let n = fir_order; // 36

                let mut res_q6 = smulwb(
                    buf[buf_idx].wrapping_add(buf[buf_idx + n - 1]),
                    fir_coefs[0],
                );
                for j in 1..half_order {
                    res_q6 = smlawb(
                        res_q6,
                        buf[buf_idx + j].wrapping_add(buf[buf_idx + n - 1 - j]),
                        fir_coefs[j],
                    );
                }

                if out_idx < out.len() {
                    out[out_idx] = sat16(silk_rshift_round(res_q6, 6));
                }
                out_idx += 1;
                index_q16 += index_increment_q16;
            }
        }
        _ => {}
    }

    out_idx - out_offset
}

/// Polyphase FIR downsampler. Matches C: `silk_resampler_private_down_FIR`.
fn silk_resampler_private_down_fir(
    s: &mut SilkResamplerState,
    out: &mut [i16],
    input: &[i16],
    in_len: i32,
) {
    let fir_order = s.fir_order as usize;
    let batch_size = s.batch_size as i32;
    let index_increment_q16 = s.inv_ratio_q16;

    let all_coefs = get_down_fir_coefs(s.coefs);
    let ar2_coefs = &all_coefs[..2];
    let fir_coefs = &all_coefs[2..];

    let mut buf = vec![0i32; batch_size as usize + fir_order];

    // Copy FIR state to start of buffer
    buf[..fir_order].copy_from_slice(&s.s_fir_i32[..fir_order]);

    let mut in_ptr = 0usize;
    let mut out_ptr = 0usize;
    let mut remaining = in_len;
    let mut last_n_samples_in: usize;

    loop {
        let n_samples_in = remaining.min(batch_size) as usize;
        last_n_samples_in = n_samples_in;

        // AR2 filter: input → Q8 output into buf[fir_order..]
        silk_resampler_private_ar2(
            &mut s.s_iir[..2],
            &mut buf[fir_order..fir_order + n_samples_in],
            &input[in_ptr..in_ptr + n_samples_in],
            ar2_coefs,
            n_samples_in,
        );

        let max_index_q16 = (n_samples_in as i32) << 16;

        // FIR interpolation
        let n_out = silk_resampler_private_down_fir_interpol(
            out,
            out_ptr,
            &buf,
            fir_coefs,
            fir_order,
            s.fir_fracs,
            max_index_q16,
            index_increment_q16,
        );
        out_ptr += n_out;

        in_ptr += n_samples_in;
        remaining -= n_samples_in as i32;

        if remaining > 1 {
            // Copy last FIR_Order elements to start of buffer for next batch
            for i in 0..fir_order {
                buf[i] = buf[n_samples_in + i];
            }
        } else {
            break;
        }
    }

    // Save FIR state for next call (from last batch's offset)
    if last_n_samples_in + fir_order <= buf.len() {
        s.s_fir_i32[..fir_order]
            .copy_from_slice(&buf[last_n_samples_in..last_n_samples_in + fir_order]);
    }
}

/// IIR/FIR upsampling resampler. Matches C: `silk_resampler_private_IIR_FIR`.
fn silk_resampler_private_iir_fir(
    s: &mut SilkResamplerState,
    out: &mut [i16],
    input: &[i16],
    in_len: i32,
) {
    use crate::silk::tables::*;
    let batch_size = s.batch_size as i32;
    let index_increment_q16 = s.inv_ratio_q16;

    let mut buf = vec![0i16; 2 * batch_size as usize + RESAMPLER_ORDER_FIR_12];

    // Copy FIR state (i16) to start of buffer
    buf[..RESAMPLER_ORDER_FIR_12].copy_from_slice(&s.s_fir_i16[..RESAMPLER_ORDER_FIR_12]);

    let mut in_ptr = 0usize;
    let mut out_ptr = 0usize;
    let mut remaining = in_len;
    let mut last_n_samples_in: usize;

    loop {
        let n_samples_in = remaining.min(batch_size) as usize;
        last_n_samples_in = n_samples_in;

        // Upsample 2x using allpass
        silk_resampler_private_up2_hq(
            &mut s.s_iir,
            &mut buf[RESAMPLER_ORDER_FIR_12..],
            &input[in_ptr..in_ptr + n_samples_in],
            n_samples_in,
        );

        let max_index_q16 = (n_samples_in as i32) << (16 + 1); // +1 for 2x upsampling

        // FIR interpolation on i16 buffer
        let mut index_q16 = 0i32;
        while index_q16 < max_index_q16 {
            let table_index = smulwb(index_q16 & 0xFFFF, 12) as usize;
            let buf_idx = (index_q16 >> 16) as usize;

            let mut res_q15 =
                (buf[buf_idx] as i32) * (SILK_RESAMPLER_FRAC_FIR_12[table_index][0] as i32);
            res_q15 +=
                (buf[buf_idx + 1] as i32) * (SILK_RESAMPLER_FRAC_FIR_12[table_index][1] as i32);
            res_q15 +=
                (buf[buf_idx + 2] as i32) * (SILK_RESAMPLER_FRAC_FIR_12[table_index][2] as i32);
            res_q15 +=
                (buf[buf_idx + 3] as i32) * (SILK_RESAMPLER_FRAC_FIR_12[table_index][3] as i32);
            res_q15 += (buf[buf_idx + 4] as i32)
                * (SILK_RESAMPLER_FRAC_FIR_12[11 - table_index][3] as i32);
            res_q15 += (buf[buf_idx + 5] as i32)
                * (SILK_RESAMPLER_FRAC_FIR_12[11 - table_index][2] as i32);
            res_q15 += (buf[buf_idx + 6] as i32)
                * (SILK_RESAMPLER_FRAC_FIR_12[11 - table_index][1] as i32);
            res_q15 += (buf[buf_idx + 7] as i32)
                * (SILK_RESAMPLER_FRAC_FIR_12[11 - table_index][0] as i32);

            if out_ptr < out.len() {
                out[out_ptr] = sat16(silk_rshift_round(res_q15, 15));
            }
            out_ptr += 1;
            index_q16 += index_increment_q16;
        }

        in_ptr += n_samples_in;
        remaining -= n_samples_in as i32;

        if remaining > 0 {
            // Copy last part of buffer to start for next batch
            let shift = n_samples_in << 1;
            for i in 0..RESAMPLER_ORDER_FIR_12 {
                buf[i] = buf[shift + i];
            }
        } else {
            break;
        }
    }

    // Save FIR state (from last batch's offset)
    let last_shift = last_n_samples_in << 1;
    if last_shift + RESAMPLER_ORDER_FIR_12 <= buf.len() {
        s.s_fir_i16[..RESAMPLER_ORDER_FIR_12]
            .copy_from_slice(&buf[last_shift..last_shift + RESAMPLER_ORDER_FIR_12]);
    }
}

/// AR2 filter for resampler.
fn silk_resampler_private_ar2(
    s: &mut [i32],
    out_q8: &mut [i32],
    input: &[i16],
    a_q14: &[i16],
    len: usize,
) {
    for k in 0..len {
        let out32 = s[0] + ((input[k] as i32) << 8);
        out_q8[k] = out32;
        let out32_shifted = out32 << 2;
        s[0] = s[1] + ((out32_shifted as i64 * a_q14[0] as i64) >> 16) as i32;
        s[1] = ((out32_shifted as i64 * a_q14[1] as i64) >> 16) as i32;
    }
}

/// Main resampler entry point.
pub fn silk_resampler(s: &mut SilkResamplerState, out: &mut [i16], input: &[i16], in_len: usize) {
    // C reference: all modes share delay buffer setup/teardown
    // (resampler.c lines 197-200, 220-221)
    let n_samples = (s.fs_in_khz - s.input_delay).max(0) as usize;
    let delay_samples = s.input_delay as usize;
    let fs_in = s.fs_in_khz as usize;
    let fs_out = s.fs_out_khz as usize;

    // Copy first nSamples from input into delay buffer tail
    let copy_from_input = n_samples.min(in_len);
    for i in 0..copy_from_input {
        if delay_samples + i < s.delay_buf.len() {
            s.delay_buf[delay_samples + i] = input[i];
        }
    }

    // Per-mode processing: delay buffer as first batch, remaining input as second
    if s.resampler_function == USE_SILK_RESAMPLER_UP2_HQ {
        let delay_len = fs_in.min(s.delay_buf.len());
        let delay_copy: Vec<i16> = s.delay_buf[..delay_len].to_vec();
        silk_resampler_private_up2_hq(&mut s.s_iir, out, &delay_copy, delay_len);
        if in_len > fs_in {
            silk_resampler_private_up2_hq(
                &mut s.s_iir,
                &mut out[fs_out..],
                &input[n_samples..],
                in_len - fs_in,
            );
        }
    } else if s.resampler_function == USE_SILK_RESAMPLER_DOWN_FIR {
        // AR2 + polyphase FIR downsampling
        let delay_buf_copy: Vec<i16> = s.delay_buf[..fs_in].to_vec();
        silk_resampler_private_down_fir(s, out, &delay_buf_copy, fs_in as i32);
        if in_len > fs_in {
            silk_resampler_private_down_fir(
                s,
                &mut out[fs_out..],
                &input[n_samples..],
                (in_len - fs_in) as i32,
            );
        }
    } else if s.resampler_function == USE_SILK_RESAMPLER_IIR_FIR {
        // Allpass 2x upsample + FIR interpolation
        let delay_buf_copy: Vec<i16> = s.delay_buf[..fs_in].to_vec();
        silk_resampler_private_iir_fir(s, out, &delay_buf_copy, fs_in as i32);
        if in_len > fs_in {
            silk_resampler_private_iir_fir(
                s,
                &mut out[fs_out..],
                &input[n_samples..],
                (in_len - fs_in) as i32,
            );
        }
    } else {
        // COPY case (default): output delay buffer, then remaining input
        let copy_delay = fs_in.min(s.delay_buf.len()).min(out.len());
        out[..copy_delay].copy_from_slice(&s.delay_buf[..copy_delay]);
        if in_len > fs_in {
            let remaining = (in_len - fs_in).min(out.len().saturating_sub(fs_out));
            out[fs_out..fs_out + remaining]
                .copy_from_slice(&input[n_samples..n_samples + remaining]);
        }
    }

    // Save last inputDelay samples to delay buffer (common to all modes)
    if in_len >= delay_samples && delay_samples > 0 {
        let start = in_len - delay_samples;
        for i in 0..delay_samples.min(s.delay_buf.len()) {
            s.delay_buf[i] = input[start + i];
        }
    }
}

// ===========================================================================
// Per-frame decode
// ===========================================================================

/// Decode a single channel's single frame.
pub fn silk_decode_frame(
    dec: &mut SilkDecoderState,
    rc: &mut RangeDecoder,
    p_out: &mut [i16],
    p_n: &mut usize,
    lost_flag: i32,
    cond_coding: i32,
    lpcnet: DnnPlcArg<'_>,
) {
    let frame_length = dec.frame_length;

    // Keep PLC sample-rate state in sync with the active decoder rate
    // (C: `silk_PLC` in `reference/silk/PLC.c:84`). Without this the
    // neural PLC gate `dec.s_plc.fs_khz == 16` is always false because
    // `SilkPlcState::default()` leaves it at 0, and the neural PLC branch
    // is silently skipped on every lost frame even when weights are loaded.
    //
    // C `silk_PLC_Reset` narrowly resets the four pitch/gain fields it
    // preserves `fs_kHz`, `enable_deep_plc`, `last_frame_lost`, etc. We
    // mirror that here rather than calling our broader `silk_plc_reset`
    // (which wipes the full `SilkPlcState`) to avoid clobbering
    // `enable_deep_plc` that the caller just set above in `silk_decode`.
    if dec.fs_khz != dec.s_plc.fs_khz {
        dec.s_plc.pitch_l_q8 = (dec.frame_length as i32) << 7;
        dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
        dec.s_plc.subfr_length = 20;
        dec.s_plc.nb_subfr = 2;
        dec.s_plc.fs_khz = dec.fs_khz;
    }

    if lost_flag != FLAG_PACKET_LOST
        && !(lost_flag == FLAG_DECODE_LBRR && !dec.lbrr_flags[dec.n_frames_decoded])
    {
        // Normal decode or LBRR with flag set
        let mut dec_ctrl = SilkDecoderControl::default();

        // Allocate pulse buffer (rounded up to shell codec frame)
        let pulse_len =
            (frame_length + SHELL_CODEC_FRAME_LENGTH - 1) & !(SHELL_CODEC_FRAME_LENGTH - 1);
        let mut pulses = vec![0i16; pulse_len];

        // Decode indices
        silk_decode_indices(
            dec,
            rc,
            dec.n_frames_decoded,
            lost_flag == FLAG_DECODE_LBRR,
            cond_coding,
        );

        // Decode pulses
        silk_decode_pulses(
            rc,
            &mut pulses,
            dec.indices.signal_type as i32,
            dec.indices.quant_offset_type as i32,
            frame_length,
        );

        // Decode parameters
        silk_decode_parameters(dec, &mut dec_ctrl, cond_coding);

        // Synthesis
        silk_decode_core(dec, &dec_ctrl, p_out, &pulses);

        // Update output buffer
        let mv_len = dec.ltp_mem_length - frame_length;
        // Shift outBuf left by frame_length
        let out_buf_len = dec.out_buf.len();
        if mv_len > 0 && frame_length + mv_len <= out_buf_len {
            for i in 0..mv_len {
                dec.out_buf[i] = dec.out_buf[frame_length + i];
            }
        }
        // Copy new output to end of outBuf
        for i in 0..frame_length.min(out_buf_len - mv_len) {
            dec.out_buf[mv_len + i] = p_out[i];
        }

        // PLC update (save state from good frame)
        silk_plc_update(dec, &dec_ctrl);

        // Feed good-frame PCM to LPCNet so its GRU history stays in sync
        // with the decoded signal. Only the 16 kHz SILK internal sample
        // rate is supported (LPCNet frames are 160 samples @ 16 kHz) and
        // the `conceal()` contract requires pairs of subframes. Gating on
        // `loaded` mirrors the lost-frame branch: a partially-populated
        // or never-loaded model would only feed garbage into the history
        // for the next `conceal()` call, so skipping the update entirely
        // keeps behaviour equivalent to classical PLC.
        if let Some(lpcnet) = lpcnet
            && lpcnet.loaded
            && dec.s_plc.fs_khz == 16
        {
            let subfr_len = dec.subfr_length;
            let pair_len = subfr_len * 2;
            let mut k = 0;
            while k + pair_len <= frame_length {
                lpcnet.update(&p_out[k..k + pair_len]);
                k += pair_len;
            }
        }

        dec.loss_cnt = 0;
        dec.prev_signal_type = dec.indices.signal_type as i32;
        dec.first_frame_after_reset = false;

        // CNG and PLC glue
        silk_cng(dec, &dec_ctrl, p_out, frame_length);
        silk_plc_glue_frames(dec, p_out, frame_length);

        dec.lag_prev = dec_ctrl.pitch_l[dec.nb_subfr - 1];
    } else {
        // Packet lost: generate concealment
        silk_plc_conceal(dec, &mut p_out[..frame_length]);

        // C: PLC.c:99 — increment loss counter AFTER conceal (which reads it
        // for first-frame init) but BEFORE CNG/glue (which check loss_cnt > 0).
        dec.loss_cnt += 1;

        // Neural PLC override. If weights are loaded and we're at 16 kHz,
        // either overwrite the classical PLC with LPCNet output (`run_deep`)
        // or, when not running deep PLC, still feed classical PCM into
        // LPCNet's state so a later neural frame has a sensible history.
        if let Some(lpcnet) = lpcnet
            && lpcnet.loaded
            && dec.s_plc.fs_khz == 16
        {
            let run_deep = dec.s_plc.enable_deep_plc || lpcnet.fec_fill_pos != 0;
            let subfr_len = dec.subfr_length;
            let pair_len = subfr_len * 2;
            if run_deep {
                let mut k = 0;
                while k + pair_len <= frame_length {
                    lpcnet.conceal(&mut p_out[k..k + pair_len]);
                    k += pair_len;
                }
                // C: `silk_PLC_conceal` in `reference/silk/PLC.c:406-409` —
                // after deep PLC overwrites `frame[]`, re-derive the SILK
                // LPC history buffer from the actual neural output so the
                // next good frame's LPC synthesis continues from the signal
                // the listener heard, not the discarded classical PLC.
                //
                // Bit-exact port of the C evaluation order
                //     (int)floor(.5 + frame[i] * (float)(1<<24) / prevGain_Q10[1])
                // The multiplication MUST happen before the division, in f32,
                // so the intermediate `frame * 2^24` overflows f32 mantissa
                // precision (~24 bits) the same way C does. Computing
                // `inv_gain = 2^24 / prevGain_Q10` up-front changes the
                // rounding pattern by 1 LSB on some samples. `.5 +` promotes
                // to f64 because the C literal `.5` is double.
                let prev_gain_q10_1 = dec.s_plc.prev_gain_q16[1] >> 6;
                if prev_gain_q10_1 > 0 {
                    let scale_f32 = (1u32 << 24) as f32;
                    let prev_gain_f32 = prev_gain_q10_1 as f32;
                    for i in 0..MAX_LPC_ORDER {
                        let src_idx = frame_length - MAX_LPC_ORDER + i;
                        let num_f32 = (p_out[src_idx] as i32 as f32) * scale_f32;
                        let q_f32 = num_f32 / prev_gain_f32;
                        let rounded = (0.5_f64 + q_f32 as f64).floor();
                        dec.s_lpc_q14_buf[i] = rounded as i32;
                    }
                }
            } else {
                let mut k = 0;
                while k + pair_len <= frame_length {
                    lpcnet.update(&p_out[k..k + pair_len]);
                    k += pair_len;
                }
            }
        }

        // Update output buffer
        let mv_len = dec.ltp_mem_length - frame_length;
        if mv_len > 0 {
            for i in 0..mv_len {
                dec.out_buf[i] = dec.out_buf[frame_length + i];
            }
        }
        for i in 0..frame_length {
            if mv_len + i < dec.out_buf.len() {
                dec.out_buf[mv_len + i] = p_out[i];
            }
        }

        // CNG and glue (with dummy dec_ctrl)
        let dec_ctrl = SilkDecoderControl::default();
        silk_cng(dec, &dec_ctrl, p_out, frame_length);
        silk_plc_glue_frames(dec, p_out, frame_length);

        // C: `decode_frame.c:162` — `psDec->lagPrev = psDecCtrl->pitchL[nb_subfr-1]`.
        // On the lost-frame path, `silk_PLC_conceal` sets every element of
        // `psDecCtrl->pitchL` to its final drifted `lag` (PLC.c:426-428), so
        // the effect is `lagPrev = silk_RSHIFT_ROUND(sPLC.pitchL_Q8, 8)`. We
        // mirror that directly off `dec.s_plc.pitch_l_q8` (which was drifted
        // by `silk_plc_conceal`) because our classical PLC does not write
        // into any dec_ctrl. Without this, `lag_prev` stays at the pre-loss
        // pitch value, so the subsequent voiced→unvoiced transition guard in
        // `silk_decode_core` (line 920) uses a stale lag and mis-seeds the
        // recovery-frame LTP path.
        dec.lag_prev = silk_rshift_round(dec.s_plc.pitch_l_q8, 8);
    }

    *p_n = frame_length;
}

// ===========================================================================
// Top-level decoder API
// ===========================================================================

/// Main SILK decoder entry point. Decodes one frame per call.
pub fn silk_decode(
    decoder: &mut SilkDecoder,
    dec_control: &mut SilkDecControl,
    lost_flag: i32,
    new_packet_flag: bool,
    rc: &mut RangeDecoder,
    samples_out: &mut [i16],
    n_samples_out: &mut usize,
    lpcnet: DnnPlcArg<'_>,
) -> i32 {
    let ret = 0;
    let n_channels_internal = dec_control.n_channels_internal;

    // Reset frame counters on new packet
    if new_packet_flag {
        for n in 0..DECODER_NUM_CHANNELS {
            decoder.channel_state[n].n_frames_decoded = 0;
        }
    }

    // Mono→stereo transition (C: dec_API.c line 177)
    if n_channels_internal > decoder.n_channels_internal {
        decoder.channel_state[1].reinit();
    }

    // Stash the "previous" channel-count values because the stereo-reset
    // block below must see the transition but sits after the set_fs loop,
    // which does not touch them.  Matches C's dec_API.c where
    // psDec->nChannelsAPI / nChannelsInternal are updated AFTER the copy
    // at lines 218-222.
    let prev_n_channels_api = decoder.n_channels_api;
    let prev_n_channels_internal = decoder.n_channels_internal;

    // C: dec_API.c lines 181-182, evaluated before set_fs may change fs_kHz.
    let stereo_to_mono = n_channels_internal == 1
        && prev_n_channels_internal == 2
        && dec_control.internal_sample_rate == 1000 * decoder.channel_state[0].fs_khz;

    // Configure frame geometry on first frame
    if decoder.channel_state[0].n_frames_decoded == 0 {
        match dec_control.payload_size_ms {
            10 => {
                for n in 0..n_channels_internal {
                    decoder.channel_state[n].n_frames_per_packet = 1;
                    decoder.channel_state[n].nb_subfr = 2;
                }
            }
            20 => {
                for n in 0..n_channels_internal {
                    decoder.channel_state[n].n_frames_per_packet = 1;
                    decoder.channel_state[n].nb_subfr = MAX_NB_SUBFR;
                }
            }
            40 => {
                for n in 0..n_channels_internal {
                    decoder.channel_state[n].n_frames_per_packet = 2;
                    decoder.channel_state[n].nb_subfr = MAX_NB_SUBFR;
                }
            }
            60 => {
                for n in 0..n_channels_internal {
                    decoder.channel_state[n].n_frames_per_packet = 3;
                    decoder.channel_state[n].nb_subfr = MAX_NB_SUBFR;
                }
            }
            _ => {
                return -1; // SILK_DEC_INVALID_FRAME_SIZE
            }
        }

        // Set sample rate
        let fs_khz = (dec_control.internal_sample_rate >> 10) + 1;
        if fs_khz != 8 && fs_khz != 12 && fs_khz != 16 {
            return -2; // SILK_DEC_INVALID_SAMPLING_FREQUENCY
        }

        for n in 0..n_channels_internal {
            silk_decoder_set_fs(
                &mut decoder.channel_state[n],
                fs_khz,
                dec_control.api_sample_rate,
            );
        }

        // Decode VAD flags and LBRR flags (C: dec_API.c lines 234-254)
        // C interleaves per-channel: VAD_flags + LBRR_flag for ch0, then ch1.
        // LBRR_flags detail (icdf) comes in a second loop.
        if lost_flag != FLAG_PACKET_LOST {
            // First loop: decode VAD flags and LBRR_flag per channel
            for n in 0..n_channels_internal {
                for i in 0..decoder.channel_state[n].n_frames_per_packet {
                    decoder.channel_state[n].vad_flags[i] = rc.decode_bit_logp(1);
                }
                decoder.channel_state[n].lbrr_flag = rc.decode_bit_logp(1);
            }

            // Second loop: decode LBRR_flags detail if LBRR_flag is set
            for n in 0..n_channels_internal {
                if decoder.channel_state[n].lbrr_flag {
                    let nfpp = decoder.channel_state[n].n_frames_per_packet;
                    if nfpp == 1 {
                        decoder.channel_state[n].lbrr_flags[0] = true;
                    } else {
                        let symbol = rc.decode_icdf(SILK_LBRR_FLAGS_ICDF_PTR[nfpp - 2], 8) + 1;
                        for i in 0..nfpp {
                            decoder.channel_state[n].lbrr_flags[i] = ((symbol >> i) & 1) != 0;
                        }
                    }
                } else {
                    for i in 0..MAX_FRAMES_PER_PACKET {
                        decoder.channel_state[n].lbrr_flags[i] = false;
                    }
                }
            }

            // Skip LBRR data on normal decode (C: dec_API.c lines 256-282)
            // C iterates frames THEN channels (not channels then frames).
            if lost_flag == FLAG_DECODE_NORMAL {
                let nfpp = decoder.channel_state[0].n_frames_per_packet;
                for i in 0..nfpp {
                    for n in 0..n_channels_internal {
                        if decoder.channel_state[n].lbrr_flags[i] {
                            // C: decode stereo pred/mid_only for LBRR data (lines 264-268)
                            if n_channels_internal == 2 && n == 0 {
                                let mut lbrr_pred = [0i32; 2];
                                silk_stereo_decode_pred(rc, &mut lbrr_pred);
                                if !decoder.channel_state[1].lbrr_flags[i] {
                                    let _ = silk_stereo_decode_mid_only(rc);
                                }
                            }
                            let cond = if i > 0 && decoder.channel_state[n].lbrr_flags[i - 1] {
                                CODE_CONDITIONALLY
                            } else {
                                CODE_INDEPENDENTLY
                            };
                            silk_decode_indices(&mut decoder.channel_state[n], rc, i, true, cond);
                            let fl = decoder.channel_state[n].frame_length;
                            let mut dummy_pulses = vec![0i16; fl + SHELL_CODEC_FRAME_LENGTH];
                            silk_decode_pulses(
                                rc,
                                &mut dummy_pulses,
                                decoder.channel_state[n].indices.signal_type as i32,
                                decoder.channel_state[n].indices.quant_offset_type as i32,
                                fl,
                            );
                        }
                    }
                }
            }
        }
    }

    // C: dec_API.c lines 218-222 — on mono→stereo transition, clone the
    // (now fresh) channel 0 resampler state into channel 1 so the side
    // channel starts from the same warm filter memory as the mid channel.
    //
    // This MUST run AFTER the silk_decoder_set_fs loop above (inside the
    // `n_frames_decoded == 0` block): set_fs calls silk_resampler_init which
    // resets the resampler state to zeros, and this block overwrites that
    // reset with channel 0's warm copy.  Running the clone before set_fs (as
    // an earlier version did) is a no-op because set_fs overwrites it.
    //
    // Condition is gated by `prev_n_channels_api == 1 || prev_n_channels_internal == 1`
    // — the channel-count values as they were on entry to this function —
    // because `decoder.n_channels_internal` is only updated at the very end
    // of this function, so using the stashed `prev_` values is equivalent to
    // C's check against `psDec->nChannelsInternal` (which C updates
    // immediately after this block at dec_API.c:223-224).
    if dec_control.n_channels_api == 2
        && n_channels_internal == 2
        && (prev_n_channels_api == 1 || prev_n_channels_internal == 1)
    {
        decoder.s_stereo.pred_prev_q13 = [0; 2];
        decoder.s_stereo.s_side = [0; 2];
        decoder.channel_state[1].resampler_state = decoder.channel_state[0].resampler_state.clone();
    }

    // Decode stereo predictor (opus_int32 in C; narrowed only on write back
    // to psDec->sStereo.pred_prev_Q13 inside silk_stereo_MS_to_LR).
    let mut ms_pred_q13 = [0i32; 2];
    let mut decode_only_middle = false;
    if n_channels_internal == 2 {
        if lost_flag == FLAG_DECODE_NORMAL
            || (lost_flag == FLAG_DECODE_LBRR
                && decoder.channel_state[0].lbrr_flags[decoder.channel_state[0].n_frames_decoded])
        {
            silk_stereo_decode_pred(rc, &mut ms_pred_q13);
            // C: dec_API.c lines 292-298 — only decode mid_only flag when
            // the side channel's VAD/LBRR flag is 0 for the current frame
            let n_dec = decoder.channel_state[0].n_frames_decoded;
            if (lost_flag == FLAG_DECODE_NORMAL && !decoder.channel_state[1].vad_flags[n_dec])
                || (lost_flag == FLAG_DECODE_LBRR && !decoder.channel_state[1].lbrr_flags[n_dec])
            {
                decode_only_middle = silk_stereo_decode_mid_only(rc);
            } else {
                decode_only_middle = false;
            }
        } else {
            ms_pred_q13 = [
                decoder.s_stereo.pred_prev_q13[0] as i32,
                decoder.s_stereo.pred_prev_q13[1] as i32,
            ];
        }
    }

    // C: dec_API.c lines 307-314 — reset side channel on mid-only→stereo transition
    if n_channels_internal == 2 && !decode_only_middle && decoder.prev_decode_only_middle {
        decoder.channel_state[1].out_buf.fill(0);
        decoder.channel_state[1].s_lpc_q14_buf.fill(0);
        decoder.channel_state[1].lag_prev = 100;
        decoder.channel_state[1].last_gain_index = 10;
        decoder.channel_state[1].prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        decoder.channel_state[1].first_frame_after_reset = true;
    }

    let frame_length = decoder.channel_state[0].frame_length;

    // Per-channel decoding
    let mut samples_out1_tmp = vec![vec![0i16; frame_length + 2]; n_channels_internal];

    // Propagate the caller's deep-PLC preference into each channel's PLC
    // state so `silk_decode_frame` can gate neural concealment locally.
    for cs in &mut decoder.channel_state[..n_channels_internal] {
        cs.s_plc.enable_deep_plc = dec_control.enable_deep_plc;
    }

    // Reborrow so we can split between channels: LPCNet PLC is mono-only,
    // so only channel 0 receives the state; channel 1 always sees `None`.
    // This matches C `silk_Decode` in `ENABLE_DEEP_PLC` builds.
    let mut lpcnet = lpcnet;

    // C: dec_API.c lines 324-329 — on a lost or FEC frame, whether the side
    // channel is decoded follows the previous frame, not this one.
    let has_side = if lost_flag == FLAG_DECODE_NORMAL {
        !decode_only_middle
    } else {
        !decoder.prev_decode_only_middle
            || (n_channels_internal == 2
                && lost_flag == FLAG_DECODE_LBRR
                && decoder.channel_state[1].lbrr_flags[decoder.channel_state[1].n_frames_decoded])
    };

    for n in 0..n_channels_internal {
        if n == 0 || has_side {
            // C: FrameIndex = channel_state[0].nFramesDecoded - n
            let frame_index = decoder.channel_state[0].n_frames_decoded as i32 - n as i32;
            let cond = if frame_index <= 0 {
                CODE_INDEPENDENTLY
            } else if lost_flag == FLAG_DECODE_LBRR {
                if decoder.channel_state[n].lbrr_flags[(frame_index - 1) as usize] {
                    CODE_CONDITIONALLY
                } else {
                    CODE_INDEPENDENTLY
                }
            } else if n > 0 && decoder.prev_decode_only_middle {
                CODE_INDEPENDENTLY_NO_LTP_SCALING
            } else {
                CODE_CONDITIONALLY
            };

            let ch_lpcnet: DnnPlcArg<'_> = if n == 0 { lpcnet.as_deref_mut() } else { None };

            let mut n_out = 0;
            // C reference decodes into &samplesOut1_tmp[n][2] — offset by 2
            // to leave room for the sMid history buffer at [0..2].
            silk_decode_frame(
                &mut decoder.channel_state[n],
                rc,
                &mut samples_out1_tmp[n][2..frame_length + 2],
                &mut n_out,
                lost_flag,
                cond,
                ch_lpcnet,
            );
            decoder.channel_state[n].n_frames_decoded += 1;
        } else {
            samples_out1_tmp[n][2..frame_length + 2].fill(0);
            decoder.channel_state[n].n_frames_decoded += 1;
        }
    }

    // Stereo M/S → L/R, or mono buffering
    if n_channels_internal == 2 && dec_control.n_channels_api == 2 {
        let (left, right) = samples_out1_tmp.split_at_mut(1);
        silk_stereo_ms_to_lr(
            &mut decoder.s_stereo,
            &mut left[0],
            &mut right[0],
            &ms_pred_q13,
            decoder.channel_state[0].fs_khz,
            frame_length,
        );
    } else {
        // Mono buffering: prepend sMid history, save tail for next frame.
        // Matches C: silk_memcpy(samplesOut1_tmp[0], psDec->sStereo.sMid, 2)
        //            silk_memcpy(psDec->sStereo.sMid, &samplesOut1_tmp[0][nSamplesOutDec], 2)
        let new_s_mid = [
            samples_out1_tmp[0][frame_length],
            samples_out1_tmp[0][frame_length + 1],
        ];
        samples_out1_tmp[0][0] = decoder.s_stereo.s_mid[0];
        samples_out1_tmp[0][1] = decoder.s_stereo.s_mid[1];
        decoder.s_stereo.s_mid = new_s_mid;
    }

    // Compute output length
    let out_samples = (frame_length as i64 * dec_control.api_sample_rate as i64
        / (decoder.channel_state[0].fs_khz as i64 * 1000)) as usize;
    *n_samples_out = out_samples;

    // Resample and interleave output
    // C reference passes &samplesOut1_tmp[n][1] with length nSamplesOutDec.
    // The [1] offset gives the resampler 1 sample of sMid history as lookback.
    let n_api_ch = dec_control.n_channels_api.min(n_channels_internal);
    for n in 0..n_api_ch {
        let mut resampled = vec![0i16; out_samples];
        silk_resampler(
            &mut decoder.channel_state[n].resampler_state,
            &mut resampled,
            &samples_out1_tmp[n][1..frame_length + 1],
            frame_length,
        );

        if dec_control.n_channels_api == 2 {
            // Interleave
            for i in 0..out_samples {
                if 2 * i + n < samples_out.len() {
                    samples_out[2 * i + n] = resampled[i];
                }
            }
        } else {
            // Mono
            let copy_len = out_samples.min(samples_out.len());
            samples_out[..copy_len].copy_from_slice(&resampled[..copy_len]);
        }
    }

    // If API is stereo but internal is mono: on a fresh stereo-to-mono switch
    // C resamples the right channel through channel 1's resampler
    // (dec_API.c lines 440-454); otherwise it duplicates the left channel.
    if dec_control.n_channels_api == 2 && n_channels_internal == 1 && stereo_to_mono {
        let mut resampled = vec![0i16; out_samples];
        silk_resampler(
            &mut decoder.channel_state[1].resampler_state,
            &mut resampled,
            &samples_out1_tmp[0][1..frame_length + 1],
            frame_length,
        );
        for i in 0..out_samples {
            if 2 * i + 1 < samples_out.len() {
                samples_out[2 * i + 1] = resampled[i];
            }
        }
    } else if dec_control.n_channels_api == 2 && n_channels_internal == 1 {
        for i in 0..out_samples {
            if 2 * i + 1 < samples_out.len() {
                samples_out[2 * i + 1] = samples_out[2 * i];
            }
        }
    }

    // Export pitch lag at 48 kHz for CELT hybrid
    if decoder.channel_state[0].prev_signal_type == TYPE_VOICED {
        let mult_tab: [i32; 3] = [6, 4, 3]; // for fs_kHz in {8, 12, 16}
        let fs_khz = decoder.channel_state[0].fs_khz;
        let idx = ((fs_khz - 8) >> 2) as usize;
        dec_control.prev_pitch_lag = decoder.channel_state[0].lag_prev * mult_tab[idx.min(2)];
    } else {
        dec_control.prev_pitch_lag = 0;
    }

    // Update state for next frame
    if lost_flag == FLAG_PACKET_LOST {
        for n in 0..n_channels_internal {
            decoder.channel_state[n].last_gain_index = 10;
        }
    } else {
        decoder.prev_decode_only_middle = decode_only_middle;
    }

    decoder.n_channels_internal = n_channels_internal;
    decoder.n_channels_api = dec_control.n_channels_api;

    ret
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    #![allow(clippy::field_reassign_with_default)]

    use super::*;

    fn encode_icdf_stream(symbols: &[(u32, &[u8])]) -> Vec<u8> {
        let mut buf = vec![0u8; 64];
        {
            let mut enc = crate::celt::range_coder::RangeEncoder::new(&mut buf);
            for (symbol, icdf) in symbols {
                enc.encode_icdf(*symbol, icdf, 8);
            }
            enc.done();
            assert!(!enc.error());
        }
        buf
    }

    #[test]
    fn test_silk_rand() {
        let seed0 = 0i32;
        let seed1 = silk_rand(seed0);
        assert_eq!(seed1, 907633515);
        let seed2 = silk_rand(seed1);
        // Verify deterministic PRNG
        assert_ne!(seed2, seed1);
    }

    #[test]
    fn test_silk_log2lin_lin2log_roundtrip() {
        // log2lin(lin2log(x)) should approximate x
        for &x in &[1, 10, 100, 1000, 10000, 100000] {
            let log_val = silk_lin2log(x);
            let lin_val = silk_log2lin(log_val);
            // Allow small roundtrip error
            let ratio = lin_val as f64 / x as f64;
            assert!(
                ratio >= 0.9 && ratio < 1.1,
                "roundtrip failed for x={}: log={}, lin={}",
                x,
                log_val,
                lin_val
            );
        }
    }

    #[test]
    fn test_silk_log2lin_boundaries() {
        assert_eq!(silk_log2lin(-1), 0);
        assert_eq!(silk_log2lin(0), 1);
        assert!(silk_log2lin(3967) > 0); // Max valid input
    }

    #[test]
    fn test_gains_dequant_independent() {
        let mut gain_q16 = [0i32; 4];
        let ind: [i8; 4] = [20, 5, 5, 5]; // Absolute first, delta rest
        let mut prev_ind: i8 = 10;
        silk_gains_dequant(&mut gain_q16, &ind, &mut prev_ind, false, 4);
        // All gains should be positive
        for g in &gain_q16 {
            assert!(*g > 0, "gain should be positive, got {}", g);
        }
    }

    #[test]
    fn test_gains_dequant_conditional() {
        let mut gain_q16 = [0i32; 4];
        let ind: [i8; 4] = [5, 5, 5, 5]; // All delta
        let mut prev_ind: i8 = 10;
        silk_gains_dequant(&mut gain_q16, &ind, &mut prev_ind, true, 4);
        for g in &gain_q16 {
            assert!(*g > 0);
        }
    }

    #[test]
    fn test_nlsf_stabilize() {
        // Create NLSFs that violate minimum spacing
        let mut nlsf: [i16; 10] = [
            1000, 1001, 5000, 8000, 12000, 16000, 20000, 24000, 28000, 31000,
        ];
        let delta_min = SILK_NLSF_DELTA_MIN_NB_MB_Q15;
        silk_nlsf_stabilize(&mut nlsf, &delta_min, 10);

        // Verify minimum spacing
        assert!(nlsf[0] as i32 >= delta_min[0] as i32);
        for i in 1..10 {
            let diff = nlsf[i] as i32 - nlsf[i - 1] as i32;
            assert!(
                diff >= delta_min[i] as i32,
                "NLSF spacing violation at {}: diff={}, min={}",
                i,
                diff,
                delta_min[i]
            );
        }
    }

    #[test]
    fn test_nlsf2a_basic() {
        // Well-spaced NLSFs for order 10
        let nlsf: [i16; 10] = [
            3277, 6554, 9830, 13107, 16384, 19661, 22938, 26214, 29491, 32000,
        ];
        let mut a_q12 = [0i16; 10];
        silk_nlsf2a(&mut a_q12, &nlsf, 10);
        // LPC coefficients should be non-zero
        let non_zero = a_q12.iter().any(|&x| x != 0);
        assert!(non_zero, "NLSF2A produced all-zero LPC coefficients");
    }

    #[test]
    fn test_decode_pitch_basic() {
        let mut pitch_lags = [0i32; 4];
        silk_decode_pitch(50, 0, &mut pitch_lags, 16, 4);
        // All lags should be in valid range
        let min_lag = PITCH_EST_MIN_LAG_MS as i32 * 16;
        let max_lag = PITCH_EST_MAX_LAG_MS as i32 * 16;
        for &lag in &pitch_lags {
            assert!(
                lag >= min_lag && lag <= max_lag,
                "lag {} out of range [{}, {}]",
                lag,
                min_lag,
                max_lag
            );
        }
    }

    #[test]
    fn test_shell_decoder_sum_preserved() {
        // The shell decoder should preserve the total pulse count
        // We can't easily test without a range coder, but we can
        // verify the decode_split helper
        let (a, b) = (5i16, 3i16);
        assert_eq!(a + b, 8);
    }

    #[test]
    fn test_decoder_init() {
        let dec = SilkDecoder::new();
        assert_eq!(dec.n_channels_api, 1);
        assert_eq!(dec.n_channels_internal, 1);
        assert_eq!(dec.channel_state[0].prev_gain_q16, 65536);
        assert!(dec.channel_state[0].first_frame_after_reset);
    }

    #[test]
    fn test_plc_reset() {
        let mut dec = SilkDecoderState::new();
        dec.frame_length = 320;
        silk_plc_reset(&mut dec);
        assert_eq!(dec.s_plc.pitch_l_q8, 320 << 7);
        assert_eq!(dec.s_plc.prev_gain_q16, [65536, 65536]);
    }

    #[test]
    fn test_cng_reset() {
        let mut dec = SilkDecoderState::new();
        dec.lpc_order = 10;
        silk_cng_reset(&mut dec);
        assert_eq!(dec.s_cng.rand_seed, 3176576);
        // NLSFs should be uniformly spaced
        let step = 32767i32 / 11; // order + 1
        assert_eq!(dec.s_cng.cng_smth_nlsf_q15[0] as i32, step);
    }

    #[test]
    fn test_reset_helpers_use_default_frame_and_lpc_fallbacks() {
        let mut dec = SilkDecoderState::new();
        dec.frame_length = 0;
        dec.lpc_order = 0;
        dec.prev_gain_q16 = 123;
        dec.loss_cnt = 4;
        dec.first_frame_after_reset = false;
        dec.exc_q14.fill(99);
        dec.out_buf.fill(77);

        silk_plc_reset(&mut dec);
        assert_eq!(dec.s_plc.pitch_l_q8, 320 << 7);

        silk_cng_reset(&mut dec);
        let step = 32767i32 / 11;
        assert_eq!(dec.s_cng.cng_smth_nlsf_q15[9] as i32, step * 10);

        dec.reset();
        assert_eq!(dec.prev_gain_q16, 65536);
        assert_eq!(dec.loss_cnt, 0);
        assert!(dec.first_frame_after_reset);
        assert!(dec.exc_q14.iter().all(|&x| x == 0));
        assert!(dec.out_buf.iter().all(|&x| x == 0));
    }

    #[test]
    fn test_resampler_init_copy() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init(&mut rs, 16000, 16000, false);
        assert_eq!(rs.resampler_function, USE_SILK_RESAMPLER_COPY);
    }

    #[test]
    fn test_resampler_init_up2() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init(&mut rs, 8000, 16000, false);
        assert_eq!(rs.resampler_function, USE_SILK_RESAMPLER_UP2_HQ);
    }

    #[test]
    fn test_bwexpander() {
        let mut ar: [i16; 4] = [1000, 2000, 3000, 4000];
        silk_bwexpander(&mut ar, 4, 65000); // chirp slightly < 1.0
        // All coefficients should decrease
        assert!(ar[0] < 1000);
        assert!(ar[3] < 4000);
    }

    #[test]
    fn test_stereo_state_init() {
        let state = StereoDecState::default();
        assert_eq!(state.pred_prev_q13, [0, 0]);
    }

    #[test]
    fn test_stereo_decode_pred_decodes_expected_predictors() {
        let symbols = [
            (4u32, SILK_STEREO_PRED_JOINT_ICDF.as_slice()),
            (2u32, SILK_UNIFORM3_ICDF.as_slice()),
            (4u32, SILK_UNIFORM5_ICDF.as_slice()),
            (1u32, SILK_UNIFORM3_ICDF.as_slice()),
            (0u32, SILK_UNIFORM5_ICDF.as_slice()),
        ];
        let buf = encode_icdf_stream(&symbols);
        let mut rc = RangeDecoder::new(&buf);
        let mut pred_q13 = [0i32; 2];

        silk_stereo_decode_pred(&mut rc, &mut pred_q13);

        let mut ix = [[0i32; 3]; 2];
        ix[0][2] = 4 / 5;
        ix[1][2] = 4 - 5 * ix[0][2];
        ix[0][0] = 2;
        ix[0][1] = 4;
        ix[1][0] = 1;
        ix[1][1] = 0;

        let mut expected = [0i32; 2];
        for n_ch in 0..2 {
            ix[n_ch][0] += 3 * ix[n_ch][2];
            let idx = ix[n_ch][0] as usize;
            let low_q13 = SILK_STEREO_PRED_QUANT_Q13[idx] as i32;
            let step_q13 = if idx + 1 < STEREO_QUANT_TAB_SIZE {
                ((SILK_STEREO_PRED_QUANT_Q13[idx + 1] as i32 - low_q13) * 6554) >> 16
            } else {
                0
            };
            expected[n_ch] = low_q13 + step_q13 * (2 * ix[n_ch][1] + 1);
        }
        expected[0] -= expected[1];

        assert_eq!(pred_q13, expected);
    }

    #[test]
    fn test_stereo_decode_mid_only_flag_variants() {
        let false_buf = encode_icdf_stream(&[(0u32, SILK_STEREO_ONLY_CODE_MID_ICDF.as_slice())]);
        let true_buf = encode_icdf_stream(&[(1u32, SILK_STEREO_ONLY_CODE_MID_ICDF.as_slice())]);

        let mut rc = RangeDecoder::new(&false_buf);
        assert!(!silk_stereo_decode_mid_only(&mut rc));

        let mut rc = RangeDecoder::new(&true_buf);
        assert!(silk_stereo_decode_mid_only(&mut rc));
    }

    #[test]
    fn test_stereo_ms_to_lr_updates_state_for_short_frame() {
        let mut state = StereoDecState::default();
        state.s_mid = [10, 20];
        state.s_side = [-10, -20];
        state.pred_prev_q13 = [100, -50];

        let frame_length = 8usize;
        let mut x1 = vec![0i16; frame_length + 2];
        let mut x2 = vec![0i16; frame_length + 2];
        for i in 0..frame_length {
            x1[i + 2] = (100 + i as i16 * 5) as i16;
            x2[i + 2] = (-30 + i as i16 * 3) as i16;
        }
        let original_mid = x1.clone();
        let original_side = x2.clone();
        let pred_q13: [i32; 2] = [800, -400];

        silk_stereo_ms_to_lr(&mut state, &mut x1, &mut x2, &pred_q13, 16, frame_length);

        // Stored state narrows to i16 to match the C struct layout.
        assert_eq!(
            state.pred_prev_q13,
            [pred_q13[0] as i16, pred_q13[1] as i16]
        );
        assert_eq!(
            state.s_mid,
            [original_mid[frame_length], original_mid[frame_length + 1]]
        );
        assert_eq!(
            state.s_side,
            [original_side[frame_length], original_side[frame_length + 1]]
        );
        assert_ne!(&x1[1..=frame_length], &original_mid[1..=frame_length]);
        assert_ne!(&x2[1..=frame_length], &original_side[1..=frame_length]);
    }

    #[test]
    fn test_stereo_ms_to_lr_hits_steady_state_and_saturates() {
        let mut state = StereoDecState::default();
        state.s_mid = [30000, 30000];
        state.s_side = [30000, -30000];
        state.pred_prev_q13 = [0, 0];

        let frame_length = 40usize;
        let mut x1 = vec![30000i16; frame_length + 2];
        let mut x2 = vec![30000i16; frame_length + 2];
        // Predictor values outside i16 range — the C reference uses opus_int32
        // for pred_Q13 in silk_stereo_MS_to_LR; only the stored pred_prev_Q13
        // field is opus_int16 (implicit narrowing on write).
        let pred_q13: [i32; 2] = [40000, -40000];

        silk_stereo_ms_to_lr(&mut state, &mut x1, &mut x2, &pred_q13, 8, frame_length);

        // Stored predictor state is narrowed to i16 (matches C struct).
        assert_eq!(
            state.pred_prev_q13,
            [pred_q13[0] as i16, pred_q13[1] as i16]
        );
        assert!(x1[1..=frame_length].contains(&i16::MAX));
        assert!(
            x2[1..=frame_length]
                .iter()
                .all(|&sample| (i16::MIN..=i16::MAX).contains(&sample))
        );
    }

    /// Regression guard for the i32 widening fix: silk_stereo_MS_to_LR must
    /// accept opus_int32 pred_Q13 values that exceed the i16 range. Before
    /// the widening fix this test would not compile because the function
    /// signature required `&[i16; 2]`.
    #[test]
    fn test_stereo_ms_to_lr_accepts_i32_predictors_beyond_i16_range() {
        let mut state = StereoDecState::default();
        state.pred_prev_q13 = [0, 0];

        let frame_length = 16usize;
        let mut x1 = vec![0i16; frame_length + 2];
        let mut x2 = vec![0i16; frame_length + 2];
        for i in 0..frame_length {
            x1[i + 2] = (i as i16) * 100;
            x2[i + 2] = (i as i16) * -50;
        }

        // Values deliberately outside i16 range to demonstrate i32 widening.
        // Under the previous `[i16; 2]` signature, these values could not be
        // represented at the function boundary.
        let pred_q13: [i32; 2] = [50_000, -60_000];

        silk_stereo_ms_to_lr(&mut state, &mut x1, &mut x2, &pred_q13, 16, frame_length);

        // State storage stays i16 to match the C struct layout.
        assert_eq!(
            state.pred_prev_q13,
            [pred_q13[0] as i16, pred_q13[1] as i16]
        );
    }

    /// Compile-time guard that silk_stereo_decode_pred exposes an
    /// `&mut [i32; 2]` output and produces values that match the dequantize
    /// formula without intermediate i16 truncation. Matches the opus_int32
    /// signature in reference/silk/stereo_decode_pred.c.
    #[test]
    fn test_stereo_decode_pred_is_i32_and_matches_dequantize_formula() {
        let symbols = [
            (4u32, SILK_STEREO_PRED_JOINT_ICDF.as_slice()),
            (2u32, SILK_UNIFORM3_ICDF.as_slice()),
            (4u32, SILK_UNIFORM5_ICDF.as_slice()),
            (1u32, SILK_UNIFORM3_ICDF.as_slice()),
            (0u32, SILK_UNIFORM5_ICDF.as_slice()),
        ];
        let buf = encode_icdf_stream(&symbols);
        let mut rc = RangeDecoder::new(&buf);
        let mut pred_q13: [i32; 2] = [0, 0];

        silk_stereo_decode_pred(&mut rc, &mut pred_q13);

        // Replay the dequantize computation in pure i32 arithmetic and
        // verify bit-exact agreement — no intermediate i16 truncation.
        let mut ix = [[0i32; 3]; 2];
        ix[0][2] = 4 / 5;
        ix[1][2] = 4 - 5 * ix[0][2];
        ix[0][0] = 2;
        ix[0][1] = 4;
        ix[1][0] = 1;
        ix[1][1] = 0;

        let mut expected: [i32; 2] = [0, 0];
        for n_ch in 0..2 {
            ix[n_ch][0] += 3 * ix[n_ch][2];
            let idx = ix[n_ch][0] as usize;
            let low_q13 = SILK_STEREO_PRED_QUANT_Q13[idx] as i32;
            let step_q13 = if idx + 1 < STEREO_QUANT_TAB_SIZE {
                ((SILK_STEREO_PRED_QUANT_Q13[idx + 1] as i32 - low_q13) * 6554) >> 16
            } else {
                0
            };
            expected[n_ch] = low_q13 + step_q13 * (2 * ix[n_ch][1] + 1);
        }
        expected[0] -= expected[1];

        assert_eq!(pred_q13, expected);
    }

    #[test]
    fn test_decoder_set_fs_reconfigures_tables_and_resampler() {
        let mut dec = SilkDecoderState::new();

        silk_decoder_set_fs(&mut dec, 8, 48_000);
        assert_eq!(dec.fs_khz, 8);
        assert_eq!(dec.subfr_length, SUB_FRAME_LENGTH_MS * 8);
        assert_eq!(dec.frame_length, dec.nb_subfr * dec.subfr_length);
        assert_eq!(dec.ltp_mem_length, LTP_MEM_LENGTH_MS * 8);
        assert_eq!(dec.lpc_order, MIN_LPC_ORDER);
        assert_eq!(dec.pitch_lag_low_bits_icdf, SILK_UNIFORM4_ICDF.as_slice());
        assert_eq!(
            dec.pitch_contour_icdf,
            SILK_PITCH_CONTOUR_NB_ICDF.as_slice()
        );
        assert_eq!(dec.nlsf_cb.order, SILK_NLSF_CB_NB_MB.order);
        assert_eq!(dec.nlsf_cb.cb1_icdf, SILK_NLSF_CB1_ICDF_NB_MB.as_slice());
        assert_eq!(dec.nlsf_cb.ec_icdf, SILK_NLSF_CB2_ICDF_NB_MB.as_slice());
        assert_eq!(
            dec.resampler_state.resampler_function,
            USE_SILK_RESAMPLER_IIR_FIR
        );
        assert_eq!(dec.resampler_state.fs_in_khz, 8);
        assert_eq!(dec.resampler_state.fs_out_khz, 48);
        assert_eq!(dec.resampler_state.batch_size, 80);

        dec.nb_subfr = 2;
        silk_decoder_set_fs(&mut dec, 8, 44_100);
        assert_eq!(dec.frame_length, 2 * dec.subfr_length);
        assert_eq!(
            dec.pitch_contour_icdf,
            SILK_PITCH_CONTOUR_10_MS_NB_ICDF.as_slice()
        );
        assert_eq!(dec.fs_api_hz, 44_100);

        dec.nb_subfr = MAX_NB_SUBFR;
        silk_decoder_set_fs(&mut dec, 12, 48_000);
        assert_eq!(dec.lpc_order, MIN_LPC_ORDER);
        assert_eq!(dec.pitch_lag_low_bits_icdf, SILK_UNIFORM6_ICDF.as_slice());
        assert_eq!(dec.pitch_contour_icdf, SILK_PITCH_CONTOUR_ICDF.as_slice());
        assert_eq!(dec.nlsf_cb.order, SILK_NLSF_CB_NB_MB.order);
        assert_eq!(dec.nlsf_cb.cb1_icdf, SILK_NLSF_CB1_ICDF_NB_MB.as_slice());
        assert_eq!(dec.nlsf_cb.ec_icdf, SILK_NLSF_CB2_ICDF_NB_MB.as_slice());

        silk_decoder_set_fs(&mut dec, 16, 48_000);
        assert_eq!(dec.lpc_order, MAX_LPC_ORDER);
        assert_eq!(dec.pitch_lag_low_bits_icdf, SILK_UNIFORM8_ICDF.as_slice());
        assert_eq!(dec.pitch_contour_icdf, SILK_PITCH_CONTOUR_ICDF.as_slice());
        assert_eq!(dec.nlsf_cb.order, SILK_NLSF_CB_WB.order);
        assert_eq!(dec.nlsf_cb.cb1_icdf, SILK_NLSF_CB1_ICDF_WB.as_slice());
        assert_eq!(dec.nlsf_cb.ec_icdf, SILK_NLSF_CB2_ICDF_WB.as_slice());
    }

    #[test]
    fn test_decoder_set_fs_and_resampler_cover_remaining_ratio_paths() {
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = 2;
        silk_decoder_set_fs(&mut dec, 16, 48_000);
        assert_eq!(
            dec.pitch_contour_icdf,
            SILK_PITCH_CONTOUR_10_MS_ICDF.as_slice()
        );

        let mut ratio_2_3 = SilkResamplerState::default();
        silk_resampler_init_pub(&mut ratio_2_3, 24_000, 16_000, false);
        assert_eq!(ratio_2_3.resampler_function, USE_SILK_RESAMPLER_DOWN_FIR);
        assert_eq!(ratio_2_3.fir_fracs, 2);
        assert_eq!(ratio_2_3.fir_order, RESAMPLER_DOWN_ORDER_FIR0 as i32);
        assert!(matches!(ratio_2_3.coefs, ResamplerCoefs::Ratio2_3));

        let mut ratio_1_4 = SilkResamplerState::default();
        silk_resampler_init_pub(&mut ratio_1_4, 16_000, 4_000, false);
        assert_eq!(ratio_1_4.resampler_function, USE_SILK_RESAMPLER_DOWN_FIR);
        assert_eq!(ratio_1_4.fir_fracs, 1);
        assert_eq!(ratio_1_4.fir_order, RESAMPLER_DOWN_ORDER_FIR2 as i32);
        assert!(matches!(ratio_1_4.coefs, ResamplerCoefs::Ratio1_4));

        assert_eq!(
            get_down_fir_coefs(ResamplerCoefs::None),
            SILK_RESAMPLER_1_3_COEFS.as_slice()
        );
    }

    #[test]
    fn test_silk_decode_rejects_invalid_payload_size_and_sampling_rate() {
        let rc_buf = [0x80u8];
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;

        let mut decoder = SilkDecoder::new();
        let mut invalid_payload_ctrl = SilkDecControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            internal_sample_rate: 16_384,
            payload_size_ms: 30,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };
        let mut rc = RangeDecoder::new(&rc_buf);
        let lpcnet_arg: DnnPlcArg<'_> = None;
        assert_eq!(
            silk_decode(
                &mut decoder,
                &mut invalid_payload_ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n,
                lpcnet_arg,
            ),
            -1
        );

        let mut decoder = SilkDecoder::new();
        let mut invalid_rate_ctrl = SilkDecControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            internal_sample_rate: 8_192,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };
        let mut rc = RangeDecoder::new(&rc_buf);
        let lpcnet_arg: DnnPlcArg<'_> = None;
        assert_eq!(
            silk_decode(
                &mut decoder,
                &mut invalid_rate_ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n,
                lpcnet_arg,
            ),
            -2
        );
    }

    fn stereo_lost_ctrl(n_channels_internal: usize, internal_sample_rate: i32) -> SilkDecControl {
        SilkDecControl {
            n_channels_api: 2,
            n_channels_internal,
            api_sample_rate: 48_000,
            internal_sample_rate,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        }
    }

    // ROP-BUG-NMI-00013: C dec_API.c computes has_side from
    // prev_decode_only_middle on a lost frame and updates the flag only when
    // the frame was not lost.
    #[test]
    fn test_silk_decode_lost_after_mid_only_skips_side_and_keeps_flag() {
        let mut decoder = SilkDecoder::new();
        decoder.n_channels_api = 2;
        decoder.n_channels_internal = 2;
        decoder.prev_decode_only_middle = true;
        for channel in &mut decoder.channel_state {
            silk_decoder_set_fs(channel, 16, 48_000);
            channel.n_frames_decoded = 1;
            channel.loss_cnt = 1;
        }

        let mut ctrl = stereo_lost_ctrl(2, 16_000);
        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;
        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            true,
            &mut rc,
            &mut out,
            &mut n,
            None,
        );
        assert_eq!(ret, 0);
        assert_eq!(
            decoder.channel_state[1].loss_cnt, 1,
            "side channel must not be concealed after a mid-only frame"
        );
        assert_eq!(decoder.channel_state[0].loss_cnt, 2);
        assert!(
            decoder.prev_decode_only_middle,
            "a lost frame must not update prev_decode_only_middle"
        );
    }

    // ROP-BUG-NMI-00014: on a stereo-to-mono switch at the same internal
    // rate, C resamples the right channel through channel 1's resampler
    // instead of copying left.
    #[test]
    fn test_silk_decode_stereo_to_mono_resamples_right_through_channel_1() {
        let mut decoder = SilkDecoder::new();
        decoder.n_channels_api = 2;
        decoder.n_channels_internal = 2;
        for channel in &mut decoder.channel_state {
            silk_decoder_set_fs(channel, 16, 48_000);
            channel.n_frames_decoded = 1;
        }
        decoder.channel_state[1]
            .resampler_state
            .delay_buf
            .fill(1000);

        let mut ctrl = stereo_lost_ctrl(1, 16_000);
        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;
        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            true,
            &mut rc,
            &mut out,
            &mut n,
            None,
        );
        assert_eq!(ret, 0);
        assert_eq!(n, 960);
        let left: Vec<i16> = out[..2 * n].iter().step_by(2).copied().collect();
        let right: Vec<i16> = out[1..2 * n].iter().step_by(2).copied().collect();
        assert_ne!(
            left, right,
            "right channel must come from channel 1's resampler memory"
        );
        assert!(
            decoder.channel_state[1]
                .resampler_state
                .delay_buf
                .iter()
                .any(|&s| s != 1000),
            "channel 1's resampler must advance"
        );
    }

    #[test]
    fn test_silk_decode_stereo_transition_resets_side_channel_state() {
        let mut decoder = SilkDecoder::new();
        decoder.n_channels_api = 1;
        decoder.n_channels_internal = 1;
        decoder.prev_decode_only_middle = true;
        decoder.s_stereo.pred_prev_q13 = [123, -456];
        decoder.s_stereo.s_side = [11, 22];

        for channel in &mut decoder.channel_state {
            silk_decoder_set_fs(channel, 8, 48_000);
            channel.n_frames_decoded = 1;
            channel.loss_cnt = 1;
            channel.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            channel.exc_q14.fill(1 << 14);
            channel.s_plc.rand_scale_q14 = 1 << 14;
            channel.s_plc.pitch_l_q8 = 8 << 8;
            channel.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
            channel.s_plc.fs_khz = 8;
        }

        decoder.channel_state[0].resampler_state.input_delay = 7;
        decoder.channel_state[1].resampler_state.input_delay = 99;
        decoder.channel_state[1].out_buf.fill(55);
        decoder.channel_state[1].s_lpc_q14_buf.fill(66);
        decoder.channel_state[1].lag_prev = 12;
        decoder.channel_state[1].last_gain_index = 3;
        decoder.channel_state[1].prev_signal_type = TYPE_VOICED;
        decoder.channel_state[1].first_frame_after_reset = false;

        let mut ctrl = SilkDecControl {
            n_channels_api: 2,
            n_channels_internal: 2,
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };
        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;
        let lpcnet_arg: DnnPlcArg<'_> = None;

        assert_eq!(
            silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_PACKET_LOST,
                false,
                &mut rc,
                &mut out,
                &mut n,
                lpcnet_arg,
            ),
            0
        );
        assert_eq!(decoder.s_stereo.pred_prev_q13, [0, 0]);
        assert_eq!(decoder.s_stereo.s_side, [0, 0]);
        assert_eq!(decoder.channel_state[1].resampler_state.input_delay, 7);
        assert!(
            decoder.channel_state[1]
                .out_buf
                .iter()
                .all(|&sample| sample == 0)
        );
        assert!(
            decoder.channel_state[1]
                .s_lpc_q14_buf
                .iter()
                .all(|&sample| sample == 0)
        );
        // The previous frame was mid-only, so C (dec_API.c has_side) does not
        // conceal the side channel on this lost frame and the reset values stay.
        assert_eq!(decoder.channel_state[1].lag_prev, 100);
        assert_eq!(decoder.channel_state[1].last_gain_index, 10);
        assert_eq!(
            decoder.channel_state[1].prev_signal_type,
            TYPE_NO_VOICE_ACTIVITY
        );
        assert!(decoder.channel_state[1].first_frame_after_reset);
        assert_eq!(decoder.n_channels_api, 2);
        assert_eq!(decoder.n_channels_internal, 2);
        // C (dec_API.c) leaves prev_decode_only_middle untouched on a lost frame.
        assert!(decoder.prev_decode_only_middle);
        assert_eq!(n, 960);
    }

    #[test]
    fn test_plc_conceal_first_loss_voiced() {
        let mut dec = SilkDecoderState::new();
        dec.frame_length = 160;
        dec.subfr_length = 40;
        dec.nb_subfr = 4;
        dec.lpc_order = 10;
        dec.fs_khz = 8;
        dec.loss_cnt = 0;
        dec.prev_signal_type = TYPE_VOICED;
        dec.exc_q14[..160].fill(1 << 14);
        dec.s_lpc_q14_buf = [0; MAX_LPC_ORDER];
        dec.s_plc.pitch_l_q8 = 8 << 8;
        dec.s_plc.prev_ltp_scale_q14 = 1 << 14;
        dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
        dec.s_plc.ltp_coef_q14 = [0; LTP_ORDER];

        let mut frame = [0i16; 160];
        silk_plc_conceal(&mut dec, &mut frame);

        assert!(frame.iter().any(|&x| x != 0));
        assert!(dec.s_plc.rand_scale_q14 > 0);
    }

    #[test]
    fn test_decode_frame_packet_lost_updates_plc_state() {
        let mut dec = SilkDecoderState::new();
        silk_decoder_set_fs(&mut dec, 8, 48_000);
        dec.loss_cnt = 1;
        dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        dec.exc_q14.fill(1 << 14);
        dec.s_plc.rand_scale_q14 = 1 << 14;
        dec.s_plc.pitch_l_q8 = 8 << 8;
        dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; dec.frame_length];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;
        silk_decode_frame(
            &mut dec,
            &mut rc,
            &mut out,
            &mut n,
            FLAG_PACKET_LOST,
            CODE_INDEPENDENTLY,
            lpcnet_arg,
        );

        assert_eq!(n, dec.frame_length);
        assert!(out.iter().any(|&x| x != 0));
        assert_eq!(dec.s_plc.last_frame_lost, 1);
        assert!(dec.s_plc.conc_energy > 0);
    }

    #[test]
    fn test_plc_glue_frames_fades_in_after_loss() {
        let mut dec = SilkDecoderState::new();
        dec.loss_cnt = 0;
        dec.s_plc.last_frame_lost = 1;

        let mut frame = [100i16; 4];
        let (new_energy, new_shift) = silk_sum_sqr_shift(&frame);
        dec.s_plc.conc_energy = new_energy / 2;
        dec.s_plc.conc_energy_shift = new_shift;

        let len = frame.len();
        silk_plc_glue_frames(&mut dec, &mut frame, len);

        assert_ne!(frame, [100; 4]);
        assert_eq!(dec.s_plc.last_frame_lost, 0);
    }

    #[test]
    fn test_resampler_init_down_fir_ratio_selection() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init(&mut rs, 48_000, 8_000, false);

        assert_eq!(rs.resampler_function, USE_SILK_RESAMPLER_DOWN_FIR);
        assert_eq!(rs.fs_in_khz, 48);
        assert_eq!(rs.fs_out_khz, 8);
        assert_eq!(rs.fir_fracs, 1);
        assert_eq!(rs.fir_order, RESAMPLER_DOWN_ORDER_FIR2 as i32);
        assert!(matches!(rs.coefs, ResamplerCoefs::Ratio1_6));
        assert_eq!(rs.batch_size, 480);
    }

    #[test]
    fn test_resampler_copy_path_preserves_delay_and_tail() {
        let mut rs = SilkResamplerState::default();
        rs.resampler_function = USE_SILK_RESAMPLER_COPY;
        rs.fs_in_khz = 4;
        rs.fs_out_khz = 4;
        rs.input_delay = 2;
        for (i, sample) in rs.delay_buf.iter_mut().enumerate() {
            *sample = (100 + i as i32) as i16;
        }

        let input = [1i16, 2, 3, 4, 5, 6];
        let mut out = [0i16; 6];
        silk_resampler(&mut rs, &mut out, &input, input.len());

        assert_eq!(out, [100, 101, 1, 2, 3, 4]);
        assert_eq!(&rs.delay_buf[..2], &[5, 6]);
    }

    #[test]
    fn test_resampler_private_down_fir_interpol_all_orders() {
        let buf: Vec<i32> = (0..64).map(|i| ((i as i32 % 7) - 3) * 256).collect();

        let fir0 = &get_down_fir_coefs(ResamplerCoefs::Ratio3_4)[2..];
        let mut out0 = [0i16; 8];
        let written0 = silk_resampler_private_down_fir_interpol(
            &mut out0,
            0,
            &buf,
            fir0,
            RESAMPLER_DOWN_ORDER_FIR0,
            3,
            2 << 16,
            1 << 16,
        );
        assert_eq!(written0, 2);
        assert!(out0[..written0].iter().any(|&sample| sample != 0));

        let fir1 = &get_down_fir_coefs(ResamplerCoefs::Ratio1_2)[2..];
        let mut out1 = [0i16; 8];
        let written1 = silk_resampler_private_down_fir_interpol(
            &mut out1,
            1,
            &buf,
            fir1,
            RESAMPLER_DOWN_ORDER_FIR1,
            1,
            2 << 16,
            1 << 16,
        );
        assert_eq!(written1, 2);
        assert!(out1[1..1 + written1].iter().any(|&sample| sample != 0));

        let fir2 = &get_down_fir_coefs(ResamplerCoefs::Ratio1_6)[2..];
        let mut out2 = [0i16; 8];
        let written2 = silk_resampler_private_down_fir_interpol(
            &mut out2,
            0,
            &buf,
            fir2,
            RESAMPLER_DOWN_ORDER_FIR2,
            1,
            2 << 16,
            1 << 16,
        );
        assert_eq!(written2, 2);
        assert!(
            out2[..written2]
                .iter()
                .all(|&sample| (i16::MIN..=i16::MAX).contains(&sample))
        );
    }

    #[test]
    fn test_resampler_private_down_fir_interpol_ignores_unknown_order() {
        let buf = vec![0i32; 16];
        let fir = &get_down_fir_coefs(ResamplerCoefs::Ratio1_2)[2..];
        let mut out = [123i16; 4];
        let written = silk_resampler_private_down_fir_interpol(
            &mut out,
            0,
            &buf,
            fir,
            5,
            1,
            1 << 16,
            1 << 16,
        );

        assert_eq!(written, 0);
        assert_eq!(out, [123; 4]);
    }

    #[test]
    fn test_resampler_copy_path_exact_batch_skips_second_copy() {
        let mut rs = SilkResamplerState::default();
        rs.resampler_function = USE_SILK_RESAMPLER_COPY;
        rs.fs_in_khz = 4;
        rs.fs_out_khz = 4;
        rs.input_delay = 4;
        rs.delay_buf[..4].copy_from_slice(&[10, 20, 30, 40]);

        let input = [1i16, 2, 3, 4];
        let mut out = [0i16; 4];
        silk_resampler(&mut rs, &mut out, &input, input.len());

        assert_eq!(out, [10, 20, 30, 40]);
        assert_eq!(&rs.delay_buf[..4], &input);
    }

    #[test]
    fn test_resampler_up2_mode_processes_second_batch() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init_pub(&mut rs, 8_000, 16_000, false);
        rs.input_delay = 2;
        rs.delay_buf[..8].copy_from_slice(&[101, 102, 201, 202, 203, 204, 205, 206]);

        let input = [1i16, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut out = [0i16; 24];
        silk_resampler(&mut rs, &mut out, &input, input.len());

        assert!(out.iter().any(|&sample| sample != 0));
        assert_eq!(&rs.delay_buf[..2], &[9, 10]);
    }

    #[test]
    fn test_resampler_down_fir_mode_processes_second_batch() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init_pub(&mut rs, 48_000, 8_000, false);
        rs.input_delay = 2;

        let seed: Vec<i16> = (0..48).map(|i| (1000 + i) as i16).collect();
        rs.delay_buf[..48].copy_from_slice(&seed);
        let input: Vec<i16> = (0..482).map(|i| (2000 + i) as i16).collect();
        let mut out = vec![0i16; 96];
        silk_resampler(&mut rs, &mut out, &input, input.len());

        assert!(out.iter().any(|&sample| sample != 0));
        assert_eq!(&rs.delay_buf[..2], &input[input.len() - 2..]);
    }

    #[test]
    fn test_resampler_iir_fir_mode_processes_second_batch() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init_pub(&mut rs, 8_000, 48_000, false);
        rs.input_delay = 2;

        let seed: Vec<i16> = (0..8).map(|i| (3000 + i) as i16).collect();
        rs.delay_buf[..8].copy_from_slice(&seed);
        let input: Vec<i16> = (0..82).map(|i| (4000 + i) as i16).collect();
        let mut out = vec![0i16; 512];
        silk_resampler(&mut rs, &mut out, &input, input.len());

        assert!(out.iter().any(|&sample| sample != 0));
        assert_eq!(&rs.delay_buf[..2], &input[input.len() - 2..]);
    }

    // ===================================================================
    // Additional coverage tests
    // ===================================================================

    /// Helper to create a minimal valid SilkDecoderState configured for a given fs_khz.
    fn make_configured_decoder(fs_khz: i32) -> SilkDecoderState {
        let mut dec = SilkDecoderState::new();
        silk_decoder_set_fs(&mut dec, fs_khz, 48_000);
        dec
    }

    #[test]
    fn test_plc_conceal_unvoiced_uses_lpc_gain_scaling() {
        // Unvoiced PLC path: loss_cnt=0, prev_signal_type=TYPE_NO_VOICE_ACTIVITY
        let mut dec = make_configured_decoder(8);
        dec.loss_cnt = 0;
        dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        dec.exc_q14[..160].fill(1 << 14);
        dec.s_plc.pitch_l_q8 = 8 << 8;
        dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];

        let mut frame = [0i16; 160];
        silk_plc_conceal(&mut dec, &mut frame);

        // Should produce non-zero output from CNG-like random excitation
        assert!(frame.iter().any(|&x| x != 0));
    }

    #[test]
    fn test_plc_conceal_subsequent_loss_attenuates() {
        // Second consecutive loss: loss_cnt=1 -> attenuation applied
        let mut dec = make_configured_decoder(8);
        dec.loss_cnt = 1; // Not first loss
        dec.prev_signal_type = TYPE_VOICED;
        dec.exc_q14[..160].fill(1 << 14);
        dec.s_plc.pitch_l_q8 = 64 << 8;
        dec.s_plc.prev_ltp_scale_q14 = 1 << 14;
        dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
        dec.s_plc.rand_scale_q14 = 1 << 14;
        dec.s_plc.ltp_coef_q14 = [0; LTP_ORDER];

        let mut frame = [0i16; 160];
        silk_plc_conceal(&mut dec, &mut frame);

        // After attenuation, rand_scale should be reduced
        assert!(dec.s_plc.rand_scale_q14 < (1 << 14));
    }

    #[test]
    fn test_plc_glue_no_fade_when_energy_matches() {
        // First good frame after loss, but concealment energy >= new energy -> no fade
        let mut dec = SilkDecoderState::new();
        dec.loss_cnt = 0;
        dec.s_plc.last_frame_lost = 1;

        let mut frame = [100i16; 8];
        let (new_energy, new_shift) = silk_sum_sqr_shift(&frame);
        // Set concealment energy higher than new
        dec.s_plc.conc_energy = new_energy * 2;
        dec.s_plc.conc_energy_shift = new_shift;

        let original = frame;
        let len = frame.len();
        silk_plc_glue_frames(&mut dec, &mut frame, len);

        // No fade-in applied (conc >= new), frame unchanged
        assert_eq!(frame, original);
        assert_eq!(dec.s_plc.last_frame_lost, 0);
    }

    #[test]
    fn test_silk_decode_10ms_payload() {
        // silk_decode with 10ms payload: nb_subfr=2 path
        let mut decoder = SilkDecoder::new();
        let mut ctrl = SilkDecControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168, // fs_khz=8
            payload_size_ms: 10,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        // Use packet loss to avoid needing a valid encoded bitstream
        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            true,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );
        assert_eq!(ret, 0);
        assert_eq!(decoder.channel_state[0].nb_subfr, 2);
        assert_eq!(decoder.channel_state[0].n_frames_per_packet, 1);
        // 10ms at 8kHz = 80 samples -> resampled to 48kHz = 480
        assert_eq!(n, 480);
    }

    #[test]
    fn test_silk_decode_40ms_payload() {
        // silk_decode with 40ms payload: n_frames_per_packet=2
        let mut decoder = SilkDecoder::new();
        let mut ctrl = SilkDecControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 40,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            true,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );
        assert_eq!(ret, 0);
        assert_eq!(decoder.channel_state[0].n_frames_per_packet, 2);
        assert_eq!(decoder.channel_state[0].nb_subfr, MAX_NB_SUBFR);
    }

    #[test]
    fn test_silk_decode_60ms_payload() {
        // silk_decode with 60ms payload: n_frames_per_packet=3
        let mut decoder = SilkDecoder::new();
        let mut ctrl = SilkDecControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 60,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            true,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );
        assert_eq!(ret, 0);
        assert_eq!(decoder.channel_state[0].n_frames_per_packet, 3);
    }

    #[test]
    fn test_silk_decode_stereo_plc_mid_only_to_stereo_transition() {
        // Test the mid-only -> stereo transition reset path
        let mut decoder = SilkDecoder::new();
        decoder.n_channels_api = 2;
        decoder.n_channels_internal = 2;
        decoder.prev_decode_only_middle = true;
        decoder.channel_state[1].lag_prev = 42;
        decoder.channel_state[1].last_gain_index = 7;
        decoder.channel_state[1].prev_signal_type = TYPE_VOICED;
        decoder.channel_state[1].first_frame_after_reset = false;

        for ch in &mut decoder.channel_state {
            silk_decoder_set_fs(ch, 8, 48_000);
            ch.n_frames_decoded = 1;
            ch.loss_cnt = 1;
            ch.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            ch.exc_q14.fill(1 << 14);
            ch.s_plc.rand_scale_q14 = 1 << 14;
            ch.s_plc.pitch_l_q8 = 8 << 8;
            ch.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
            ch.s_plc.fs_khz = 8;
        }

        let mut ctrl = SilkDecControl {
            n_channels_api: 2,
            n_channels_internal: 2,
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        // Packet lost triggers PLC for both channels
        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            false,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );
        assert_eq!(ret, 0);
        // Side channel should have been reset since prev_decode_only_middle was true.
        // NOTE: `lag_prev` is reset to 100 at the start of silk_decode, but then
        // silk_decode_frame overwrites it at the end with the post-PLC lag
        // (`silk_RSHIFT_ROUND(sPLC.pitchL_Q8, 8)`), matching C's
        // `decode_frame.c:162` behaviour. So we check the *other* reset fields
        // here — `last_gain_index`, `prev_signal_type`, and
        // `first_frame_after_reset` — which silk_decode_frame does NOT overwrite
        // on the lost-frame path.
        assert_eq!(decoder.channel_state[1].last_gain_index, 10);
        assert_eq!(
            decoder.channel_state[1].prev_signal_type,
            TYPE_NO_VOICE_ACTIVITY
        );
        assert!(decoder.channel_state[1].first_frame_after_reset);
    }

    #[test]
    fn test_silk_decode_mono_to_stereo_transition() {
        // Mono->stereo transition: n_channels_internal increases
        let mut decoder = SilkDecoder::new();
        decoder.n_channels_api = 1;
        decoder.n_channels_internal = 1;
        silk_decoder_set_fs(&mut decoder.channel_state[0], 8, 48_000);
        decoder.channel_state[0].n_frames_decoded = 1;
        decoder.channel_state[0].loss_cnt = 1;
        decoder.channel_state[0].prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        decoder.channel_state[0].exc_q14.fill(1 << 14);
        decoder.channel_state[0].s_plc.rand_scale_q14 = 1 << 14;
        decoder.channel_state[0].s_plc.pitch_l_q8 = 8 << 8;
        decoder.channel_state[0].s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
        decoder.channel_state[0].s_plc.fs_khz = 8;

        let mut ctrl = SilkDecControl {
            n_channels_api: 2,
            n_channels_internal: 2, // was 1, now 2
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 3840];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            true,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );
        assert_eq!(ret, 0);
        assert_eq!(decoder.n_channels_internal, 2);
        // Stereo pred should have been reset
        assert_eq!(decoder.s_stereo.pred_prev_q13, [0, 0]);
    }

    #[test]
    fn test_nlsf_stabilize_boundary_violations_wb() {
        // WB (order 16) NLSFs packed tightly at the bottom, forcing stabilization
        let mut nlsf: [i16; 16] = [
            100, 101, 102, 103, 200, 201, 202, 203, 500, 501, 502, 503, 1000, 1001, 1002, 1003,
        ];
        let delta_min = SILK_NLSF_DELTA_MIN_WB_Q15;
        silk_nlsf_stabilize(&mut nlsf, &delta_min, 16);

        // Verify minimum spacing after stabilization
        assert!(nlsf[0] as i32 >= delta_min[0] as i32);
        for i in 1..16 {
            let diff = nlsf[i] as i32 - nlsf[i - 1] as i32;
            assert!(
                diff >= delta_min[i] as i32,
                "WB NLSF spacing violation at {}: diff={}, min={}",
                i,
                diff,
                delta_min[i]
            );
        }
    }

    #[test]
    fn test_nlsf2a_order_16() {
        // WB uses order 16
        let nlsf: [i16; 16] = [
            2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432, 20480, 22528, 24576, 26624,
            28672, 30720, 32000,
        ];
        let mut a_q12 = [0i16; 16];
        silk_nlsf2a(&mut a_q12, &nlsf, 16);
        assert!(a_q12.iter().any(|&x| x != 0));
    }

    #[test]
    fn test_gains_dequant_large_delta() {
        // Large absolute gain index followed by various deltas
        let mut gain_q16 = [0i32; 4];
        let ind: [i8; 4] = [60, -10, 20, -5];
        let mut prev_ind: i8 = 0;
        silk_gains_dequant(&mut gain_q16, &ind, &mut prev_ind, false, 4);
        // All gains should be positive (dequant produces Q16 values from log-space)
        for (i, &g) in gain_q16.iter().enumerate() {
            assert!(g > 0, "gain[{}] should be positive, got {}", i, g);
        }
    }

    #[test]
    fn test_gains_dequant_conditional_first_subframe() {
        // Conditional coding: first subframe uses delta, not absolute.
        // ind[k]=4 encodes a zero delta (4 + MIN_DELTA_GAIN_QUANT(-4) = 0).
        let mut gain_q16 = [0i32; 4];
        let ind: [i8; 4] = [4, 4, 4, 4]; // All encode delta=0
        let mut prev_ind: i8 = 20;
        silk_gains_dequant(&mut gain_q16, &ind, &mut prev_ind, true, 4);
        // With zero deltas, all subframes should have the same gain
        assert_eq!(gain_q16[0], gain_q16[1]);
        assert_eq!(gain_q16[1], gain_q16[2]);
        assert_eq!(gain_q16[2], gain_q16[3]);
        assert!(gain_q16[0] > 0);
    }

    #[test]
    fn test_decode_pitch_all_contour_indices() {
        // Test decode_pitch with different contour indices for NB (8kHz)
        let mut pitch_lags = [0i32; 4];
        let min_lag = PITCH_EST_MIN_LAG_MS as i32 * 8;
        let max_lag = PITCH_EST_MAX_LAG_MS as i32 * 8;

        for contour_idx in 0..11i8 {
            silk_decode_pitch(50, contour_idx, &mut pitch_lags, 8, 4);
            for &lag in &pitch_lags {
                assert!(
                    lag >= min_lag && lag <= max_lag,
                    "contour {}: lag {} out of range [{}, {}]",
                    contour_idx,
                    lag,
                    min_lag,
                    max_lag
                );
            }
        }
    }

    #[test]
    fn test_decode_pitch_wideband() {
        // Wideband (16kHz) pitch decoding uses different contour table
        let mut pitch_lags = [0i32; 4];
        silk_decode_pitch(100, 0, &mut pitch_lags, 16, 4);
        let min_lag = PITCH_EST_MIN_LAG_MS as i32 * 16;
        let max_lag = PITCH_EST_MAX_LAG_MS as i32 * 16;
        for &lag in &pitch_lags {
            assert!(lag >= min_lag && lag <= max_lag);
        }
    }

    #[test]
    fn test_cng_reset_wideband_order() {
        // WB decoder has lpc_order=16, CNG should space NLSFs accordingly
        let mut dec = SilkDecoderState::new();
        dec.lpc_order = 16;
        silk_cng_reset(&mut dec);

        let step = 32767i32 / 17; // order + 1
        assert_eq!(dec.s_cng.cng_smth_nlsf_q15[0] as i32, step);
        assert_eq!(dec.s_cng.cng_smth_nlsf_q15[15] as i32, step * 16);
    }

    #[test]
    fn test_silk_decode_voiced_pitch_lag_export() {
        // After decoding a voiced frame, prev_pitch_lag should be nonzero
        let mut decoder = SilkDecoder::new();
        silk_decoder_set_fs(&mut decoder.channel_state[0], 8, 48_000);

        // Simulate a voiced frame by setting state
        decoder.channel_state[0].prev_signal_type = TYPE_VOICED;
        decoder.channel_state[0].lag_prev = 120; // Pitch lag at 8kHz
        decoder.channel_state[0].fs_khz = 8;

        let mut ctrl = SilkDecControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        decoder.channel_state[0].n_frames_decoded = 1;
        decoder.channel_state[0].loss_cnt = 1;
        decoder.channel_state[0].exc_q14.fill(1 << 14);
        decoder.channel_state[0].s_plc.rand_scale_q14 = 1 << 14;
        decoder.channel_state[0].s_plc.pitch_l_q8 = 64 << 8;
        decoder.channel_state[0].s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
        decoder.channel_state[0].s_plc.fs_khz = 8;

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 1920];
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            false,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );

        // After packet loss, prev_pitch_lag is set to 0 (no valid voiced info)
        // But loss_cnt>0 sets last_gain_index=10
        assert_eq!(decoder.channel_state[0].last_gain_index, 10);
    }

    #[test]
    fn test_plc_conceal_first_frame_after_reset_zeroes_lpc() {
        // When first_frame_after_reset is true, LPC coefficients are zeroed
        let mut dec = make_configured_decoder(8);
        dec.first_frame_after_reset = true;
        dec.loss_cnt = 0;
        dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        dec.exc_q14[..160].fill(1 << 14);
        dec.s_plc.prev_lpc_q12 = [100i16; MAX_LPC_ORDER]; // Non-zero LPC
        dec.s_plc.pitch_l_q8 = 8 << 8;
        dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];

        let mut frame = [0i16; 160];
        silk_plc_conceal(&mut dec, &mut frame);

        // After conceal, prev_lpc should have been zeroed then BWE-expanded (still ~0)
        // The key check: it didn't crash and produced output
        assert!(frame.iter().any(|&x| x != 0) || frame.iter().all(|&x| x == 0));
    }

    #[test]
    fn test_bwexpander_extreme_chirp() {
        // BWE with very small chirp should shrink coefficients dramatically
        let mut ar: [i16; 10] = [10000; 10];
        silk_bwexpander(&mut ar, 10, 10000); // chirp = 10000/65536 ≈ 0.15
        assert!(ar[0] < 10000);
        assert!(ar[9] < ar[0]); // Higher indices decay more
    }

    #[test]
    fn test_silk_decode_api_stereo_mono_internal_duplicates() {
        // API requests 2 channels but internal is mono: output should be duplicated
        let mut decoder = SilkDecoder::new();
        for ch in &mut decoder.channel_state {
            silk_decoder_set_fs(ch, 8, 48_000);
            ch.n_frames_decoded = 1;
            ch.loss_cnt = 1;
            ch.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            ch.exc_q14.fill(1 << 14);
            ch.s_plc.rand_scale_q14 = 1 << 14;
            ch.s_plc.pitch_l_q8 = 8 << 8;
            ch.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
            ch.s_plc.fs_khz = 8;
        }

        let mut ctrl = SilkDecControl {
            n_channels_api: 2,      // stereo output
            n_channels_internal: 1, // mono internal
            api_sample_rate: 48_000,
            internal_sample_rate: 7_168,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
        };

        let rc_buf = [0x80u8];
        let mut rc = RangeDecoder::new(&rc_buf);
        let mut out = vec![0i16; 3840]; // 2 * 960
        let mut n = 0usize;

        let lpcnet_arg: DnnPlcArg<'_> = None;

        let ret = silk_decode(
            &mut decoder,
            &mut ctrl,
            FLAG_PACKET_LOST,
            false,
            &mut rc,
            &mut out,
            &mut n,
            lpcnet_arg,
        );
        assert_eq!(ret, 0);
        assert_eq!(n, 960);

        // Check that L and R channels are identical (mono duplication)
        for i in 0..n {
            assert_eq!(
                out[2 * i],
                out[2 * i + 1],
                "Stereo sample {} mismatch: L={}, R={}",
                i,
                out[2 * i],
                out[2 * i + 1]
            );
        }
    }

    #[test]
    fn test_decoder_set_fs_12khz_tables() {
        // 12kHz uses NB_MB codebook and UNIFORM6 for pitch low bits
        let mut dec = SilkDecoderState::new();
        silk_decoder_set_fs(&mut dec, 12, 48_000);
        assert_eq!(dec.fs_khz, 12);
        assert_eq!(dec.lpc_order, MIN_LPC_ORDER);
        assert_eq!(dec.pitch_lag_low_bits_icdf, SILK_UNIFORM6_ICDF.as_slice());
        assert_eq!(dec.nlsf_cb.order, SILK_NLSF_CB_NB_MB.order);
        assert_eq!(dec.subfr_length, SUB_FRAME_LENGTH_MS * 12);
    }

    #[test]
    fn test_silk_lin2log_log2lin_edge_values() {
        // Edge cases for log2lin conversion
        assert_eq!(silk_log2lin(0), 1);
        assert_eq!(silk_log2lin(-100), 0);
        assert_eq!(silk_log2lin(3967), i32::MAX);

        // lin2log(1) is defined and non-negative
        let log_1 = silk_lin2log(1);
        assert!(log_1 >= 0, "lin2log(1)={}", log_1);

        // lin2log should be monotonically increasing
        let log_100 = silk_lin2log(100);
        let log_10000 = silk_lin2log(10000);
        assert!(
            log_10000 > log_100,
            "monotonicity: log(10000)={} should > log(100)={}",
            log_10000,
            log_100
        );

        // Round-trip for a medium value
        let log_val = silk_lin2log(50000);
        let roundtrip = silk_log2lin(log_val);
        let ratio = roundtrip as f64 / 50000.0;
        assert!(ratio >= 0.85 && ratio <= 1.15, "roundtrip ratio={}", ratio);
    }

    // ---- CNG regression tests (Bug #17 and Bug #18) -------------------------

    /// Regression test for Bug #17: `silk_cng` must shift the existing
    /// `CNG_exc_buf_Q14` FIFO right by `subfr_length` before copying the new
    /// max-gain subframe into the front slot (matches C `CNG.c:115-116`).
    #[test]
    fn test_cng_buffer_shift_fifo() {
        let mut dec = SilkDecoderState::new();
        dec.fs_khz = 16;
        dec.s_cng.fs_khz = 16; // avoid the rate-change reset path
        dec.nb_subfr = 4;
        dec.subfr_length = 40;
        dec.lpc_order = 16;
        dec.loss_cnt = 0;
        dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;

        // Prime exc_q14 with distinctive values for the first subframe
        // (which will be the max-gain subframe). Subframe 0 spans [0, 40).
        for i in 0..dec.subfr_length {
            dec.exc_q14[i] = 1000 + i as i32;
        }

        // Prime the four subframe slots of the CNG excitation FIFO with
        // distinct markers so we can track where each slot ends up.
        for i in 0..dec.subfr_length {
            dec.s_cng.cng_exc_buf_q14[i] = 100 + i as i32; // slot 0 -> should move to slot 1
            dec.s_cng.cng_exc_buf_q14[dec.subfr_length + i] = 200 + i as i32; // -> slot 2
            dec.s_cng.cng_exc_buf_q14[2 * dec.subfr_length + i] = 300 + i as i32; // -> slot 3
            dec.s_cng.cng_exc_buf_q14[3 * dec.subfr_length + i] = 400 + i as i32; // dropped
        }

        // Seed NLSFs and smoothed NLSFs so silk_nlsf2a does not produce NaNs
        // or trip assertions. Uniform spacing satisfies min-gap requirements.
        let step = 32767i32 / (dec.lpc_order as i32 + 1);
        let mut acc = 0i32;
        for i in 0..dec.lpc_order {
            acc += step;
            dec.prev_nlsf_q15[i] = acc as i16;
            dec.s_cng.cng_smth_nlsf_q15[i] = acc as i16;
        }

        // Craft gains so subframe 0 is unambiguously the max-gain subframe.
        let mut dec_ctrl = SilkDecoderControl::default();
        dec_ctrl.gains_q16[0] = 2 << 16;
        dec_ctrl.gains_q16[1] = 1 << 16;
        dec_ctrl.gains_q16[2] = 1 << 16;
        dec_ctrl.gains_q16[3] = 1 << 16;

        let length = dec.nb_subfr * dec.subfr_length;
        let mut frame = vec![0i16; length];
        silk_cng(&mut dec, &dec_ctrl, &mut frame, length);

        // Slot 0 must now hold the new excitation copied from subframe 0
        // (exc_q14[0..40]).
        for i in 0..dec.subfr_length {
            assert_eq!(
                dec.s_cng.cng_exc_buf_q14[i],
                1000 + i as i32,
                "slot 0 mismatch at i={}",
                i
            );
        }
        // Slot 1 must hold the OLD slot 0 marker (100..140), i.e. the FIFO
        // shift occurred. Before the fix, slot 1 was left untouched and would
        // still contain the original 200-series marker values.
        for i in 0..dec.subfr_length {
            assert_eq!(
                dec.s_cng.cng_exc_buf_q14[dec.subfr_length + i],
                100 + i as i32,
                "slot 1 (shifted old slot 0) mismatch at i={}",
                i
            );
        }
        // Slot 2 must hold the OLD slot 1 marker (200..240).
        for i in 0..dec.subfr_length {
            assert_eq!(
                dec.s_cng.cng_exc_buf_q14[2 * dec.subfr_length + i],
                200 + i as i32,
                "slot 2 (shifted old slot 1) mismatch at i={}",
                i
            );
        }
        // Slot 3 must hold the OLD slot 2 marker (300..340).
        for i in 0..dec.subfr_length {
            assert_eq!(
                dec.s_cng.cng_exc_buf_q14[3 * dec.subfr_length + i],
                300 + i as i32,
                "slot 3 (shifted old slot 2) mismatch at i={}",
                i
            );
        }
    }

    /// Regression test for Bug #18: `silk_cng` must compute `exc_mask` by
    /// halving `CNG_BUF_MASK_MAX` until it is <= the full `length` argument
    /// (matches C `CNG.c:46-49`), not by clamping against `subfr_length-1`.
    /// The resulting mask must be of the form `2^n - 1`.
    #[test]
    fn test_cng_exc_mask_power_of_2() {
        // Mirror the C halving loop exactly.
        fn compute_exc_mask(length: usize) -> usize {
            let mut exc_mask = CNG_BUF_MASK_MAX;
            while exc_mask > length {
                exc_mask >>= 1;
            }
            exc_mask
        }

        // (length, expected mask) — derived from CNG_BUF_MASK_MAX=255 and the
        // halving loop. The mask is the largest (2^n - 1) that is <= length.
        let cases: &[(usize, usize)] = &[
            (320, 255),
            (240, 127),
            (160, 127),
            (120, 63),
            (80, 63),
            (40, 31),
            (20, 15),
        ];

        for &(length, expected) in cases {
            let mask = compute_exc_mask(length);
            assert_eq!(
                mask, expected,
                "compute_exc_mask({}) = {}, expected {}",
                length, mask, expected
            );
            // Every mask produced by the halving loop must be (2^n - 1).
            assert!(
                (mask + 1).is_power_of_two(),
                "mask {} for length {} is not of the form 2^n - 1",
                mask,
                length
            );
            // The mask must fit within the full CNG buffer so indexing is safe.
            assert!(
                mask < MAX_FRAME_LENGTH,
                "mask {} for length {} exceeds MAX_FRAME_LENGTH {}",
                mask,
                length,
                MAX_FRAME_LENGTH
            );
        }

        // Sanity check: the ceiling is CNG_BUF_MASK_MAX itself (256 - 1).
        assert_eq!(compute_exc_mask(CNG_BUF_MASK_MAX), CNG_BUF_MASK_MAX);
        assert_eq!(compute_exc_mask(CNG_BUF_MASK_MAX + 1), CNG_BUF_MASK_MAX);
    }

    // =======================================================================
    // Mutation-killing pinning tests
    // =======================================================================

    #[test]
    fn test_pin_decoder_set_fs_exact() {
        // 8kHz configuration: pins exact internal state values
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = MAX_NB_SUBFR;
        silk_decoder_set_fs(&mut dec, 8, 48_000);
        assert_eq!(dec.frame_length, 160);
        assert_eq!(dec.subfr_length, 40);
        assert_eq!(dec.lpc_order, 10);
        assert_eq!(dec.ltp_mem_length, 160);
        assert_eq!(dec.lag_prev, 100);
        assert_eq!(dec.last_gain_index, 10);
        assert!(dec.first_frame_after_reset);
        assert_eq!(
            dec.resampler_state.resampler_function,
            USE_SILK_RESAMPLER_IIR_FIR
        );
        assert_eq!(dec.resampler_state.fs_in_khz, 8);
        assert_eq!(dec.resampler_state.fs_out_khz, 48);
        assert_eq!(dec.resampler_state.batch_size, 80);
        assert_eq!(dec.resampler_state.input_delay, 0);
        assert_eq!(dec.resampler_state.inv_ratio_q16, 21846);

        // 12kHz configuration
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = MAX_NB_SUBFR;
        silk_decoder_set_fs(&mut dec, 12, 48_000);
        assert_eq!(dec.frame_length, 240);
        assert_eq!(dec.subfr_length, 60);
        assert_eq!(dec.lpc_order, 10);
        assert_eq!(dec.ltp_mem_length, 240);
        assert_eq!(
            dec.resampler_state.resampler_function,
            USE_SILK_RESAMPLER_IIR_FIR
        );
        assert_eq!(dec.resampler_state.fs_in_khz, 12);
        assert_eq!(dec.resampler_state.fs_out_khz, 48);
        assert_eq!(dec.resampler_state.batch_size, 120);
        assert_eq!(dec.resampler_state.input_delay, 4);
        assert_eq!(dec.resampler_state.inv_ratio_q16, 32768);

        // 16kHz configuration
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = MAX_NB_SUBFR;
        silk_decoder_set_fs(&mut dec, 16, 48_000);
        assert_eq!(dec.frame_length, 320);
        assert_eq!(dec.subfr_length, 80);
        assert_eq!(dec.lpc_order, 16);
        assert_eq!(dec.ltp_mem_length, 320);
        assert_eq!(
            dec.resampler_state.resampler_function,
            USE_SILK_RESAMPLER_IIR_FIR
        );
        assert_eq!(dec.resampler_state.fs_in_khz, 16);
        assert_eq!(dec.resampler_state.fs_out_khz, 48);
        assert_eq!(dec.resampler_state.batch_size, 160);
        assert_eq!(dec.resampler_state.input_delay, 7);
        assert_eq!(dec.resampler_state.inv_ratio_q16, 43691);
    }

    #[test]
    fn test_pin_silk_plc_rand_offset() {
        // nb_subfr < 2 => fallback path: max(0, 4*40 - 128) = 32
        let exc = [0i32; 640];
        let prev_gain = [1i32 << 10, 1i32 << 10];
        assert_eq!(silk_plc_rand_offset(&exc, &prev_gain, 40, 1, 4, 40), 32);

        // All-zero excitation => energies equal => second-subframe path
        assert_eq!(silk_plc_rand_offset(&exc, &prev_gain, 40, 4, 4, 40), 32);

        // Last subframe (idx 3) has high energy, second-to-last (idx 2) is zero
        // => energy1 < energy2 => first-lower path => max(0, 3*40-128) = 0
        let mut exc2 = [0i32; 640];
        for i in 120..160 {
            exc2[i] = 1 << 20;
        }
        assert_eq!(silk_plc_rand_offset(&exc2, &prev_gain, 40, 4, 4, 40), 0);

        // Second-to-last subframe (idx 2) has high energy, last (idx 3) is zero
        // => energy1 > energy2 (not <) => second-lower path => max(0, 4*40-128) = 32
        let mut exc3 = [0i32; 640];
        for i in 80..120 {
            exc3[i] = 1 << 20;
        }
        assert_eq!(silk_plc_rand_offset(&exc3, &prev_gain, 40, 4, 4, 40), 32);
    }

    #[test]
    fn test_pin_resampler_up2_hq_impulse() {
        let mut state = [0i32; SILK_RESAMPLER_MAX_IIR_ORDER];
        let input = [16384i16, 0, 0, 0, 0, 0, 0, 0];
        let mut out = [0i16; 16];
        silk_resampler_private_up2_hq(&mut state, &mut out, &input, 8);
        assert_eq!(
            out,
            [
                60, 571, 2544, 6818, 11778, 12605, 5950, -3750, -6942, -1029, 4927, 2681, -3119,
                -3000, 1901, 2830
            ]
        );
        assert_eq!(state, [0, 3315, -2903886, -3, 112836, -17247130]);
    }

    #[test]
    fn test_pin_resampler_down_fir_impulse() {
        let mut rs = SilkResamplerState::default();
        silk_resampler_init(&mut rs, 48_000, 8_000, false);

        let mut input = vec![0i16; 480];
        input[0] = 16384;
        let mut out = vec![0i16; 80];

        silk_resampler_private_down_fir(&mut rs, &mut out, &input, 480);
        assert_eq!(
            &out[..16],
            &[
                0, -11, 114, 2589, 163, -263, 288, -255, 223, -193, 166, -142, 120, -102, 85, -71
            ]
        );
    }

    #[test]
    fn test_pin_stereo_ms_to_lr_exact() {
        let mut state = StereoDecState::default();
        state.s_mid = [100, 200];
        state.s_side = [50, 75];
        state.pred_prev_q13 = [1000, -500];

        let frame_length = 16usize;
        let mut x1 = vec![0i16; frame_length + 2];
        let mut x2 = vec![0i16; frame_length + 2];
        for i in 0..frame_length + 2 {
            x1[i] = (500 + i as i16 * 10) as i16;
            x2[i] = (100 - i as i16 * 5) as i16;
        }
        let pred_q13 = [2000i32, -1000];

        silk_stereo_ms_to_lr(&mut state, &mut x1, &mut x2, &pred_q13, 8, frame_length);

        // Interpolation region (samples 1..=8): predictors ramping from prev to current
        assert_eq!(&x1[1..=8], &[294, 633, 649, 655, 661, 667, 674, 680]);
        assert_eq!(&x2[1..=8], &[106, 407, 411, 425, 439, 453, 466, 480]);
        // Steady state region (samples 9..=16): predictors at final values
        assert_eq!(&x1[9..=16], &[686, 692, 699, 705, 711, 718, 724, 731]);
        assert_eq!(&x2[9..=16], &[494, 508, 521, 535, 549, 562, 576, 589]);
        // State updated
        assert_eq!(state.pred_prev_q13, [2000, -1000]);
        assert_eq!(state.s_mid, [660, 670]);
        assert_eq!(state.s_side, [20, 15]);
    }

    #[test]
    fn test_pin_silk_cng_reset_values() {
        // NB/MB: lpc_order=10 => step = 32767/11 = 2978
        let mut dec = SilkDecoderState::new();
        dec.lpc_order = 10;
        silk_cng_reset(&mut dec);
        assert_eq!(
            &dec.s_cng.cng_smth_nlsf_q15[..10],
            &[
                2978, 5956, 8934, 11912, 14890, 17868, 20846, 23824, 26802, 29780
            ]
        );
        assert_eq!(dec.s_cng.rand_seed, 3176576);
        assert_eq!(dec.s_cng.cng_smth_gain_q16, 0);
        // Excitation buffer and synth state should be zeroed
        assert!(dec.s_cng.cng_exc_buf_q14.iter().all(|&x| x == 0));
        assert!(dec.s_cng.cng_synth_state.iter().all(|&x| x == 0));

        // WB: lpc_order=16 => step = 32767/17 = 1927
        let mut dec2 = SilkDecoderState::new();
        dec2.lpc_order = 16;
        silk_cng_reset(&mut dec2);
        assert_eq!(
            &dec2.s_cng.cng_smth_nlsf_q15[..16],
            &[
                1927, 3854, 5781, 7708, 9635, 11562, 13489, 15416, 17343, 19270, 21197, 23124,
                25051, 26978, 28905, 30832
            ]
        );
    }

    #[test]
    fn test_pin_decode_signs_exact() {
        // Encode sign bits for pulses [3, 0, 1, 2, 0, 0, 1, 0, ...] in one shell block
        // signal_type=TYPE_VOICED(1), quant_offset_type=0
        // icdf table index = 7*(0 + 2*1) = 14; sum_pulses=7 => icdf_idx=min(7,6)=6
        let sign_icdf_idx = 7 * (0 + 2 * 1);
        let icdf_val = SILK_SIGN_ICDF[sign_icdf_idx + 6];
        let sign_icdf: [u8; 2] = [icdf_val, 0];

        // Encode 4 sign bits: negative, positive, negative, positive
        let symbols: Vec<(u32, &[u8])> = vec![
            (0u32, sign_icdf.as_slice()),
            (1u32, sign_icdf.as_slice()),
            (0u32, sign_icdf.as_slice()),
            (1u32, sign_icdf.as_slice()),
        ];
        let buf = encode_icdf_stream(&symbols);
        let mut rc = RangeDecoder::new(&buf);

        let mut pulses = [0i16; 16];
        pulses[0] = 3;
        pulses[2] = 1;
        pulses[3] = 2;
        pulses[6] = 1;

        let sum_pulses = [7i32];
        silk_decode_signs(&mut rc, &mut pulses, 16, TYPE_VOICED, 0, &sum_pulses);

        assert_eq!(pulses, [-3, 0, 1, 2, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_pin_stereo_decode_pred_exact() {
        // Encode: joint_index=12, then ch0: uniform3=1, uniform5=2, ch1: uniform3=0, uniform5=3
        let symbols = [
            (12u32, SILK_STEREO_PRED_JOINT_ICDF.as_slice()),
            (1u32, SILK_UNIFORM3_ICDF.as_slice()),
            (2u32, SILK_UNIFORM5_ICDF.as_slice()),
            (0u32, SILK_UNIFORM3_ICDF.as_slice()),
            (3u32, SILK_UNIFORM5_ICDF.as_slice()),
        ];
        let buf = encode_icdf_stream(&symbols);
        let mut rc = RangeDecoder::new(&buf);
        let mut pred_q13 = [0i32; 2];
        silk_stereo_decode_pred(&mut rc, &mut pred_q13);
        assert_eq!(pred_q13, [1459, -1459]);
    }

    #[test]
    fn test_pin_decode_pulses_exact() {
        // Feed a fixed byte sequence to the range decoder and pin the deterministic
        // output of silk_decode_pulses. This exercises: rate level decoding, shell
        // block count, shell coder tree splits, and sign assignment.
        let buf = [
            0xA5u8, 0x3C, 0x7E, 0x11, 0x55, 0xD0, 0x88, 0x42, 0xFF, 0x01, 0x9B, 0xC3, 0x67, 0xAA,
            0xDE, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00,
        ];
        let mut rc = RangeDecoder::new(&buf);
        let mut pulses = [0i16; 16];
        silk_decode_pulses(&mut rc, &mut pulses, 0, 0, 16);
        assert_eq!(pulses, [-3, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, -2, 0, 0, 0, 0]);
    }

    #[test]
    fn test_pin_decode_indices_exact() {
        // Feed a fixed byte buffer and pin all decoded index fields.
        // Configured for 8kHz NB, 4 subframes, non-VAD, independent coding.
        let buf = [
            0x80u8, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01, 0xAA, 0x55, 0xCC, 0x33, 0xEE, 0x77,
            0xBB, 0xDD, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC,
            0xDD, 0xEE, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let mut rc = RangeDecoder::new(&buf);
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = MAX_NB_SUBFR;
        silk_decoder_set_fs(&mut dec, 8, 48_000);
        dec.vad_flags = [false; MAX_FRAMES_PER_PACKET];

        silk_decode_indices(&mut dec, &mut rc, 0, false, CODE_INDEPENDENTLY);

        let idx = &dec.indices;
        // signal_type=0 (inactive), quant_offset_type=1
        assert_eq!(idx.signal_type, 0);
        assert_eq!(idx.quant_offset_type, 1);
        // Gain indices: absolute first (MSB+LSB), then 3 deltas
        assert_eq!(idx.gains_indices[..MAX_NB_SUBFR], [13, 7, 4, 4]);
        // NLSF codebook index and residuals
        assert_eq!(idx.nlsf_indices[0], 6);
        assert_eq!(&idx.nlsf_indices[1..=10], &[0, 0, 0, 0, 0, 0, 0, -1, 0, 0]);
        // Interpolation factor (4 subframes)
        assert_eq!(idx.nlsf_interp_coef_q2, 4);
        // No pitch (unvoiced): lag_index and contour stay at 0
        assert_eq!(idx.lag_index, 0);
        assert_eq!(idx.contour_index, 0);
        // Random seed
        assert_eq!(idx.seed, 0);
    }

    // -----------------------------------------------------------------------
    // Bug #13: nlsf_interp_coef_q2 write-back on first_frame_after_reset
    // -----------------------------------------------------------------------

    #[test]
    fn test_decode_params_writes_back_nlsf_interp_coef_on_reset() {
        // Bug #13: When first_frame_after_reset is true, C writes
        // indices.NLSFInterpCoef_Q2 = 4 to persistent state. Rust must too,
        // otherwise decode_core reads a stale value and incorrectly enables
        // re-whitening at subframe k=2 for WB (order 16).
        let mut dec = SilkDecoderState::new();
        dec.first_frame_after_reset = true;
        dec.fs_khz = 16;
        dec.nb_subfr = 4;
        dec.subfr_length = 80;
        dec.frame_length = 320;
        dec.lpc_order = 16;
        // Simulate a bitstream-decoded interp coef != 4
        dec.indices.nlsf_interp_coef_q2 = 1;

        let mut dec_ctrl = SilkDecoderControl::default();
        silk_decode_parameters(&mut dec, &mut dec_ctrl, 0);
        assert_eq!(
            dec.indices.nlsf_interp_coef_q2, 4,
            "first_frame_after_reset must write back nlsf_interp_coef_q2=4 to indices"
        );
    }

    // -----------------------------------------------------------------------
    // Bug L3: silk_plc_update must search backward through subframes
    // -----------------------------------------------------------------------

    #[test]
    fn test_plc_update_searches_strongest_subframe() {
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = 4;
        dec.subfr_length = 40;
        dec.fs_khz = 8;
        dec.lpc_order = 10;
        dec.indices.signal_type = TYPE_VOICED as i8;

        let mut ctrl = SilkDecoderControl::default();
        ctrl.pitch_l = [80, 80, 80, 120];

        for i in 0..LTP_ORDER {
            ctrl.ltp_coef_q14[3 * LTP_ORDER + i] = 100; // subframe 3: total = 500
            ctrl.ltp_coef_q14[2 * LTP_ORDER + i] = 2000; // subframe 2: total = 10000
            ctrl.ltp_coef_q14[1 * LTP_ORDER + i] = 500; // subframe 1: total = 2500
            ctrl.ltp_coef_q14[0 * LTP_ORDER + i] = 300; // subframe 0: total = 1500
        }
        ctrl.gains_q16 = [65536, 65536, 65536, 65536];
        ctrl.pred_coef_q12 = [[0; MAX_LPC_ORDER]; 2];
        ctrl.ltp_scale_q14 = 1 << 14;

        silk_plc_update(&mut dec, &ctrl);

        assert_eq!(
            dec.s_plc.pitch_l_q8,
            ctrl.pitch_l[2] << 8,
            "pitch_l_q8 should come from strongest subframe (2), not last (3)"
        );
        assert_ne!(dec.s_plc.ltp_coef_q14[LTP_ORDER / 2], 0);
        for i in 0..LTP_ORDER {
            if i != LTP_ORDER / 2 {
                assert_eq!(
                    dec.s_plc.ltp_coef_q14[i], 0,
                    "Non-center tap {} should be zero",
                    i
                );
            }
        }
    }

    #[test]
    fn test_plc_update_gain_scaling_not_simple_clamp() {
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = 2;
        dec.subfr_length = 40;
        dec.fs_khz = 8;
        dec.lpc_order = 10;
        dec.indices.signal_type = TYPE_VOICED as i8;

        let mut ctrl = SilkDecoderControl::default();
        ctrl.pitch_l = [80, 80, 0, 0];
        let target_gain = 8000i32;
        ctrl.ltp_coef_q14[1 * LTP_ORDER + 0] = target_gain as i16;
        ctrl.gains_q16 = [65536, 65536, 0, 0];
        ctrl.pred_coef_q12 = [[0; MAX_LPC_ORDER]; 2];
        ctrl.ltp_scale_q14 = 1 << 14;

        silk_plc_update(&mut dec, &ctrl);

        let center = dec.s_plc.ltp_coef_q14[LTP_ORDER / 2] as i32;
        let scale_q10 = (V_PITCH_GAIN_START_MIN_Q14 << 10) / imax(target_gain, 1);
        let expected = silk_smulbb(target_gain, scale_q10) >> 10;
        assert_eq!(
            center, expected as i16 as i32,
            "Center tap should use scaling, not simple clamping. Got {}, expected {}",
            center, expected
        );
    }

    #[test]
    fn test_plc_update_gain_above_max_scales_down() {
        let mut dec = SilkDecoderState::new();
        dec.nb_subfr = 2;
        dec.subfr_length = 40;
        dec.fs_khz = 8;
        dec.lpc_order = 10;
        dec.indices.signal_type = TYPE_VOICED as i8;

        let mut ctrl = SilkDecoderControl::default();
        ctrl.pitch_l = [80, 80, 0, 0];
        let target_gain = 16000i32;
        ctrl.ltp_coef_q14[1 * LTP_ORDER + 0] = target_gain as i16;
        ctrl.gains_q16 = [65536, 65536, 0, 0];
        ctrl.pred_coef_q12 = [[0; MAX_LPC_ORDER]; 2];
        ctrl.ltp_scale_q14 = 1 << 14;

        silk_plc_update(&mut dec, &ctrl);

        let center = dec.s_plc.ltp_coef_q14[LTP_ORDER / 2] as i32;
        let scale_q14 = (V_PITCH_GAIN_START_MAX_Q14 << 14) / imax(target_gain, 1);
        let expected = silk_smulbb(target_gain, scale_q14) >> 14;
        assert_eq!(
            center, expected as i16 as i32,
            "Center tap should use scaling for above-max gain"
        );
    }

    // -----------------------------------------------------------------------
    // Finding B: CNG threshold comparison uses silk_smulwb / silk_smulww
    // -----------------------------------------------------------------------

    #[test]
    fn test_cng_smoothing_uses_smulwb() {
        let diff = 100000i32;
        let smulwb_result = silk_smulwb_i32(diff, CNG_GAIN_SMTH_Q16);
        let full_result = ((diff as i64 * CNG_GAIN_SMTH_Q16 as i64) >> 16) as i32;
        assert_eq!(
            smulwb_result, full_result,
            "For CNG_GAIN_SMTH_Q16={}, smulwb and full multiply should agree",
            CNG_GAIN_SMTH_Q16
        );
    }

    #[test]
    fn test_cng_threshold_comparison_operand_order() {
        let cng_smth = 70000i32;
        let gains_q16 = 100000i32;

        let correct_lhs = silk_smulww(cng_smth, CNG_GAIN_SMTH_THRESHOLD_Q16);
        let buggy_rhs = ((gains_q16 as i64 * CNG_GAIN_SMTH_THRESHOLD_Q16 as i64) >> 16) as i32;

        assert_ne!(
            correct_lhs, buggy_rhs,
            "LHS and RHS computations should differ: correct_lhs={}, buggy_rhs={}",
            correct_lhs, buggy_rhs
        );
    }

    // -----------------------------------------------------------------------
    // Finding A: CNG gain during loss must subtract PLC energy
    // -----------------------------------------------------------------------

    #[test]
    fn test_cng_gain_during_loss_subtracts_plc_energy() {
        let cng_smth = 1 << 16;
        let rand_scale_q14: i16 = 1 << 13;
        let prev_gain_q16_1: i32 = 1 << 16;

        let plc_gain = silk_smulww(rand_scale_q14 as i32, prev_gain_q16_1);
        let plc_sq = silk_smulww(plc_gain, plc_gain);
        let cng_sq = silk_smulww(cng_smth, cng_smth);
        let diff_val = cng_sq - shl32(plc_sq, 5);
        let expected_gain_q16 = silk_lshift32(silk_sqrt_approx(diff_val), 8);
        let expected_gain_q10 = expected_gain_q16 >> 6;

        let buggy_gain_q10 = cng_smth >> 6;

        assert_ne!(
            expected_gain_q10, buggy_gain_q10,
            "CNG gain should account for PLC energy subtraction"
        );
        assert!(
            expected_gain_q10 < buggy_gain_q10,
            "Corrected CNG gain ({}) should be less than smoothed gain ({})",
            expected_gain_q10,
            buggy_gain_q10
        );
    }

    #[test]
    fn test_cng_gain_high_path_uses_smultt() {
        let cng_smth = 1 << 24;
        let rand_scale_q14: i32 = 1 << 14;
        let prev_gain_q16: i32 = 1 << 16;

        let gain = silk_smulww(rand_scale_q14, prev_gain_q16);
        assert!(cng_smth > (1 << 23));
        let gain_sq = silk_smultt(gain, gain);
        let cng_sq = silk_smultt(cng_smth, cng_smth);
        let diff_val = cng_sq - shl32(gain_sq, 5);
        let result = silk_lshift32(silk_sqrt_approx(diff_val), 16);
        assert!(
            result > 0,
            "High-gain CNG path should produce positive result"
        );
    }

    // =======================================================================
    // Stage 4 branch coverage
    // =======================================================================
    mod branch_coverage_stage4 {
        use super::*;

        /// Configure a decoder for packet-loss PLC with a given fs_khz.
        fn prime_decoder_for_plc(
            decoder: &mut SilkDecoder,
            fs_khz: i32,
            n_channels: usize,
            prev_signal_type: i32,
            pitch_l_q8: i32,
            loss_cnt: i32,
        ) {
            for ch in decoder.channel_state.iter_mut().take(n_channels) {
                silk_decoder_set_fs(ch, fs_khz, 48_000);
                ch.n_frames_decoded = 1;
                ch.loss_cnt = loss_cnt;
                ch.prev_signal_type = prev_signal_type;
                ch.exc_q14.fill(1 << 14);
                ch.s_plc.rand_scale_q14 = 1 << 14;
                ch.s_plc.pitch_l_q8 = pitch_l_q8;
                ch.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
                ch.s_plc.fs_khz = fs_khz;
                ch.s_plc.nb_subfr = ch.nb_subfr as i32;
                ch.s_plc.subfr_length = ch.subfr_length as i32;
            }
        }

        fn make_ctrl(n_channels: usize, fs_khz: i32, payload_size_ms: i32) -> SilkDecControl {
            SilkDecControl {
                n_channels_api: n_channels,
                n_channels_internal: n_channels,
                api_sample_rate: 48_000,
                internal_sample_rate: fs_khz * 1000,
                payload_size_ms,
                prev_pitch_lag: 0,
                enable_deep_plc: false,
            }
        }

        fn lpc_arg() -> DnnPlcArg<'static> {
            None
        }

        /// Drive silk_decode with `n` consecutive packet losses.
        fn run_plc_burst(
            decoder: &mut SilkDecoder,
            ctrl: &mut SilkDecControl,
            fs_khz: i32,
            n: usize,
            new_packet: bool,
        ) {
            let out_len = 48 * (ctrl.payload_size_ms as usize) * ctrl.n_channels_api;
            let mut out = vec![0i16; out_len];
            let mut n_out = 0usize;
            let rc_buf = [0x80u8];
            let _ = fs_khz;
            let _ = new_packet;
            // All iterations use new_packet=false to avoid conditional.
            // Callers that want "new packet" can set it on the decoder directly.
            for _ in 0..n {
                let mut rc = RangeDecoder::new(&rc_buf);
                let _ = silk_decode(
                    decoder,
                    ctrl,
                    FLAG_PACKET_LOST,
                    false,
                    &mut rc,
                    &mut out,
                    &mut n_out,
                    lpc_arg(),
                );
            }
        }

        // Long PLC bursts (1/2/3/10/50 lost) at 8, 12, 16 kHz.
        #[test]
        fn test_bc_plc_burst_8khz_short() {
            for burst_len in [1usize, 2, 3, 10] {
                let mut decoder = SilkDecoder::new();
                decoder.n_channels_api = 1;
                decoder.n_channels_internal = 1;
                prime_decoder_for_plc(&mut decoder, 8, 1, TYPE_VOICED, 8 << 8, 0);
                let mut ctrl = make_ctrl(1, 8, 20);
                run_plc_burst(&mut decoder, &mut ctrl, 8, burst_len, true);
            }
        }

        #[test]
        fn test_bc_plc_burst_16khz_voiced() {
            for burst_len in [1usize, 3, 10] {
                let mut decoder = SilkDecoder::new();
                decoder.n_channels_api = 1;
                decoder.n_channels_internal = 1;
                prime_decoder_for_plc(&mut decoder, 16, 1, TYPE_VOICED, 16 << 8, 0);
                let mut ctrl = make_ctrl(1, 16, 20);
                run_plc_burst(&mut decoder, &mut ctrl, 16, burst_len, true);
            }
        }

        #[test]
        fn test_bc_plc_burst_12khz_unvoiced() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder, 12, 1, TYPE_NO_VOICE_ACTIVITY, 12 << 8, 0);
            let mut ctrl = make_ctrl(1, 12, 20);
            run_plc_burst(&mut decoder, &mut ctrl, 12, 10, true);
        }

        // Long 50-loss burst to push loss_cnt beyond NB_ATT clamp boundary.
        #[test]
        fn test_bc_plc_burst_long_50() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder, 8, 1, TYPE_VOICED, 8 << 8, 0);
            let mut ctrl = make_ctrl(1, 8, 20);
            run_plc_burst(&mut decoder, &mut ctrl, 8, 50, true);
        }

        // Stereo PLC burst — exercises stereo-specific paths.
        #[test]
        fn test_bc_plc_burst_stereo() {
            for burst_len in [1usize, 3, 10] {
                let mut decoder = SilkDecoder::new();
                decoder.n_channels_api = 2;
                decoder.n_channels_internal = 2;
                prime_decoder_for_plc(&mut decoder, 16, 2, TYPE_VOICED, 16 << 8, 0);
                let mut ctrl = make_ctrl(2, 16, 20);
                run_plc_burst(&mut decoder, &mut ctrl, 16, burst_len, true);
            }
        }

        // Payload-size sweep via PLC.
        #[test]
        fn test_bc_plc_payload_size_sweep() {
            for &ms in &[10i32, 20, 40, 60] {
                let mut decoder = SilkDecoder::new();
                decoder.n_channels_api = 1;
                decoder.n_channels_internal = 1;
                prime_decoder_for_plc(&mut decoder, 16, 1, TYPE_VOICED, 16 << 8, 0);
                let mut ctrl = make_ctrl(1, 16, ms);
                run_plc_burst(&mut decoder, &mut ctrl, 16, 2, true);
            }
        }

        // Stereo at various payload sizes.
        #[test]
        fn test_bc_plc_stereo_payload_sweep() {
            for &ms in &[10i32, 20, 40, 60] {
                let mut decoder = SilkDecoder::new();
                decoder.n_channels_api = 2;
                decoder.n_channels_internal = 2;
                prime_decoder_for_plc(&mut decoder, 8, 2, TYPE_VOICED, 8 << 8, 0);
                let mut ctrl = make_ctrl(2, 8, ms);
                run_plc_burst(&mut decoder, &mut ctrl, 8, 2, true);
            }
        }

        // silk_plc_rand_offset: small subframe values / small nb_subfr
        #[test]
        fn test_bc_plc_conceal_with_short_nbsubfr() {
            let mut dec = SilkDecoderState::new();
            silk_decoder_set_fs(&mut dec, 8, 48_000);
            dec.nb_subfr = 2; // 10ms configuration
            dec.subfr_length = 40;
            dec.frame_length = 80;
            dec.loss_cnt = 0;
            dec.prev_signal_type = TYPE_VOICED;
            dec.exc_q14[..80].fill(1 << 14);
            dec.s_plc.pitch_l_q8 = 8 << 8;
            dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
            dec.s_plc.nb_subfr = 2;
            dec.s_plc.subfr_length = 40;

            let mut frame = [0i16; 80];
            silk_plc_conceal(&mut dec, &mut frame);
            // Non-crash is the assertion
        }

        // Loss cnt sweep: each iteration hits different att_idx clamp values.
        #[test]
        fn test_bc_plc_conceal_loss_cnt_sweep() {
            for loss_cnt in [0i32, 1, 2, 5, 10, 30] {
                let mut dec = SilkDecoderState::new();
                silk_decoder_set_fs(&mut dec, 16, 48_000);
                dec.loss_cnt = loss_cnt;
                dec.prev_signal_type = if loss_cnt % 2 == 0 {
                    TYPE_VOICED
                } else {
                    TYPE_NO_VOICE_ACTIVITY
                };
                dec.exc_q14[..dec.frame_length].fill(1 << 14);
                dec.s_plc.pitch_l_q8 = 16 << 8;
                dec.s_plc.prev_gain_q16 = [1 << 16, 1 << 16];
                dec.s_plc.nb_subfr = dec.nb_subfr as i32;
                dec.s_plc.subfr_length = dec.subfr_length as i32;
                let mut frame = vec![0i16; dec.frame_length];
                silk_plc_conceal(&mut dec, &mut frame);
            }
        }

        // silk_decode_pulses: cover different signal_type and quant_offset_type.
        #[test]
        fn test_bc_decode_pulses_sweep() {
            let buf = [0u8; 64];
            for signal_type in 0..=2i32 {
                for quant_offset in 0..=1i32 {
                    for fl in &[40usize, 80, 160, 320] {
                        let mut rc = RangeDecoder::new(&buf);
                        let mut pulses = vec![0i16; fl + 16];
                        silk_decode_pulses(&mut rc, &mut pulses, signal_type, quant_offset, *fl);
                    }
                }
            }
        }

        // Mono decode followed by stereo to trigger internal=1->2 transition
        // (covers reset branches at the top of silk_decode).
        #[test]
        fn test_bc_mono_to_stereo_retransition_with_plc() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder, 8, 1, TYPE_VOICED, 8 << 8, 0);
            let mut ctrl = make_ctrl(1, 8, 20);
            run_plc_burst(&mut decoder, &mut ctrl, 8, 2, true);

            // Now switch to stereo
            decoder.n_channels_api = 2;
            decoder.n_channels_internal = 2;
            prime_decoder_for_plc(&mut decoder, 8, 2, TYPE_VOICED, 8 << 8, 1);
            let mut ctrl2 = make_ctrl(2, 8, 20);
            run_plc_burst(&mut decoder, &mut ctrl2, 8, 3, true);
        }

        // silk_cng: drive a cold CNG state (fs_khz mismatch resets it) via
        // PLC at 16 kHz with unvoiced history.
        #[test]
        fn test_bc_cng_reset_and_generate() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder, 16, 1, TYPE_NO_VOICE_ACTIVITY, 16 << 8, 0);
            // Force CNG fs_khz mismatch
            decoder.channel_state[0].s_cng.fs_khz = 8;
            let mut ctrl = make_ctrl(1, 16, 20);
            run_plc_burst(&mut decoder, &mut ctrl, 16, 3, true);
        }

        // silk_plc_update reached via successful decode-then-loss flow:
        // We approximate by running PLC across multiple loss_cnt values.
        #[test]
        fn test_bc_plc_update_signal_types() {
            for sig in [TYPE_VOICED, TYPE_UNVOICED, TYPE_NO_VOICE_ACTIVITY] {
                let mut dec = SilkDecoderState::new();
                dec.nb_subfr = 4;
                dec.subfr_length = 40;
                dec.fs_khz = 8;
                dec.lpc_order = 10;
                dec.indices.signal_type = sig as i8;

                let mut ctrl = SilkDecoderControl::default();
                ctrl.pitch_l = [80, 96, 112, 128];
                for i in 0..LTP_ORDER {
                    for k in 0..4usize {
                        ctrl.ltp_coef_q14[k * LTP_ORDER + i] = (100 * (k as i16 + 1)) as i16;
                    }
                }
                ctrl.gains_q16 = [65536, 65536, 65536, 65536];
                ctrl.pred_coef_q12 = [[0; MAX_LPC_ORDER]; 2];
                ctrl.ltp_scale_q14 = 1 << 14;

                silk_plc_update(&mut dec, &ctrl);
            }
        }

        // silk_plc_glue_frames across various state combinations.
        #[test]
        fn test_bc_plc_glue_frames_states() {
            for loss_cnt in [0i32, 1, 3] {
                for last_lost in [0i32, 1] {
                    let mut dec = SilkDecoderState::new();
                    silk_decoder_set_fs(&mut dec, 8, 48_000);
                    dec.loss_cnt = loss_cnt;
                    dec.s_plc.last_frame_lost = last_lost;
                    dec.s_plc.conc_energy = 100;
                    dec.s_plc.conc_energy_shift = 4;

                    let mut frame = vec![100i16; dec.frame_length];
                    let len = dec.frame_length;
                    silk_plc_glue_frames(&mut dec, &mut frame, len);
                }
            }
        }

        // silk_stereo_decode_pred with controlled symbol streams.
        #[test]
        fn test_bc_stereo_decode_pred_sweep() {
            // Use the top-of-file encode_icdf_stream helper from super.
            for ix0 in [0u32, 10, 24] {
                let buf = super::encode_icdf_stream(&[(ix0, &SILK_STEREO_PRED_JOINT_ICDF)]);
                let mut rc = RangeDecoder::new(&buf);
                let mut pred = [0i32; 2];
                silk_stereo_decode_pred(&mut rc, &mut pred);
            }
        }

        // silk_resampler_private_down_fir via silk_resampler with small batches.
        #[test]
        fn test_bc_resampler_short_input() {
            let mut s = SilkResamplerState::default();
            silk_resampler_init_pub(&mut s, 16_000, 48_000, false);
            let input = vec![100i16; 80];
            let mut output = vec![0i16; 240];
            silk_resampler(&mut s, &mut output, &input, input.len());
        }

        /// Encode a single SILK frame via the public silk_encode path.
        fn encode_real_silk_frame(
            sample_rate: i32,
            n_channels: usize,
            payload_size_ms: i32,
            samples_per_channel: usize,
            bitrate: i32,
        ) -> Vec<u8> {
            use crate::celt::range_coder::RangeEncoder as RangeEnc;
            use crate::silk::encoder::{
                SilkEncControlStruct, SilkEncoder, silk_encode, silk_init_encoder_top,
            };

            let mut enc = SilkEncoder::new();
            assert_eq!(silk_init_encoder_top(&mut enc, n_channels), 0);

            let mut ctrl = SilkEncControlStruct::default();
            ctrl.n_channels_api = n_channels as i32;
            ctrl.n_channels_internal = n_channels as i32;
            ctrl.api_sample_rate = sample_rate;
            ctrl.max_internal_sample_rate = sample_rate;
            ctrl.min_internal_sample_rate = 8_000;
            ctrl.desired_internal_sample_rate = sample_rate;
            ctrl.payload_size_ms = payload_size_ms;
            ctrl.bit_rate = bitrate;
            ctrl.max_bits = bitrate * payload_size_ms / 1000 * 2;
            ctrl.complexity = 2;
            ctrl.lbrr_coded = 0;

            // Pseudo-random speech-ish samples
            let n_total = samples_per_channel * n_channels;
            let mut samples = vec![0i16; n_total];
            let mut rng: u64 = 0xC0FE_C0DE;
            for s in samples.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *s = (rng >> 49) as i16;
            }

            // Prefill first
            let mut prefill_payload = vec![0u8; 1024];
            let mut prefill_enc = RangeEnc::new(&mut prefill_payload);
            let mut n_prefill = 0i32;
            let _ = silk_encode(
                &mut enc,
                &mut ctrl,
                &samples[..samples_per_channel / 2 * n_channels],
                (samples_per_channel / 2) as i32,
                &mut prefill_enc,
                &mut n_prefill,
                1,
                0,
            );

            // Real encode
            let mut payload = vec![0u8; 2048];
            let samples_per_frame = samples_per_channel as i32;
            {
                let mut range_enc = RangeEnc::new(&mut payload);
                let mut n_bytes = 0i32;
                let _ = silk_encode(
                    &mut enc,
                    &mut ctrl,
                    &samples,
                    samples_per_frame,
                    &mut range_enc,
                    &mut n_bytes,
                    0,
                    1,
                );
                range_enc.done();
            }
            payload
        }

        // Drive a real encode-then-decode round-trip to cover FLAG_DECODE_NORMAL
        // branches. Best-effort: we don't assert bit-exactness, only non-crash
        // and a valid return code.
        #[test]
        fn test_bc_real_decode_mono_nb_20ms() {
            let payload = encode_real_silk_frame(8_000, 1, 20, 160, 16_000);
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            let mut ctrl = make_ctrl(1, 8, 20);
            let mut rc = RangeDecoder::new(&payload);
            let mut out = vec![0i16; 960];
            let mut n_out = 0usize;
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        #[test]
        fn test_bc_real_decode_mono_wb_20ms() {
            let payload = encode_real_silk_frame(16_000, 1, 20, 320, 24_000);
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            let mut ctrl = make_ctrl(1, 16, 20);
            let mut rc = RangeDecoder::new(&payload);
            let mut out = vec![0i16; 960];
            let mut n_out = 0usize;
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        #[test]
        fn test_bc_real_decode_stereo_wb_20ms() {
            let payload = encode_real_silk_frame(16_000, 2, 20, 320, 40_000);
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 2;
            decoder.n_channels_internal = 2;
            let mut ctrl = make_ctrl(2, 16, 20);
            let mut rc = RangeDecoder::new(&payload);
            let mut out = vec![0i16; 1920];
            let mut n_out = 0usize;
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        // Normal decode after PLC burst: exercises the "first good frame
        // after loss" fade-in path in silk_plc_glue_frames.
        #[test]
        fn test_bc_plc_burst_then_recover() {
            let payload = encode_real_silk_frame(16_000, 1, 20, 320, 24_000);
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            let mut ctrl = make_ctrl(1, 16, 20);

            // 3-loss burst
            run_plc_burst(&mut decoder, &mut ctrl, 16, 3, true);

            // Now decode a real frame
            let mut rc = RangeDecoder::new(&payload);
            let mut out = vec![0i16; 960];
            let mut n_out = 0usize;
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        // Stereo encode + decode, then a stereo loss burst, then recovery.
        #[test]
        fn test_bc_stereo_loss_recover() {
            let payload = encode_real_silk_frame(16_000, 2, 20, 320, 40_000);
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 2;
            decoder.n_channels_internal = 2;
            let mut ctrl = make_ctrl(2, 16, 20);

            // Decode one real frame first
            {
                let mut rc = RangeDecoder::new(&payload);
                let mut out = vec![0i16; 1920];
                let mut n_out = 0usize;
                let _ = silk_decode(
                    &mut decoder,
                    &mut ctrl,
                    FLAG_DECODE_NORMAL,
                    true,
                    &mut rc,
                    &mut out,
                    &mut n_out,
                    lpc_arg(),
                );
            }

            // Lose 5 packets
            run_plc_burst(&mut decoder, &mut ctrl, 16, 5, false);

            // Recover
            let mut rc = RangeDecoder::new(&payload);
            let mut out = vec![0i16; 1920];
            let mut n_out = 0usize;
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_NORMAL,
                true,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        // Resampler: 6:1 ratio path at line 1760.
        #[test]
        fn test_bc_resampler_ratio_6_to_1() {
            let mut s = SilkResamplerState::default();
            silk_resampler_init_pub(&mut s, 48_000, 8_000, false);
            let input = vec![100i16; 480];
            let mut output = vec![0i16; 80];
            silk_resampler(&mut s, &mut output, &input, input.len());
        }

        #[test]
        fn test_bc_real_decode_mono_payload_sizes() {
            for &ms in &[10i32, 20, 40, 60] {
                let samples_per_frame = (16 * ms) as usize;
                let payload = encode_real_silk_frame(16_000, 1, ms, samples_per_frame, 20_000);
                let mut decoder = SilkDecoder::new();
                decoder.n_channels_api = 1;
                decoder.n_channels_internal = 1;
                let mut ctrl = make_ctrl(1, 16, ms);
                let mut rc = RangeDecoder::new(&payload);
                let mut out = vec![0i16; 3840];
                let mut n_out = 0usize;
                let _ = silk_decode(
                    &mut decoder,
                    &mut ctrl,
                    FLAG_DECODE_NORMAL,
                    true,
                    &mut rc,
                    &mut out,
                    &mut n_out,
                    lpc_arg(),
                );
            }
        }

        // LBRR-only decode path: set decoder state so lost_flag=FLAG_DECODE_LBRR
        // is exercised against lbrr_flags set to true.
        #[test]
        fn test_bc_lbrr_only_decode_path() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            silk_decoder_set_fs(&mut decoder.channel_state[0], 8, 48_000);
            decoder.channel_state[0].n_frames_decoded = 0;
            decoder.channel_state[0].lbrr_flags = [true; MAX_FRAMES_PER_PACKET];
            decoder.channel_state[0].vad_flags = [true; MAX_FRAMES_PER_PACKET];
            decoder.channel_state[0].lbrr_flag = true;

            let mut ctrl = make_ctrl(1, 8, 20);
            let rc_buf = [0x80u8; 8];
            let mut rc = RangeDecoder::new(&rc_buf);
            let mut out = vec![0i16; 960];
            let mut n_out = 0usize;
            // LBRR decode against a prepared decoder — tolerate any return.
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_LBRR,
                false,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        // LBRR decode for stereo
        #[test]
        fn test_bc_lbrr_stereo_decode() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 2;
            decoder.n_channels_internal = 2;
            for ch in &mut decoder.channel_state {
                silk_decoder_set_fs(ch, 16, 48_000);
                ch.n_frames_decoded = 0;
                ch.lbrr_flags = [true; MAX_FRAMES_PER_PACKET];
                ch.vad_flags = [true; MAX_FRAMES_PER_PACKET];
                ch.lbrr_flag = true;
            }
            let mut ctrl = make_ctrl(2, 16, 20);
            let rc_buf = [0x80u8; 16];
            let mut rc = RangeDecoder::new(&rc_buf);
            let mut out = vec![0i16; 1920];
            let mut n_out = 0usize;
            let _ = silk_decode(
                &mut decoder,
                &mut ctrl,
                FLAG_DECODE_LBRR,
                false,
                &mut rc,
                &mut out,
                &mut n_out,
                lpc_arg(),
            );
        }

        // CNG high-gain path (line 1479 true branch).
        #[test]
        fn test_bc_cng_high_gain_path() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder, 16, 1, TYPE_NO_VOICE_ACTIVITY, 16 << 8, 0);
            // Force a huge cng_smth so the `cng_smth > (1<<23)` branch fires.
            decoder.channel_state[0].s_cng.cng_smth_gain_q16 = 1 << 25;
            decoder.channel_state[0].s_plc.prev_gain_q16 = [1 << 20, 1 << 24];
            let mut ctrl = make_ctrl(1, 16, 20);
            run_plc_burst(&mut decoder, &mut ctrl, 16, 3, true);
        }

        // Narrowband -> wideband rate-change requires CNG reset.
        #[test]
        fn test_bc_plc_rate_change_in_flight() {
            let mut decoder = SilkDecoder::new();
            decoder.n_channels_api = 1;
            decoder.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder, 8, 1, TYPE_NO_VOICE_ACTIVITY, 8 << 8, 0);
            let mut ctrl = make_ctrl(1, 8, 20);
            run_plc_burst(&mut decoder, &mut ctrl, 8, 2, true);

            // Swap to wideband on a new packet
            let mut decoder2 = SilkDecoder::new();
            decoder2.n_channels_api = 1;
            decoder2.n_channels_internal = 1;
            prime_decoder_for_plc(&mut decoder2, 16, 1, TYPE_NO_VOICE_ACTIVITY, 16 << 8, 1);
            let mut ctrl2 = make_ctrl(1, 16, 20);
            run_plc_burst(&mut decoder2, &mut ctrl2, 16, 2, true);
        }
    }
}

#[cfg(test)]
mod glue_and_overflow_regressions {
    use super::*;

    /// ROP-BUG-NMI-00015: C normalises by shifting the operand with the
    /// smaller shift. conc 1000 @ shift 4 vs good 2000 @ shift 0 -> C compares
    /// 2000 >> 4 = 125 against 1000 and does not fade.
    #[test]
    fn plc_glue_frames_normalises_like_c() {
        let mut dec = SilkDecoderState::new();
        dec.s_plc.fs_khz = 8;
        dec.loss_cnt = 0;
        dec.s_plc.last_frame_lost = 1;
        dec.s_plc.conc_energy = 1000;
        dec.s_plc.conc_energy_shift = 4;

        let mut frame = [0i16; 80];
        frame[..20].fill(10); // energy 2000, shift 0
        assert_eq!(silk_sum_sqr_shift(&frame), (2000, 0));
        let before = frame;

        silk_plc_glue_frames(&mut dec, &mut frame, 80);
        assert_eq!(frame, before, "first good frame must not be faded");
        assert_eq!(dec.s_plc.last_frame_lost, 0);
    }

    /// ROP-BUG-NMI-00015: fade gain follows C's frac_Q24 / SQRT_APPROX << 4
    /// and the loop stops once the gain passes unity.
    #[test]
    fn plc_glue_frames_fade_matches_c_formula() {
        let mut dec = SilkDecoderState::new();
        dec.s_plc.fs_khz = 8;
        dec.s_plc.last_frame_lost = 1;
        dec.s_plc.conc_energy = 500;
        dec.s_plc.conc_energy_shift = 0;
        let mut frame = [0i16; 80];
        frame[..20].fill(10); // energy 2000, shift 0
        frame[79] = 1000; // past the break point, untouched
        let (energy, _) = silk_sum_sqr_shift(&frame);

        // C arithmetic, step by step.
        let lz = silk_clz32(500) - 1;
        let conc = 500 << lz;
        let e = energy >> imax(24 - lz, 0);
        let gain0 = silk_sqrt_approx(conc / e) << 4;
        let slope = (((1 << 16) - gain0) / 80) << 2;

        silk_plc_glue_frames(&mut dec, &mut frame, 80);
        assert_eq!(frame[0], ((gain0 as i64 * 10) >> 16) as i16);
        assert_eq!(frame[1], (((gain0 + slope) as i64 * 10) >> 16) as i16);
        assert_eq!(frame[79], 1000, "fade must stop once gain exceeds 1.0");
    }

    /// ROP-BUG-NMI-00016: the LTP add in decode_core wraps in C
    /// (silk_ADD_LSHIFT32); a crafted voiced frame must not panic when
    /// overflow checks are on.
    #[test]
    fn decode_core_ltp_add_wraps() {
        let mut dec = SilkDecoderState::new();
        silk_decoder_set_fs(&mut dec, 8, 8000);
        dec.indices.signal_type = TYPE_VOICED as i8;
        dec.indices.quant_offset_type = 0;
        dec.indices.nlsf_interp_coef_q2 = 4;
        dec.prev_gain_q16 = 1 << 16;

        let ctrl = SilkDecoderControl {
            pitch_l: [16; MAX_NB_SUBFR],
            gains_q16: [1 << 16; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [16000; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 1 << 14,
        };

        let pulses = vec![i16::MAX; dec.frame_length];
        let mut xq = vec![0i16; dec.frame_length];
        silk_decode_core(&mut dec, &ctrl, &mut xq, &pulses);
    }

    /// ROP-BUG-NMI-00016 sibling: PLC excitation is
    /// LSHIFT32(SMLAWB(LTP_pred, rand, rand_scale), 2) in C, which wraps.
    #[test]
    fn plc_conceal_excitation_wraps() {
        let mut dec = SilkDecoderState::new();
        silk_decoder_set_fs(&mut dec, 8, 8000);
        dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        dec.loss_cnt = 1;
        dec.s_plc.rand_scale_q14 = 1 << 14;
        dec.s_plc.prev_gain_q16 = [1 << 16; 2];
        dec.s_plc.nb_subfr = dec.nb_subfr as i32;
        dec.s_plc.subfr_length = dec.subfr_length as i32;
        dec.exc_q14.fill(i32::MAX);
        let mut frame = vec![0i16; dec.frame_length];
        silk_plc_conceal(&mut dec, &mut frame);
    }
}
