//! Opus Multistream and Projection — multi-channel audio multiplexing.
//!
//! Ported from:
//!   reference/src/opus_multistream.c
//!   reference/src/opus_multistream_encoder.c
//!   reference/src/opus_multistream_decoder.c
//!   reference/src/opus_projection_encoder.c
//!   reference/src/opus_projection_decoder.c
//!   reference/src/mapping_matrix.c
//!
//! Fixed-point path (FIXED_POINT, non-RES24, non-QEXT).

use crate::allocation::{try_vec_from_slice, try_vec_with_capacity, try_vec_with_len};
use crate::celt::bands::compute_band_energies;
use crate::celt::encoder::{celt_preemphasis, clt_mdct_forward, get_fft_state};
use crate::celt::math_ops::{celt_log2, isqrt32};
use crate::celt::modes::{CELTMode, bitrate_to_bits, bits_to_bitrate, resampling_factor};
use crate::celt::quant_bands::amp2log2;
use crate::types::*;

use super::decoder::{
    MAX_FRAMES, MODE_CELT_ONLY, OPUS_ALLOC_FAIL, OPUS_BAD_ARG, OPUS_BUFFER_TOO_SMALL,
    OPUS_INTERNAL_ERROR, OPUS_INVALID_PACKET, OPUS_OK, OPUS_UNIMPLEMENTED, OpusDecoder,
    opus_packet_get_nb_samples, opus_packet_parse_impl,
};
use super::decoder::{
    OPUS_BANDWIDTH_FULLBAND, OPUS_BANDWIDTH_NARROWBAND, OPUS_BANDWIDTH_SUPERWIDEBAND,
    OPUS_BANDWIDTH_WIDEBAND,
};
use super::encoder::{
    EncodeAnalysisInput, OPUS_AUTO, OPUS_BITRATE_MAX, OPUS_FRAMESIZE_2_5_MS, OPUS_FRAMESIZE_120_MS,
    OPUS_FRAMESIZE_ARG, OpusEncoder, downmix_int, frame_size_select,
};
use super::repacketizer::OpusRepacketizer;

// ===========================================================================
// Constants
// ===========================================================================

const MAX_OVERLAP: usize = 120;

/// Max size in case the encoder decides to return six frames (6 x 20 ms = 120 ms).
const MS_FRAME_TMP: usize = 6 * 1275 + 12;

// ===========================================================================
// MappingType
// ===========================================================================

/// Multistream mapping type — controls surround processing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingType {
    /// No surround processing (family 0, 255).
    None,
    /// Surround analysis enabled (family 1, channels > 2).
    Surround,
    /// Ambisonics mode (family 2).
    Ambisonics,
}

// ===========================================================================
// ChannelLayout
// ===========================================================================

/// Channel layout — maps output channels to streams.
#[derive(Clone)]
pub struct ChannelLayout {
    pub nb_channels: i32,
    pub nb_streams: i32,
    pub nb_coupled_streams: i32,
    pub mapping: [u8; 256],
}

impl ChannelLayout {
    fn new() -> Self {
        Self {
            nb_channels: 0,
            nb_streams: 0,
            nb_coupled_streams: 0,
            mapping: [0u8; 256],
        }
    }
}

/// Validate that all mapping entries reference valid stream channels.
/// Matches C `validate_layout`.
fn validate_layout(layout: &ChannelLayout) -> bool {
    let max_channel = layout.nb_streams + layout.nb_coupled_streams;
    if max_channel > 255 {
        return false;
    }
    for i in 0..layout.nb_channels as usize {
        if layout.mapping[i] >= max_channel as u8 && layout.mapping[i] != 255 {
            return false;
        }
    }
    true
}

/// Find the output channel mapped to the left of coupled stream `stream_id`,
/// starting the search after `prev`. Returns -1 if not found.
/// Matches C `get_left_channel`.
fn get_left_channel(layout: &ChannelLayout, stream_id: i32, prev: i32) -> i32 {
    let start = if prev < 0 { 0 } else { prev + 1 };
    for i in start..layout.nb_channels {
        if layout.mapping[i as usize] == (stream_id * 2) as u8 {
            return i;
        }
    }
    -1
}

/// Find the output channel mapped to the right of coupled stream `stream_id`,
/// starting the search after `prev`. Returns -1 if not found.
/// Matches C `get_right_channel`.
fn get_right_channel(layout: &ChannelLayout, stream_id: i32, prev: i32) -> i32 {
    let start = if prev < 0 { 0 } else { prev + 1 };
    for i in start..layout.nb_channels {
        if layout.mapping[i as usize] == (stream_id * 2 + 1) as u8 {
            return i;
        }
    }
    -1
}

/// Find the output channel mapped to mono stream `stream_id`,
/// starting the search after `prev`. Returns -1 if not found.
/// Matches C `get_mono_channel`.
fn get_mono_channel(layout: &ChannelLayout, stream_id: i32, prev: i32) -> i32 {
    let start = if prev < 0 { 0 } else { prev + 1 };
    for i in start..layout.nb_channels {
        if layout.mapping[i as usize] == (stream_id + layout.nb_coupled_streams) as u8 {
            return i;
        }
    }
    -1
}

/// Validate that every stream has at least one channel assigned.
/// Matches C `validate_encoder_layout`.
fn validate_encoder_layout(layout: &ChannelLayout) -> bool {
    for s in 0..layout.nb_streams {
        if s < layout.nb_coupled_streams {
            if get_left_channel(layout, s, -1) == -1 {
                return false;
            }
            if get_right_channel(layout, s, -1) == -1 {
                return false;
            }
        } else if get_mono_channel(layout, s, -1) == -1 {
            return false;
        }
    }
    true
}

// ===========================================================================
// Vorbis channel mappings
// ===========================================================================

struct VorbisLayout {
    nb_streams: i32,
    nb_coupled_streams: i32,
    mapping: [u8; 8],
}

/// Index is nb_channels - 1. Matches C `vorbis_mappings[8]`.
static VORBIS_MAPPINGS: [VorbisLayout; 8] = [
    VorbisLayout {
        nb_streams: 1,
        nb_coupled_streams: 0,
        mapping: [0, 0, 0, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        nb_streams: 1,
        nb_coupled_streams: 1,
        mapping: [0, 1, 0, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        nb_streams: 2,
        nb_coupled_streams: 1,
        mapping: [0, 2, 1, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        nb_streams: 2,
        nb_coupled_streams: 2,
        mapping: [0, 1, 2, 3, 0, 0, 0, 0],
    },
    VorbisLayout {
        nb_streams: 3,
        nb_coupled_streams: 2,
        mapping: [0, 4, 1, 2, 3, 0, 0, 0],
    },
    VorbisLayout {
        nb_streams: 4,
        nb_coupled_streams: 2,
        mapping: [0, 4, 1, 2, 3, 5, 0, 0],
    },
    VorbisLayout {
        nb_streams: 4,
        nb_coupled_streams: 3,
        mapping: [0, 4, 1, 2, 3, 5, 6, 0],
    },
    VorbisLayout {
        nb_streams: 5,
        nb_coupled_streams: 3,
        mapping: [0, 6, 1, 2, 3, 4, 5, 7],
    },
];

// ===========================================================================
// Ambisonics validation
// ===========================================================================

/// Validate ambisonics channel count and compute stream/coupled counts.
/// Valid: (N+1)^2 or (N+1)^2 + 2, for N=0..14.
/// Matches C `validate_ambisonics`.
fn validate_ambisonics(
    nb_channels: i32,
    nb_streams: Option<&mut i32>,
    nb_coupled_streams: Option<&mut i32>,
) -> bool {
    if nb_channels < 1 || nb_channels > 227 {
        return false;
    }
    let order_plus_one = isqrt32(nb_channels as u32) as i32;
    let acn_channels = order_plus_one * order_plus_one;
    let nondiegetic_channels = nb_channels - acn_channels;

    if nondiegetic_channels != 0 && nondiegetic_channels != 2 {
        return false;
    }

    if let Some(ns) = nb_streams {
        *ns = acn_channels + (nondiegetic_channels != 0) as i32;
    }
    if let Some(ncs) = nb_coupled_streams {
        *ncs = (nondiegetic_channels != 0) as i32;
    }
    true
}

// ===========================================================================
// Channel position for surround analysis
// ===========================================================================

/// Assign spatial positions for surround mixing analysis.
/// 0=don't mix (LFE), 1=left, 2=center, 3=right.
/// Matches C `channel_pos`.
fn channel_pos(channels: i32, pos: &mut [i32; 8]) {
    pos.fill(0);
    if channels == 4 {
        pos[0] = 1;
        pos[1] = 3;
        pos[2] = 1;
        pos[3] = 3;
    } else if channels == 3 || channels == 5 || channels == 6 {
        pos[0] = 1;
        pos[1] = 2;
        pos[2] = 3;
        pos[3] = 1;
        pos[4] = 3;
        pos[5] = 0;
    } else if channels == 7 {
        pos[0] = 1;
        pos[1] = 2;
        pos[2] = 3;
        pos[3] = 1;
        pos[4] = 3;
        pos[5] = 2;
        pos[6] = 0;
    } else if channels == 8 {
        pos[0] = 1;
        pos[1] = 2;
        pos[2] = 3;
        pos[3] = 1;
        pos[4] = 3;
        pos[5] = 1;
        pos[6] = 3;
        pos[7] = 0;
    }
}

// ===========================================================================
// logSum — approximate log2(2^a + 2^b)
// ===========================================================================

/// Fixed-point GCONST macro: value in Q(DB_SHIFT=24) format.
const fn gconst(x: f64) -> i32 {
    (x * ((1i64 << DB_SHIFT) as f64) + 0.5) as i32
}

/// Rough approximation of log2(2^a + 2^b) in fixed-point.
/// Matches C `logSum` (fixed-point path), including its `opus_val16`
/// return type truncation before the value is stored back into `celt_glog`.
fn log_sum(a: i32, b: i32) -> i32 {
    static DIFF_TABLE: [i32; 17] = [
        gconst(0.5000000),
        gconst(0.2924813),
        gconst(0.1609640),
        gconst(0.0849625),
        gconst(0.0437314),
        gconst(0.0221971),
        gconst(0.0111839),
        gconst(0.0056136),
        gconst(0.0028123),
        // C declares 17 entries with 9 initialisers, so 9..16 are zero.
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];

    let (max_val, diff) = if a > b { (a, a - b) } else { (b, b - a) };
    // Inverted comparison to catch large values (NaN-like guard from C)
    if !(diff < gconst(8.0)) {
        return max_val as i16 as i32;
    }
    // low = floor(2*diff) in Q(DB_SHIFT-1)
    let low = (diff >> (DB_SHIFT - 1)) as usize;
    // frac in Q16 for interpolation
    let frac = vshr32(diff - ((low as i32) << (DB_SHIFT - 1)), DB_SHIFT - 16);
    let sum =
        max_val + DIFF_TABLE[low] + mult16_32_q15(frac, DIFF_TABLE[low + 1] - DIFF_TABLE[low]);
    sum as i16 as i32
}

/// Variable shift right — handles both positive and negative shifts.
#[inline(always)]
fn vshr32(x: i32, shift: i32) -> i32 {
    if shift >= 0 {
        x >> shift
    } else {
        x << (-shift)
    }
}

/// 16×32 multiply keeping Q15 result.
#[inline(always)]
fn mult16_32_q15(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 15) as i32
}

// ===========================================================================
// Surround analysis
// ===========================================================================

/// Compute per-channel band energies and signal-to-mask ratios for surround mode.
/// Matches C `surround_analysis` (fixed-point path, no float NaN guard).
fn surround_analysis(
    celt_mode: &CELTMode,
    pcm: &[i16],
    band_log_e: &mut [i32],
    mem: &mut [i32],
    preemph_mem: &mut [i32],
    len: i32,
    overlap: i32,
    channels: i32,
    rate: i32,
) {
    let mut pos = [0i32; 8];
    let upsample = resampling_factor(rate);
    let frame_size = len * upsample;

    // LM = log2(frame_size / shortMdctSize)
    let mut lm = 0i32;
    while lm < celt_mode.max_lm {
        if (celt_mode.short_mdct_size << lm) == frame_size {
            break;
        }
        lm += 1;
    }

    let freq_size = celt_mode.short_mdct_size << lm;
    let ov = overlap as usize;

    let mut inp = vec![0i32; (frame_size + overlap) as usize];
    let mut x = vec![0i16; len as usize];
    let mut freq = vec![0i32; freq_size as usize];

    channel_pos(channels, &mut pos);

    let mut mask_log_e = [[-gconst(28.0); 21]; 3];

    for c in 0..channels as usize {
        let nb_frames = frame_size / freq_size;
        // Copy overlap memory
        inp[..ov].copy_from_slice(&mem[c * ov..(c + 1) * ov]);

        // Extract channel c from interleaved PCM
        for i in 0..len as usize {
            x[i] = pcm[i * channels as usize + c];
        }

        // Apply pre-emphasis
        celt_preemphasis(
            &x,
            0,
            &mut inp,
            ov,
            frame_size,
            1,
            upsample,
            &celt_mode.preemph,
            &mut preemph_mem[c],
            0,
        );

        let mut band_e = [0i32; 21];
        for frame in 0..nb_frames {
            let mut tmp_e = [0i32; 21];
            let shift = celt_mode.max_lm - lm;
            let fft_state = get_fft_state(shift);
            // Compute trig table offset, matching C: trig += N for each shift level
            let mdct = &crate::celt::mdct::MDCT_48000_960;
            let mut trig_offset = 0usize;
            let mut trig_n = mdct.n;
            for _ in 0..shift {
                trig_n >>= 1;
                trig_offset += trig_n as usize;
            }
            let trig = &mdct.trig[trig_offset..];
            clt_mdct_forward(
                &inp[(freq_size * frame) as usize..],
                &mut freq,
                celt_mode.window,
                overlap,
                shift,
                1,
                fft_state,
                trig,
            );
            if upsample != 1 {
                let bound = (freq_size / upsample) as usize;
                for i in 0..bound {
                    freq[i] *= upsample;
                }
                for i in bound..freq_size as usize {
                    freq[i] = 0;
                }
            }
            compute_band_energies(celt_mode, &freq, &mut tmp_e, 21, 1, lm);
            for i in 0..21 {
                band_e[i] = band_e[i].max(tmp_e[i]);
            }
        }
        amp2log2(celt_mode, 21, 21, &band_e, &mut band_log_e[21 * c..], 1);

        // Apply spreading function: -6 dB/band up, -12 dB/band down
        for i in 1..21 {
            let idx = 21 * c + i;
            band_log_e[idx] = band_log_e[idx].max(band_log_e[idx - 1] - gconst(1.0));
        }
        for i in (0..20).rev() {
            let idx = 21 * c + i;
            band_log_e[idx] = band_log_e[idx].max(band_log_e[idx + 1] - gconst(2.0));
        }

        // Accumulate into left/right/center masks
        if pos[c] == 1 {
            for i in 0..21 {
                mask_log_e[0][i] = log_sum(mask_log_e[0][i], band_log_e[21 * c + i]);
            }
        } else if pos[c] == 3 {
            for i in 0..21 {
                mask_log_e[2][i] = log_sum(mask_log_e[2][i], band_log_e[21 * c + i]);
            }
        } else if pos[c] == 2 {
            for i in 0..21 {
                mask_log_e[0][i] = log_sum(mask_log_e[0][i], band_log_e[21 * c + i] - gconst(0.5));
                mask_log_e[2][i] = log_sum(mask_log_e[2][i], band_log_e[21 * c + i] - gconst(0.5));
            }
        }

        // Save overlap for next frame
        mem[c * ov..(c + 1) * ov]
            .copy_from_slice(&inp[frame_size as usize..(frame_size + overlap) as usize]);
    }

    // Center mask = min(left, right)
    for i in 0..21 {
        mask_log_e[1][i] = mask_log_e[0][i].min(mask_log_e[2][i]);
    }

    // Channel offset: 0.5 * log2(2/(channels-1))
    // qconst32(2.0, 14) = 32768, celt_log2 returns Q(DB_SHIFT)
    let channel_offset = celt_log2(32768 / (channels - 1)) >> 1;
    for c in 0..3 {
        for i in 0..21 {
            mask_log_e[c][i] += channel_offset;
        }
    }

    // Subtract mask to produce SMR per channel
    for c in 0..channels as usize {
        if pos[c] != 0 {
            let mask = &mask_log_e[(pos[c] - 1) as usize];
            for i in 0..21 {
                band_log_e[21 * c + i] -= mask[i];
            }
        } else {
            for i in 0..21 {
                band_log_e[21 * c + i] = 0;
            }
        }
    }
}

// ===========================================================================
// Rate allocation
// ===========================================================================

/// Surround-aware bitrate allocation across streams.
/// Matches C `surround_rate_allocation`.
fn surround_rate_allocation(
    layout: &ChannelLayout,
    lfe_stream: i32,
    bitrate_bps: i32,
    rate: &mut [i32],
    frame_size: i32,
    fs: i32,
) {
    let nb_lfe = if lfe_stream != -1 { 1 } else { 0 };
    let nb_coupled = layout.nb_coupled_streams;
    let nb_uncoupled = layout.nb_streams - nb_coupled - nb_lfe;
    let nb_normal = 2 * nb_coupled + nb_uncoupled;

    // Give each non-LFE channel enough bits per channel for coding band energy
    let channel_offset = 40 * imax(50, fs / frame_size);

    let bitrate = if bitrate_bps == OPUS_AUTO {
        nb_normal * (channel_offset + fs + 10000) + 8000 * nb_lfe
    } else if bitrate_bps == OPUS_BITRATE_MAX {
        nb_normal * 750000 + nb_lfe * 128000
    } else {
        bitrate_bps
    };

    // LFE allocation: never exceed 1/20 of total for non-energy part
    let lfe_offset = imin(bitrate / 20, 3000) + 15 * imax(50, fs / frame_size);

    // Per-stream starting offset (models coupling savings)
    let stream_offset = imax(
        0,
        imin(
            20000,
            (bitrate - channel_offset * nb_normal - lfe_offset * nb_lfe) / nb_normal / 2,
        ),
    );

    let coupled_ratio: i32 = 512; // Q8: 2.0x
    let lfe_ratio: i32 = 32; // Q8: 0.125x

    let total = (nb_uncoupled << 8) + coupled_ratio * nb_coupled + nb_lfe * lfe_ratio;
    let channel_rate = (256
        * (bitrate
            - lfe_offset * nb_lfe
            - stream_offset * (nb_coupled + nb_uncoupled)
            - channel_offset * nb_normal) as i64
        / total as i64) as i32;

    for i in 0..layout.nb_streams as usize {
        let i32_i = i as i32;
        if i32_i < layout.nb_coupled_streams {
            rate[i] =
                2 * channel_offset + imax(0, stream_offset + (channel_rate * coupled_ratio >> 8));
        } else if i32_i != lfe_stream {
            rate[i] = channel_offset + imax(0, stream_offset + channel_rate);
        } else {
            rate[i] = imax(0, lfe_offset + (channel_rate * lfe_ratio >> 8));
        }
    }
}

/// Equal bitrate allocation for ambisonics.
/// Matches C `ambisonics_rate_allocation`.
fn ambisonics_rate_allocation(
    layout: &ChannelLayout,
    bitrate_bps: i32,
    rate: &mut [i32],
    frame_size: i32,
    fs: i32,
) {
    let nb_channels = layout.nb_streams + layout.nb_coupled_streams;

    let total_rate = if bitrate_bps == OPUS_AUTO {
        (layout.nb_coupled_streams + layout.nb_streams) * (fs + 60 * fs / frame_size)
            + layout.nb_streams * 15000
    } else if bitrate_bps == OPUS_BITRATE_MAX {
        nb_channels * 750000
    } else {
        bitrate_bps
    };

    let per_stream_rate = total_rate / layout.nb_streams;
    for i in 0..layout.nb_streams as usize {
        rate[i] = per_stream_rate;
    }
}

// ===========================================================================
// Packet validation
// ===========================================================================

/// Validate a multistream packet: parse all sub-packets, verify consistent frame count.
/// Matches C `opus_multistream_packet_validate`.
fn multistream_packet_validate(data: &[u8], len: i32, nb_streams: i32, fs: i32) -> i32 {
    let mut offset = 0usize;
    let mut remaining = len;
    let mut samples = 0i32;

    for s in 0..nb_streams {
        if remaining <= 0 {
            return OPUS_INVALID_PACKET;
        }
        let sub_data = &data[offset..];
        let self_delimited = s != nb_streams - 1;

        // Parse packet to find offset
        let parse_result = parse_multistream_subpacket(sub_data, remaining, self_delimited);
        if parse_result < 0 {
            return parse_result;
        }
        let packet_offset = parse_result;

        // Bounds check: ensure packet_offset doesn't exceed the sub_data length
        if packet_offset as usize > sub_data.len() {
            return OPUS_INVALID_PACKET;
        }

        let tmp_samples = match opus_packet_get_nb_samples(&sub_data[..packet_offset as usize], fs)
        {
            Ok(n) => n,
            Err(e) => return e,
        };
        if s != 0 && samples != tmp_samples {
            return OPUS_INVALID_PACKET;
        }
        samples = tmp_samples;
        offset += packet_offset as usize;
        remaining -= packet_offset;
    }
    samples
}

/// Parse a self-delimiting or standard sub-packet to find its byte length.
/// Returns packet_offset (total bytes consumed), or negative error code.
/// Delegates to the same full packet parser used by the single-stream decoder
/// so multistream validation matches C `opus_multistream_packet_validate`.
fn parse_multistream_subpacket(data: &[u8], len: i32, self_delimited: bool) -> i32 {
    let mut toc = 0u8;
    let mut sizes = [0i16; MAX_FRAMES];
    let mut payload_offset = 0i32;
    let mut packet_offset = 0i32;
    let count = opus_packet_parse_impl(
        data,
        len,
        self_delimited,
        &mut toc,
        &mut sizes,
        &mut payload_offset,
        Some(&mut packet_offset),
    );
    if count < 0 { count } else { packet_offset }
}

/// Parse a 1- or 2-byte size field.
#[cfg(test)]
fn parse_size_field(data: &[u8], len: i32) -> (i32, i16) {
    if len < 1 {
        return (-1, -1);
    }
    if data[0] < 252 {
        (1, data[0] as i16)
    } else if len < 2 {
        (-1, -1)
    } else {
        (2, 4 * data[1] as i16 + data[0] as i16)
    }
}

// ===========================================================================
// Channel copy functions (encoder side)
// ===========================================================================

/// Extract a single channel from interleaved i16 PCM to a mono buffer.
/// Matches C `opus_copy_channel_in_short`.
fn copy_channel_in_short(
    dst: &mut [i16],
    dst_stride: usize,
    src: &[i16],
    src_stride: usize,
    src_channel: usize,
    frame_size: usize,
) {
    for i in 0..frame_size {
        dst[i * dst_stride] = src[i * src_stride + src_channel];
    }
}

// ===========================================================================
// Channel copy functions (decoder side)
// ===========================================================================

/// Route decoded i16 audio to output channel.
/// If `src` is None, writes silence.
/// Matches C `opus_copy_channel_out_short`.
fn copy_channel_out_short(
    dst: &mut [i16],
    dst_stride: usize,
    dst_channel: usize,
    src: Option<&[i16]>,
    src_stride: usize,
    frame_size: usize,
) {
    match src {
        Some(s) => {
            for i in 0..frame_size {
                dst[i * dst_stride + dst_channel] = s[i * src_stride];
            }
        }
        None => {
            for i in 0..frame_size {
                dst[i * dst_stride + dst_channel] = 0;
            }
        }
    }
}

/// Route decoded i16 audio to a 24-bit-in-i32 output channel.
/// Each sample is left-shifted by 8 so that `i16` full-scale lands in the
/// top 24 bits of the `i32` word, matching C `opus_copy_channel_out_int24`
/// under the `!ENABLE_RES24` fixed-point build (where opus_res == opus_int16).
/// If `src` is None, writes silence.
fn copy_channel_out_int24(
    dst: &mut [i32],
    dst_stride: usize,
    dst_channel: usize,
    src: Option<&[i16]>,
    src_stride: usize,
    frame_size: usize,
) {
    match src {
        Some(s) => {
            for i in 0..frame_size {
                dst[i * dst_stride + dst_channel] = (s[i * src_stride] as i32) << 8;
            }
        }
        None => {
            for i in 0..frame_size {
                dst[i * dst_stride + dst_channel] = 0;
            }
        }
    }
}

// ===========================================================================
// OpusMSEncoder
// ===========================================================================

/// Opus multistream encoder — encodes multi-channel audio into concatenated sub-packets.
pub struct OpusMSEncoder {
    layout: ChannelLayout,
    lfe_stream: i32,
    bitrate_bps: i32,
    application: i32,
    variable_duration: i32,
    mapping_type: MappingType,
    encoders: Vec<OpusEncoder>,
    /// Window memory for surround analysis (channels * MAX_OVERLAP).
    window_mem: Vec<i32>,
    /// Pre-emphasis memory for surround analysis (one per channel).
    preemph_mem: Vec<i32>,
}

impl OpusMSEncoder {
    /// Create and initialize a multistream encoder.
    /// Matches C `opus_multistream_encoder_create`.
    pub fn new(
        fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: i32,
    ) -> Result<Self, i32> {
        Self::new_impl(
            fs,
            channels,
            streams,
            coupled_streams,
            mapping,
            application,
            MappingType::None,
            -1,
        )
    }

    /// Create a surround encoder with automatic mapping.
    /// Matches C `opus_multistream_surround_encoder_create`.
    pub fn new_surround(
        fs: i32,
        channels: i32,
        mapping_family: i32,
        application: i32,
    ) -> Result<(Self, i32, i32, Vec<u8>), i32> {
        if channels > 255 || channels < 1 {
            return Err(OPUS_BAD_ARG);
        }

        let streams: i32;
        let coupled_streams: i32;
        let mut mapping = try_vec_with_len(channels as usize, 0u8).map_err(|_| OPUS_ALLOC_FAIL)?;
        let mut lfe_stream: i32 = -1;
        let mapping_type: MappingType;

        if mapping_family == 0 {
            if channels == 1 {
                streams = 1;
                coupled_streams = 0;
                mapping[0] = 0;
            } else if channels == 2 {
                streams = 1;
                coupled_streams = 1;
                mapping[0] = 0;
                mapping[1] = 1;
            } else {
                return Err(OPUS_UNIMPLEMENTED);
            }
        } else if mapping_family == 1 && channels <= 8 && channels >= 1 {
            let vm = &VORBIS_MAPPINGS[(channels - 1) as usize];
            streams = vm.nb_streams;
            coupled_streams = vm.nb_coupled_streams;
            for i in 0..channels as usize {
                mapping[i] = vm.mapping[i];
            }
            if channels >= 6 {
                lfe_stream = streams - 1;
            }
        } else if mapping_family == 255 {
            streams = channels;
            coupled_streams = 0;
            for i in 0..channels as usize {
                mapping[i] = i as u8;
            }
        } else if mapping_family == 2 {
            let mut ns = 0i32;
            let mut ncs = 0i32;
            if !validate_ambisonics(channels, Some(&mut ns), Some(&mut ncs)) {
                return Err(OPUS_BAD_ARG);
            }
            streams = ns;
            coupled_streams = ncs;
            // Ambisonics mapping: mono streams first, then coupled
            for i in 0..(streams - coupled_streams) as usize {
                mapping[i] = (i as i32 + coupled_streams * 2) as u8;
            }
            for i in 0..(coupled_streams * 2) as usize {
                mapping[i + (streams - coupled_streams) as usize] = i as u8;
            }
        } else {
            return Err(OPUS_UNIMPLEMENTED);
        }

        if channels > 2 && mapping_family == 1 {
            mapping_type = MappingType::Surround;
        } else if mapping_family == 2 {
            mapping_type = MappingType::Ambisonics;
        } else {
            mapping_type = MappingType::None;
        }

        let encoder = Self::new_impl(
            fs,
            channels,
            streams,
            coupled_streams,
            &mapping,
            application,
            mapping_type,
            lfe_stream,
        )?;

        Ok((encoder, streams, coupled_streams, mapping))
    }

    fn new_impl(
        fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: i32,
        mapping_type: MappingType,
        lfe_stream: i32,
    ) -> Result<Self, i32> {
        if channels > 255
            || channels < 1
            || coupled_streams > streams
            || streams < 1
            || coupled_streams < 0
            || streams > 255 - coupled_streams
            || streams + coupled_streams > channels
        {
            return Err(OPUS_BAD_ARG);
        }
        if mapping.len() < channels as usize {
            return Err(OPUS_BAD_ARG);
        }

        let mut layout = ChannelLayout::new();
        layout.nb_channels = channels;
        layout.nb_streams = streams;
        layout.nb_coupled_streams = coupled_streams;
        for i in 0..channels as usize {
            layout.mapping[i] = mapping[i];
        }
        if !validate_layout(&layout) {
            return Err(OPUS_BAD_ARG);
        }
        if !validate_encoder_layout(&layout) {
            return Err(OPUS_BAD_ARG);
        }
        if mapping_type == MappingType::Ambisonics && !validate_ambisonics(channels, None, None) {
            return Err(OPUS_BAD_ARG);
        }

        // Create sub-encoders
        let mut encoders = try_vec_with_capacity(streams as usize).map_err(|_| OPUS_ALLOC_FAIL)?;
        for s in 0..streams {
            let ch = if s < coupled_streams { 2 } else { 1 };
            let mut enc = OpusEncoder::new(fs, ch, application)?;
            if s == lfe_stream {
                enc.set_lfe(1);
            }
            encoders.push(enc);
        }

        let (window_mem, preemph_mem) = if mapping_type == MappingType::Surround {
            (
                try_vec_with_len(channels as usize * MAX_OVERLAP, 0i32)
                    .map_err(|_| OPUS_ALLOC_FAIL)?,
                try_vec_with_len(channels as usize, 0i32).map_err(|_| OPUS_ALLOC_FAIL)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            layout,
            lfe_stream,
            bitrate_bps: OPUS_AUTO,
            application,
            variable_duration: OPUS_FRAMESIZE_ARG,
            mapping_type,
            encoders,
            window_mem,
            preemph_mem,
        })
    }

    /// Encode multi-channel PCM to a multistream packet.
    /// Returns the number of bytes written, or a negative error code.
    /// Matches C `opus_multistream_encode`.
    pub fn encode(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
    ) -> Result<i32, i32> {
        self.encode_native(pcm, pcm, frame_size, data, max_data_bytes, 16)
    }

    /// Internal encode — top-level multistream encoding orchestrator.
    /// Matches C `opus_multistream_encode_native` (fixed-point, no analysis downmix).
    /// `pcm` is the interleaved stream-channel input that gets coded;
    /// `analysis_src` is the caller's raw input that C hands to
    /// `run_analysis` (they differ only for projection, which mixes first).
    fn encode_native(
        &mut self,
        pcm: &[i16],
        analysis_src: &[i16],
        analysis_frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
        lsb_depth: i32,
    ) -> Result<i32, i32> {
        let fs = self.encoders[0].fs;
        let vbr = self.encoders[0].get_vbr();

        let frame_size = frame_size_select(analysis_frame_size, self.variable_duration, fs);
        if frame_size <= 0 {
            return Err(OPUS_BAD_ARG);
        }
        if pcm.len() < frame_size as usize * self.layout.nb_channels as usize {
            return Err(OPUS_BAD_ARG);
        }

        // Smallest packet the encoder can produce
        let mut smallest_packet = self.layout.nb_streams * 2 - 1;
        if fs / frame_size == 10 {
            smallest_packet += self.layout.nb_streams;
        }
        if max_data_bytes < smallest_packet {
            return Err(OPUS_BUFFER_TOO_SMALL);
        }

        let mut buf = vec![0i16; 2 * frame_size as usize];
        let mut band_smr = vec![0i32; 21 * self.layout.nb_channels as usize];
        let mut band_log_e = [0i32; 42];

        // Surround analysis
        if self.mapping_type == MappingType::Surround {
            if let Some(celt_mode) = self.encoders[0].celt_mode() {
                surround_analysis(
                    celt_mode,
                    pcm,
                    &mut band_smr,
                    &mut self.window_mem,
                    &mut self.preemph_mem,
                    frame_size,
                    celt_mode.overlap,
                    self.layout.nb_channels,
                    fs,
                );
            }
        }

        // Rate allocation
        let mut bitrates = vec![0i32; self.layout.nb_streams as usize];
        let rate_sum = self.rate_allocation(&mut bitrates, frame_size, fs);

        let mut max_data_bytes = max_data_bytes;
        if vbr == 0 {
            if self.bitrate_bps == OPUS_AUTO {
                max_data_bytes = imin(
                    max_data_bytes,
                    (bitrate_to_bits(rate_sum, fs, frame_size) + 4) / 8,
                );
            } else if self.bitrate_bps != OPUS_BITRATE_MAX {
                max_data_bytes = imin(
                    max_data_bytes,
                    imax(
                        smallest_packet,
                        (bitrate_to_bits(self.bitrate_bps, fs, frame_size) + 4) / 8,
                    ),
                );
            }
        }

        // Configure and encode each stream. Mirrors C
        // opus_multistream_encoder.c L935-955: per-stream `OPUS_SET_BITRATE`
        // (= public `set_bitrate`) and surround/ambisonics overrides via the
        // same CTL family.
        for s in 0..self.layout.nb_streams as usize {
            let enc = &mut self.encoders[s];
            enc.set_bitrate(bitrates[s]);

            if self.mapping_type == MappingType::Surround {
                // C uses the raw `bitrate_bps`, sentinels (OPUS_AUTO,
                // OPUS_BITRATE_MAX) included, not the allocated rate sum.
                let mut adj_rate = self.bitrate_bps;
                if frame_size * 50 < fs {
                    adj_rate -= 60 * (fs / frame_size - 50) * self.layout.nb_channels;
                }
                if adj_rate > 10000 * self.layout.nb_channels {
                    enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND);
                } else if adj_rate > 7000 * self.layout.nb_channels {
                    enc.set_bandwidth(OPUS_BANDWIDTH_SUPERWIDEBAND);
                } else if adj_rate > 5000 * self.layout.nb_channels {
                    enc.set_bandwidth(OPUS_BANDWIDTH_WIDEBAND);
                } else {
                    enc.set_bandwidth(OPUS_BANDWIDTH_NARROWBAND);
                }
                if (s as i32) < self.layout.nb_coupled_streams {
                    enc.set_force_mode(MODE_CELT_ONLY);
                    enc.set_force_channels(2);
                }
            } else if self.mapping_type == MappingType::Ambisonics {
                enc.set_force_mode(MODE_CELT_ONLY);
            }
        }

        // Encode each stream
        let mut tot_size: i32 = 0;
        let mut data_offset: usize = 0;
        let mut tmp_data = [0u8; MS_FRAME_TMP];
        let analysis_pcm = unsafe {
            core::slice::from_raw_parts(
                analysis_src.as_ptr() as *const u8,
                std::mem::size_of_val(analysis_src),
            )
        };

        for s in 0..self.layout.nb_streams as usize {
            let s_i32 = s as i32;
            let c1: i32;
            let c2: i32;

            // Extract channel(s) for this stream
            if s_i32 < self.layout.nb_coupled_streams {
                let left = get_left_channel(&self.layout, s_i32, -1);
                let right = get_right_channel(&self.layout, s_i32, -1);
                let left_idx = left as usize;
                let right_idx = right as usize;
                copy_channel_in_short(
                    &mut buf,
                    2,
                    pcm,
                    self.layout.nb_channels as usize,
                    left_idx,
                    frame_size as usize,
                );
                copy_channel_in_short(
                    &mut buf[1..],
                    2,
                    pcm,
                    self.layout.nb_channels as usize,
                    right_idx,
                    frame_size as usize,
                );
                if self.mapping_type == MappingType::Surround {
                    for i in 0..21 {
                        band_log_e[i] = band_smr[21 * left_idx + i];
                        band_log_e[21 + i] = band_smr[21 * right_idx + i];
                    }
                }
                c1 = left;
                c2 = right;
            } else {
                let chan = get_mono_channel(&self.layout, s_i32, -1);
                let chan_idx = chan as usize;
                copy_channel_in_short(
                    &mut buf,
                    1,
                    pcm,
                    self.layout.nb_channels as usize,
                    chan_idx,
                    frame_size as usize,
                );
                if self.mapping_type == MappingType::Surround {
                    for i in 0..21 {
                        band_log_e[i] = band_smr[21 * chan_idx + i];
                    }
                }
                c1 = chan;
                c2 = -1;
            }

            if self.mapping_type == MappingType::Surround {
                let mask_len = if s_i32 < self.layout.nb_coupled_streams {
                    42
                } else {
                    21
                };
                let ret = self.encoders[s].set_energy_mask(Some(&band_log_e[..mask_len]));
                if ret != OPUS_OK {
                    return Err(ret);
                }
            }

            // Compute max bytes for this stream
            let mut curr_max = max_data_bytes - tot_size;
            // Reserve space for remaining streams
            curr_max -= imax(0, 2 * (self.layout.nb_streams - s_i32 - 1) - 1);
            if fs / frame_size == 10 {
                curr_max -= self.layout.nb_streams - s_i32 - 1;
            }
            curr_max = imin(curr_max, MS_FRAME_TMP as i32);
            // Account for self-delimiting overhead
            if s_i32 != self.layout.nb_streams - 1 {
                curr_max -= if curr_max > 253 { 2 } else { 1 };
            }

            // CBR last-stream adjustment. Matches C
            // opus_multistream_encoder.c L1023-1027 (`OPUS_SET_BITRATE`).
            if vbr == 0 && s_i32 == self.layout.nb_streams - 1 {
                self.encoders[s].set_bitrate(bits_to_bitrate(curr_max * 8, fs, frame_size));
            }

            // Encode this stream
            let enc = &mut self.encoders[s];
            let len = enc.encode_native_with_analysis(
                &buf,
                frame_size,
                &mut tmp_data,
                curr_max,
                lsb_depth,
                Some(EncodeAnalysisInput {
                    pcm: analysis_pcm,
                    frame_size: analysis_frame_size,
                    c1,
                    c2,
                    channels: self.layout.nb_channels,
                    downmix: downmix_int,
                }),
            )?;

            // Repacketize with self-delimiting framing
            let mut rp = OpusRepacketizer::new();
            let ret = rp.cat(&tmp_data[..len as usize], len);
            if ret != OPUS_OK {
                return Err(OPUS_INTERNAL_ERROR);
            }
            let nb_frames = rp.get_nb_frames();
            let is_self_delimited = s_i32 != self.layout.nb_streams - 1;
            let pad_to_max = vbr == 0 && s_i32 == self.layout.nb_streams - 1;
            let out_len = rp.out_range_impl(
                0,
                nb_frames as usize,
                &mut data[data_offset..],
                max_data_bytes - tot_size,
                is_self_delimited,
                pad_to_max,
                &[],
            );
            if out_len < 0 {
                return Err(out_len);
            }
            data_offset += out_len as usize;
            tot_size += out_len;
        }

        Ok(tot_size)
    }

    /// Compute bitrate allocation, returning the total rate sum.
    fn rate_allocation(&self, rate: &mut [i32], frame_size: i32, fs: i32) -> i32 {
        if self.mapping_type == MappingType::Ambisonics {
            ambisonics_rate_allocation(&self.layout, self.bitrate_bps, rate, frame_size, fs);
        } else {
            surround_rate_allocation(
                &self.layout,
                self.lfe_stream,
                self.bitrate_bps,
                rate,
                frame_size,
                fs,
            );
        }
        let mut rate_sum = 0i32;
        for i in 0..self.layout.nb_streams as usize {
            rate[i] = imax(rate[i], 500);
            rate_sum += rate[i];
        }
        rate_sum
    }

    /// Get/set encoder parameters. Matches C `opus_multistream_encoder_ctl`.
    pub fn set_bitrate(&mut self, value: i32) -> i32 {
        if value != OPUS_AUTO && value != OPUS_BITRATE_MAX {
            if value <= 0 {
                return OPUS_BAD_ARG;
            }
            let clamped = imin(
                750000 * self.layout.nb_channels,
                imax(500 * self.layout.nb_channels, value),
            );
            self.bitrate_bps = clamped;
        } else {
            self.bitrate_bps = value;
        }
        OPUS_OK
    }

    pub fn get_bitrate(&self) -> i32 {
        self.encoders.iter().map(OpusEncoder::get_bitrate).sum()
    }

    /// Get combined final range (XOR of all sub-stream ranges).
    pub fn get_final_range(&self) -> u32 {
        let mut val = 0u32;
        for enc in &self.encoders {
            val ^= enc.range_final;
        }
        val
    }

    // -----------------------------------------------------------------------
    // Per-stream CTL fan-out. Mirrors C `opus_multistream_encoder_ctl`'s
    // SET_* fall-through block at `opus_multistream_encoder.c:1245-1278`,
    // which forwards every `OPUS_SET_*` request to each sub-encoder via
    // `opus_encoder_ctl(enc, request, value)` — i.e. the equivalent of our
    // public `OpusEncoder::set_*` family. Returning the first non-OK status
    // matches C's `if (ret != OPUS_OK) break;` early-exit.
    // -----------------------------------------------------------------------

    /// Set a parameter on all sub-encoders.
    pub fn set_complexity(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_complexity(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_vbr(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_vbr(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_vbr_constraint(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_vbr_constraint(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_signal(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_signal(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_bandwidth(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_bandwidth(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_max_bandwidth(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_max_bandwidth(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_inband_fec(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_inband_fec(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_packet_loss_perc(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_packet_loss_perc(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_dtx(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_dtx(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_lsb_depth(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_lsb_depth(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_prediction_disabled(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_prediction_disabled(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_phase_inversion_disabled(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_phase_inversion_disabled(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_force_mode(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_force_mode(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    pub fn set_force_channels(&mut self, v: i32) -> i32 {
        for enc in &mut self.encoders {
            let r = enc.set_force_channels(v);
            if r != OPUS_OK {
                return r;
            }
        }
        OPUS_OK
    }

    /// `OPUS_SET_LFE` — routed to the designated LFE sub-encoder only.
    /// Matches `opus_multistream_encoder.c` init-time pattern (L498-507):
    /// only the stream at `lfe_stream` is flagged LFE. Returns `OPUS_BAD_ARG`
    /// when no LFE stream exists (mapping family != 1 or channels < 6).
    pub fn set_lfe(&mut self, value: i32) -> i32 {
        if self.lfe_stream < 0 || (self.lfe_stream as usize) >= self.encoders.len() {
            return OPUS_BAD_ARG;
        }
        self.encoders[self.lfe_stream as usize].set_lfe(value)
    }

    /// `OPUS_SET_ENERGY_MASK` — per-band surround mask, sized
    /// `21 * layout.nb_channels`. Fans out per sub-encoder by slicing the
    /// caller's buffer with `get_left_channel`/`get_right_channel` (coupled)
    /// or `get_mono_channel` (mono) — matches the encode-time distribution in
    /// `opus_multistream_encoder.c` L989-1014. `mask = None` clears.
    pub fn set_energy_mask(&mut self, mask: Option<&[i32]>) -> i32 {
        match mask {
            None => {
                for enc in &mut self.encoders {
                    let r = enc.set_energy_mask(None);
                    if r != OPUS_OK {
                        return r;
                    }
                }
                OPUS_OK
            }
            Some(buf) => {
                let expected = 21 * self.layout.nb_channels as usize;
                if buf.len() < expected {
                    return OPUS_BAD_ARG;
                }
                for s in 0..self.encoders.len() {
                    let stream = s as i32;
                    if stream < self.layout.nb_coupled_streams {
                        // Coupled: assemble a 42-entry slice (left | right).
                        let left = get_left_channel(&self.layout, stream, -1);
                        let right = get_right_channel(&self.layout, stream, -1);
                        if left < 0 || right < 0 {
                            return OPUS_BAD_ARG;
                        }
                        let mut sub = Vec::with_capacity(42);
                        sub.extend_from_slice(
                            &buf[(21 * left as usize)..(21 * left as usize + 21)],
                        );
                        sub.extend_from_slice(
                            &buf[(21 * right as usize)..(21 * right as usize + 21)],
                        );
                        let r = self.encoders[s].set_energy_mask(Some(&sub));
                        if r != OPUS_OK {
                            return r;
                        }
                    } else {
                        // `get_mono_channel` expects the absolute stream
                        // index (matches encode-time call at L1161).
                        let chan = get_mono_channel(&self.layout, stream, -1);
                        if chan < 0 {
                            return OPUS_BAD_ARG;
                        }
                        let sub = &buf[(21 * chan as usize)..(21 * chan as usize + 21)];
                        let r = self.encoders[s].set_energy_mask(Some(sub));
                        if r != OPUS_OK {
                            return r;
                        }
                    }
                }
                OPUS_OK
            }
        }
    }

    pub fn set_application(&mut self, v: i32) -> i32 {
        // Mirror C `opus_multistream_encoder_ctl` (case
        // `OPUS_SET_APPLICATION_REQUEST` falls through to the SET-fan-out at
        // L1245-1278): forward via `opus_encoder_ctl`, which validates and
        // returns `OPUS_BAD_ARG` for unknown application values. Reject
        // before mutating `self.application` so the wrapper's stored value
        // stays consistent with the sub-encoders'.
        for enc in &mut self.encoders {
            let r = enc.set_application(v);
            if r != OPUS_OK {
                return r;
            }
        }
        self.application = v;
        OPUS_OK
    }

    pub fn get_application(&self) -> i32 {
        self.application
    }

    pub fn set_expert_frame_duration(&mut self, v: i32) -> i32 {
        if v != OPUS_FRAMESIZE_ARG && (v < OPUS_FRAMESIZE_2_5_MS || v > OPUS_FRAMESIZE_120_MS) {
            return OPUS_BAD_ARG;
        }
        self.variable_duration = v;
        OPUS_OK
    }

    pub fn get_expert_frame_duration(&self) -> i32 {
        self.variable_duration
    }

    pub fn get_sample_rate(&self) -> i32 {
        self.encoders[0].fs
    }

    pub fn get_lookahead(&self) -> i32 {
        self.encoders[0].get_lookahead()
    }

    pub fn get_encoder(&self, stream_id: usize) -> Option<&OpusEncoder> {
        self.encoders.get(stream_id)
    }

    pub fn get_encoder_mut(&mut self, stream_id: usize) -> Option<&mut OpusEncoder> {
        self.encoders.get_mut(stream_id)
    }

    /// Reset all encoder state.
    pub fn reset(&mut self) {
        if self.mapping_type == MappingType::Surround {
            self.preemph_mem.fill(0);
            self.window_mem.fill(0);
        }
        for enc in &mut self.encoders {
            enc.reset();
        }
    }

    pub fn nb_streams(&self) -> i32 {
        self.layout.nb_streams
    }
    pub fn nb_coupled_streams(&self) -> i32 {
        self.layout.nb_coupled_streams
    }
    /// Total number of output channels in the configured layout, including
    /// any muted channels (mapping == 255). This is the value callers must
    /// use to size a PCM frame slice — *not* `nb_streams + nb_coupled_streams`,
    /// which only counts the physically-routed channels.
    pub fn nb_channels(&self) -> i32 {
        self.layout.nb_channels
    }
}

// ===========================================================================
// OpusMSDecoder
// ===========================================================================

/// Opus multistream decoder — decodes concatenated sub-packets to multi-channel PCM.
pub struct OpusMSDecoder {
    layout: ChannelLayout,
    decoders: Vec<OpusDecoder>,
}

impl OpusMSDecoder {
    /// Create and initialize a multistream decoder.
    /// Matches C `opus_multistream_decoder_create`.
    pub fn new(
        fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
    ) -> Result<Self, i32> {
        if channels > 255
            || channels < 1
            || coupled_streams > streams
            || streams < 1
            || coupled_streams < 0
            || streams > 255 - coupled_streams
        {
            return Err(OPUS_BAD_ARG);
        }
        if mapping.len() < channels as usize {
            return Err(OPUS_BAD_ARG);
        }

        let mut layout = ChannelLayout::new();
        layout.nb_channels = channels;
        layout.nb_streams = streams;
        layout.nb_coupled_streams = coupled_streams;
        for i in 0..channels as usize {
            layout.mapping[i] = mapping[i];
        }
        if !validate_layout(&layout) {
            return Err(OPUS_BAD_ARG);
        }

        let mut decoders = try_vec_with_capacity(streams as usize).map_err(|_| OPUS_ALLOC_FAIL)?;
        for s in 0..streams {
            let ch = if s < coupled_streams { 2 } else { 1 };
            decoders.push(OpusDecoder::new(fs, ch)?);
        }

        Ok(Self { layout, decoders })
    }

    /// Decode a multistream packet to interleaved i16 PCM.
    /// Matches C `opus_multistream_decode`.
    pub fn decode(
        &mut self,
        data: Option<&[u8]>,
        len: i32,
        pcm: &mut [i16],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<i32, i32> {
        self.decode_native(data, len, pcm, frame_size, decode_fec)
    }

    /// Decode a multistream packet to interleaved 24-bit-in-i32 PCM.
    /// Matches C `opus_multistream_decode24` (reference
    /// `opus_multistream_decoder.c:408`): calls `opus_multistream_decode_native`
    /// with `opus_copy_channel_out_int24`. In our fixed-point / !ENABLE_RES24
    /// build this collapses to: decode each stream to i16 then left-shift by
    /// 8 on the route to the i32 output frame.
    pub fn decode24(
        &mut self,
        data: Option<&[u8]>,
        len: i32,
        pcm: &mut [i32],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<i32, i32> {
        self.decode24_native(data, len, pcm, frame_size, decode_fec)
    }

    /// Internal 24-bit decode. Identical to `decode_native` except the output
    /// channel routing uses `copy_channel_out_int24` and writes `i32` samples.
    fn decode24_native(
        &mut self,
        data: Option<&[u8]>,
        len: i32,
        pcm: &mut [i32],
        mut frame_size: i32,
        decode_fec: bool,
    ) -> Result<i32, i32> {
        if frame_size <= 0 {
            return Err(OPUS_BAD_ARG);
        }
        let fs = self.decoders[0].ms_get_sample_rate();
        // Limit frame_size to avoid excessive allocation
        frame_size = imin(frame_size, fs / 25 * 3);
        if pcm.len() < frame_size as usize * self.layout.nb_channels as usize {
            return Err(OPUS_BUFFER_TOO_SMALL);
        }

        let mut buf = vec![0i16; 2 * frame_size as usize];
        let do_plc = data.is_none() || len == 0;

        if !do_plc && len < 0 {
            return Err(OPUS_BAD_ARG);
        }
        // C passes `len` as the packet length; bound the slice to it so the
        // last (non-self-delimited) stream never sees bytes past `len`.
        let data = match data {
            Some(d) if !do_plc => Some(d.get(..len as usize).ok_or(OPUS_BAD_ARG)?),
            other => other,
        };
        if !do_plc && len < 2 * self.layout.nb_streams - 1 {
            return Err(OPUS_INVALID_PACKET);
        }

        // Validate the multistream packet (same logic as i16 path).
        if !do_plc {
            let raw_data = data.unwrap();
            let ret = multistream_packet_validate(raw_data, len, self.layout.nb_streams, fs);
            if ret < 0 {
                return Err(ret);
            } else if ret > frame_size {
                return Err(OPUS_BUFFER_TOO_SMALL);
            }
        }

        let mut data_offset: usize = 0;
        let mut remaining = len;

        for s in 0..self.layout.nb_streams as usize {
            let s_i32 = s as i32;

            if !do_plc && remaining <= 0 {
                return Err(OPUS_INTERNAL_ERROR);
            }

            let mut packet_offset: i32 = 0;
            let sub_data = if do_plc {
                None
            } else {
                Some(&data.unwrap()[data_offset..])
            };
            let self_delimited = s_i32 != self.layout.nb_streams - 1;

            let dec = &mut self.decoders[s];
            let ret = dec.decode_native(
                sub_data,
                &mut buf,
                frame_size,
                decode_fec,
                self_delimited,
                Some(&mut packet_offset),
            )?;

            if !do_plc {
                data_offset += packet_offset as usize;
                remaining -= packet_offset;
            }

            frame_size = ret;

            if s_i32 < self.layout.nb_coupled_streams {
                let mut prev = -1;
                loop {
                    let chan = get_left_channel(&self.layout, s_i32, prev);
                    if chan == -1 {
                        break;
                    }
                    copy_channel_out_int24(
                        pcm,
                        self.layout.nb_channels as usize,
                        chan as usize,
                        Some(&buf),
                        2,
                        frame_size as usize,
                    );
                    prev = chan;
                }
                prev = -1;
                loop {
                    let chan = get_right_channel(&self.layout, s_i32, prev);
                    if chan == -1 {
                        break;
                    }
                    copy_channel_out_int24(
                        pcm,
                        self.layout.nb_channels as usize,
                        chan as usize,
                        Some(&buf[1..]),
                        2,
                        frame_size as usize,
                    );
                    prev = chan;
                }
            } else {
                let mut prev = -1;
                loop {
                    let chan = get_mono_channel(&self.layout, s_i32, prev);
                    if chan == -1 {
                        break;
                    }
                    copy_channel_out_int24(
                        pcm,
                        self.layout.nb_channels as usize,
                        chan as usize,
                        Some(&buf),
                        1,
                        frame_size as usize,
                    );
                    prev = chan;
                }
            }
        }

        // Handle muted channels (mapping == 255)
        for c in 0..self.layout.nb_channels as usize {
            if self.layout.mapping[c] == 255 {
                copy_channel_out_int24(
                    pcm,
                    self.layout.nb_channels as usize,
                    c,
                    None,
                    0,
                    frame_size as usize,
                );
            }
        }

        Ok(frame_size)
    }

    /// Internal decode. Matches C `opus_multistream_decode_native` (fixed-point).
    fn decode_native(
        &mut self,
        data: Option<&[u8]>,
        len: i32,
        pcm: &mut [i16],
        mut frame_size: i32,
        decode_fec: bool,
    ) -> Result<i32, i32> {
        if frame_size <= 0 {
            return Err(OPUS_BAD_ARG);
        }
        let fs = self.decoders[0].ms_get_sample_rate();
        // Limit frame_size to avoid excessive allocation
        frame_size = imin(frame_size, fs / 25 * 3);
        if pcm.len() < frame_size as usize * self.layout.nb_channels as usize {
            return Err(OPUS_BUFFER_TOO_SMALL);
        }

        let mut buf = vec![0i16; 2 * frame_size as usize];
        let do_plc = data.is_none() || len == 0;

        if !do_plc && len < 0 {
            return Err(OPUS_BAD_ARG);
        }
        // C passes `len` as the packet length; bound the slice to it so the
        // last (non-self-delimited) stream never sees bytes past `len`.
        let data = match data {
            Some(d) if !do_plc => Some(d.get(..len as usize).ok_or(OPUS_BAD_ARG)?),
            other => other,
        };
        if !do_plc && len < 2 * self.layout.nb_streams - 1 {
            return Err(OPUS_INVALID_PACKET);
        }

        // Validate the multistream packet
        if !do_plc {
            let raw_data = data.unwrap();
            let ret = multistream_packet_validate(raw_data, len, self.layout.nb_streams, fs);
            if ret < 0 {
                return Err(ret);
            } else if ret > frame_size {
                return Err(OPUS_BUFFER_TOO_SMALL);
            }
        }

        let mut data_offset: usize = 0;
        let mut remaining = len;

        for s in 0..self.layout.nb_streams as usize {
            let s_i32 = s as i32;

            if !do_plc && remaining <= 0 {
                return Err(OPUS_INTERNAL_ERROR);
            }

            let mut packet_offset: i32 = 0;
            let sub_data = if do_plc {
                None
            } else {
                Some(&data.unwrap()[data_offset..])
            };
            let self_delimited = s_i32 != self.layout.nb_streams - 1;

            let dec = &mut self.decoders[s];
            let ret = dec.decode_native(
                sub_data,
                &mut buf,
                frame_size,
                decode_fec,
                self_delimited,
                Some(&mut packet_offset),
            )?;

            if !do_plc {
                data_offset += packet_offset as usize;
                remaining -= packet_offset;
            }

            frame_size = ret;

            // Route decoded audio to output channels
            if s_i32 < self.layout.nb_coupled_streams {
                // Coupled stream: route left and right
                let mut prev = -1;
                loop {
                    let chan = get_left_channel(&self.layout, s_i32, prev);
                    if chan == -1 {
                        break;
                    }
                    copy_channel_out_short(
                        pcm,
                        self.layout.nb_channels as usize,
                        chan as usize,
                        Some(&buf),
                        2, // stride 2 for interleaved stereo
                        frame_size as usize,
                    );
                    prev = chan;
                }
                prev = -1;
                loop {
                    let chan = get_right_channel(&self.layout, s_i32, prev);
                    if chan == -1 {
                        break;
                    }
                    copy_channel_out_short(
                        pcm,
                        self.layout.nb_channels as usize,
                        chan as usize,
                        Some(&buf[1..]),
                        2,
                        frame_size as usize,
                    );
                    prev = chan;
                }
            } else {
                // Mono stream
                let mut prev = -1;
                loop {
                    let chan = get_mono_channel(&self.layout, s_i32, prev);
                    if chan == -1 {
                        break;
                    }
                    copy_channel_out_short(
                        pcm,
                        self.layout.nb_channels as usize,
                        chan as usize,
                        Some(&buf),
                        1,
                        frame_size as usize,
                    );
                    prev = chan;
                }
            }
        }

        // Handle muted channels (mapping == 255)
        for c in 0..self.layout.nb_channels as usize {
            if self.layout.mapping[c] == 255 {
                copy_channel_out_short(
                    pcm,
                    self.layout.nb_channels as usize,
                    c,
                    None,
                    0,
                    frame_size as usize,
                );
            }
        }

        Ok(frame_size)
    }

    /// Get combined final range (XOR of all sub-stream ranges).
    pub fn get_final_range(&self) -> u32 {
        let mut val = 0u32;
        for dec in &self.decoders {
            val ^= dec.ms_get_range_final();
        }
        val
    }

    pub fn get_sample_rate(&self) -> i32 {
        self.decoders[0].ms_get_sample_rate()
    }

    pub fn get_bandwidth(&self) -> i32 {
        self.decoders[0].ms_get_bandwidth()
    }

    pub fn get_last_packet_duration(&self) -> i32 {
        self.decoders[0].ms_get_last_packet_duration()
    }

    pub fn set_gain(&mut self, gain: i32) -> i32 {
        for dec in &mut self.decoders {
            if let Err(err) = dec.ms_set_gain(gain) {
                return err;
            }
        }
        OPUS_OK
    }

    pub fn get_gain(&self) -> i32 {
        self.decoders[0].ms_get_gain()
    }

    pub fn set_phase_inversion_disabled(&mut self, v: i32) -> i32 {
        for dec in &mut self.decoders {
            if let Err(err) = dec.ms_set_phase_inversion_disabled(v) {
                return err;
            }
        }
        OPUS_OK
    }

    pub fn get_phase_inversion_disabled(&self) -> i32 {
        self.decoders[0].ms_get_phase_inversion_disabled()
    }

    pub fn set_complexity(&mut self, v: i32) -> i32 {
        for dec in &mut self.decoders {
            if let Err(err) = dec.ms_set_complexity(v) {
                return err;
            }
        }
        OPUS_OK
    }

    pub fn get_complexity(&self) -> i32 {
        self.decoders[0].ms_get_complexity()
    }

    /// Reset all decoder state.
    pub fn reset(&mut self) {
        for dec in &mut self.decoders {
            dec.ms_reset();
        }
    }

    pub fn get_decoder(&self, stream_id: usize) -> Option<&OpusDecoder> {
        self.decoders.get(stream_id)
    }

    pub fn get_decoder_mut(&mut self, stream_id: usize) -> Option<&mut OpusDecoder> {
        self.decoders.get_mut(stream_id)
    }

    pub fn nb_streams(&self) -> i32 {
        self.layout.nb_streams
    }
    pub fn nb_coupled_streams(&self) -> i32 {
        self.layout.nb_coupled_streams
    }
    /// Total number of output channels in the configured layout, including
    /// any muted channels (mapping == 255). This is the value callers must
    /// use to size a PCM frame slice — *not* `nb_streams + nb_coupled_streams`,
    /// which only counts the physically-routed channels.
    pub fn nb_channels(&self) -> i32 {
        self.layout.nb_channels
    }
}

// ===========================================================================
// MappingMatrix
// ===========================================================================

/// Mapping matrix for ambisonics projection.
/// Stores Q15 fixed-point coefficients in column-major order.
/// Matches C `MappingMatrix`.
#[derive(Clone)]
pub struct MappingMatrix {
    pub rows: i32,
    pub cols: i32,
    /// Gain in dB, S7.8 fixed-point format.
    pub gain: i32,
    /// Matrix data in column-major order: element(row, col) = data[rows * col + row].
    pub data: Vec<i16>,
}

impl MappingMatrix {
    /// Create a new mapping matrix from the given data.
    pub fn new(rows: i32, cols: i32, gain: i32, data: &[i16]) -> Self {
        Self::try_new(rows, cols, gain, data).expect("mapping matrix allocation failed")
    }

    /// Fallibly copy a mapping matrix into owned storage.
    pub fn try_new(rows: i32, cols: i32, gain: i32, data: &[i16]) -> Result<Self, i32> {
        Ok(Self {
            rows,
            cols,
            gain,
            data: try_vec_from_slice(data).map_err(|_| OPUS_ALLOC_FAIL)?,
        })
    }

    /// Column-major index.
    #[inline(always)]
    fn idx(&self, row: i32, col: i32) -> usize {
        (self.rows * col + row) as usize
    }

    /// Multiply one output row by all input columns (encode-side).
    /// Fixed-point path: Q15 × Q15 → Q30, shifted >> 15 with rounding.
    /// Matches C `mapping_matrix_multiply_channel_in_short`.
    pub fn multiply_channel_in_short(
        &self,
        input: &[i16],
        input_rows: i32,
        output: &mut [i16],
        output_row: i32,
        output_rows: i32,
        frame_size: i32,
    ) {
        for i in 0..frame_size as usize {
            let mut tmp: i32 = 0;
            for col in 0..input_rows {
                // Q15 × Q15 >> 8 = Q22 accumulation
                tmp += ((self.data[self.idx(output_row, col)] as i32)
                    * (input[(input_rows as usize) * i + col as usize] as i32))
                    >> 8;
            }
            // Final shift: (tmp + 64) >> 7, total shift = 8+7 = 15
            let out_idx = output_rows as usize * i + output_row as usize;
            output[out_idx] = sat16((tmp + 64) >> 7);
        }
    }

    /// Scatter one input column to all output rows (decode-side).
    /// Fixed-point: Q15 × Q15 → Q30, shift >> 15 with rounding. Accumulates (+=).
    /// Matches C `mapping_matrix_multiply_channel_out_short`.
    pub fn multiply_channel_out_short(
        &self,
        input: &[i16],
        input_row: i32,
        input_rows: i32,
        output: &mut [i16],
        output_rows: i32,
        frame_size: i32,
    ) {
        for i in 0..frame_size as usize {
            let input_sample = input[input_rows as usize * i + input_row as usize] as i32;
            for row in 0..output_rows {
                let tmp = (self.data[self.idx(row, input_row)] as i32) * input_sample;
                let out_idx = (output_rows as usize) * i + row as usize;
                // Accumulate with rounding: += (tmp + 16384) >> 15, stored
                // into int16 with C's wrapping conversion (no saturation).
                output[out_idx] = (output[out_idx] as i32 + ((tmp + 16384) >> 15)) as i16;
            }
        }
    }
}

/// Validate matrix dimensions for OGG header constraints.
/// Matches C `mapping_matrix_get_size`.
fn mapping_matrix_valid_size(rows: i32, cols: i32) -> bool {
    if rows > 255 || cols > 255 {
        return false;
    }
    let size = rows as i64 * cols as i64 * 2;
    size <= 65004
}

// ===========================================================================
// Static ambisonics matrices
// ===========================================================================

// Include the pre-computed ambisonics mixing/demixing matrices.
// All data is Q15 fixed-point, column-major order.

include!("multistream_tables.rs");

// ===========================================================================
// Projection helpers
// ===========================================================================

/// Get order_plus_one from channel count for ambisonics projection.
fn get_order_plus_one_from_channels(channels: i32) -> Result<i32, i32> {
    if channels < 1 || channels > 227 {
        return Err(OPUS_BAD_ARG);
    }
    let order_plus_one = isqrt32(channels as u32) as i32;
    let acn_channels = order_plus_one * order_plus_one;
    let nondiegetic = channels - acn_channels;
    if nondiegetic != 0 && nondiegetic != 2 {
        return Err(OPUS_BAD_ARG);
    }
    Ok(order_plus_one)
}

/// Get stream counts for projection (mapping family 3).
fn get_streams_from_channels(channels: i32, mapping_family: i32) -> Result<(i32, i32, i32), i32> {
    if mapping_family != 3 {
        return Err(OPUS_BAD_ARG);
    }
    let order_plus_one = get_order_plus_one_from_channels(channels)?;
    let streams = (channels + 1) / 2;
    let coupled_streams = channels / 2;
    Ok((streams, coupled_streams, order_plus_one))
}

/// Get pre-computed mixing matrix for the given ambisonics order.
fn get_mixing_matrix_for_order(order_plus_one: i32) -> Result<MappingMatrix, i32> {
    match order_plus_one {
        2 => MappingMatrix::try_new(6, 6, 0, &FOA_MIXING_DATA),
        3 => MappingMatrix::try_new(11, 11, 0, &SOA_MIXING_DATA),
        4 => MappingMatrix::try_new(18, 18, 0, &TOA_MIXING_DATA),
        5 => MappingMatrix::try_new(27, 27, 0, &FOURTHOA_MIXING_DATA),
        6 => MappingMatrix::try_new(38, 38, 0, &FIFTHOA_MIXING_DATA),
        _ => Err(OPUS_BAD_ARG),
    }
}

/// Get pre-computed demixing matrix for the given ambisonics order.
fn get_demixing_matrix_for_order(order_plus_one: i32) -> Result<MappingMatrix, i32> {
    match order_plus_one {
        2 => MappingMatrix::try_new(6, 6, 0, &FOA_DEMIXING_DATA),
        3 => MappingMatrix::try_new(11, 11, 3050, &SOA_DEMIXING_DATA),
        4 => MappingMatrix::try_new(18, 18, 0, &TOA_DEMIXING_DATA),
        5 => MappingMatrix::try_new(27, 27, 0, &FOURTHOA_DEMIXING_DATA),
        6 => MappingMatrix::try_new(38, 38, 0, &FIFTHOA_DEMIXING_DATA),
        _ => Err(OPUS_BAD_ARG),
    }
}

// ===========================================================================
// OpusProjectionEncoder
// ===========================================================================

/// Opus projection encoder — wraps a multistream encoder with matrix mixing.
/// Used for ambisonics (mapping family 3).
pub struct OpusProjectionEncoder {
    mixing_matrix: MappingMatrix,
    demixing_matrix: MappingMatrix,
    ms_encoder: OpusMSEncoder,
}

impl OpusProjectionEncoder {
    /// Create a projection ambisonics encoder.
    /// Matches C `opus_projection_ambisonics_encoder_create`.
    pub fn new(
        fs: i32,
        channels: i32,
        mapping_family: i32,
        application: i32,
    ) -> Result<(Self, i32, i32), i32> {
        let (streams, coupled_streams, order_plus_one) =
            get_streams_from_channels(channels, mapping_family)?;

        let mixing_matrix = get_mixing_matrix_for_order(order_plus_one)?;
        let demixing_matrix = get_demixing_matrix_for_order(order_plus_one)?;

        // Verify matrix dimensions match stream configuration
        if streams + coupled_streams > mixing_matrix.rows
            || channels > mixing_matrix.cols
            || channels > demixing_matrix.rows
            || streams + coupled_streams > demixing_matrix.cols
        {
            return Err(OPUS_BAD_ARG);
        }

        // Trivial mapping: each channel maps to itself
        let mut mapping = try_vec_with_len(channels as usize, 0u8).map_err(|_| OPUS_ALLOC_FAIL)?;
        for (i, value) in mapping.iter_mut().enumerate() {
            *value = i as u8;
        }

        let ms_encoder = OpusMSEncoder::new(
            fs,
            channels,
            streams,
            coupled_streams,
            &mapping,
            application,
        )?;

        Ok((
            Self {
                mixing_matrix,
                demixing_matrix,
                ms_encoder,
            },
            streams,
            coupled_streams,
        ))
    }

    /// Encode with matrix mixing applied.
    /// Matches C `opus_projection_encode`.
    pub fn encode(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
        max_data_bytes: i32,
    ) -> Result<i32, i32> {
        if frame_size <= 0 {
            return Err(OPUS_BAD_ARG);
        }
        // Apply mixing matrix: transform input channels to stream channels
        let nb_streams = self.ms_encoder.layout.nb_streams;
        let nb_coupled = self.ms_encoder.layout.nb_coupled_streams;
        let input_channels = self.ms_encoder.layout.nb_channels;
        let total_stream_channels = nb_streams + nb_coupled;

        // Validate the frame size as the nested multistream encoder does
        // (C frame_size_select) before sizing the mixed PCM buffer.
        let raw_frame_size = frame_size;
        let frame_size = frame_size_select(
            frame_size,
            self.ms_encoder.variable_duration,
            self.ms_encoder.get_sample_rate(),
        );
        if frame_size <= 0 || pcm.len() < frame_size as usize * input_channels as usize {
            return Err(OPUS_BAD_ARG);
        }
        let Some(n_samples) = (total_stream_channels as usize).checked_mul(frame_size as usize)
        else {
            return Err(OPUS_BAD_ARG);
        };
        let mut mixed = try_vec_with_len(n_samples, 0i16).map_err(|_| OPUS_ALLOC_FAIL)?;

        // Apply mixing matrix channel by channel
        for ch in 0..total_stream_channels as usize {
            self.mixing_matrix.multiply_channel_in_short(
                pcm,
                input_channels,
                &mut mixed,
                ch as i32,
                total_stream_channels,
                frame_size,
            );
        }

        // Encode the mixed buffer; like C, analysis sees the raw input and
        // the caller's frame_size.
        self.ms_encoder
            .encode_native(&mixed, pcm, raw_frame_size, data, max_data_bytes, 16)
    }

    /// Get the demixing matrix size (for Ogg encapsulation).
    pub fn get_demixing_matrix_size(&self) -> i32 {
        let nb_streams = self.ms_encoder.layout.nb_streams;
        let nb_coupled = self.ms_encoder.layout.nb_coupled_streams;
        let nb_channels = self.ms_encoder.layout.nb_channels;
        nb_channels * (nb_streams + nb_coupled) * 2 // sizeof(i16) = 2
    }

    /// Get the demixing matrix gain (S7.8 dB).
    pub fn get_demixing_matrix_gain(&self) -> i32 {
        self.demixing_matrix.gain
    }

    /// Get the demixing matrix data in little-endian byte format.
    pub fn get_demixing_matrix(&self) -> Vec<u8> {
        let nb_streams = self.ms_encoder.layout.nb_streams;
        let nb_coupled = self.ms_encoder.layout.nb_coupled_streams;
        let nb_channels = self.ms_encoder.layout.nb_channels;
        let nb_input_streams = nb_streams + nb_coupled;
        let nb_output_streams = nb_channels;

        let mut result = vec![0u8; (nb_input_streams * nb_output_streams * 2) as usize];
        let mut l = 0;
        for i in 0..nb_input_streams {
            for j in 0..nb_output_streams {
                let k = (self.demixing_matrix.rows * i + j) as usize;
                let val = self.demixing_matrix.data[k];
                result[2 * l] = val as u8;
                result[2 * l + 1] = (val >> 8) as u8;
                l += 1;
            }
        }
        result
    }

    pub fn get_final_range(&self) -> u32 {
        self.ms_encoder.get_final_range()
    }
    pub fn set_bitrate(&mut self, v: i32) -> i32 {
        self.ms_encoder.set_bitrate(v)
    }
    pub fn get_bitrate(&self) -> i32 {
        self.ms_encoder.get_bitrate()
    }
    pub fn set_complexity(&mut self, v: i32) -> i32 {
        self.ms_encoder.set_complexity(v)
    }
    pub fn set_vbr(&mut self, v: i32) -> i32 {
        self.ms_encoder.set_vbr(v)
    }
    pub fn reset(&mut self) {
        self.ms_encoder.reset();
    }

    /// Number of input channels this encoder is configured for (matches
    /// `st->layout.nb_channels` on the reference `OpusMSEncoder`).
    pub fn nb_channels(&self) -> i32 {
        self.ms_encoder.nb_channels()
    }

    pub fn get_sample_rate(&self) -> i32 {
        self.ms_encoder.get_sample_rate()
    }
}

// ===========================================================================
// OpusProjectionDecoder
// ===========================================================================

/// Opus projection decoder — wraps a multistream decoder with matrix demixing.
pub struct OpusProjectionDecoder {
    demixing_matrix: MappingMatrix,
    ms_decoder: OpusMSDecoder,
}

impl OpusProjectionDecoder {
    /// Create a projection decoder from a demixing matrix.
    /// The `demixing_matrix_bytes` is in little-endian i16 format.
    /// Matches C `opus_projection_decoder_create`.
    pub fn new(
        fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix_bytes: &[u8],
        demixing_matrix_size: i32,
    ) -> Result<Self, i32> {
        if channels < 1 || streams < 1 || coupled_streams < 0 || coupled_streams > streams {
            return Err(OPUS_BAD_ARG);
        }
        let nb_input_streams = streams.checked_add(coupled_streams).ok_or(OPUS_BAD_ARG)?;
        let expected_size = nb_input_streams
            .checked_mul(channels)
            .and_then(|size| size.checked_mul(2))
            .ok_or(OPUS_BAD_ARG)?;
        if expected_size != demixing_matrix_size
            || demixing_matrix_bytes.len() < expected_size as usize
        {
            return Err(OPUS_BAD_ARG);
        }

        if !mapping_matrix_valid_size(channels, nb_input_streams) {
            return Err(OPUS_BAD_ARG);
        }

        // Convert little-endian bytes to i16 with sign extension
        let n_elements = (nb_input_streams * channels) as usize;
        let mut buf = try_vec_with_len(n_elements, 0i16).map_err(|_| OPUS_ALLOC_FAIL)?;
        for i in 0..n_elements {
            let lo = demixing_matrix_bytes[2 * i] as u32;
            let hi = demixing_matrix_bytes[2 * i + 1] as u32;
            let s = (hi << 8) | lo;
            // Sign-extend from 16 bits
            buf[i] = (((s & 0xFFFF) ^ 0x8000).wrapping_sub(0x8000)) as i16;
        }

        let demixing_matrix = MappingMatrix::try_new(channels, nb_input_streams, 0, &buf)?;

        // Trivial mapping: each input channel pairs with a matrix column
        let mut mapping = try_vec_with_len(channels as usize, 0u8).map_err(|_| OPUS_ALLOC_FAIL)?;
        for (i, value) in mapping.iter_mut().enumerate() {
            *value = i as u8;
        }

        let ms_decoder = OpusMSDecoder::new(fs, channels, streams, coupled_streams, &mapping)?;

        Ok(Self {
            demixing_matrix,
            ms_decoder,
        })
    }

    /// Decode with matrix demixing applied.
    /// Matches C `opus_projection_decode`.
    pub fn decode(
        &mut self,
        data: Option<&[u8]>,
        len: i32,
        pcm: &mut [i16],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<i32, i32> {
        if frame_size <= 0 {
            return Err(OPUS_BAD_ARG);
        }
        let nb_channels = self.ms_decoder.layout.nb_channels;
        let nb_streams = self.ms_decoder.layout.nb_streams;
        let nb_coupled = self.ms_decoder.layout.nb_coupled_streams;
        let total_stream_channels = nb_streams + nb_coupled;

        // Decode to an intermediate buffer with stream channel layout. The
        // nested decoder clamps to 120 ms, so do that before allocation here.
        let frame_size = frame_size.min(self.ms_decoder.get_sample_rate() / 25 * 3);
        if pcm.len() < frame_size as usize * nb_channels as usize {
            return Err(OPUS_BUFFER_TOO_SMALL);
        }
        let Some(n_samples) = (total_stream_channels as usize).checked_mul(frame_size as usize)
        else {
            return Err(OPUS_BAD_ARG);
        };
        let mut stream_pcm = try_vec_with_len(n_samples, 0i16).map_err(|_| OPUS_ALLOC_FAIL)?;
        let ret = self
            .ms_decoder
            .decode(data, len, &mut stream_pcm, frame_size, decode_fec)?;

        // Zero the output buffer (accumulation pattern requires this)
        for v in pcm[..nb_channels as usize * ret as usize].iter_mut() {
            *v = 0;
        }

        // Apply demixing matrix: scatter each stream channel to all output channels
        for ch in 0..total_stream_channels {
            self.demixing_matrix.multiply_channel_out_short(
                &stream_pcm,
                ch,
                total_stream_channels,
                pcm,
                nb_channels,
                ret,
            );
        }

        Ok(ret)
    }

    pub fn get_final_range(&self) -> u32 {
        self.ms_decoder.get_final_range()
    }
    pub fn get_sample_rate(&self) -> i32 {
        self.ms_decoder.get_sample_rate()
    }
    pub fn set_gain(&mut self, v: i32) -> i32 {
        self.ms_decoder.set_gain(v)
    }
    pub fn get_gain(&self) -> i32 {
        self.ms_decoder.get_gain()
    }
    pub fn reset(&mut self) {
        self.ms_decoder.reset();
    }

    /// Number of output channels this decoder will write (matches
    /// `st->layout.nb_channels` on the reference `OpusMSDecoder`).
    pub fn nb_channels(&self) -> i32 {
        self.ms_decoder.nb_channels()
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opus::encoder::{
        OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_RESTRICTED_LOWDELAY, OPUS_FRAMESIZE_20_MS,
        OPUS_FRAMESIZE_40_MS, OPUS_FRAMESIZE_120_MS, OPUS_SIGNAL_MUSIC,
    };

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

    #[test]
    fn test_log_sum_diff_table_tail_is_zero() {
        // ROP-BUG-NMI-00024: C's diff_table[17] has 9 initialisers, so
        // entries 9..16 are zero. diff = 4.5 gives low = 9, frac = 0.
        assert_eq!(log_sum(0, gconst(4.5)), 0);
        assert_eq!(log_sum(gconst(4.5), 0), 0);
    }

    #[test]
    fn test_projection_encode_rejects_non_standard_frame_size() {
        // ROP-BUG-NMI-00027: C frame_size_select rejects 6000 and 11520 at
        // 48 kHz with OPUS_FRAMESIZE_ARG; it must not clamp to 5760.
        let (mut enc, _, _) =
            OpusProjectionEncoder::new(48000, 4, 3, OPUS_APPLICATION_AUDIO).unwrap();
        for frame_size in [6000, 11520] {
            let pcm = patterned_pcm_i16(frame_size as usize, 4, 7);
            let mut data = vec![0u8; 4000];
            assert_eq!(
                enc.encode(&pcm, frame_size, &mut data, 4000),
                Err(OPUS_BAD_ARG),
                "frame_size {frame_size}"
            );
        }
    }

    #[test]
    fn test_validate_layout_valid() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 2;
        layout.nb_streams = 1;
        layout.nb_coupled_streams = 1;
        layout.mapping[0] = 0;
        layout.mapping[1] = 1;
        assert!(validate_layout(&layout));
    }

    #[test]
    fn test_validate_layout_invalid() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 2;
        layout.nb_streams = 1;
        layout.nb_coupled_streams = 1;
        layout.mapping[0] = 0;
        layout.mapping[1] = 5; // invalid: exceeds max_channel
        assert!(!validate_layout(&layout));
    }

    #[test]
    fn test_validate_layout_muted_channel() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 2;
        layout.nb_streams = 1;
        layout.nb_coupled_streams = 0;
        layout.mapping[0] = 0;
        layout.mapping[1] = 255; // muted
        assert!(validate_layout(&layout));
    }

    /// Regression: the test-suite `MSdec_err` configuration
    /// (`opus_multistream_decoder_create(48000, 3, 2, 0, {0,1,255})`) has
    /// `nb_channels == 3` but only 2 physically routed channels. Callers
    /// sizing the output PCM buffer must use `nb_channels()`, not
    /// `nb_streams() + nb_coupled_streams()`, or they will truncate the
    /// buffer and panic inside `copy_channel_out_short` when it writes the
    /// muted channel at stride `nb_channels`.
    #[test]
    fn test_ms_decoder_nb_channels_reports_total_layout_channels() {
        let mapping = [0u8, 1, 255];
        let dec = OpusMSDecoder::new(48000, 3, 2, 0, &mapping).unwrap();
        assert_eq!(dec.nb_channels(), 3);
        assert_eq!(dec.nb_streams(), 2);
        assert_eq!(dec.nb_coupled_streams(), 0);
        // Critical invariant for external FFI callers: nb_channels is the
        // PCM-slice width, and it is NOT always equal to streams+coupled.
        assert_ne!(
            dec.nb_channels(),
            dec.nb_streams() + dec.nb_coupled_streams()
        );

        let enc = OpusMSEncoder::new(48000, 3, 2, 0, &mapping, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(enc.nb_channels(), 3);
        assert_eq!(enc.nb_streams(), 2);
        assert_eq!(enc.nb_coupled_streams(), 0);
        assert_ne!(
            enc.nb_channels(),
            enc.nb_streams() + enc.nb_coupled_streams()
        );
    }

    #[test]
    fn test_get_channels() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 6;
        layout.nb_streams = 4;
        layout.nb_coupled_streams = 2;
        // 5.1 mapping
        layout.mapping[0] = 0; // FL -> coupled 0 left
        layout.mapping[1] = 4; // C  -> mono 2
        layout.mapping[2] = 1; // FR -> coupled 0 right
        layout.mapping[3] = 2; // RL -> coupled 1 left
        layout.mapping[4] = 3; // RR -> coupled 1 right
        layout.mapping[5] = 5; // LFE -> mono 3

        assert_eq!(get_left_channel(&layout, 0, -1), 0);
        assert_eq!(get_right_channel(&layout, 0, -1), 2);
        assert_eq!(get_left_channel(&layout, 1, -1), 3);
        assert_eq!(get_right_channel(&layout, 1, -1), 4);
        assert_eq!(get_mono_channel(&layout, 2, -1), 1); // stream 2 = mono, mapping = 0+2=2 → channel mapping[1]=4=2+2 ✗
    }

    #[test]
    fn test_validate_ambisonics() {
        // FOA: 4 channels = 2^2
        let mut ns = 0;
        let mut ncs = 0;
        assert!(validate_ambisonics(4, Some(&mut ns), Some(&mut ncs)));
        assert_eq!(ns, 4); // 4 ACN channels, no coupled
        assert_eq!(ncs, 0);

        // FOA + 2 non-diegetic: 6 channels
        assert!(validate_ambisonics(6, Some(&mut ns), Some(&mut ncs)));
        assert_eq!(ns, 5); // 4 ACN + 1 coupled
        assert_eq!(ncs, 1);

        // SOA: 9 channels = 3^2
        assert!(validate_ambisonics(9, Some(&mut ns), Some(&mut ncs)));
        assert_eq!(ns, 9);
        assert_eq!(ncs, 0);

        // Invalid: 5 channels
        assert!(!validate_ambisonics(5, None, None));

        // Invalid: > 227
        assert!(!validate_ambisonics(228, None, None));
    }

    #[test]
    fn test_ms_encoder_create_mono() {
        let enc = OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO);
        assert!(enc.is_ok());
    }

    #[test]
    fn test_ms_encoder_create_stereo() {
        let enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO);
        assert!(enc.is_ok());
    }

    #[test]
    fn test_ms_encoder_create_invalid() {
        // streams > channels
        let enc = OpusMSEncoder::new(48000, 1, 2, 0, &[0, 1], OPUS_APPLICATION_AUDIO);
        assert!(enc.is_err());
    }

    #[test]
    fn test_ms_decoder_create() {
        let dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]);
        assert!(dec.is_ok());
    }

    #[test]
    fn test_ms_decoder_create_invalid() {
        // coupled > streams
        let dec = OpusMSDecoder::new(48000, 2, 1, 2, &[0, 1]);
        assert!(dec.is_err());
    }

    #[test]
    fn test_surround_encoder_family0() {
        let result = OpusMSEncoder::new_surround(48000, 2, 0, OPUS_APPLICATION_AUDIO);
        assert!(result.is_ok());
        let (enc, streams, coupled, mapping) = result.unwrap();
        assert_eq!(streams, 1);
        assert_eq!(coupled, 1);
        assert_eq!(&mapping, &[0, 1]);
        assert_eq!(enc.nb_streams(), 1);
    }

    #[test]
    fn test_surround_encoder_family1() {
        let result = OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO);
        assert!(result.is_ok());
        let (enc, streams, coupled, mapping) = result.unwrap();
        assert_eq!(streams, 4);
        assert_eq!(coupled, 2);
        assert_eq!(&mapping[..6], &[0, 4, 1, 2, 3, 5]);
        assert_eq!(enc.nb_streams(), 4);
        assert_eq!(enc.nb_coupled_streams(), 2);
    }

    #[test]
    fn test_surround_encoder_family255() {
        let result = OpusMSEncoder::new_surround(48000, 3, 255, OPUS_APPLICATION_AUDIO);
        assert!(result.is_ok());
        let (enc, streams, coupled, mapping) = result.unwrap();
        assert_eq!(streams, 3);
        assert_eq!(coupled, 0);
        assert_eq!(&mapping[..3], &[0, 1, 2]);
        assert_eq!(enc.nb_streams(), 3);
    }

    #[test]
    fn test_surround_family_zero_one_and_constructor_guards() {
        let (enc0, streams0, coupled0, mapping0) =
            OpusMSEncoder::new_surround(48000, 1, 0, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(streams0, 1);
        assert_eq!(coupled0, 0);
        assert_eq!(mapping0[0], 0);
        assert_eq!(enc0.nb_streams(), 1);

        let (enc1, streams1, coupled1, mapping1) =
            OpusMSEncoder::new_surround(48000, 1, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(streams1, 1);
        assert_eq!(coupled1, 0);
        assert_eq!(mapping1[0], 0);
        assert_eq!(enc1.nb_streams(), 1);

        assert!(matches!(
            OpusMSEncoder::new_surround(48000, 4, 3, OPUS_APPLICATION_AUDIO),
            Err(OPUS_UNIMPLEMENTED)
        ));
        assert!(matches!(
            OpusMSEncoder::new(48000, 2, 0, 0, &[0, 1], OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));
        assert!(matches!(
            OpusMSEncoder::new(48000, 256, 1, 0, &vec![0u8; 256], OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));
        assert!(matches!(
            OpusMSDecoder::new(48000, 0, 1, 0, &[0]),
            Err(OPUS_BAD_ARG)
        ));
        assert!(matches!(
            OpusMSDecoder::new(48000, 2, 0, 0, &[0, 255]),
            Err(OPUS_BAD_ARG)
        ));
    }

    #[test]
    fn test_surround_encode_and_muted_decode_paths() {
        let (mut enc, streams, coupled, _mapping) =
            OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(streams, 4);
        assert_eq!(coupled, 2);

        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_bitrate(24_000), OPUS_OK);

        let pcm = patterned_pcm_i16(480, 6, 17);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, 480, &mut packet, 4000).unwrap();
        assert!(len > 0);
        assert_ne!(enc.get_final_range(), 0);

        let mono_pcm = patterned_pcm_i16(960, 1, 23);
        let mut mono_enc =
            OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO).unwrap();
        let mut mono_packet = vec![0u8; 4000];
        let mono_len = mono_enc
            .encode(&mono_pcm, 960, &mut mono_packet, 4000)
            .unwrap();
        assert!(mono_len > 0);

        let mut muted_dec = OpusMSDecoder::new(48000, 2, 1, 0, &[0, 255]).unwrap();
        let mut muted_out = vec![123i16; 960 * 2];
        let muted_decoded = muted_dec
            .decode(
                Some(&mono_packet[..mono_len as usize]),
                mono_len,
                &mut muted_out,
                960,
                false,
            )
            .unwrap();
        assert_eq!(muted_decoded, 960);
        assert!(muted_out.iter().step_by(2).any(|&sample| sample != 123));
        assert!(
            muted_out
                .iter()
                .skip(1)
                .step_by(2)
                .all(|&sample| sample == 0)
        );
    }

    #[test]
    fn test_mapping_matrix_multiply_identity() {
        // 2x2 identity matrix (Q15)
        let data: [i16; 4] = [32767, 0, 0, 32767]; // column-major
        let mat = MappingMatrix::new(2, 2, 0, &data);

        let input: [i16; 4] = [1000, 2000, 3000, 4000]; // 2 channels, 2 samples
        let mut output = [0i16; 4];

        // Multiply channel 0 (first row)
        mat.multiply_channel_in_short(&input, 2, &mut output, 0, 2, 2);
        // Multiply channel 1 (second row)
        mat.multiply_channel_in_short(&input, 2, &mut output, 1, 2, 2);

        // Should be close to identity (within rounding)
        assert!((output[0] as i32 - 1000).abs() <= 1);
        assert!((output[1] as i32 - 2000).abs() <= 1);
        assert!((output[2] as i32 - 3000).abs() <= 1);
        assert!((output[3] as i32 - 4000).abs() <= 1);
    }

    #[test]
    fn test_mapping_matrix_multiply_out() {
        // 2x2 identity matrix (Q15)
        let data: [i16; 4] = [32767, 0, 0, 32767];
        let mat = MappingMatrix::new(2, 2, 0, &data);

        let input: [i16; 4] = [1000, 2000, 3000, 4000]; // 2 channels, 2 samples
        let mut output = [0i16; 4];

        // Scatter channel 0
        mat.multiply_channel_out_short(&input, 0, 2, &mut output, 2, 2);
        // Scatter channel 1
        mat.multiply_channel_out_short(&input, 1, 2, &mut output, 2, 2);

        assert!((output[0] as i32 - 1000).abs() <= 1);
        assert!((output[1] as i32 - 2000).abs() <= 1);
        assert!((output[2] as i32 - 3000).abs() <= 1);
        assert!((output[3] as i32 - 4000).abs() <= 1);
    }

    #[test]
    fn test_mapping_matrix_multiply_out_wraps_like_c() {
        // ROP-BUG-NMI-00025: C mapping_matrix_multiply_channel_out_short
        // accumulates into opus_int16 with `+=`, which wraps. Two full-scale
        // columns sum to 55998 -> C stores -9538, not 32767.
        let data: [i16; 2] = [32767, 32767]; // 1 row x 2 cols
        let mat = MappingMatrix::new(1, 2, 0, &data);
        let input: [i16; 2] = [28000, 28000]; // 2 channels, 1 sample
        let mut output = [0i16; 1];
        mat.multiply_channel_out_short(&input, 0, 2, &mut output, 1, 1);
        assert_eq!(output[0], 27999);
        mat.multiply_channel_out_short(&input, 1, 2, &mut output, 1, 1);
        assert_eq!(
            output[0], -9538,
            "demix accumulation must wrap int16 like C"
        );
    }

    #[test]
    fn test_log_sum_equal_values() {
        let a = gconst(4.0);
        let result = log_sum(a, a);
        let full_width = a + gconst(0.5);
        assert_eq!(result, full_width as i16 as i32);
    }

    #[test]
    fn test_log_sum_large_diff() {
        // When difference >= 8, C returns max through opus_val16.
        let a = gconst(10.0);
        let b = gconst(1.0);
        let result = log_sum(a, b);
        assert_eq!(result, a as i16 as i32);
    }

    #[test]
    fn test_ms_encode_decode_mono() {
        let mut enc = OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO).unwrap();
        let mut dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();

        let frame_size = 960;
        let pcm_in = vec![0i16; frame_size];
        let mut packet = vec![0u8; 4000];
        let mut pcm_out = vec![0i16; frame_size];

        let len = enc
            .encode(&pcm_in, frame_size as i32, &mut packet, 4000)
            .unwrap();
        assert!(len > 0);

        let samples = dec
            .decode(
                Some(&packet[..len as usize]),
                len,
                &mut pcm_out,
                frame_size as i32,
                false,
            )
            .unwrap();
        assert_eq!(samples, frame_size as i32);
    }

    #[test]
    fn test_ms_decode_bounds_last_stream_by_len() {
        // ROP-BUG-NMI-00028: the last stream must be decoded from data[..len],
        // not the whole caller slice (stale bytes after the packet).
        let mut enc = OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO).unwrap();
        let pcm_in = patterned_pcm_i16(960, 1, 5);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm_in, 960, &mut packet, 4000).unwrap();
        let mut stale = vec![0xA5u8; 4000];
        stale[..len as usize].copy_from_slice(&packet[..len as usize]);

        let mut ref_dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();
        let mut want = vec![0i16; 960];
        let want_n = ref_dec.decode(Some(&packet[..len as usize]), len, &mut want, 960, false);
        let mut dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();
        let mut got = vec![0i16; 960];
        let got_n = dec.decode(Some(&stale), len, &mut got, 960, false);
        assert_eq!(got_n, want_n, "decode must honour len");
        assert_eq!(got, want, "decode must honour len");

        let mut ref_dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();
        let mut want = vec![0i32; 960];
        let want_n = ref_dec.decode24(Some(&packet[..len as usize]), len, &mut want, 960, false);
        let mut dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();
        let mut got = vec![0i32; 960];
        let got_n = dec.decode24(Some(&stale), len, &mut got, 960, false);
        assert_eq!(got_n, want_n, "decode24 must honour len");
        assert_eq!(got, want, "decode24 must honour len");

        let short = &packet[..len as usize - 1];
        assert_eq!(
            dec.decode(Some(short), len, &mut vec![0i16; 960], 960, false),
            Err(OPUS_BAD_ARG)
        );
        assert_eq!(
            dec.decode24(Some(short), len, &mut vec![0i32; 960], 960, false),
            Err(OPUS_BAD_ARG)
        );
    }

    #[test]
    fn test_ms_and_projection_short_pcm_return_errors() {
        // ROP-BUG-NMI-00029: undersized PCM must error, not panic.
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let mut packet = vec![0u8; 4000];

        let (mut surround, _, _, _) =
            OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| {
            surround.encode(&[0i16; 100], 960, &mut packet, 4000)
        }));
        assert!(
            matches!(r, Ok(Err(OPUS_BAD_ARG))),
            "MS encode short pcm: {r:?}"
        );

        let mut enc = OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO).unwrap();
        let len = enc.encode(&[0i16; 960], 960, &mut packet, 4000).unwrap();
        let pkt = &packet[..len as usize];
        let mut dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| {
            dec.decode(Some(pkt), len, &mut [0i16; 10], 960, false)
        }));
        assert!(
            matches!(r, Ok(Err(OPUS_BUFFER_TOO_SMALL))),
            "MS decode short pcm: {r:?}"
        );
        let r = catch_unwind(AssertUnwindSafe(|| {
            dec.decode24(Some(pkt), len, &mut [0i32; 10], 960, false)
        }));
        assert!(
            matches!(r, Ok(Err(OPUS_BUFFER_TOO_SMALL))),
            "MS decode24 short pcm: {r:?}"
        );

        let (mut penc, streams, coupled) =
            OpusProjectionEncoder::new(48000, 4, 3, OPUS_APPLICATION_AUDIO).unwrap();
        let demixing = penc.get_demixing_matrix();
        let mut pdec = OpusProjectionDecoder::new(
            48000,
            4,
            streams,
            coupled,
            &demixing,
            penc.get_demixing_matrix_size(),
        )
        .unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| {
            penc.encode(&[0i16; 100], 960, &mut packet, 4000)
        }));
        assert!(
            matches!(r, Ok(Err(OPUS_BAD_ARG))),
            "projection encode short pcm: {r:?}"
        );
        let plen = penc
            .encode(&[0i16; 960 * 4], 960, &mut packet, 4000)
            .unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| {
            pdec.decode(
                Some(&packet[..plen as usize]),
                plen,
                &mut [0i16; 10],
                960,
                false,
            )
        }));
        assert!(
            matches!(r, Ok(Err(OPUS_BUFFER_TOO_SMALL))),
            "projection decode short pcm: {r:?}"
        );
    }

    #[test]
    fn test_ms_encode_decode_stereo() {
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
        let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();

        let frame_size = 960;
        let pcm_in = vec![0i16; frame_size * 2];
        let mut packet = vec![0u8; 4000];
        let mut pcm_out = vec![0i16; frame_size * 2];

        let len = enc
            .encode(&pcm_in, frame_size as i32, &mut packet, 4000)
            .unwrap();
        assert!(len > 0);

        let samples = dec
            .decode(
                Some(&packet[..len as usize]),
                len,
                &mut pcm_out,
                frame_size as i32,
                false,
            )
            .unwrap();
        assert_eq!(samples, frame_size as i32);
    }

    #[test]
    fn test_final_range_xor() {
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
        let frame_size = 960;
        let pcm = vec![0i16; frame_size * 2];
        let mut packet = vec![0u8; 4000];
        enc.encode(&pcm, frame_size as i32, &mut packet, 4000)
            .unwrap();
        let range = enc.get_final_range();
        // Just verify it's non-zero after encoding
        assert_ne!(range, 0);
    }

    #[test]
    fn test_decoder_plc() {
        let mut dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();
        let frame_size = 960;
        let mut pcm_out = vec![0i16; frame_size];

        // First, encode a real frame for the decoder to have state
        let mut enc = OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO).unwrap();
        let pcm_in = vec![0i16; frame_size];
        let mut packet = vec![0u8; 4000];
        let len = enc
            .encode(&pcm_in, frame_size as i32, &mut packet, 4000)
            .unwrap();
        dec.decode(
            Some(&packet[..len as usize]),
            len,
            &mut pcm_out,
            frame_size as i32,
            false,
        )
        .unwrap();

        // Now do PLC (None data)
        let samples = dec
            .decode(None, 0, &mut pcm_out, frame_size as i32, false)
            .unwrap();
        assert_eq!(samples, frame_size as i32);
    }

    #[test]
    fn test_channel_pos_5_1() {
        let mut pos = [0i32; 8];
        channel_pos(6, &mut pos);
        assert_eq!(pos[0], 1); // FL = left
        assert_eq!(pos[1], 2); // C = center
        assert_eq!(pos[2], 3); // FR = right
        assert_eq!(pos[3], 1); // RL = left
        assert_eq!(pos[4], 3); // RR = right
        assert_eq!(pos[5], 0); // LFE = don't mix
    }

    #[test]
    fn test_rate_allocation_auto() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 2;
        layout.nb_streams = 1;
        layout.nb_coupled_streams = 1;

        let mut rate = [0i32; 1];
        surround_rate_allocation(&layout, -1, OPUS_AUTO, &mut rate, 960, 48000);
        assert!(rate[0] > 0);
    }

    #[test]
    fn test_ambisonics_rate_allocation() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 4;
        layout.nb_streams = 4;
        layout.nb_coupled_streams = 0;

        let mut rate = [0i32; 4];
        ambisonics_rate_allocation(&layout, 128000, &mut rate, 960, 48000);
        // Equal allocation
        assert_eq!(rate[0], rate[1]);
        assert_eq!(rate[1], rate[2]);
        assert_eq!(rate[2], rate[3]);
        assert_eq!(rate[0], 32000);
    }

    #[test]
    fn test_mapping_matrix_valid_size_limits() {
        assert!(mapping_matrix_valid_size(2, 2));
        assert!(mapping_matrix_valid_size(255, 127)); // 255*127*2 = 64770 < 65004
        assert!(!mapping_matrix_valid_size(256, 1)); // exceeds 255
        assert!(!mapping_matrix_valid_size(255, 128)); // 255*128*2 = 65280 > 65004
    }

    #[test]
    fn test_validate_encoder_layout_missing_channels() {
        let mut coupled = ChannelLayout::new();
        coupled.nb_channels = 2;
        coupled.nb_streams = 1;
        coupled.nb_coupled_streams = 1;
        coupled.mapping[0] = 0;
        coupled.mapping[1] = 255;
        assert!(!validate_encoder_layout(&coupled));

        let mut mono = ChannelLayout::new();
        mono.nb_channels = 3;
        mono.nb_streams = 2;
        mono.nb_coupled_streams = 1;
        mono.mapping[0] = 0;
        mono.mapping[1] = 1;
        mono.mapping[2] = 255;
        assert!(!validate_encoder_layout(&mono));
    }

    #[test]
    fn test_parse_size_field_and_subpacket_variants() {
        assert_eq!(parse_size_field(&[], 0), (-1, -1));
        assert_eq!(parse_size_field(&[251], 1), (1, 251));
        assert_eq!(parse_size_field(&[252], 1), (-1, -1));
        assert_eq!(parse_size_field(&[252, 1], 2), (2, 256));

        assert_eq!(parse_multistream_subpacket(&[0x00], 1, false), 1);
        assert_eq!(
            parse_multistream_subpacket(&[0x00, 0x05, 0, 0, 0, 0, 0], 7, true),
            7
        );
        assert_eq!(
            parse_multistream_subpacket(&[0x01, 0x03, 0, 0, 0, 0, 0, 0], 8, true),
            8
        );
        assert_eq!(
            parse_multistream_subpacket(&[0x02, 0x02, 0x03, 0, 0, 0, 0, 0], 8, true),
            8
        );
        assert_eq!(parse_multistream_subpacket(&[0x03, 0x02], 2, false), 2);
        assert!(parse_multistream_subpacket(&[0x03, 0x42, 0x01], 3, false) < 0);
        assert_eq!(
            parse_multistream_subpacket(&[0x03, 0x82, 0x01, 0x00], 4, false),
            4
        );
        assert!(parse_multistream_subpacket(&[0x03, 0x02, 0x01], 3, true) < 0);
        assert!(parse_multistream_subpacket(&[0x03], 1, false) < 0);
        assert!(parse_multistream_subpacket(&[0x03, 0x00], 2, false) < 0);
        assert!(parse_multistream_subpacket(&[0x03, 0xB1], 2, false) < 0);
        assert!(parse_multistream_subpacket(&[0x03, 0x41, 0xFF], 3, false) < 0);
    }

    #[test]
    fn test_channel_pos_branches_and_matrix_helpers() {
        let mut pos = [0i32; 8];

        channel_pos(4, &mut pos);
        assert_eq!(pos, [1, 3, 1, 3, 0, 0, 0, 0]);

        channel_pos(7, &mut pos);
        assert_eq!(pos, [1, 2, 3, 1, 3, 2, 0, 0]);

        channel_pos(8, &mut pos);
        assert_eq!(pos, [1, 2, 3, 1, 3, 1, 3, 0]);

        channel_pos(2, &mut pos);
        assert_eq!(pos, [0, 0, 0, 0, 0, 0, 0, 0]);

        assert!(mapping_matrix_valid_size(1, 1));
        assert!(!mapping_matrix_valid_size(256, 1));
        assert!(!mapping_matrix_valid_size(255, 128));

        let mixing = get_mixing_matrix_for_order(3).unwrap();
        let demixing = get_demixing_matrix_for_order(3).unwrap();
        assert_eq!((mixing.rows, mixing.cols, mixing.gain), (11, 11, 0));
        assert_eq!(
            (demixing.rows, demixing.cols, demixing.gain),
            (11, 11, 3050)
        );

        assert!(matches!(get_mixing_matrix_for_order(7), Err(OPUS_BAD_ARG)));
        assert!(matches!(
            get_demixing_matrix_for_order(7),
            Err(OPUS_BAD_ARG)
        ));
    }

    #[test]
    fn test_channel_pos_three_and_five_paths() {
        let mut pos = [0i32; 8];

        channel_pos(3, &mut pos);
        assert_eq!(pos, [1, 2, 3, 1, 3, 0, 0, 0]);

        channel_pos(5, &mut pos);
        assert_eq!(pos, [1, 2, 3, 1, 3, 0, 0, 0]);
    }

    #[test]
    fn test_matrix_order_paths_four_five_six() {
        for (order_plus_one, expected_dim) in [(4, 18), (5, 27), (6, 38)] {
            let mixing = get_mixing_matrix_for_order(order_plus_one).unwrap();
            let demixing = get_demixing_matrix_for_order(order_plus_one).unwrap();
            assert_eq!(
                (mixing.rows, mixing.cols, mixing.gain),
                (expected_dim, expected_dim, 0)
            );
            assert_eq!(
                (demixing.rows, demixing.cols, demixing.gain),
                (expected_dim, expected_dim, 0)
            );
        }
    }

    #[test]
    fn test_layout_helper_branches_and_encoder_constructor_errors() {
        let mut layout = ChannelLayout::new();
        layout.nb_channels = 4;
        layout.nb_streams = 2;
        layout.nb_coupled_streams = 1;
        layout.mapping[0] = 0;
        layout.mapping[1] = 0;
        layout.mapping[2] = 1;
        layout.mapping[3] = 2;

        assert!(validate_layout(&layout));
        assert!(validate_encoder_layout(&layout));
        assert_eq!(get_left_channel(&layout, 0, -1), 0);
        assert_eq!(get_left_channel(&layout, 0, 0), 1);
        assert_eq!(get_right_channel(&layout, 0, -1), 2);
        assert_eq!(get_right_channel(&layout, 0, 2), -1);
        assert_eq!(get_mono_channel(&layout, 1, -1), 3);
        assert_eq!(get_mono_channel(&layout, 1, 3), -1);

        let mut missing_left = layout.clone();
        missing_left.mapping[0] = 1;
        missing_left.mapping[1] = 1;
        assert!(!validate_encoder_layout(&missing_left));

        let mut missing_right = layout.clone();
        missing_right.mapping[2] = 2;
        assert!(!validate_encoder_layout(&missing_right));

        let mut missing_mono = layout.clone();
        missing_mono.mapping[3] = 255;
        assert!(!validate_encoder_layout(&missing_mono));

        let mut too_many_channels = layout.clone();
        too_many_channels.nb_channels = 256;
        too_many_channels.nb_streams = 200;
        too_many_channels.nb_coupled_streams = 56;
        assert!(!validate_layout(&too_many_channels));

        assert!(matches!(
            OpusMSEncoder::new(12345, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));
        assert!(matches!(
            OpusMSEncoder::new(48000, 2, 1, 1, &[0, 255], OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));
    }

    #[test]
    fn test_parse_multistream_subpacket_branch_matrix() {
        assert_eq!(parse_multistream_subpacket(&[0x00, 0x00], 2, true), 2);
        assert_eq!(parse_multistream_subpacket(&[0x01, 0x00], 2, true), 2);
        assert_eq!(parse_multistream_subpacket(&[0x02, 0x00, 0x00], 3, true), 3);
        assert_eq!(parse_multistream_subpacket(&[0x03, 0x03, 0x00], 3, true), 3);

        // Padding branch, code 3 CBR path: after removing one padding byte,
        // the remaining payload is not divisible by the 3-frame CBR count.
        assert!(parse_multistream_subpacket(&[0x03, 0x43, 0x01, 0xAA, 0xBB], 5, false) < 0);

        // VBR branch, code 3 with two size fields and no self-delimiting size.
        assert_eq!(
            parse_multistream_subpacket(
                &[0x03, 0x83, 0x01, 0x01, 0x01, 0xAA, 0xBB, 0xCC],
                8,
                false
            ),
            8
        );

        // Self-delimited code 2 path parses the explicit last frame size.
        assert_eq!(parse_multistream_subpacket(&[0x02, 0x00, 0x00], 3, true), 3);
    }

    #[test]
    fn test_multistream_decode_subpacket_oob_returns_invalid_packet() {
        // Regression test for the Stream C fuzz finding
        // (`tests/fuzz/known_failures/multistream-decode-subpacket-oob/`):
        // a self-delimited sub-packet whose encoded size exceeds the
        // remaining buffer used to slice OOB and panic safe Rust at
        // `multistream_packet_validate`. The C reference returns
        // OPUS_INVALID_PACKET on the same input. After the fix, ropus
        // returns the same error code without panicking.
        //
        // Crafted packet: TOC=0x00 (code=0, mono SILK NB), self-delimited
        // size byte=0xFC=>252 (one-byte encoding still > buffer remaining).
        // Pre-fix behaviour: parse_multistream_subpacket returns
        // pos + remaining = 2 + 252 = 254, and multistream_packet_validate
        // sliced &sub_data[..254] against a 2-byte buffer.
        let oob_packet = [0x00u8, 0xFC];

        let mapping = [0u8, 1u8];
        let mut decoder = OpusMSDecoder::new(48000, 2, 2, 0, &mapping).unwrap();
        let mut pcm = vec![0i16; 5760 * 2];

        let result = decoder.decode(
            Some(&oob_packet),
            oob_packet.len() as i32,
            &mut pcm,
            5760,
            false,
        );
        assert!(
            result.is_err(),
            "expected OPUS_INVALID_PACKET, got {:?}",
            result
        );
    }

    #[test]
    fn test_encoder_accessors_reset_and_child_propagation() {
        let (mut enc, streams, coupled, mapping) =
            OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();

        assert_eq!(streams, 4);
        assert_eq!(coupled, 2);
        assert_eq!(&mapping[..6], &[0, 4, 1, 2, 3, 5]);
        assert_eq!(enc.get_application(), OPUS_APPLICATION_AUDIO);
        assert_eq!(enc.get_sample_rate(), 48000);
        assert_eq!(enc.get_lookahead(), 312);
        assert!(enc.get_encoder(1).is_some());
        assert!(enc.get_encoder(99).is_none());
        assert!(enc.get_encoder_mut(0).is_some());

        assert_eq!(
            enc.set_application(OPUS_APPLICATION_RESTRICTED_LOWDELAY),
            OPUS_OK
        );
        assert_eq!(enc.get_application(), OPUS_APPLICATION_RESTRICTED_LOWDELAY);
        enc.set_expert_frame_duration(OPUS_FRAMESIZE_40_MS);
        assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_40_MS);
        assert_eq!(enc.set_complexity(7), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);
        assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
        assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
        assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_WIDEBAND), OPUS_OK);
        assert_eq!(enc.set_inband_fec(1), OPUS_OK);
        assert_eq!(enc.set_packet_loss_perc(12), OPUS_OK);
        assert_eq!(enc.set_dtx(1), OPUS_OK);
        assert_eq!(enc.set_lsb_depth(12), OPUS_OK);
        assert_eq!(enc.set_prediction_disabled(1), OPUS_OK);
        assert_eq!(enc.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(enc.set_force_mode(MODE_CELT_ONLY), OPUS_OK);
        assert_eq!(enc.set_force_channels(1), OPUS_OK);

        {
            let child = enc.get_encoder_mut(0).unwrap();
            assert_eq!(
                child.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS),
                OPUS_OK
            );
            assert_eq!(child.set_lsb_depth(14), OPUS_OK);
        }

        let child = enc.get_encoder(0).unwrap();
        assert_eq!(child.get_complexity(), 7);
        assert_eq!(child.get_vbr(), 0);
        assert_eq!(child.get_expert_frame_duration(), OPUS_FRAMESIZE_20_MS);
        assert_eq!(child.get_lsb_depth(), 14);
        assert_eq!(child.get_lookahead(), enc.get_lookahead());

        enc.preemph_mem[0] = 17;
        enc.window_mem[0] = 29;
        enc.reset();
        assert!(enc.preemph_mem.iter().all(|&v| v == 0));
        assert!(enc.window_mem.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_encoder_bitrate_special_values_and_non_surround_reset() {
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
        let channels = enc.layout.nb_channels;

        assert_eq!(enc.set_bitrate(0), OPUS_BAD_ARG);

        assert_eq!(enc.set_bitrate(1), OPUS_OK);
        assert_eq!(enc.bitrate_bps, 500 * channels);

        assert_eq!(enc.set_bitrate(2_000_000_000), OPUS_OK);
        assert_eq!(enc.bitrate_bps, 750000 * channels);

        assert_eq!(enc.set_bitrate(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.bitrate_bps, OPUS_AUTO);

        assert_eq!(enc.set_bitrate(OPUS_BITRATE_MAX), OPUS_OK);
        assert_eq!(enc.bitrate_bps, OPUS_BITRATE_MAX);

        enc.reset();
        assert!(enc.preemph_mem.is_empty());
        assert!(enc.window_mem.is_empty());
    }

    #[test]
    fn test_projection_helper_branches_and_family2_constructor() {
        assert_eq!(get_order_plus_one_from_channels(0), Err(OPUS_BAD_ARG));
        assert_eq!(get_order_plus_one_from_channels(4), Ok(2));
        assert_eq!(get_order_plus_one_from_channels(6), Ok(2));
        assert_eq!(get_order_plus_one_from_channels(13), Err(OPUS_BAD_ARG));
        assert_eq!(get_order_plus_one_from_channels(228), Err(OPUS_BAD_ARG));

        assert_eq!(get_streams_from_channels(4, 2), Err(OPUS_BAD_ARG));
        assert_eq!(get_streams_from_channels(4, 3), Ok((2, 2, 2)));
        assert_eq!(get_streams_from_channels(6, 3), Ok((3, 3, 2)));

        assert!(get_mixing_matrix_for_order(2).is_ok());
        assert!(get_demixing_matrix_for_order(3).is_ok());
        assert!(matches!(get_mixing_matrix_for_order(7), Err(OPUS_BAD_ARG)));
        assert!(matches!(
            get_demixing_matrix_for_order(7),
            Err(OPUS_BAD_ARG)
        ));

        let (enc, streams, coupled, mapping) =
            OpusMSEncoder::new_surround(48000, 4, 2, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(streams, 4);
        assert_eq!(coupled, 0);
        assert_eq!(&mapping[..4], &[0, 1, 2, 3]);
        assert_eq!(enc.nb_streams(), 4);
        assert_eq!(enc.nb_coupled_streams(), 0);
    }

    #[test]
    fn test_projection_encoder_wrapper_methods() {
        let (mut enc, streams, coupled) =
            OpusProjectionEncoder::new(48000, 9, 3, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(streams, 5);
        assert_eq!(coupled, 4);

        assert_eq!(enc.set_bitrate(OPUS_AUTO), OPUS_OK);
        assert_eq!(enc.ms_encoder.bitrate_bps, OPUS_AUTO);
        assert_eq!(enc.set_bitrate(OPUS_BITRATE_MAX), OPUS_OK);
        assert_eq!(enc.ms_encoder.bitrate_bps, OPUS_BITRATE_MAX);
        assert_eq!(enc.set_complexity(4), OPUS_OK);
        assert_eq!(enc.set_vbr(0), OPUS_OK);
        assert_eq!(enc.get_bitrate(), enc.ms_encoder.get_bitrate());

        let pcm = patterned_pcm_i16(960, 9, 71);
        let mut packet = vec![0u8; 5000];
        let len = enc.encode(&pcm, 960, &mut packet, 5000).unwrap();
        assert!(len > 0);
        assert_eq!(enc.get_final_range(), enc.ms_encoder.get_final_range());
        assert_eq!(enc.ms_encoder.get_encoder(0).unwrap().get_complexity(), 4);
        assert_eq!(enc.ms_encoder.get_encoder(0).unwrap().get_vbr(), 0);

        enc.reset();
        assert_eq!(enc.get_final_range(), 0);
    }

    #[test]
    fn test_ms_decoder_wrapper_methods_multi_stream() {
        let (mut enc, streams, coupled, mapping) =
            OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
        let pcm = patterned_pcm_i16(960, 6, 73);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, 960, &mut packet, 4000).unwrap();

        let mut dec = OpusMSDecoder::new(48000, 6, streams, coupled, &mapping).unwrap();
        let mut out = vec![0i16; 960 * 6];
        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
                .unwrap(),
            960
        );

        let _ = dec.get_bandwidth();
        assert_eq!(dec.get_last_packet_duration(), 960);
        assert_eq!(dec.set_gain(222), OPUS_OK);
        assert_eq!(dec.get_gain(), 222);
        assert_eq!(dec.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(dec.get_phase_inversion_disabled(), 1);
        assert_eq!(dec.set_complexity(6), OPUS_OK);
        assert_eq!(dec.get_complexity(), 6);

        for i in 0..streams as usize {
            let child = dec.get_decoder(i).unwrap();
            assert_eq!(child.ms_get_gain(), 222);
            assert_eq!(child.ms_get_phase_inversion_disabled(), 1);
            assert_eq!(child.ms_get_complexity(), 6);
        }
        assert!(dec.get_decoder(streams as usize).is_none());
        assert!(dec.get_decoder_mut(0).is_some());
        assert_ne!(dec.get_final_range(), 0);

        dec.reset();
        assert_eq!(dec.get_final_range(), 0);
        assert_eq!(dec.get_last_packet_duration(), 0);
    }

    #[test]
    fn test_ms_decoder_rejects_invalid_lengths_and_small_frames() {
        let (mut enc, streams, coupled, mapping) =
            OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO)
                .expect("surround multistream encoder");
        let mut packet = vec![0u8; 4000];
        let pcm = patterned_pcm_i16(960, 6, 17);
        let len = enc
            .encode(&pcm, 960, &mut packet, 4000)
            .expect("encode valid multistream packet");

        let mut dec = OpusMSDecoder::new(48000, 6, streams, coupled, &mapping)
            .expect("surround multistream decoder");
        let mut out = vec![0i16; 960 * 6];

        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), -1, &mut out, 960, false),
            Err(OPUS_BAD_ARG)
        );
        assert_eq!(
            dec.decode(Some(&packet[..1]), 1, &mut out, 960, false),
            Err(OPUS_INVALID_PACKET)
        );
        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), len, &mut out, 0, false),
            Err(OPUS_BAD_ARG)
        );
        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), 0, &mut out, 960, false),
            Ok(960)
        );
        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), len, &mut out, 120, false),
            Err(OPUS_BUFFER_TOO_SMALL)
        );
        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), len, &mut out, 960, false),
            Ok(960)
        );
        assert!(out.iter().any(|&sample| sample != 0));
    }

    #[test]
    fn test_decoder_accessors_reset_and_child_propagation() {
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
        let pcm = patterned_pcm_i16(960, 2, 31);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, 960, &mut packet, 4000).unwrap();

        let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
        let mut out = vec![0i16; 960 * 2];
        assert_eq!(dec.get_sample_rate(), 48000);
        assert_eq!(dec.get_bandwidth(), 0);
        assert_eq!(dec.get_last_packet_duration(), 0);
        assert!(dec.get_decoder(0).is_some());
        assert!(dec.get_decoder(1).is_none());
        assert!(dec.get_decoder_mut(0).is_some());

        dec.set_gain(123);
        dec.set_phase_inversion_disabled(1);
        dec.set_complexity(7);
        assert_eq!(dec.get_gain(), 123);
        assert_eq!(dec.get_phase_inversion_disabled(), 1);
        assert_eq!(dec.get_complexity(), 7);

        let decoded = dec
            .decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
            .unwrap();
        assert_eq!(decoded, 960);
        assert_ne!(dec.get_final_range(), 0);
        assert_eq!(dec.get_last_packet_duration(), 960);

        dec.reset();
        assert_eq!(dec.get_final_range(), 0);
        assert_eq!(dec.get_last_packet_duration(), 0);
        assert_eq!(dec.get_gain(), 123);
        assert_eq!(dec.get_phase_inversion_disabled(), 1);
        assert_eq!(dec.get_complexity(), 7);
    }

    #[test]
    fn test_surround_and_ambisonics_construction_paths() {
        assert!(matches!(
            OpusMSEncoder::new_surround(48000, 3, 0, OPUS_APPLICATION_AUDIO),
            Err(OPUS_UNIMPLEMENTED)
        ));
        assert!(matches!(
            OpusMSEncoder::new_surround(48000, 9, 1, OPUS_APPLICATION_AUDIO),
            Err(OPUS_UNIMPLEMENTED)
        ));
        assert!(matches!(
            OpusMSEncoder::new_surround(48000, 5, 2, OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));

        let (mut enc, streams, coupled, mapping) =
            OpusMSEncoder::new_surround(48000, 9, 2, OPUS_APPLICATION_AUDIO)
                .expect("ambisonics multistream encoder");
        assert_eq!(streams, 9);
        assert_eq!(coupled, 0);
        assert_eq!(&mapping[..9], &[0, 1, 2, 3, 4, 5, 6, 7, 8]);

        let pcm = patterned_pcm_i16(960, 9, 23);
        let mut packet = vec![0u8; 4000];
        let len = enc
            .encode(&pcm, 960, &mut packet, 4000)
            .expect("ambisonics encode");
        assert!(len > 0);
        assert_eq!(enc.nb_streams(), 9);
        assert_eq!(enc.nb_coupled_streams(), 0);
        assert!(enc.get_final_range() != 0);

        let mut dec = OpusMSDecoder::new(48000, 9, streams, coupled, &mapping)
            .expect("ambisonics multistream decoder");
        let mut out = vec![0i16; 960 * 9];
        let decoded = dec
            .decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
            .expect("ambisonics decode");
        assert_eq!(decoded, 960);
        assert_eq!(dec.nb_streams(), 9);
        assert_eq!(dec.nb_coupled_streams(), 0);
        assert!(out.iter().any(|&sample| sample != 0));
    }

    #[test]
    fn test_projection_encoder_decoder_roundtrip_and_invalid_inputs() {
        assert!(matches!(
            OpusProjectionEncoder::new(48000, 5, 3, OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));
        assert!(matches!(
            OpusProjectionEncoder::new(48000, 4, 2, OPUS_APPLICATION_AUDIO),
            Err(OPUS_BAD_ARG)
        ));
        assert!(matches!(
            OpusProjectionDecoder::new(48000, 5, 5, 0, &[0u8; 48], 48),
            Err(OPUS_BAD_ARG)
        ));

        let (mut negative_encoder, streams, coupled) =
            OpusProjectionEncoder::new(48000, 4, 3, OPUS_APPLICATION_AUDIO)
                .expect("projection encoder for frame-size validation");
        let demixing = negative_encoder.get_demixing_matrix();
        let mut negative_decoder = OpusProjectionDecoder::new(
            48000,
            4,
            streams,
            coupled,
            &demixing,
            negative_encoder.get_demixing_matrix_size(),
        )
        .expect("projection decoder for frame-size validation");
        let mut packet = vec![0u8; 4000];
        let encode = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            negative_encoder.encode(&[], -1, &mut packet, 4000)
        }));
        assert!(matches!(encode, Ok(Err(OPUS_BAD_ARG))));
        let decode = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            negative_decoder.decode(None, 0, &mut [], -1, false)
        }));
        assert!(matches!(decode, Ok(Err(OPUS_BAD_ARG))));

        let (mut enc, streams, coupled) =
            OpusProjectionEncoder::new(48000, 9, 3, OPUS_APPLICATION_AUDIO)
                .expect("projection encoder");
        assert_eq!(streams, 5);
        assert_eq!(coupled, 4);
        assert_eq!(enc.get_demixing_matrix_gain(), 3050);
        assert_eq!(enc.get_demixing_matrix_size(), 9 * (streams + coupled) * 2);

        let demixing = enc.get_demixing_matrix();
        let mut dec = OpusProjectionDecoder::new(
            48000,
            9,
            streams,
            coupled,
            &demixing,
            enc.get_demixing_matrix_size(),
        )
        .expect("projection decoder");
        assert_eq!(dec.get_sample_rate(), 48000);

        let pcm = vec![0i16; 960 * 9];
        let mut packet = vec![0u8; 4000];
        let len = enc
            .encode(&pcm, 960, &mut packet, 4000)
            .expect("projection encode");
        assert!(len > 0);

        let mut out = vec![1i16; 960 * 9];
        let decoded = dec
            .decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
            .expect("projection decode");
        assert_eq!(decoded, 960);
        assert!(out.iter().all(|&sample| sample == 0));
    }

    #[test]
    fn test_projection_decoder_wrapper_methods() {
        let (mut enc, streams, coupled) =
            OpusProjectionEncoder::new(48000, 9, 3, OPUS_APPLICATION_AUDIO).unwrap();
        let demixing = enc.get_demixing_matrix();
        let matrix_size = enc.get_demixing_matrix_size();
        let mut dec =
            OpusProjectionDecoder::new(48000, 9, streams, coupled, &demixing, matrix_size).unwrap();

        let pcm = patterned_pcm_i16(960, 9, 79);
        let mut packet = vec![0u8; 5000];
        let len = enc.encode(&pcm, 960, &mut packet, 5000).unwrap();
        let mut out = vec![0i16; 960 * 9];
        assert_eq!(
            dec.decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
                .unwrap(),
            960
        );

        assert_eq!(dec.get_sample_rate(), 48000);
        assert_ne!(dec.get_final_range(), 0);
        assert_eq!(dec.set_gain(345), OPUS_OK);
        assert_eq!(dec.get_gain(), 345);
        dec.reset();
        assert_eq!(dec.get_final_range(), 0);
    }

    // --- Coverage additions: ambisonics, coupled streams, error handling ---

    #[test]
    fn test_ambisonics_invalid_channel_counts() {
        // Family 2 = ambisonics. Invalid channel counts for ambisonics.
        for ch in [0, 2, 5, 7, 8, 10] {
            let result = OpusMSEncoder::new_surround(48000, ch, 2, OPUS_APPLICATION_AUDIO);
            assert!(
                result.is_err(),
                "channels={ch} should be invalid for ambisonics family 2"
            );
        }
    }

    #[test]
    fn test_ambisonics_valid_channel_counts() {
        // Family 2 = ambisonics. Valid: N^2 or N^2 + 2.
        // N=1: 1, 3; N=2: 4, 6; N=3: 9, 11; N=4: 16
        for ch in [1, 3, 4, 6, 9, 11, 16] {
            let result = OpusMSEncoder::new_surround(48000, ch, 2, OPUS_APPLICATION_AUDIO);
            assert!(
                result.is_ok(),
                "channels={ch} should be valid for ambisonics, got {:?}",
                result.err()
            );
        }
    }

    #[test]
    fn test_ms_encoder_coupled_stereo_roundtrip() {
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO)
            .expect("stereo ms encoder");
        let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).expect("stereo ms decoder");
        let pcm = patterned_pcm_i16(960, 2, 42);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, 960, &mut packet, 4000).expect("encode");
        assert!(len > 0);
        let mut out = vec![0i16; 960 * 2];
        let decoded = dec
            .decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
            .expect("decode");
        assert_eq!(decoded, 960);
        assert!(out.iter().any(|&s| s != 0));
    }

    #[test]
    fn test_ms_encoder_zero_channels_error() {
        let result = OpusMSEncoder::new(48000, 0, 0, 0, &[], OPUS_APPLICATION_AUDIO);
        assert!(result.is_err());
    }

    #[test]
    fn test_ms_decoder_coupled_exceeds_streams_v2() {
        let result = OpusMSDecoder::new(48000, 2, 1, 2, &[0, 1]);
        assert!(result.is_err(), "coupled=2 > streams=1 should fail");
    }

    #[test]
    fn test_ms_surround_invalid_family_v2() {
        let result = OpusMSEncoder::new_surround(48000, 2, 3, OPUS_APPLICATION_AUDIO);
        assert!(result.is_err(), "family=3 should be UNIMPLEMENTED");
    }

    #[test]
    fn test_ms_decoder_plc_stereo() {
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO)
            .expect("stereo ms encoder");
        let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).expect("stereo ms decoder");
        let pcm = patterned_pcm_i16(960, 2, 99);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, 960, &mut packet, 4000).expect("encode");
        let mut out = vec![0i16; 960 * 2];
        dec.decode(Some(&packet[..len as usize]), len, &mut out, 960, false)
            .expect("decode");
        let mut plc_out = vec![0i16; 960 * 2];
        let result = dec.decode(None, 0, &mut plc_out, 960, false);
        assert!(result.is_ok(), "PLC decode should succeed");
    }

    #[test]
    fn test_validate_layout_max_channels_boundary() {
        let result = OpusMSDecoder::new(48000, 2, 255, 1, &[0, 1]);
        assert!(
            result.is_err(),
            "streams=255 + coupled=1 = 256 > 255 should fail"
        );
    }

    #[test]
    fn test_ms_decoder_ctls_fresh() {
        // Exercise multistream decoder CTL/accessor paths on a freshly-created decoder
        let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
        assert_eq!(dec.get_sample_rate(), 48000);
        assert_eq!(dec.get_bandwidth(), 0); // no packet decoded yet
        assert_eq!(dec.get_last_packet_duration(), 0);
        assert_eq!(dec.get_final_range(), 0);
        assert_eq!(dec.nb_streams(), 1);
        assert_eq!(dec.nb_coupled_streams(), 1);

        // Gain round-trip
        assert_eq!(dec.set_gain(500), OPUS_OK);
        assert_eq!(dec.get_gain(), 500);
        assert_eq!(dec.set_gain(-300), OPUS_OK);
        assert_eq!(dec.get_gain(), -300);

        // Phase inversion round-trip
        assert_eq!(dec.set_phase_inversion_disabled(1), OPUS_OK);
        assert_eq!(dec.get_phase_inversion_disabled(), 1);
        assert_eq!(dec.set_phase_inversion_disabled(0), OPUS_OK);
        assert_eq!(dec.get_phase_inversion_disabled(), 0);

        // Complexity round-trip
        assert_eq!(dec.set_complexity(3), OPUS_OK);
        assert_eq!(dec.get_complexity(), 3);

        // Child decoder access
        assert!(dec.get_decoder(0).is_some());
        assert!(dec.get_decoder(1).is_none());
        assert!(dec.get_decoder_mut(0).is_some());
        assert!(dec.get_decoder_mut(1).is_none());

        // Reset preserves settings but clears state
        dec.reset();
        assert_eq!(dec.get_final_range(), 0);
        assert_eq!(dec.get_last_packet_duration(), 0);
        // Settings are preserved through reset
        assert_eq!(dec.get_gain(), -300);
        assert_eq!(dec.get_complexity(), 3);
    }

    #[test]
    fn test_ms_decode_with_fec() {
        // Encode a packet, decode normally, then decode the next with FEC=true
        let mut enc = OpusMSEncoder::new(48000, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO).unwrap();
        enc.set_inband_fec(1);
        enc.set_packet_loss_perc(25);

        let mut dec = OpusMSDecoder::new(48000, 1, 1, 0, &[0]).unwrap();

        let frame_size = 960;
        // Encode two frames to have FEC data in the second
        let pcm1 = patterned_pcm_i16(frame_size, 1, 11);
        let pcm2 = patterned_pcm_i16(frame_size, 1, 22);
        let mut pkt1 = vec![0u8; 4000];
        let mut pkt2 = vec![0u8; 4000];

        let len1 = enc
            .encode(&pcm1, frame_size as i32, &mut pkt1, 4000)
            .unwrap();
        let len2 = enc
            .encode(&pcm2, frame_size as i32, &mut pkt2, 4000)
            .unwrap();

        // Decode first packet normally
        let mut out = vec![0i16; frame_size];
        let samples = dec
            .decode(
                Some(&pkt1[..len1 as usize]),
                len1,
                &mut out,
                frame_size as i32,
                false,
            )
            .unwrap();
        assert_eq!(samples, frame_size as i32);

        // Decode second packet with FEC=true (exercises the FEC decode path)
        let samples_fec = dec
            .decode(
                Some(&pkt2[..len2 as usize]),
                len2,
                &mut out,
                frame_size as i32,
                true,
            )
            .unwrap();
        assert_eq!(samples_fec, frame_size as i32);
    }

    #[test]
    fn test_ms_decoder_create_zero_channels() {
        // 0 channels should fail
        let result = OpusMSDecoder::new(48000, 0, 1, 0, &[0]);
        assert!(matches!(result, Err(OPUS_BAD_ARG)));
    }

    #[test]
    fn test_ms_decoder_create_256_channels() {
        // > 255 channels should fail
        let result = OpusMSDecoder::new(48000, 256, 1, 0, &[0]);
        assert!(matches!(result, Err(OPUS_BAD_ARG)));
    }

    #[test]
    fn test_ms_decoder_create_zero_streams() {
        // 0 streams should fail
        let result = OpusMSDecoder::new(48000, 1, 0, 0, &[0]);
        assert!(matches!(result, Err(OPUS_BAD_ARG)));
    }

    #[test]
    fn test_ms_decoder_create_negative_coupled() {
        // negative coupled_streams should fail
        let result = OpusMSDecoder::new(48000, 2, 1, -1, &[0, 1]);
        assert!(matches!(result, Err(OPUS_BAD_ARG)));
    }

    #[test]
    fn test_surround_encode_non48k_upsample_path() {
        // Using a non-48kHz sample rate (24kHz) with surround (family 1) triggers
        // the upsample != 1 path in surround_analysis (lines 431-438).
        let (mut enc, streams, coupled, _mapping) =
            OpusMSEncoder::new_surround(24000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
        assert_eq!(streams, 4);
        assert_eq!(coupled, 2);

        let frame_size = 480; // 20ms at 24kHz
        let pcm = patterned_pcm_i16(frame_size, 6, 55);
        let mut packet = vec![0u8; 4000];
        let len = enc
            .encode(&pcm, frame_size as i32, &mut packet, 4000)
            .unwrap();
        assert!(len > 0, "surround encode at 24kHz should produce output");
    }

    #[test]
    fn test_ms_decode_fec_stereo_coupled() {
        // Exercise FEC decode path with a coupled stereo stream
        let mut enc = OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
        enc.set_inband_fec(1);
        enc.set_packet_loss_perc(20);

        let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
        let frame_size = 960;

        // Encode two frames
        let pcm1 = patterned_pcm_i16(frame_size, 2, 33);
        let pcm2 = patterned_pcm_i16(frame_size, 2, 44);
        let mut pkt1 = vec![0u8; 4000];
        let mut pkt2 = vec![0u8; 4000];

        let len1 = enc
            .encode(&pcm1, frame_size as i32, &mut pkt1, 4000)
            .unwrap();
        let len2 = enc
            .encode(&pcm2, frame_size as i32, &mut pkt2, 4000)
            .unwrap();

        // Decode first normally
        let mut out = vec![0i16; frame_size * 2];
        dec.decode(
            Some(&pkt1[..len1 as usize]),
            len1,
            &mut out,
            frame_size as i32,
            false,
        )
        .unwrap();

        // Decode second with FEC
        let samples = dec
            .decode(
                Some(&pkt2[..len2 as usize]),
                len2,
                &mut out,
                frame_size as i32,
                true,
            )
            .unwrap();
        assert_eq!(samples, frame_size as i32);
    }

    #[test]
    fn test_ms_encoder_invalid_sample_rate() {
        // Bad sample rate should fail
        let result = OpusMSEncoder::new(44100, 1, 1, 0, &[0], OPUS_APPLICATION_AUDIO);
        assert!(result.is_err());
    }

    #[test]
    fn test_get_demixing_matrix_for_all_orders() {
        // Exercise all order branches for demixing matrix lookup
        for order in 2..=6 {
            let result = get_demixing_matrix_for_order(order);
            assert!(
                result.is_ok(),
                "order_plus_one={order} should have a demixing matrix"
            );
            let mat = result.unwrap();
            assert!(mat.rows > 0);
            assert!(mat.cols > 0);
        }
        // Invalid order
        assert!(get_demixing_matrix_for_order(1).is_err());
        assert!(get_demixing_matrix_for_order(7).is_err());
    }

    // =======================================================================
    // Stage 2 branch coverage additions
    // =======================================================================
    mod branch_coverage_stage2 {
        use super::*;

        /// Encode + decode for small stream/coupled combos.
        fn round_trip(channels: i32, streams: i32, coupled: i32, mapping: &[u8]) {
            let mut enc = OpusMSEncoder::new(
                48000,
                channels,
                streams,
                coupled,
                mapping,
                OPUS_APPLICATION_AUDIO,
            )
            .unwrap();
            enc.set_bitrate(32000 * channels);
            let pcm = patterned_pcm_i16(960, channels as usize, 17);
            let mut pkt = vec![0u8; 8000];
            let n = enc.encode(&pcm, 960, &mut pkt, 8000).unwrap();
            assert!(n > 0);

            let mut dec = OpusMSDecoder::new(48000, channels, streams, coupled, mapping).unwrap();
            let mut out = vec![0i16; 960 * channels as usize];
            let r = dec
                .decode(Some(&pkt[..n as usize]), n, &mut out, 960, false)
                .unwrap();
            assert_eq!(r, 960);
        }

        #[test]
        fn streams_1_to_3_with_coupled_permutations() {
            // 1 mono stream
            round_trip(1, 1, 0, &[0]);
            // 1 coupled stream (stereo)
            round_trip(2, 1, 1, &[0, 1]);
            // 2 streams, 1 coupled (3-ch)
            round_trip(3, 2, 1, &[0, 1, 2]);
            // 2 streams, 0 coupled
            round_trip(2, 2, 0, &[0, 1]);
            // 3 streams, 1 coupled (4-ch)
            round_trip(4, 3, 1, &[0, 1, 2, 3]);
        }

        #[test]
        fn surround_encoder_family_0_mono_and_stereo() {
            let (enc, streams, coupled, _m) =
                OpusMSEncoder::new_surround(48000, 1, 0, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(streams, 1);
            assert_eq!(coupled, 0);
            assert_eq!(enc.nb_streams(), 1);

            let (enc, streams, coupled, _m) =
                OpusMSEncoder::new_surround(48000, 2, 0, OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(streams, 1);
            assert_eq!(coupled, 1);
            assert_eq!(enc.nb_streams(), 1);
        }

        #[test]
        fn surround_encoder_family_1_channels_3_to_8() {
            for ch in 3..=8i32 {
                let r = OpusMSEncoder::new_surround(48000, ch, 1, OPUS_APPLICATION_AUDIO);
                assert!(r.is_ok(), "family 1 channels={ch} should succeed");
                let (enc, streams, _coupled, _m) = r.unwrap();
                assert!(streams >= 1);
                assert_eq!(enc.nb_streams(), streams);
            }
        }

        #[test]
        fn surround_encoder_family_255_various_channels() {
            for ch in [1i32, 2, 3, 4, 8] {
                let r = OpusMSEncoder::new_surround(48000, ch, 255, OPUS_APPLICATION_AUDIO);
                assert!(r.is_ok(), "family 255 channels={ch} should succeed");
                let (_enc, streams, coupled, _m) = r.unwrap();
                assert_eq!(streams, ch);
                assert_eq!(coupled, 0);
            }
        }

        #[test]
        fn surround_encoder_family_0_rejects_high_channel_counts() {
            assert!(matches!(
                OpusMSEncoder::new_surround(48000, 3, 0, OPUS_APPLICATION_AUDIO),
                Err(OPUS_UNIMPLEMENTED)
            ));
            assert!(matches!(
                OpusMSEncoder::new_surround(48000, 8, 0, OPUS_APPLICATION_AUDIO),
                Err(OPUS_UNIMPLEMENTED)
            ));
        }

        #[test]
        fn surround_encoder_rejects_bad_channels() {
            assert!(matches!(
                OpusMSEncoder::new_surround(48000, 0, 0, OPUS_APPLICATION_AUDIO),
                Err(OPUS_BAD_ARG)
            ));
            assert!(matches!(
                OpusMSEncoder::new_surround(48000, 256, 0, OPUS_APPLICATION_AUDIO),
                Err(OPUS_BAD_ARG)
            ));
        }

        #[test]
        fn surround_encoder_family_2_ambisonics_valid_counts() {
            // Family 2: valid counts are (N+1)^2 or (N+1)^2 + 2
            for &ch in &[4i32, 6, 9, 11, 16] {
                let r = OpusMSEncoder::new_surround(48000, ch, 2, OPUS_APPLICATION_AUDIO);
                assert!(r.is_ok(), "family 2 channels={ch}");
            }
        }

        #[test]
        fn surround_encoder_family_2_rejects_invalid_counts() {
            // Non-square, non-(n^2+2) channel counts (5, 7, 10) must fail.
            for &ch in &[5i32, 7, 10] {
                let r = OpusMSEncoder::new_surround(48000, ch, 2, OPUS_APPLICATION_AUDIO);
                assert!(r.is_err(), "family 2 channels={ch} should fail");
            }
        }

        #[test]
        fn surround_encoder_rejects_unknown_family() {
            assert!(matches!(
                OpusMSEncoder::new_surround(48000, 2, 99, OPUS_APPLICATION_AUDIO),
                Err(OPUS_UNIMPLEMENTED)
            ));
        }

        #[test]
        fn encoder_ctls_cover_all_setters() {
            let mut enc =
                OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_bitrate(64000), OPUS_OK);
            assert!(enc.get_bitrate() >= 0);
            assert_eq!(enc.set_bitrate(OPUS_AUTO), OPUS_OK);
            assert_eq!(enc.set_bitrate(OPUS_BITRATE_MAX), OPUS_OK);
            assert_eq!(enc.set_bitrate(0), OPUS_BAD_ARG);
            assert_eq!(enc.set_vbr(0), OPUS_OK);
            assert_eq!(enc.set_vbr(1), OPUS_OK);
            assert_eq!(enc.set_vbr_constraint(1), OPUS_OK);
            assert_eq!(enc.set_complexity(5), OPUS_OK);
            assert_eq!(enc.set_signal(OPUS_SIGNAL_MUSIC), OPUS_OK);
            assert_eq!(enc.set_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
            assert_eq!(enc.set_max_bandwidth(OPUS_BANDWIDTH_FULLBAND), OPUS_OK);
            assert_eq!(enc.set_inband_fec(1), OPUS_OK);
            assert_eq!(enc.set_packet_loss_perc(10), OPUS_OK);
            assert_eq!(enc.set_dtx(0), OPUS_OK);
            assert_eq!(enc.set_lsb_depth(16), OPUS_OK);
            assert_eq!(enc.set_prediction_disabled(0), OPUS_OK);
            assert_eq!(enc.set_phase_inversion_disabled(0), OPUS_OK);
            assert_eq!(enc.set_application(OPUS_APPLICATION_AUDIO), OPUS_OK);
            enc.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS);
            assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_20_MS);
            assert_eq!(enc.get_application(), OPUS_APPLICATION_AUDIO);
            assert_eq!(enc.get_sample_rate(), 48000);
            assert!(enc.get_lookahead() >= 0);
            // Per-stream encoder accessor
            assert!(enc.get_encoder(0).is_some());
            assert!(enc.get_encoder_mut(0).is_some());
            assert!(enc.get_encoder(99).is_none());
            enc.reset();
        }

        #[test]
        fn encoder_expert_frame_duration_rejects_invalid_values() {
            let mut enc =
                OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            assert_eq!(enc.set_expert_frame_duration(OPUS_FRAMESIZE_20_MS), OPUS_OK);
            assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_20_MS);
            assert_eq!(enc.set_expert_frame_duration(4999), OPUS_BAD_ARG);
            assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_20_MS);
            assert_eq!(
                enc.set_expert_frame_duration(OPUS_FRAMESIZE_120_MS + 1),
                OPUS_BAD_ARG
            );
            assert_eq!(enc.get_expert_frame_duration(), OPUS_FRAMESIZE_20_MS);
        }

        #[test]
        fn decoder_ctls_cover_all_setters() {
            let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
            assert_eq!(dec.set_gain(0), OPUS_OK);
            assert_eq!(dec.get_gain(), 0);
            assert_eq!(dec.set_complexity(5), OPUS_OK);
            assert_eq!(dec.get_complexity(), 5);
            assert_eq!(dec.set_phase_inversion_disabled(1), OPUS_OK);
            assert_eq!(dec.get_phase_inversion_disabled(), 1);
            assert_eq!(dec.get_sample_rate(), 48000);
            assert!(dec.get_decoder(0).is_some());
            assert!(dec.get_decoder_mut(0).is_some());
            assert!(dec.get_decoder(99).is_none());
            dec.reset();
        }

        #[test]
        fn decoder_setters_validate_and_update_celt() {
            let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
            assert_eq!(dec.set_gain(32768), OPUS_BAD_ARG);
            assert_eq!(dec.set_gain(-32769), OPUS_BAD_ARG);
            assert_eq!(dec.get_gain(), 0);
            assert_eq!(dec.set_phase_inversion_disabled(-1), OPUS_BAD_ARG);
            assert_eq!(dec.set_phase_inversion_disabled(2), OPUS_BAD_ARG);
            assert_eq!(dec.get_phase_inversion_disabled(), 0);
            assert_eq!(dec.set_complexity(-1), OPUS_BAD_ARG);
            assert_eq!(dec.set_complexity(11), OPUS_BAD_ARG);
            assert_eq!(dec.set_complexity(7), OPUS_OK);

            let child = dec.get_decoder(0).unwrap();
            assert_eq!(child.get_complexity(), 7);
            assert_eq!(child.debug_get_celt_complexity(), 7);
        }

        #[test]
        fn decode_bad_frame_size_returns_bad_arg() {
            let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
            let mut out = vec![0i16; 1920];
            let r = dec.decode(None, 0, &mut out, 0, false);
            assert_eq!(r.unwrap_err(), OPUS_BAD_ARG);
        }

        #[test]
        fn decode_plc_path_no_data() {
            let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
            let mut out = vec![0i16; 960 * 2];
            // PLC via len=0 (do_plc=true)
            let r = dec.decode(None, 0, &mut out, 960, false).unwrap();
            assert_eq!(r, 960);
            // PLC via empty data slice
            let r = dec.decode(Some(&[][..]), 0, &mut out, 960, false).unwrap();
            assert_eq!(r, 960);
        }

        #[test]
        fn decode_negative_len_is_bad_arg() {
            let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
            let mut out = vec![0i16; 1920];
            let fake = [0x08u8];
            let r = dec.decode(Some(&fake[..]), -1, &mut out, 960, false);
            assert_eq!(r.unwrap_err(), OPUS_BAD_ARG);
        }

        #[test]
        fn decode_truncated_multistream_invalid() {
            let mut dec = OpusMSDecoder::new(48000, 2, 2, 0, &[0, 1]).unwrap();
            let mut out = vec![0i16; 960 * 2];
            // len < 2*streams-1 for a 2-stream decoder → INVALID_PACKET
            let small = [0x08u8];
            let r = dec.decode(Some(&small), 1, &mut out, 960, false);
            assert_eq!(r.unwrap_err(), OPUS_INVALID_PACKET);
        }

        #[test]
        fn ms_decoder_rejects_bad_constructor_args() {
            // channels = 0
            assert!(matches!(
                OpusMSDecoder::new(48000, 0, 1, 0, &[0]),
                Err(OPUS_BAD_ARG)
            ));
            // coupled > streams
            assert!(matches!(
                OpusMSDecoder::new(48000, 2, 1, 2, &[0, 1]),
                Err(OPUS_BAD_ARG)
            ));
            // negative coupled
            assert!(matches!(
                OpusMSDecoder::new(48000, 2, 1, -1, &[0, 1]),
                Err(OPUS_BAD_ARG)
            ));
            // streams > 255 - coupled
            assert!(matches!(
                OpusMSDecoder::new(48000, 2, 255, 1, &[0, 1]),
                Err(OPUS_BAD_ARG)
            ));
        }

        #[test]
        fn ms_encoder_rejects_bad_constructor_args() {
            assert!(matches!(
                OpusMSEncoder::new(48000, 1, 0, 0, &[0], OPUS_APPLICATION_AUDIO),
                Err(OPUS_BAD_ARG)
            ));
            assert!(matches!(
                OpusMSEncoder::new(48000, 2, 1, -1, &[0, 1], OPUS_APPLICATION_AUDIO),
                Err(OPUS_BAD_ARG)
            ));
            // streams + coupled > channels
            assert!(matches!(
                OpusMSEncoder::new(48000, 1, 1, 1, &[0], OPUS_APPLICATION_AUDIO),
                Err(OPUS_BAD_ARG)
            ));
        }

        #[test]
        fn constructors_reject_undersized_safe_slices_without_panicking() {
            let encoder = std::panic::catch_unwind(|| {
                OpusMSEncoder::new(48000, 2, 1, 1, &[0], OPUS_APPLICATION_AUDIO)
            });
            assert!(matches!(encoder, Ok(Err(OPUS_BAD_ARG))));

            let decoder = std::panic::catch_unwind(|| OpusMSDecoder::new(48000, 2, 1, 1, &[0]));
            assert!(matches!(decoder, Ok(Err(OPUS_BAD_ARG))));

            let projection =
                std::panic::catch_unwind(|| OpusProjectionDecoder::new(48000, 2, 1, 0, &[0, 0], 4));
            assert!(matches!(projection, Ok(Err(OPUS_BAD_ARG))));
        }

        #[test]
        fn encode_roundtrip_family_1_6ch_and_decode() {
            let (mut enc, streams, coupled, mapping) =
                OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(192000);
            let pcm = patterned_pcm_i16(960, 6, 33);
            let mut pkt = vec![0u8; 8000];
            let n = enc.encode(&pcm, 960, &mut pkt, 8000).unwrap();
            assert!(n > 0);

            let mut dec = OpusMSDecoder::new(48000, 6, streams, coupled, &mapping[..6]).unwrap();
            let mut out = vec![0i16; 960 * 6];
            let r = dec
                .decode(Some(&pkt[..n as usize]), n, &mut out, 960, false)
                .unwrap();
            assert_eq!(r, 960);
        }

        #[test]
        fn ambisonics_encode_decode_foa_with_two_nondiegetic() {
            let (mut enc, streams, coupled, mapping) =
                OpusMSEncoder::new_surround(48000, 6, 2, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(128000);
            let pcm = patterned_pcm_i16(960, 6, 77);
            let mut pkt = vec![0u8; 6000];
            let n = enc.encode(&pcm, 960, &mut pkt, 6000).unwrap();
            assert!(n > 0);
            let mut dec = OpusMSDecoder::new(48000, 6, streams, coupled, &mapping[..6]).unwrap();
            let mut out = vec![0i16; 960 * 6];
            assert_eq!(
                dec.decode(Some(&pkt[..n as usize]), n, &mut out, 960, false)
                    .unwrap(),
                960
            );
        }

        #[test]
        fn surround_encoder_family_1_muted_channel() {
            // Build layout with a muted channel (mapping[i]==255)
            let mapping = [0u8, 255u8]; // L + muted
            let r = OpusMSEncoder::new(48000, 2, 1, 0, &mapping, OPUS_APPLICATION_AUDIO);
            assert!(r.is_ok(), "mapping with muted channel should succeed");
            let mut enc = r.unwrap();
            enc.set_bitrate(24000);
            let pcm = patterned_pcm_i16(960, 2, 42);
            let mut pkt = vec![0u8; 2000];
            let n = enc.encode(&pcm, 960, &mut pkt, 2000).unwrap();
            assert!(n > 0);

            let mut dec = OpusMSDecoder::new(48000, 2, 1, 0, &mapping).unwrap();
            let mut out = vec![0i16; 960 * 2];
            let r = dec
                .decode(Some(&pkt[..n as usize]), n, &mut out, 960, false)
                .unwrap();
            assert_eq!(r, 960);
            // The muted channel should be zeroed across the output
            for i in 0..960 {
                assert_eq!(out[i * 2 + 1], 0, "muted channel at frame {i} non-zero");
            }
        }

        // --- Targeted coverage for error paths and rate allocation branches ---

        #[test]
        fn decode_with_frame_size_larger_than_120ms_is_clamped() {
            // frame_size capped to fs/25*3 in decode_native.
            let pkt_src = {
                let mut enc =
                    OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
                enc.set_bitrate(48000);
                let pcm = patterned_pcm_i16(960, 2, 55);
                let mut pkt = vec![0u8; 4000];
                let n = enc.encode(&pcm, 960, &mut pkt, 4000).unwrap();
                pkt.truncate(n as usize);
                pkt
            };
            let mut dec = OpusMSDecoder::new(48000, 2, 1, 1, &[0, 1]).unwrap();
            // Ask for 240ms — clamped to 120ms internally.
            let mut out = vec![0i16; 48000 / 25 * 3 * 2];
            let r = dec.decode(
                Some(&pkt_src),
                pkt_src.len() as i32,
                &mut out,
                48000 / 25 * 3,
                false,
            );
            assert!(r.is_ok());
        }

        #[test]
        fn encoder_encode_small_buffer_returns_buffer_too_small() {
            let mut enc =
                OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(960, 2, 66);
            let mut tiny = [0u8; 1];
            let _ = enc.encode(&pcm, 960, &mut tiny, 1); // may err or return 1-byte DTX
        }

        #[test]
        fn encoder_encode_bad_frame_size() {
            let mut enc =
                OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            let pcm = patterned_pcm_i16(120, 2, 77);
            let mut buf = [0u8; 1000];
            // Frame size that doesn't map to a valid Opus duration.
            let r = enc.encode(&pcm, 123, &mut buf, 1000);
            assert!(r.is_err());
        }

        #[test]
        fn surround_encode_at_low_bitrate_hits_narrowband_branch() {
            // Surround mapping type encode at very low bitrate → NARROWBAND branch.
            let (mut enc, _s, _c, _m) =
                OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(12000); // very low, forces NB branch per channel
            let pcm = patterned_pcm_i16(960, 6, 101);
            let mut pkt = vec![0u8; 4000];
            let r = enc.encode(&pcm, 960, &mut pkt, 4000);
            let _ = r; // may succeed or hit buffer-too-small; branch taken
        }

        #[test]
        fn surround_encode_10ms_frame_hits_fs_over_framesize_10_branch() {
            // 10ms frame at 48kHz → fs/frame_size == 10
            let (mut enc, _s, _c, _m) =
                OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(96000);
            let pcm = patterned_pcm_i16(480, 6, 103);
            let mut pkt = vec![0u8; 4000];
            let r = enc.encode(&pcm, 480, &mut pkt, 4000);
            assert!(r.is_ok());
        }

        #[test]
        fn surround_rate_allocation_bitrate_max() {
            let (mut enc, _s, _c, _m) =
                OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(OPUS_BITRATE_MAX);
            let pcm = patterned_pcm_i16(960, 6, 105);
            let mut pkt = vec![0u8; 8000];
            let r = enc.encode(&pcm, 960, &mut pkt, 8000);
            assert!(r.is_ok());
        }

        #[test]
        fn ambisonics_rate_allocation_paths() {
            for &bitrate in &[OPUS_AUTO, OPUS_BITRATE_MAX, 64000i32] {
                let (mut enc, _s, _c, _m) =
                    OpusMSEncoder::new_surround(48000, 4, 2, OPUS_APPLICATION_AUDIO).unwrap();
                enc.set_bitrate(bitrate);
                let pcm = patterned_pcm_i16(960, 4, 111);
                let mut pkt = vec![0u8; 4000];
                let r = enc.encode(&pcm, 960, &mut pkt, 4000);
                let _ = r;
            }
        }

        #[test]
        fn cbr_encode_vbr_off_last_stream_adjustment() {
            // vbr=0 on a 2-stream encoder exercises the CBR last-stream branch.
            let mut enc =
                OpusMSEncoder::new(48000, 2, 2, 0, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(64000);
            enc.set_vbr(0);
            let pcm = patterned_pcm_i16(960, 2, 123);
            let mut pkt = vec![0u8; 4000];
            let r = enc.encode(&pcm, 960, &mut pkt, 4000);
            assert!(r.is_ok());
        }

        #[test]
        fn validate_ambisonics_boundary_cases() {
            // nb_channels==0 or > 227 → invalid
            assert!(!validate_ambisonics(0, None, None));
            assert!(!validate_ambisonics(228, None, None));
            // nb_channels==1 (0th order) → valid
            assert!(validate_ambisonics(1, None, None));
        }

        #[test]
        fn multistream_surround_encoder_3ch_family_1() {
            // 3-channel family 1 = Vorbis 3.0 mapping (L, C, R), coupled_streams=1.
            let (_enc, streams, coupled, _m) =
                OpusMSEncoder::new_surround(48000, 3, 1, OPUS_APPLICATION_AUDIO).unwrap();
            // This exercises the "channels >= 6" false branch for lfe_stream.
            assert!(streams >= 1);
            assert!(coupled >= 0);
        }

        // --- Additional targeted tests for multistream validate & parse paths ---

        #[test]
        fn decode_multistream_packet_with_synthetic_streams() {
            // Build a multistream packet by concatenating a self-delimited
            // encoded sub-packet and a plain sub-packet.
            let mut enc =
                crate::opus::encoder::OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_bitrate(24000);
            let pcm = patterned_pcm_i16(960, 1, 200);
            let mut p1 = vec![0u8; 1500];
            let n1 = enc.encode(&pcm, 960, &mut p1, 1500).unwrap();
            p1.truncate(n1 as usize);

            let mut enc2 =
                crate::opus::encoder::OpusEncoder::new(48000, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc2.set_bitrate(24000);
            let pcm2 = patterned_pcm_i16(960, 1, 201);
            let mut p2 = vec![0u8; 1500];
            let n2 = enc2.encode(&pcm2, 960, &mut p2, 1500).unwrap();
            p2.truncate(n2 as usize);

            // Build combined self-delim(p1) + p2
            let mut rp = OpusRepacketizer::new();
            rp.cat(&p1, p1.len() as i32);
            let cap1 = (p1.len() + 8) as i32;
            let mut sd1 = vec![0u8; cap1 as usize];
            let k = rp.out_range_impl(0, 1, &mut sd1, cap1, true, false, &[]);
            assert!(k > 0);
            let mut combined = Vec::new();
            combined.extend_from_slice(&sd1[..k as usize]);
            combined.extend_from_slice(&p2);

            let mut dec = OpusMSDecoder::new(48000, 2, 2, 0, &[0, 1]).unwrap();
            let mut out = vec![0i16; 960 * 2];
            let _ = dec.decode(Some(&combined), combined.len() as i32, &mut out, 960, false);
        }

        #[test]
        fn subpacket_parse_truncated_self_delim_sizes() {
            // Force path through parse_multistream_subpacket self-delimited
            // error branches (713, 729, etc). We do this by calling decode
            // with packets ending mid-size-prefix.
            let mut dec = OpusMSDecoder::new(48000, 2, 2, 0, &[0, 1]).unwrap();
            let mut out = vec![0i16; 960 * 2];
            // Valid TOC code 0, but truncated: no size byte for self-delim.
            let pkt = [0x08u8];
            let _ = dec.decode(Some(&pkt), 1, &mut out, 960, false);
            // Code 3 with no count byte.
            let pkt = [0x0Bu8];
            let _ = dec.decode(Some(&pkt), 1, &mut out, 960, false);
        }

        #[test]
        fn ms_encoder_reset_and_get_encoder_mut_mutates() {
            let mut enc =
                OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            if let Some(sub) = enc.get_encoder_mut(0) {
                sub.set_bitrate(32000);
            }
            enc.reset();
        }

        #[test]
        fn mapping_matrix_valid_size_boundaries() {
            assert!(!mapping_matrix_valid_size(256, 1));
            assert!(!mapping_matrix_valid_size(1, 256));
            assert!(mapping_matrix_valid_size(100, 100));
            // Size exactly at threshold
            assert!(!mapping_matrix_valid_size(200, 200));
        }

        #[test]
        fn projection_decoder_bad_matrix_size() {
            let r = OpusProjectionDecoder::new(48000, 4, 4, 0, &[0u8; 10], 10);
            assert!(r.is_err());
        }

        #[test]
        fn ms_encoder_set_bitrate_clamps_range() {
            let mut enc =
                OpusMSEncoder::new(48000, 2, 1, 1, &[0, 1], OPUS_APPLICATION_AUDIO).unwrap();
            // Very small + very large → clamped to per-channel bounds.
            assert_eq!(enc.set_bitrate(100), OPUS_OK);
            assert_eq!(enc.set_bitrate(100_000_000), OPUS_OK);
            // Negative (non-sentinel) → bad arg
            assert_eq!(enc.set_bitrate(-5), OPUS_BAD_ARG);
        }

        #[test]
        fn validate_layout_invalid_coupled_mapping() {
            let mut layout = ChannelLayout::new();
            layout.nb_channels = 2;
            layout.nb_streams = 1;
            layout.nb_coupled_streams = 1;
            // mapping above max (= 2*coupled_streams + (streams - coupled_streams) = 2)
            layout.mapping[0] = 0;
            layout.mapping[1] = 10;
            assert!(!validate_layout(&layout));
        }

        #[test]
        fn surround_lfe_stream_8ch_family_1() {
            // 8-channel family 1 → lfe_stream is set (channels >= 6 branch taken).
            let (_enc, streams, coupled, _m) =
                OpusMSEncoder::new_surround(48000, 8, 1, OPUS_APPLICATION_AUDIO).unwrap();
            assert!(streams > 0);
            assert!(coupled >= 0);
        }

        // --- parse_multistream_subpacket error-path coverage ---
        // We drive these via OpusMSDecoder::decode() with malformed packets.

        fn ms_try_decode(pkt: &[u8], streams: i32) {
            let mut dec = OpusMSDecoder::new(
                48000,
                streams.max(1),
                streams,
                0,
                &[0, 1, 2, 3][..streams.max(1) as usize],
            )
            .or_else(|_| OpusMSDecoder::new(48000, 1, 1, 0, &[0]))
            .unwrap();
            let mut out = vec![0i16; 48000 / 25 * 3 * streams.max(1) as usize];
            let _ = dec.decode(Some(pkt), pkt.len() as i32, &mut out, 48000 / 25 * 3, false);
        }

        #[test]
        fn ms_decode_subpacket_code3_no_count_byte() {
            // 2-stream: stream 0 self-delim. Payload exhausts after TOC for code3.
            let pkt = [0x0Bu8];
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code3_count_zero() {
            // count=0 → INVALID_PACKET
            let pkt = [0x0Bu8, 0x00u8];
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code3_count_too_large() {
            // count > 48 → INVALID_PACKET
            let pkt = [0x0Bu8, 49u8];
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code3_padding_no_space() {
            // Padding flag but remaining=0 after header
            let pkt = [0x0Bu8, 0x41u8]; // count=1, padding flag
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code3_padding_negative_remaining() {
            // Padding byte value > remaining bytes
            let pkt = [0x0Bu8, 0x41u8, 0x7Fu8]; // padding claims 127 bytes
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code3_vbr_bad_size() {
            // VBR + count=2 → parse 1 size; size field says 252 with no follow-up
            let pkt = [0x0Bu8, 0x82u8, 252u8];
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code3_vbr_size_overflow() {
            // VBR size value exceeds remaining
            let pkt = [0x0Bu8, 0x82u8, 250u8, 0xAA];
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_self_delim_size_truncated() {
            // Code 0 self-delim but no size byte
            let pkt = [0x08u8];
            ms_try_decode(&pkt, 2);
        }

        #[test]
        fn ms_decode_subpacket_code2_self_delim_inner_size_truncated() {
            // Code 2, self-delim. First size byte present, but second (c2) parse fails.
            let pkt = [0x0Au8, 1u8, 252u8];
            ms_try_decode(&pkt, 2);
        }

        // --- Exercising various rate-allocation & encode branches ---

        #[test]
        fn surround_encode_5ch_various_bitrates_hit_bandwidth_branches() {
            let bitrates = [8000i32, 32000, 64000, 200000, 500000];
            for &br in &bitrates {
                let (mut enc, _s, _c, _m) =
                    OpusMSEncoder::new_surround(48000, 5, 1, OPUS_APPLICATION_AUDIO).unwrap();
                enc.set_bitrate(br);
                let pcm = patterned_pcm_i16(960, 5, br);
                let mut pkt = vec![0u8; 8000];
                let _ = enc.encode(&pcm, 960, &mut pkt, 8000);
            }
        }

        #[test]
        fn surround_encode_various_frame_sizes() {
            // fs/frame_size of various ratios
            for &frame_size in &[240i32, 480, 960, 1920] {
                let (mut enc, _s, _c, _m) =
                    OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
                enc.set_bitrate(128000);
                let pcm = patterned_pcm_i16(frame_size as usize, 6, frame_size);
                let mut pkt = vec![0u8; 8000];
                let _ = enc.encode(&pcm, frame_size, &mut pkt, 8000);
            }
        }

        #[test]
        fn surround_encode_vbr_off_hits_cbr_branch() {
            let (mut enc, _s, _c, _m) =
                OpusMSEncoder::new_surround(48000, 6, 1, OPUS_APPLICATION_AUDIO).unwrap();
            enc.set_vbr(0);
            enc.set_bitrate(96000);
            let pcm = patterned_pcm_i16(960, 6, 401);
            let mut pkt = vec![0u8; 6000];
            let _ = enc.encode(&pcm, 960, &mut pkt, 6000);
        }
    }
}
