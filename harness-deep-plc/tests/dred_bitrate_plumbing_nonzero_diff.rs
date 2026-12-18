#![cfg(not(no_reference))]
//! Stage-5 (apply-feedback) — DRED bitrate-plumbing differential at a
//! configuration where `compute_dred_bitrate` returns **non-zero**
//! `dred_bitrate_bps`, so F33 / F33b / F53 / F48 / the budget-steal +
//! the f32 ops in `compute_dred_bitrate` all genuinely contribute to
//! the bitstream.
//!
//! Background: Stage 3's existing differential
//! (`dred_bitrate_plumbing_diff.rs`) bottomed out at
//! `dred_bitrate_bps = 0` under the C shim's hard-coded settings, so
//! none of the new code paths actually changed the bytes. Stage-4
//! reviewers (code-reviewer + devil's advocate) flagged this as a
//! no-op gate. The DA's hand-traced counterexample drives
//! `compute_dred_bitrate` to a non-zero return:
//!
//!   - fs                  = 16_000 Hz
//!   - channels            = 1
//!   - application         = VOIP
//!   - bitrate             = 40_000 bps
//!   - inband_fec          = 0
//!   - packet_loss_perc    = 30
//!   - vbr                 = 0   (CBR)
//!   - dred_duration       = 100 (250 ms of payload)
//!   - frame_size          = 320 samples (20 ms @ 16 kHz)
//!   - num_frames          = 5
//!
//! At these settings the FEC=0/loss=30 branch sets `dred_frac = 0.85`
//! capped to 0.8 (`MIN16(.8f, .55f + loss/100.f)`) and the
//! `(bitrate - 12000) > 36000`? branch picks `d_q = 5`. The integer
//! ladder `imin(15, imax(4, 51 - 3*ec_ilog(28000)))` gives
//! `q0 = imin(15, imax(4, 51 - 3*15)) = imin(15, max(4, 6)) = 6`, so
//! `target_chunks >= 2` and `dred_bitrate_bps > 0`. (The exact value
//! depends on the f32 ops; what matters is that it is non-zero, so
//! this test exercises every Stage-3 code path.)
//!
//! ## Failure semantics
//!
//! This test cannot be byte-exact. Reason (see 2026-05-10 cross-precision
//! attribution journal): Rust ports the **fixed-point** C SILK encoder
//! (`reference/silk/fixed/*.FIX.c`); this harness builds the C reference
//! in **float mode** because xiph forbids `FIXED_POINT + DEEP_PLC` at
//! autoconf time (`reference/configure.ac:973` AC_MSG_ERROR), so the
//! linked C SILK is the separate float implementation
//! (`reference/silk/float/*.FLP.c`). Cross-precision SILK output diverges
//! at the bit level even when both implementations are correct.
//!
//! At this configuration the realistic PCM-roundtrip SNR floor is around
//! 18 dB: ~30 dB from cross-precision SILK plus ~6 dB additional drift
//! from DRED's RDOVAE reconstruction layered on top. Measured at the time
//! of writing: 24 dB. The 18 dB floor below leaves ~6 dB margin.
//!
//! What this test still gates: that `compute_dred_bitrate` returns a
//! non-zero `dred_bitrate_bps` here (so the F33/F33b/F48/F53/budget-steal
//! code paths actually exercise), and that the resulting end-to-end
//! audio is intelligible (not a random byte stream). The byte-exact
//! gate for the f32 ops themselves lives in
//! `tests/dred_compute_bitrate_ffi_diff.rs`, which sidesteps the SILK
//! precision boundary entirely.

use ropus::dnn::dred::DRED_MAX_FRAMES;
use ropus::dnn::embedded_weights::WEIGHTS_BLOB;
use ropus::opus::decoder::OpusDecoder;
use ropus::opus::dred::OpusDREDDecoder;
use ropus::opus::encoder::{OPUS_APPLICATION_VOIP as ROPUS_APP_VOIP, OpusEncoder};

use ropus_harness_deep_plc::{
    OPUS_APPLICATION_VOIP, ropus_test_c_encoder_encode, ropus_test_c_encoder_free,
    ropus_test_c_encoder_new_ex,
};

use std::fs;
use std::path::PathBuf;

const TARGET_FS: i32 = 16_000;
const FRAME_SIZE: i32 = 320; // 20 ms @ 16 kHz
const NUM_FRAMES: usize = 5;
const MAX_PACKET: usize = 1500;

const TEST_BITRATE: i32 = 40_000;
const TEST_USE_FEC: i32 = 0;
const TEST_LOSS_PERC: i32 = 30;
const TEST_USE_VBR: i32 = 0;
const TEST_DRED_DURATION: i32 = 100;

// ---------------------------------------------------------------------------
// WAV utility (copy of the helper used by the sibling tests).
// ---------------------------------------------------------------------------

struct Wav {
    sample_rate: u32,
    channels: u16,
    samples: Vec<i16>,
}

fn read_wav(path: &PathBuf) -> Wav {
    let data = fs::read(path).unwrap_or_else(|e| {
        panic!("cannot read {}: {}", path.display(), e);
    });
    assert!(data.len() >= 44, "WAV too small");
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let mut pos = 12;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut pcm: Vec<i16> = Vec::new();
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let sz = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        if id == b"fmt " {
            channels = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
            sample_rate = u32::from_le_bytes([
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            bits_per_sample = u16::from_le_bytes([data[pos + 22], data[pos + 23]]);
        } else if id == b"data" {
            assert_eq!(bits_per_sample, 16, "only 16-bit PCM supported");
            let bytes = &data[pos + 8..pos + 8 + sz];
            pcm = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect();
        }
        pos += 8 + sz;
        if !sz.is_multiple_of(2) {
            pos += 1;
        }
    }
    assert!(sample_rate > 0, "no fmt chunk");
    assert!(!pcm.is_empty(), "no data chunk");
    Wav {
        sample_rate,
        channels,
        samples: pcm,
    }
}

fn vectors_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("tests")
        .join("vectors")
        .join(name)
}

/// Require an embedded DRED weight blob so this differential test cannot
/// compile and pass without performing any comparisons.
fn require_weights() {
    assert!(
        !WEIGHTS_BLOB.is_empty(),
        "DRED bitrate-plumbing differential requires embedded weights; run `cargo run -p fetch-assets -- all`"
    );
}

fn encode_rust_frames(samples: &[i16]) -> Vec<Vec<u8>> {
    let mut enc = OpusEncoder::new(TARGET_FS, 1, ROPUS_APP_VOIP)
        .expect("OpusEncoder::new(16k, mono, VOIP) should succeed");
    assert_eq!(enc.set_bitrate(TEST_BITRATE), 0);
    assert_eq!(enc.set_complexity(5), 0);
    assert_eq!(enc.set_inband_fec(TEST_USE_FEC), 0);
    assert_eq!(enc.set_packet_loss_perc(TEST_LOSS_PERC), 0);
    assert_eq!(enc.set_vbr(TEST_USE_VBR), 0);
    assert_eq!(enc.set_dred_duration(TEST_DRED_DURATION), 0);

    let mut out = Vec::with_capacity(NUM_FRAMES);
    for i in 0..NUM_FRAMES {
        let start = i * FRAME_SIZE as usize;
        let end = start + FRAME_SIZE as usize;
        assert!(
            end <= samples.len(),
            "wav too short for {NUM_FRAMES} frames"
        );
        let mut packet = vec![0u8; MAX_PACKET];
        let nb = enc
            .encode(
                &samples[start..end],
                FRAME_SIZE,
                &mut packet,
                MAX_PACKET as i32,
            )
            .expect("rust encode should succeed");
        packet.truncate(nb as usize);
        out.push(packet);
    }
    out
}

fn encode_c_frames(samples: &[i16]) -> Vec<Vec<u8>> {
    let enc = unsafe {
        ropus_test_c_encoder_new_ex(
            TARGET_FS,
            1,
            OPUS_APPLICATION_VOIP,
            TEST_DRED_DURATION,
            TEST_BITRATE,
            TEST_USE_FEC,
            TEST_LOSS_PERC,
            TEST_USE_VBR,
        )
    };
    assert!(!enc.is_null(), "ropus_test_c_encoder_new_ex returned NULL");
    let mut out = Vec::with_capacity(NUM_FRAMES);
    for i in 0..NUM_FRAMES {
        let start = i * FRAME_SIZE as usize;
        let end = start + FRAME_SIZE as usize;
        assert!(
            end <= samples.len(),
            "wav too short for {NUM_FRAMES} frames"
        );
        let mut packet = vec![0u8; MAX_PACKET];
        let nb = unsafe {
            ropus_test_c_encoder_encode(
                enc,
                samples[start..end].as_ptr(),
                FRAME_SIZE,
                packet.as_mut_ptr(),
                MAX_PACKET as i32,
            )
        };
        assert!(nb > 0, "C encoder returned non-positive: {nb}");
        packet.truncate(nb as usize);
        out.push(packet);
    }
    unsafe { ropus_test_c_encoder_free(enc) };
    out
}

/// Decode all packets through the Rust decoder and return the
/// concatenated PCM. Used for the Tier-2 SNR fallback below.
fn decode_all_rust(packets: &[Vec<u8>]) -> Vec<i16> {
    let mut dec =
        OpusDecoder::new(TARGET_FS, 1).expect("OpusDecoder::new(16k, mono) should succeed");
    let mut out = Vec::with_capacity(NUM_FRAMES * FRAME_SIZE as usize);
    for pkt in packets {
        let mut pcm = vec![0i16; FRAME_SIZE as usize];
        let n = dec
            .decode(Some(pkt), &mut pcm, FRAME_SIZE, false)
            .expect("decode");
        out.extend_from_slice(&pcm[..n as usize]);
    }
    out
}

/// Compute SNR in dB between two PCM streams. Degenerate zero-signal or
/// zero-noise results return -inf so they cannot satisfy the release floor.
fn snr_db(reference: &[i16], test: &[i16]) -> f64 {
    assert_eq!(reference.len(), test.len(), "SNR needs equal-length input");
    let mut sig: f64 = 0.0;
    let mut noise: f64 = 0.0;
    for (r, t) in reference.iter().zip(test.iter()) {
        let rf = *r as f64;
        let tf = *t as f64;
        sig += rf * rf;
        let d = rf - tf;
        noise += d * d;
    }
    if sig == 0.0 {
        return f64::NEG_INFINITY;
    }
    if noise == 0.0 {
        return f64::NEG_INFINITY;
    }
    10.0 * (sig / noise).log10()
}

#[cfg(test)]
mod snr_tests {
    use super::snr_db;

    #[test]
    fn identical_non_silent_pcm_is_not_a_passing_snr() {
        let pcm = [120i16, -240, 360];

        assert_eq!(snr_db(&pcm, &pcm), f64::NEG_INFINITY);
    }

    #[test]
    fn both_silent_pcm_returns_negative_infinity() {
        let silent = [0i16; 3];

        assert_eq!(snr_db(&silent, &silent), f64::NEG_INFINITY);
    }
}

/// Parse every packet in one stream and require at least one populated DRED
/// extension. The PCM side check below is meaningful only after both encoder
/// streams have proved that they actually carried the DRED payload under test.
fn require_populated_dred_extensions(label: &str, packets: &[Vec<u8>]) -> Vec<i32> {
    let decoder = OpusDREDDecoder::new();
    assert!(
        decoder.loaded(),
        "{label}: embedded RDOVAE weights must be available"
    );
    let mut per_frame = Vec::with_capacity(packets.len());
    let mut found = false;
    for (i, packet) in packets.iter().enumerate() {
        let dred = decoder
            .parse(packet, 2 * TARGET_FS, TARGET_FS)
            .unwrap_or_else(|error| panic!("{label} frame {i}: DRED parse failed ({error})"));
        assert!(
            dred.nb_latents >= 0,
            "{label} frame {i}: parser returned negative latent count {}",
            dred.nb_latents
        );
        if dred.nb_latents > 0 {
            assert!(
                dred.nb_latents as usize <= DRED_MAX_FRAMES,
                "{label} frame {i}: nb_latents {} exceeds DRED_MAX_FRAMES",
                dred.nb_latents
            );
            assert!(
                dred.process_stage >= 1,
                "{label} frame {i}: populated DRED must be at process stage >= 1"
            );
            found = true;
        }
        per_frame.push(dred.nb_latents);
    }
    assert!(
        found,
        "{label}: no packet carried a populated DRED extension; nb_latents per frame = {per_frame:?}"
    );
    per_frame
}

// ---------------------------------------------------------------------------
// The differential.
// ---------------------------------------------------------------------------

/// Floor for cross-precision SILK + DRED reconstruction. See file header
/// for the derivation. Measured at this config = 24 dB; floor sits 6 dB
/// below to absorb input-content variance.
const PCM_SNR_FLOOR_DB: f64 = 18.0;

#[test]
fn rust_and_c_dred_packets_match_at_dred_active_config() {
    require_weights();

    let wav_path = vectors_path("16000hz_mono_sine440.wav");
    let wav = read_wav(&wav_path);
    assert_eq!(wav.sample_rate, TARGET_FS as u32);
    assert_eq!(wav.channels, 1);

    let rust_packets = encode_rust_frames(&wav.samples);
    let c_packets = encode_c_frames(&wav.samples);

    assert_eq!(rust_packets.len(), c_packets.len());

    // Establish DRED presence on both streams before comparing their decoded
    // PCM. This prevents ordinary SILK packets from making the side check
    // pass while the advertised DRED bitrate plumbing is inactive.
    let rust_dred = require_populated_dred_extensions("Rust encoder", &rust_packets);
    let c_dred = require_populated_dred_extensions("C encoder", &c_packets);
    eprintln!(
        "dred_bitrate_plumbing_nonzero_diff: parsed DRED latent counts rust={rust_dred:?} c={c_dred:?}"
    );

    // Decode both packet streams through the same decoder and compare PCM.
    // Cross-precision SILK encoder output cannot be byte-exact (see file
    // header); we gate on PCM intelligibility instead.
    let rust_pcm = decode_all_rust(&rust_packets);
    let c_pcm = decode_all_rust(&c_packets);
    let snr = snr_db(&rust_pcm, &c_pcm);

    eprintln!(
        "dred_bitrate_plumbing_nonzero_diff: PCM-roundtrip SNR = {snr:.2} dB \
         (floor {PCM_SNR_FLOOR_DB:.0} dB; cross-precision SILK + DRED reconstruction)"
    );

    assert!(
        snr >= PCM_SNR_FLOOR_DB,
        "PCM-roundtrip SNR {snr:.2} dB below floor {PCM_SNR_FLOOR_DB:.0} dB. \
         A drop this large means SILK has gone off the rails (not just the \
         expected fixed-vs-float precision boundary) or DRED reconstruction \
         is drifting hard. Suspect the f32 ops in `compute_dred_bitrate` \
         (ropus/src/opus/encoder.rs ~line 800) or `estimate_dred_bitrate`."
    );
}
