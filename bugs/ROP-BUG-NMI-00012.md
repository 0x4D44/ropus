# ROP-BUG-NMI-00012 — Codec hot paths heap-allocate every frame (CELT, SILK decode, Opus decode transitions)

- **State:** Open
- **Priority:** Could
- **Severity:** Low
- **Area:** celt,silk,opus
- **Raised:** 2026-12-20T12:53:55Z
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
- **State history:** Open (2026-12-20T12:53:55Z, raised via `deltic bugs new --land` model=claude-opus-5-5@medium)

## Observation

Found by code review (2026-12-20, CR pass across ropus/); confirmed by reading the Rust and the pinned C reference (788cc89c). Not run.

C uses stack ALLOC or pointers; Rust allocates on every frame:
- bands.rs:1038-1044 quant_partition next_lowband2 = lb[nu..].to_vec() (once per recursive split with a lowband); :1785, :1803 quant_all_bands Some(_norm[off..off+n].to_vec()) per band (twice in dual stereo); :1564/:1567 special_hybrid_folding to_vec.
- quant_bands.rs:444-445, :479 quant_coarse_energy vec! buffers per frame.
- mdct.rs:217 clt_mdct_backward builds a Vec<KissFftCpx> per call (16 calls per stereo 20 ms transient frame).
- pitch.rs:457-459, :585 pitch_search / remove_doubling Vecs; lpc.rs:133, :229, :298, :305 celt_autocorr / celt_fir / celt_iir Vecs.
Effect: output is bit-exact; this costs allocator traffic on a real-time path (roughly 20+ allocations per decoded CELT frame) and blocks no-alloc use.
Fix: borrow slices (next_lowband2 = &lb[nu..]; the empty branch is unreachable since lb.len() >= 2*nu), and use fixed stack arrays sized by mode constants (max band N, 480-point FFT, CELT_LPC_ORDER, max pitch).

More instances found by the same review (same cause: C stack ALLOC/VLA became a per-call Vec):
- celt/encoder.rs:2354 pcm_as_i32 per frame; :1780 pre Vec<Vec>, :1823 pitch_buf and out_seg/out_seg2 in run_prefilter per frame.
- celt/decoder.rs:355 scratch per frame at 8/12/16/24 kHz output; per lost frame x, _exc, ac, fir_tmp, iir_input, win_slice, lp_pitch_buf, ch_bufs.
- silk/decoder.rs:2318 pulses, :2699 samples_out1_tmp, resampler resampled/delay_copy, :913-916 s_lpc_q14/s_ltp/s_ltp_q15, :935 dec_ctrl.clone(), :959 res_q14 per subframe, plc_rand_offset exc_buf (about 10 allocations per 20 ms frame).
- opus/decoder.rs: every CELT->SILK/hybrid switch calls silk_dec.init(), which rebuilds channel states via SilkDecoderState::new() -> try_new().expect(..) (silk/decoder.rs:333-334), so decode and reset() can panic under allocation failure (abort across the capi FFI); transition/redundancy/short-PLC scratch at :841, :861, :1006, :1026, :1128, :1149, :1170, :1182; decode24 allocates a Vec per call (:1435) while decode_float reuses scratch.
Fix: in-place SilkDecoder reset; scratch buffers held in the decoder/encoder state or fixed stack arrays.

Evidence fingerprint: `manual:v1:codec-hot-paths-heap-allocate-every-frame-celt--3d117d1055690821`


## Fix

<unfixed — raised only>

## Notes

- 2026-12-20 (gap CR pass, claude-opus-5-5): SILK encoder instances. silk/encoder.rs:4212 in silk_noise_shape_quantizer_del_dec's per-sample loop, each state replacement does `let saved: Vec<i32> = dst.s_lpc_q14[..i].to_vec();` (C does one partial memcpy from offset i): up to 320 allocations per 20 ms 16 kHz frame at complexity >= 2. Also per frame/subframe: :4293-4295, :4396, :4530-4532, :4579 (s_ltp_q15, s_ltp, x_sc_q10, ps_del_dec, xq_src to_vec), :2216, :2223, :2229-2230, :2291-2292 (six Vecs per NLSF encode), :2991, :2995-2996 (three per silk_encode_pulses). Fix: copy only the tail fields in place; fixed MAX_* stack arrays or encoder-held scratch.

- 2026-12-20 (gap CR pass, claude-opus-5-5): SILK encoder analysis kernels and resampler. silk/encoder.rs:4656 silk_autocorr builds a Vec<i32> then celt_autocorr copies again; :4942 residual_energy_fix lpc_res Vec; ~:5000 residual_energy16_covar cn Vec; silk/common.rs:781 down2_3 vec![0i32; 484]; silk/decoder.rs:2033 and :2106 down_fir / iir_fir buf Vec (run per frame by encoder and decoder). C uses stack ALLOC/VLA.

- 2026-12-20 (gap CR pass, claude-opus-5-5): DNN instances. dnn/fargan.rs:650, :667, :699, :722, :748 (per subframe); dnn/core.rs:632-633 (every GRU call), :670/:683 (GLU), :736/:767 (conv1d), :1310-1352 (adaconv, 9 Vecs per frame), :1440-1489 (adacomb), :1569-1592 (adashape). About 60 heap allocations per 10 ms FARGAN frame on the neural PLC / DRED decode path. C uses fixed stack arrays.

- 2026-12-20 (gap CR pass, claude-opus-5-5): Opus encoder frame core. opus/encoder.rs:2776 vec![0i16; pcm_buf_len] every frame; :3480 dummy_buf vec (up to 1276 bytes) every CELT/hybrid frame; :2840 pcm_f32 Vec per frame with DRED on; :3400 redundancy_frame; :3066/:3089 window and delay_buffer .to_vec() on SILK prefill. C: stack ALLOC (opus_encoder.c:1966, :2297).
- 2026-12-20 (lead, claude-opus-5-5): measured before deciding (Arthur: fix only if it shows). `ropus-compare bench` on trunk 5b39f69, release, 10 iters of 1 s, CBR 64 kb/s, complexity 10: 48 kHz stereo noise: Rust encode 7.02 ms vs C 6.58 ms (1.07x slower), decode 2.23 vs 3.25 ms (1.46x faster); 16 kHz mono noise: encode 4.25 vs 3.94 ms (1.08x slower), decode 1.12 vs 1.04 ms (1.07x slower). No measurable case for the refactor on speed; parked. Still relevant for hard real-time callers that forbid allocation on the audio thread.
