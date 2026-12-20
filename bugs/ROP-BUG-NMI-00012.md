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
