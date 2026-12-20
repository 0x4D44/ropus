#![cfg(not(no_reference))]
//! Differential tests against the C reference for small parity fixes
//! (ROP-BUG-NMI-00032). Each case calls the C and Rust function with
//! the same inputs and requires bit-identical outputs.

use ropus::silk::encoder::{silk_nlsf_encode, silk_nlsf_vq_weights_laroia};
use ropus::silk::tables::{SILK_NLSF_CB_NB_MB, SILK_NLSF_CB_WB};
use std::os::raw::c_int;

/// Opaque stand-in for C `silk_NLSF_CB_struct`; only its address is used.
#[repr(C)]
struct CNlsfCb {
    _opaque: [u8; 0],
}

#[link(name = "opus_ref", kind = "static")]
unsafe extern "C" {
    static silk_NLSF_CB_WB: CNlsfCb;
    static silk_NLSF_CB_NB_MB: CNlsfCb;
    fn silk_NLSF_encode(
        nlsf_indices: *mut i8,
        nlsf_q15: *mut i16,
        cb: *const CNlsfCb,
        w_q2: *const i16,
        nlsf_mu_q20: c_int,
        n_survivors: c_int,
        signal_type: c_int,
    ) -> i32;
}

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
}

/// ROP-BUG-NMI-00032: C `silk_NLSF_encode` sorts RD_Q25 in place and returns
/// the minimum RD; the return value must match C, not survivor 0's RD.
#[test]
fn nlsf_encode_returns_min_rd_like_c() {
    let mut rng = Lcg(0x00C0_FFEE);
    let mut nonzero_stage1 = 0;
    for case in 0..2000 {
        let wb = case % 2 == 0;
        let order = if wb { 16 } else { 10 };
        let (rcb, ccb) = if wb {
            (&SILK_NLSF_CB_WB, &raw const silk_NLSF_CB_WB)
        } else {
            (&SILK_NLSF_CB_NB_MB, &raw const silk_NLSF_CB_NB_MB)
        };
        // Random strictly increasing NLSFs in (0, 32768).
        let mut nlsf = [0i16; 16];
        let mut v: Vec<i32> = (0..order)
            .map(|_| 200 + (rng.next() % 32300) as i32)
            .collect();
        v.sort_unstable();
        for i in 0..order {
            nlsf[i] = (v[i] + 40 * i as i32).min(32700) as i16;
        }
        let mut w = [0i16; 16];
        silk_nlsf_vq_weights_laroia(&mut w, &nlsf, order);
        let mu = 1000 + (rng.next() % 20000) as i32;
        let n_surv = 2 + (rng.next() % 15) as i32;
        let signal_type = (rng.next() % 3) as i32;

        let (mut r_idx, mut c_idx) = ([0i8; 17], [0i8; 17]);
        let (mut r_nlsf, mut c_nlsf) = (nlsf, nlsf);
        let r_rd = silk_nlsf_encode(&mut r_idx, &mut r_nlsf, rcb, &w, mu, n_surv, signal_type);
        let c_rd = unsafe {
            silk_NLSF_encode(
                c_idx.as_mut_ptr(),
                c_nlsf.as_mut_ptr(),
                ccb,
                w.as_ptr(),
                mu,
                n_surv,
                signal_type,
            )
        };
        assert_eq!(r_idx, c_idx, "case {case}: indices differ");
        assert_eq!(r_nlsf, c_nlsf, "case {case}: quantised NLSFs differ");
        assert_eq!(
            r_rd, c_rd,
            "case {case}: returned RD_Q25 differs (Rust {r_rd}, C {c_rd})"
        );
        if r_idx[0] != 0 {
            nonzero_stage1 += 1;
        }
    }
    assert!(
        nonzero_stage1 > 0,
        "no case chose a non-zero stage-1 codevector"
    );
}
