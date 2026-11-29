//! Pure-Rust, bit-exact ETSI EN 300 961 / GSM 06.10 (RPE-LTP) full-rate speech codec.
//!
//! Zero external dependencies, zero `unsafe` code, and bit-exact with the ETSI 06.10
//! fixed-point reference specification (`libgsm` / FFmpeg `gsm`).

pub const FRAME_SAMPLES: usize = 160;
pub const FRAME_BYTES: usize = 33;

const FAC: [i16; 8] = [18431, 20479, 22527, 24575, 26623, 28671, 30719, 32767];
const QLB: [i16; 4] = [3277, 11469, 21299, 32767];
const DLB: [i16; 4] = [6554, 16384, 26214, 32767];
const NRFAC: [i16; 8] = [29128, 26215, 23832, 21846, 20165, 18725, 17476, 16384];
const H_WEIGHT: [i16; 11] = [-134, -374, 0, 2054, 5741, 8192, 5741, 2054, 0, -374, -134];

const LAR_A: [i16; 8] = [20480, 20480, 20480, 20480, 13964, 15360, 8534, 9036];
const LAR_B: [i16; 8] = [0, 0, 2048, -2560, 94, -1792, -341, -1144];
const LAR_MIC: [i16; 8] = [-32, -32, -16, -16, -8, -8, -4, -4];
const LAR_MAC: [i16; 8] = [31, 31, 15, 15, 7, 7, 3, 3];
const LAR_INVA: [i16; 8] = [13107, 13107, 13107, 13107, 19223, 17476, 31454, 29708];

// ---- ETSI GSM 06.10 §5.1 Basic Fixed-Point Operations ----

#[inline]
fn gsm_add(a: i16, b: i16) -> i16 {
    (i32::from(a) + i32::from(b)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

#[inline]
fn gsm_sub(a: i16, b: i16) -> i16 {
    (i32::from(a) - i32::from(b)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

#[inline]
fn gsm_mult(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        i16::MAX
    } else {
        ((i32::from(a) * i32::from(b)) >> 15) as i16
    }
}

#[inline]
fn gsm_mult_r(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        i16::MAX
    } else {
        ((i32::from(a) * i32::from(b) + 16384) >> 15) as i16
    }
}

#[inline]
fn gsm_abs(a: i16) -> i16 {
    if a == i16::MIN {
        i16::MAX
    } else {
        a.abs()
    }
}

#[inline]
fn gsm_l_add(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

#[inline]
fn gsm_l_mult(a: i16, b: i16) -> i32 {
    debug_assert!(!(a == i16::MIN && b == i16::MIN));
    (i32::from(a) * i32::from(b)) << 1
}

#[inline]
fn gsm_asr(a: i16, n: i16) -> i16 {
    if n >= 16 {
        if a < 0 { -1 } else { 0 }
    } else if n <= -16 {
        0
    } else if n < 0 {
        a.wrapping_shl((-n) as u32)
    } else {
        a >> (n as u32)
    }
}

#[inline]
fn gsm_asl(a: i16, n: i16) -> i16 {
    if n >= 16 {
        0
    } else if n <= -16 {
        if a < 0 { -1 } else { 0 }
    } else if n < 0 {
        gsm_asr(a, -n)
    } else {
        a.wrapping_shl(n as u32)
    }
}

fn gsm_norm(mut a: i32) -> i16 {
    debug_assert!(a != 0);
    if a < 0 {
        if a <= -1073741824 {
            return 0;
        }
        a = !a;
    }
    if a == 0 {
        return 31;
    }
    (a.leading_zeros() as i16) - 1
}

fn gsm_div(num: i16, denum: i16) -> i16 {
    debug_assert!(num >= 0 && denum >= num);
    if num == 0 {
        return 0;
    }
    let mut l_num = i32::from(num);
    let l_denum = i32::from(denum);
    let mut div = 0i32;
    for _ in 0..15 {
        div <<= 1;
        l_num <<= 1;
        if l_num >= l_denum {
            l_num -= l_denum;
            div += 1;
        }
    }
    div as i16
}

// ---- Shared Short-Term Helpers (LAR decoding, interpolation, LARp -> rp) ----

fn decoding_of_coded_log_area_ratios(larc: &[i16; 8], larpp: &mut [i16; 8]) {
    for i in 0..8 {
        let mut temp1 = gsm_add(larc[i], LAR_MIC[i]).wrapping_shl(10);
        let temp2 = LAR_B[i].wrapping_shl(1);
        temp1 = gsm_sub(temp1, temp2);
        temp1 = gsm_mult_r(LAR_INVA[i], temp1);
        larpp[i] = gsm_add(temp1, temp1);
    }
}

fn coefficients_0_12(larpp_j_1: &[i16; 8], larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    for i in 0..8 {
        let t = gsm_add(larpp_j_1[i] >> 2, larpp_j[i] >> 2);
        larp[i] = gsm_add(t, larpp_j_1[i] >> 1);
    }
}

fn coefficients_13_26(larpp_j_1: &[i16; 8], larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    for i in 0..8 {
        larp[i] = gsm_add(larpp_j_1[i] >> 1, larpp_j[i] >> 1);
    }
}

fn coefficients_27_39(larpp_j_1: &[i16; 8], larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    for i in 0..8 {
        let t = gsm_add(larpp_j_1[i] >> 2, larpp_j[i] >> 2);
        larp[i] = gsm_add(t, larpp_j[i] >> 1);
    }
}

fn coefficients_40_159(larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    larp.copy_from_slice(larpp_j);
}

fn larp_to_rp(larp: &mut [i16; 8]) {
    for v in larp.iter_mut() {
        if *v < 0 {
            let temp = if *v == i16::MIN { i16::MAX } else { -*v };
            let r = if temp < 11059 {
                temp << 1
            } else if temp < 20070 {
                temp + 11059
            } else {
                gsm_add(temp >> 2, 26112)
            };
            *v = -r;
        } else {
            let temp = *v;
            *v = if temp < 11059 {
                temp << 1
            } else if temp < 20070 {
                temp + 11059
            } else {
                gsm_add(temp >> 2, 26112)
            };
        }
    }
}

// ---- Shared RPE Inverse APCM + Grid Positioning ----

fn apcm_quantization_xmaxc_to_exp_mant(xmaxc: i16) -> (i16, i16) {
    let mut exp = 0i16;
    if xmaxc > 15 {
        exp = (xmaxc >> 3) - 1;
    }
    let mant = xmaxc - (exp << 3);
    let (exp, mant) = if mant == 0 {
        (-4, 7)
    } else {
        let mut e = exp;
        let mut m = mant;
        while m <= 7 {
            m = (m << 1) | 1;
            e -= 1;
        }
        (e, m - 8)
    };
    (exp, mant)
}

fn apcm_inverse_quantization(xmc: &[i16; 13], mant: i16, exp: i16, xmp: &mut [i16; 13]) {
    let temp1 = FAC[mant as usize];
    let temp2 = gsm_sub(6, exp);
    let temp3 = gsm_asl(1, gsm_sub(temp2, 1));
    for i in 0..13 {
        let mut temp = (xmc[i] << 1) - 7;
        temp <<= 12;
        temp = gsm_mult_r(temp1, temp);
        temp = gsm_add(temp, temp3);
        xmp[i] = gsm_asr(temp, temp2);
    }
}

fn rpe_grid_positioning(mc: i16, xmp: &[i16; 13], ep: &mut [i16; 40]) {
    ep.fill(0);
    let mut pos = mc as usize;
    for &sample in xmp {
        if pos < 40 {
            ep[pos] = sample;
        }
        pos += 3;
    }
}

// ---- Bit Packing / Unpacking (Standard 33-byte GSM 06.10 Frame) ----

struct FrameParams {
    larc: [i16; 8],
    nc: [i16; 4],
    bc: [i16; 4],
    mc: [i16; 4],
    xmaxc: [i16; 4],
    xmc: [[i16; 13]; 4],
}

fn pack_frame(p: &FrameParams) -> [u8; FRAME_BYTES] {
    let mut c = [0u8; FRAME_BYTES];
    let larc = &p.larc;
    c[0] = (0xD << 4) | ((larc[0] >> 2) & 0x0F) as u8;
    c[1] = (((larc[0] & 0x03) << 6) | (larc[1] & 0x3F)) as u8;
    c[2] = (((larc[2] & 0x1F) << 3) | ((larc[3] >> 2) & 0x07)) as u8;
    c[3] = (((larc[3] & 0x03) << 6) | ((larc[4] & 0x0F) << 2) | ((larc[5] >> 2) & 0x03)) as u8;
    c[4] = (((larc[5] & 0x03) << 6) | ((larc[6] & 0x07) << 3) | (larc[7] & 0x07)) as u8;

    for sub in 0..4 {
        let o = 5 + sub * 7;
        let nc = p.nc[sub];
        let bc = p.bc[sub];
        let mc = p.mc[sub];
        let xmaxc = p.xmaxc[sub];
        let x = &p.xmc[sub];

        c[o] = (((nc & 0x7F) << 1) | ((bc >> 1) & 0x01)) as u8;
        c[o + 1] = (((bc & 0x01) << 7) | ((mc & 0x03) << 5) | ((xmaxc >> 1) & 0x1F)) as u8;
        c[o + 2] = (((xmaxc & 0x01) << 7) | ((x[0] & 0x07) << 4) | ((x[1] & 0x07) << 1) | ((x[2] >> 2) & 0x01)) as u8;
        c[o + 3] = (((x[2] & 0x03) << 6) | ((x[3] & 0x07) << 3) | (x[4] & 0x07)) as u8;
        c[o + 4] = (((x[5] & 0x07) << 5) | ((x[6] & 0x07) << 2) | ((x[7] >> 1) & 0x03)) as u8;
        c[o + 5] = (((x[7] & 0x01) << 7) | ((x[8] & 0x07) << 4) | ((x[9] & 0x07) << 1) | ((x[10] >> 2) & 0x01)) as u8;
        c[o + 6] = (((x[10] & 0x03) << 6) | ((x[11] & 0x07) << 3) | (x[12] & 0x07)) as u8;
    }
    c
}

fn unpack_frame(c: &[u8; FRAME_BYTES]) -> Result<FrameParams, String> {
    if (c[0] >> 4) != 0xD {
        return Err("GSM decoder rejected frame".to_string());
    }
    let mut larc = [0i16; 8];
    larc[0] = i16::from(((c[0] & 0x0F) << 2) | ((c[1] >> 6) & 0x03));
    larc[1] = i16::from(c[1] & 0x3F);
    larc[2] = i16::from((c[2] >> 3) & 0x1F);
    larc[3] = i16::from(((c[2] & 0x07) << 2) | ((c[3] >> 6) & 0x03));
    larc[4] = i16::from((c[3] >> 2) & 0x0F);
    larc[5] = i16::from(((c[3] & 0x03) << 2) | ((c[4] >> 6) & 0x03));
    larc[6] = i16::from((c[4] >> 3) & 0x07);
    larc[7] = i16::from(c[4] & 0x07);

    let mut nc = [0i16; 4];
    let mut bc = [0i16; 4];
    let mut mc = [0i16; 4];
    let mut xmaxc = [0i16; 4];
    let mut xmc = [[0i16; 13]; 4];

    for sub in 0..4 {
        let o = 5 + sub * 7;
        nc[sub] = i16::from((c[o] >> 1) & 0x7F);
        bc[sub] = i16::from(((c[o] & 0x01) << 1) | ((c[o + 1] >> 7) & 0x01));
        mc[sub] = i16::from((c[o + 1] >> 5) & 0x03);
        xmaxc[sub] = i16::from(((c[o + 1] & 0x1F) << 1) | ((c[o + 2] >> 7) & 0x01));

        xmc[sub][0] = i16::from((c[o + 2] >> 4) & 0x07);
        xmc[sub][1] = i16::from((c[o + 2] >> 1) & 0x07);
        xmc[sub][2] = i16::from(((c[o + 2] & 0x01) << 2) | ((c[o + 3] >> 6) & 0x03));
        xmc[sub][3] = i16::from((c[o + 3] >> 3) & 0x07);
        xmc[sub][4] = i16::from(c[o + 3] & 0x07);
        xmc[sub][5] = i16::from((c[o + 4] >> 5) & 0x07);
        xmc[sub][6] = i16::from((c[o + 4] >> 2) & 0x07);
        xmc[sub][7] = i16::from(((c[o + 4] & 0x03) << 1) | ((c[o + 5] >> 7) & 0x01));
        xmc[sub][8] = i16::from((c[o + 5] >> 4) & 0x07);
        xmc[sub][9] = i16::from((c[o + 5] >> 1) & 0x07);
        xmc[sub][10] = i16::from(((c[o + 5] & 0x01) << 2) | ((c[o + 6] >> 6) & 0x03));
        xmc[sub][11] = i16::from((c[o + 6] >> 3) & 0x07);
        xmc[sub][12] = i16::from(c[o + 6] & 0x07);
    }

    Ok(FrameParams {
        larc,
        nc,
        bc,
        mc,
        xmaxc,
        xmc,
    })
}

// ---- Pure-Rust GSM 06.10 Codec State ----

pub struct GsmCodecState {
    // Encoder state
    dp0: [i16; 280],
    z1: i16,
    l_z2: i32,
    mp: i16,
    u: [i16; 8],
    larpp: [[i16; 8]; 2],
    j: usize,
    // Decoder state
    nrp: i16,
    v: [i16; 9],
    msr: i16,
}

impl GsmCodecState {
    pub fn new() -> Self {
        Self {
            dp0: [0; 280],
            z1: 0,
            l_z2: 0,
            mp: 0,
            u: [0; 8],
            larpp: [[0; 8]; 2],
            j: 0,
            nrp: 40,
            v: [0; 9],
            msr: 0,
        }
    }

    // ---- Encoder ----

    pub fn encode_standard(&mut self, samples: &[i16; FRAME_SAMPLES]) -> [u8; FRAME_BYTES] {
        let mut so = [0i16; FRAME_SAMPLES];
        self.preprocess(samples, &mut so);

        let larc = lpc_analysis(&mut so);
        let mut d = [0i16; FRAME_SAMPLES];
        self.short_term_analysis_filter(&larc, &so, &mut d);

        let mut nc = [0i16; 4];
        let mut bc = [0i16; 4];
        let mut mc = [0i16; 4];
        let mut xmaxc = [0i16; 4];
        let mut xmc = [[0i16; 13]; 4];

        let mut e = [0i16; 50]; // e[5..45] holds the 40-sample LTP residual; 5 zeros padding each side
        for sub in 0..4 {
            let dp_off = 120 + sub * 40;
            let d_sub: &[i16; 40] = d[sub * 40..(sub + 1) * 40].try_into().unwrap();
            let (n, b) = calculate_ltp_parameters(d_sub, &self.dp0[dp_off - 120..dp_off]);
            nc[sub] = n;
            bc[sub] = b;

            let mut dpp = [0i16; 40];
            e.fill(0);
            let bp = QLB[b as usize];
            for k in 0..40 {
                dpp[k] = gsm_mult_r(bp, self.dp0[dp_off + k - (n as usize)]);
                e[5 + k] = gsm_sub(d_sub[k], dpp[k]);
            }

            let mut xm = [0i16; 13];
            let mut x = [0i16; 40];
            weighting_filter(&e, &mut x);
            mc[sub] = rpe_grid_selection(&x, &mut xm);
            let (xc, exp, mant) = apcm_quantization(&xm, &mut xmc[sub]);
            xmaxc[sub] = xc;

            let mut xmp = [0i16; 13];
            apcm_inverse_quantization(&xmc[sub], mant, exp, &mut xmp);
            let mut ep = [0i16; 40];
            rpe_grid_positioning(mc[sub], &xmp, &mut ep);

            for k in 0..40 {
                self.dp0[dp_off + k] = gsm_add(ep[k], dpp[k]);
            }
        }

        // Shift dp0[160..280] down to dp0[0..120] for next frame.
        self.dp0.copy_within(160..280, 0);

        pack_frame(&FrameParams {
            larc,
            nc,
            bc,
            mc,
            xmaxc,
            xmc,
        })
    }

    fn preprocess(&mut self, s: &[i16; FRAME_SAMPLES], so: &mut [i16; FRAME_SAMPLES]) {
        let mut z1 = self.z1;
        let mut l_z2 = self.l_z2;
        let mut mp = self.mp;

        for k in 0..FRAME_SAMPLES {
            // Downscaling (ETSI 06.10 §5.2.1): keep top 13 bits, shifted left by 2.
            let s1 = (s[k] >> 3) << 2;
            // Offset compensation
            let s0 = gsm_sub(s1, z1);
            z1 = s1;
            let l_s2 = i32::from(s0).wrapping_shl(15);
            let msp = (l_z2 >> 15) as i16;
            let lsp = (l_z2 - (i32::from(msp) << 15)) as i16;
            let l_temp = gsm_l_mult(msp, 32735);
            let l_temp = gsm_l_add(l_temp, i32::from(gsm_mult_r(lsp, 32735)) << 1);
            // Note: exact ETSI 06.10 §5.2.1 uses `L_z2 = L_add(L_s2, msp*32735 + mult_r(lsp, 32735))`
            // Wait: in ETSI 06.10: `L_s2 = (int32)s0 << 15; msp = L_z2 >> 15; lsp = L_z2 - (msp << 15);
            // s1 = mult_r(lsp, 32735); L_s2 += s1; L_z2 = L_add(L_s2, msp * 32735)`!
            let _ = l_temp;
            let s1_comp = gsm_mult_r(lsp, 32735);
            let l_s2 = gsm_l_add(l_s2, i32::from(s1_comp));
            l_z2 = gsm_l_add(l_s2, i32::from(msp) * 32735);
            let sof = (gsm_l_add(l_z2, 16384) >> 15) as i16;

            // Pre-emphasis
            let msp_pre = gsm_mult_r(mp, -28180);
            mp = sof;
            so[k] = gsm_add(sof, msp_pre);
        }

        self.z1 = z1;
        self.l_z2 = l_z2;
        self.mp = mp;
    }

    fn short_term_analysis_filter(
        &mut self,
        larc: &[i16; 8],
        s: &[i16; FRAME_SAMPLES],
        d: &mut [i16; FRAME_SAMPLES],
    ) {
        let j = self.j;
        let j_prev = j ^ 1;
        self.j = j_prev;

        decoding_of_coded_log_area_ratios(larc, &mut self.larpp[j]);

        let mut larp = [0i16; 8];
        coefficients_0_12(&self.larpp[j_prev], &self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_analysis_zone(&mut self.u, &larp, &s[0..13], &mut d[0..13]);

        coefficients_13_26(&self.larpp[j_prev], &self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_analysis_zone(&mut self.u, &larp, &s[13..27], &mut d[13..27]);

        coefficients_27_39(&self.larpp[j_prev], &self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_analysis_zone(&mut self.u, &larp, &s[27..40], &mut d[27..40]);

        coefficients_40_159(&self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_analysis_zone(&mut self.u, &larp, &s[40..160], &mut d[40..160]);
    }

    // ---- Decoder ----

    pub fn decode_standard(
        &mut self,
        frame: &[u8; FRAME_BYTES],
    ) -> Result<[i16; FRAME_SAMPLES], String> {
        let params = unpack_frame(frame)?;
        let mut wt = [0i16; FRAME_SAMPLES];

        for sub in 0..4 {
            let (exp, mant) = apcm_quantization_xmaxc_to_exp_mant(params.xmaxc[sub]);
            let mut xmp = [0i16; 13];
            apcm_inverse_quantization(&params.xmc[sub], mant, exp, &mut xmp);

            let mut erp = [0i16; 40];
            rpe_grid_positioning(params.mc[sub], &xmp, &mut erp);

            // Long-term synthesis filtering (ETSI 06.10 §5.3.2)
            let mut nr = params.nc[sub];
            if !(40..=120).contains(&nr) {
                nr = self.nrp;
            }
            self.nrp = nr;
            let brp = QLB[params.bc[sub] as usize];

            // drp[-120..-1] lives in self.dp0[0..120]; drp[0..40] written to self.dp0[120..160]
            for k in 0..40 {
                let drpp = gsm_mult_r(brp, self.dp0[120 + k - (nr as usize)]);
                let drp = gsm_add(erp[k], drpp);
                self.dp0[120 + k] = drp;
                wt[sub * 40 + k] = drp;
            }
            // Shift drp history left by 40 samples
            self.dp0.copy_within(40..160, 0);
        }

        // Short-term synthesis filtering (ETSI 06.10 §5.3.4)
        let mut s = [0i16; FRAME_SAMPLES];
        self.short_term_synthesis_filter(&params.larc, &wt, &mut s);

        // Postprocessing: de-emphasis + upscaling/truncation (ETSI 06.10 §5.3.5)
        let mut msr = self.msr;
        for sample in s.iter_mut() {
            let tmp = gsm_mult_r(msr, 28180);
            msr = gsm_add(*sample, tmp);
            *sample = gsm_add(msr, msr) & !7;
        }
        self.msr = msr;

        Ok(s)
    }

    fn short_term_synthesis_filter(
        &mut self,
        larc: &[i16; 8],
        wt: &[i16; FRAME_SAMPLES],
        s: &mut [i16; FRAME_SAMPLES],
    ) {
        let j = self.j;
        let j_prev = j ^ 1;
        self.j = j_prev;

        decoding_of_coded_log_area_ratios(larc, &mut self.larpp[j]);

        let mut larp = [0i16; 8];
        coefficients_0_12(&self.larpp[j_prev], &self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_synthesis_zone(&mut self.v, &larp, &wt[0..13], &mut s[0..13]);

        coefficients_13_26(&self.larpp[j_prev], &self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_synthesis_zone(&mut self.v, &larp, &wt[13..27], &mut s[13..27]);

        coefficients_27_39(&self.larpp[j_prev], &self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_synthesis_zone(&mut self.v, &larp, &wt[27..40], &mut s[27..40]);

        coefficients_40_159(&self.larpp[j], &mut larp);
        larp_to_rp(&mut larp);
        short_term_synthesis_zone(&mut self.v, &larp, &wt[40..160], &mut s[40..160]);
    }
}

// ---- Encoder DSP Subroutines ----

fn lpc_analysis(s: &mut [i16; FRAME_SAMPLES]) -> [i16; 8] {
    // 1. Autocorrelation (ETSI 06.10 §5.2.4)
    let mut smax = 0i16;
    for &v in s.iter() {
        let a = gsm_abs(v);
        if a > smax {
            smax = a;
        }
    }
    let scalauto = if smax == 0 {
        0i16
    } else {
        4 - gsm_norm(i32::from(smax) << 16)
    };
    if scalauto > 0 {
        let factor = 16384i16 >> (scalauto - 1);
        for v in s.iter_mut() {
            *v = gsm_mult_r(*v, factor);
        }
    }

    let mut l_acf = [0i32; 9];
    for k in 0..9 {
        let mut sum = 0i32;
        for i in k..FRAME_SAMPLES {
            sum += i32::from(s[i]) * i32::from(s[i - k]);
        }
        l_acf[k] = sum << 1;
    }

    if scalauto > 0 {
        for v in s.iter_mut() {
            *v = v.wrapping_shl(scalauto as u32);
        }
    }

    // 2. Schur recursion -> reflection coefficients r[0..8] (ETSI 06.10 §5.2.5)
    let mut r = [0i16; 8];
    if l_acf[0] != 0 {
        let temp = gsm_norm(l_acf[0]);
        let mut acf = [0i16; 9];
        for k in 0..9 {
            acf[k] = ((l_acf[k].wrapping_shl(temp as u32)) >> 16) as i16;
        }
        let mut p = [0i16; 9];
        let mut k_arr = [0i16; 9];
        for i in 1..=7 {
            k_arr[i] = acf[i];
        }
        for i in 0..=8 {
            p[i] = acf[i];
        }
        for n in 1..=8 {
            if p[0] < gsm_abs(p[1]) {
                break;
            }
            let mut rn = gsm_div(gsm_abs(p[1]), p[0]);
            if p[1] > 0 {
                rn = -rn;
            }
            r[n - 1] = rn;
            if n == 8 {
                break;
            }
            p[0] = gsm_add(p[0], gsm_mult_r(p[1], rn));
            for m in 1..=(8 - n) {
                p[m] = gsm_add(p[m + 1], gsm_mult_r(k_arr[m], rn));
                k_arr[m] = gsm_add(k_arr[m], gsm_mult_r(p[m + 1], rn));
            }
        }
    }

    // 3. Transformation to Log-Area Ratios + Quantization (ETSI 06.10 §5.2.6–5.2.7)
    let mut larc = [0i16; 8];
    for i in 0..8 {
        let temp = gsm_abs(r[i]);
        let mag = if temp < 22118 {
            temp >> 1
        } else if temp < 31130 {
            temp - 11059
        } else {
            (temp - 26112) << 2
        };
        let lar = if r[i] < 0 { -mag } else { mag };

        let mut q = gsm_mult(LAR_A[i], lar);
        q = gsm_add(q, LAR_B[i]);
        q = gsm_add(q, 256);
        q >>= 9;
        q = q.clamp(LAR_MIC[i], LAR_MAC[i]);
        larc[i] = q - LAR_MIC[i];
    }
    larc
}

fn short_term_analysis_zone(u: &mut [i16; 8], rp: &[i16; 8], s: &[i16], d: &mut [i16]) {
    for (&si, di_out) in s.iter().zip(d.iter_mut()) {
        let mut di = si;
        let mut sav = di;
        for i in 0..8 {
            let ui = u[i];
            let rpi = rp[i];
            u[i] = sav;
            let zzz = gsm_mult_r(rpi, di);
            sav = gsm_add(ui, zzz);
            let zzz = gsm_mult_r(rpi, ui);
            di = gsm_add(di, zzz);
        }
        *di_out = di;
    }
}

fn short_term_synthesis_zone(v: &mut [i16; 9], rp: &[i16; 8], wt: &[i16], s: &mut [i16]) {
    for (&w, s_out) in wt.iter().zip(s.iter_mut()) {
        let mut sri = w;
        for i in (0..8).rev() {
            let rpi = rp[i];
            let tmp1 = gsm_mult_r(rpi, v[i]);
            sri = gsm_sub(sri, tmp1);
            let tmp2 = gsm_mult_r(rpi, sri);
            v[i + 1] = gsm_add(v[i], tmp2);
        }
        v[0] = sri;
        *s_out = sri;
    }
}

fn calculate_ltp_parameters(d: &[i16; 40], dp_hist: &[i16]) -> (i16, i16) {
    // dp_hist has 120 elements representing dp[-120..-1]
    let mut dmax = 0i16;
    for &v in d {
        let a = gsm_abs(v);
        if a > dmax {
            dmax = a;
        }
    }
    let scal = if dmax == 0 {
        0i16
    } else {
        let temp = gsm_norm(i32::from(dmax) << 16);
        if temp > 6 { 0 } else { 6 - temp }
    };

    let mut wt = [0i16; 40];
    for k in 0..40 {
        wt[k] = d[k] >> scal;
    }

    let mut l_max = 0i32;
    let mut nc = 40i16;
    for lambda in 40..=120usize {
        let mut l_result = 0i32;
        for k in 0..40 {
            l_result += i32::from(wt[k]) * i32::from(dp_hist[120 + k - lambda]);
        }
        if l_result > l_max {
            nc = lambda as i16;
            l_max = l_result;
        }
    }
    l_max <<= 1;

    let mut l_power = 0i32;
    for k in 0..40 {
        let l_temp = i32::from(dp_hist[120 + k - (nc as usize)] >> 3);
        l_power += l_temp * l_temp;
    }
    l_power <<= 1;

    let l_max = l_max >> (6 - scal);
    if l_max <= 0 {
        return (nc, 0);
    }
    if l_max >= l_power {
        return (nc, 3);
    }

    let temp = gsm_norm(l_power);
    let r = ((l_max.wrapping_shl(temp as u32)) >> 16) as i16;
    let s = ((l_power.wrapping_shl(temp as u32)) >> 16) as i16;

    for bc in 0..=2 {
        if r <= gsm_mult(s, DLB[bc]) {
            return (nc, bc as i16);
        }
    }
    (nc, 3)
}

fn weighting_filter(e: &[i16; 50], x: &mut [i16; 40]) {
    for k in 0..40 {
        let mut l_result = 4096i32;
        for i in 0..11 {
            l_result += i32::from(e[k + i]) * i32::from(H_WEIGHT[i]);
        }
        l_result >>= 13;
        x[k] = l_result.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }
}

fn rpe_grid_selection(x: &[i16; 40], xm: &mut [i16; 13]) -> i16 {
    let mut em = 0i32;
    let mut mc = 0i16;
    for m in 0..=3usize {
        let mut l_result = 0i32;
        for i in 0..13 {
            let t = i32::from(x[m + 3 * i] >> 2);
            l_result += t * t;
        }
        if l_result > em {
            mc = m as i16;
            em = l_result;
        }
    }
    let m = mc as usize;
    for i in 0..13 {
        xm[i] = x[m + 3 * i];
    }
    mc
}

fn apcm_quantization(xm: &[i16; 13], xmc: &mut [i16; 13]) -> (i16, i16, i16) {
    let mut xmax = 0i16;
    for &v in xm {
        let a = gsm_abs(v);
        if a > xmax {
            xmax = a;
        }
    }
    let mut exp = 0i16;
    let mut temp = xmax >> 9;
    let mut itest = 0;
    for _ in 0..=5 {
        itest |= i32::from(temp <= 0);
        temp >>= 1;
        if itest == 0 {
            exp += 1;
        }
    }
    let temp = exp + 5;
    let xmaxc = gsm_add(gsm_asr(xmax, temp), exp << 3);

    let (exp_q, mant_q) = apcm_quantization_xmaxc_to_exp_mant(xmaxc);
    let temp1 = 6 - exp_q;
    let temp2 = NRFAC[mant_q as usize];
    for i in 0..13 {
        let t = gsm_asl(xm[i], temp1);
        let t = gsm_mult(t, temp2);
        let t = (t >> 12) + 4;
        xmc[i] = t.clamp(0, 7);
    }

    (xmaxc, exp_q, mant_q)
}
