// 読み手の 1 つの形: 6 層 / 24 層混合 2/4-bit（enc.kind = "g6" / "g24m"）を AVX2 int8 (vpmaddubsw, K=64) / portable int8 で推論する。
// 行（トークン）を 2 つに分けて rayon::join で 2 スレッドに配る（注意は、鍵と値は全部の行、出力の行だけを分ける）。
// ZEIBAN_FP32=1 で FP32 参照経路、ZEIBAN_PORTABLE=1 で portable int8 経路、既定で AVX2 int8 経路を実行する。
#[cfg(target_arch = "aarch64")]
use crate::enc::neon_on;
use crate::enc::{avx_on, D};
use crate::Bundle;
use anyhow::{bail, Context, Result};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

const H: usize = 512;
const HEADS: usize = 4;
const FF: usize = 2048;
const STATE: usize = 768;
const EPS: f32 = 1e-6;
const MAX_LEN: usize = 256;
const KGRP: usize = 64;

fn fp32_mode() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static FP32: OnceLock<bool> = OnceLock::new();
        *FP32.get_or_init(|| std::env::var_os("ZEIBAN_FP32").is_some())
    }
}

// 4-bit block16 [out / 16][inp][8]
pub struct P4 {
    inp: usize,
    blocks: usize,
    p: &'static [u8],
    s: &'static [f32],
}

impl P4 {
    fn load(b: &'static Bundle, name: &str, out: usize, inp: usize) -> Result<Self> {
        let (p, s) = (b.get::<u8>(name)?, b.get::<f32>(&format!("{name}.s"))?);
        if p.len() != out * inp / 2 || s.len() != out || out % 16 != 0 {
            bail!("{name}: P4 形が [{out}, {inp}] でない");
        }
        Ok(Self { inp, blocks: out / 16, p, s })
    }
}

// 2-bit block16 [out / 16][inp][4]
pub struct P2 {
    inp: usize,
    blocks: usize,
    p: &'static [u8],
    s: &'static [f32],
}

impl P2 {
    fn load(b: &'static Bundle, name: &str, out: usize, inp: usize) -> Result<Self> {
        let (p, s) = (b.get::<u8>(name)?, b.get::<f32>(&format!("{name}.s"))?);
        if p.len() != out * inp / 4 || s.len() != out || out % 16 != 0 {
            bail!("{name}: P2 形が [{out}, {inp}] でない");
        }
        Ok(Self { inp, blocks: out / 16, p, s })
    }
}

// k128_v1 2-bit SEQ: [out][inp / 128][32]
pub struct P2K {
    out: usize,
    inp: usize,
    p: &'static [u8],
    s: &'static [f32],
}

impl P2K {
    fn load(b: &'static Bundle, name: &str, out: usize, inp: usize) -> Result<Self> {
        let (p, s) = (b.get::<u8>(name)?, b.get::<f32>(&format!("{name}.s"))?);
        if p.len() != out * inp / 4 || s.len() != out || out % 4 != 0 || inp % 128 != 0 {
            bail!("{name}: P2K 形が [{out}, {inp}] でない");
        }
        Ok(Self { out, inp, p, s })
    }
}

// k128_v1 4-bit: [out][inp / 64][32]
pub struct P4K<'a> {
    out: usize,
    inp: usize,
    p: &'a [u8],
    s: &'a [f32],
}

impl<'a> P4K<'a> {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(out: usize, inp: usize, p: &'a [u8], s: &'a [f32]) -> Self {
        assert!(p.len() == out * inp / 2 && s.len() == out && out % 4 == 0 && inp % 64 == 0, "P4K の形が [{out}, {inp}] でない");
        Self { out, inp, p, s }
    }
}

impl P4K<'static> {
    fn load(b: &'static Bundle, name: &str, out: usize, inp: usize) -> Result<Self> {
        let (p, s) = (b.get::<u8>(name)?, b.get::<f32>(&format!("{name}.s"))?);
        if p.len() != out * inp / 2 || s.len() != out || out % 4 != 0 || inp % 64 != 0 {
            bail!("{name}: P4K 形が [{out}, {inp}] でない");
        }
        Ok(Self { out, inp, p, s })
    }
}

pub enum Mat {
    Q4(P4),
    Q2(P2),
    Q4K(P4K<'static>),
    Q2K(P2K),
}

impl Mat {
    fn load(b: &'static Bundle, name: &str, out: usize, inp: usize, bits: usize, k128: bool) -> Result<Self> {
        match (bits, k128) {
            (4, false) => Ok(Self::Q4(P4::load(b, name, out, inp)?)),
            (2, false) => Ok(Self::Q2(P2::load(b, name, out, inp)?)),
            (4, true) => Ok(Self::Q4K(P4K::load(b, name, out, inp)?)),
            (2, true) => Ok(Self::Q2K(P2K::load(b, name, out, inp)?)),
            _ => bail!("{name}: 非対応ビット幅 {bits}"),
        }
    }
}

pub struct QuantX {
    pub n: usize,
    pub inp: usize,
    pub groups: usize,
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub sum: Vec<i32>,
}

macro_rules! kernels {
    ($($(#[$m:meta])* $v:vis fn $f:ident($($a:ident: $t:ty),*) $(-> $ret:ty)?;)*) => {$(
        $(#[$m])*
        $v fn $f($($a: $t),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if avx_on() {
                // SAFETY: avx_on は CPU に AVX2 と FMA があるときだけ真
                return unsafe { avx::$f($($a),*) };
            }
            #[cfg(target_arch = "aarch64")]
            if neon_on() {
                // SAFETY: aarch64 では NEON はいつも在る
                return unsafe { neon::$f($($a),*) };
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            // SAFETY: simd128 命令セット有効時のみコンパイルされる
            return unsafe { wasm_simd::$f($($a),*) };
            #[allow(unreachable_code)]
            portable::$f($($a),*)
        }
    )*};
}

kernels! {
    pub fn quantize_x_k64(x: &[f32], n: usize, inp: usize) -> QuantX;
    fn linear4(p: &P4, x: &[f32], n: usize, y: &mut [f32]);
    fn linear2(p: &P2, x: &[f32], n: usize, y: &mut [f32]);
    fn linear2_q8(p: &P2K, x: &QuantX, y: &mut [f32]);
    pub fn linear4_q8(p: &P4K, rows: usize, x: &QuantX, y: &mut [f32]);
    fn linear2_k_fp32(p: &P2K, x: &[f32], n: usize, y: &mut [f32]);
    fn linear4_k_fp32(p: &P4K, rows: usize, x: &[f32], n: usize, y: &mut [f32]);
    fn rms(x: &[f32], w: &[f32], dim: usize, out: &mut [f32]);
    pub fn gelu_mul(a: &[f32], b: &[f32], out: &mut [f32]);
    fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, hd: usize, kv: usize, from: usize, out: &mut [f32]);
    pub fn dots4(q: &[f32], node: &[u8], out: &mut [f32]);
}

#[inline]
fn linear_mat_q8(m: &Mat, qx: Option<&QuantX>, x_fp: &[f32], n: usize, y: &mut [f32]) {
    match m {
        Mat::Q4(p) => linear4(p, x_fp, n, y),
        Mat::Q2(p) => linear2(p, x_fp, n, y),
        Mat::Q4K(p) => {
            if fp32_mode() {
                linear4_k_fp32(p, p.out, x_fp, n, y);
            } else {
                linear4_q8(p, p.out, qx.expect("QuantX"), y);
            }
        }
        Mat::Q2K(p) => {
            if fp32_mode() {
                linear2_k_fp32(p, x_fp, n, y);
            } else {
                linear2_q8(p, qx.expect("QuantX"), y);
            }
        }
    }
}

#[inline]
fn linear_mat(m: &Mat, x: &[f32], n: usize, y: &mut [f32]) {
    let qx = match (m, fp32_mode()) {
        (Mat::Q2K(p), false) => Some(quantize_x_k64(x, n, p.inp)),
        (Mat::Q4K(p), false) => Some(quantize_x_k64(x, n, p.inp)),
        _ => None,
    };
    linear_mat_q8(m, qx.as_ref(), x, n, y);
}

mod portable {
    use super::{QuantX, EPS, HEADS, KGRP, P2, P2K, P4, P4K};

    pub fn quantize_x_k64(x: &[f32], n: usize, inp: usize) -> QuantX {
        assert!(x.len() == n * inp && inp % KGRP == 0);
        let groups = inp / KGRP;
        let mut q = vec![0i8; n * inp];
        let mut scale = vec![0f32; n * groups];
        let mut sum = vec![0i32; n * groups];
        for r in 0..n {
            let xr = &x[r * inp..][..inp];
            let qr = &mut q[r * inp..][..inp];
            for g in 0..groups {
                let src = &xr[g * KGRP..][..KGRP];
                let dst = &mut qr[g * KGRP..][..KGRP];
                let mut amax = 0f32;
                for &v in src {
                    amax = amax.max(v.abs());
                }
                let sc = (amax / 127.0).max(1e-12);
                let inv = 1.0 / sc;
                let mut acc = 0i32;
                for j in 0..KGRP {
                    let qi = (src[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    dst[j] = qi;
                    acc += qi as i32;
                }
                scale[r * groups + g] = sc;
                sum[r * groups + g] = acc;
            }
        }
        QuantX { n, inp, groups, q, scale, sum }
    }

    fn hsum(s: [f32; 8]) -> f32 {
        ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut s = [0f32; 8];
        for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
            for j in 0..8 {
                s[j] += x[j] * y[j];
            }
        }
        hsum(s)
    }

    #[inline]
    pub fn w16(b: &[u8]) -> [f32; 16] {
        const M: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let v = u64::from_le_bytes(b[..8].try_into().unwrap());
        let (lo, hi) = ((v & M).to_le_bytes(), ((v >> 4) & M).to_le_bytes());
        let mut w = [0f32; 16];
        for j in 0..8 {
            w[2 * j] = lo[j] as f32 - 8.0;
            w[2 * j + 1] = hi[j] as f32 - 8.0;
        }
        w
    }

    #[inline]
    pub fn w16_p2(b: &[u8]) -> [f32; 16] {
        let mut w = [0f32; 16];
        for j in 0..4 {
            let x = b[j];
            w[4 * j] = ((x & 3) as i8 * 2 - 3) as f32;
            w[4 * j + 1] = (((x >> 2) & 3) as i8 * 2 - 3) as f32;
            w[4 * j + 2] = (((x >> 4) & 3) as i8 * 2 - 3) as f32;
            w[4 * j + 3] = (((x >> 6) & 3) as i8 * 2 - 3) as f32;
        }
        w
    }

    const MC: usize = 48;
    const RN: usize = 2;

    #[inline]
    fn kern<const R: usize>(wf: &[f32], x: &[f32], inp: usize, s: &[f32], y: &mut [f32], out: usize) {
        let mut a = [[0f32; 16]; R];
        for (l, w) in wf.chunks_exact(16).enumerate() {
            for r in 0..R {
                let xv = x[r * inp + l];
                for c in 0..16 {
                    a[r][c] += xv * w[c];
                }
            }
        }
        for r in 0..R {
            for (c, yv) in y[r * out..][..16].iter_mut().enumerate() {
                *yv += a[r][c] * s[c];
            }
        }
    }

    fn linear_blocked<const BPC: usize>(raw: &[u8], scales: &[f32], blocks: usize, inp: usize, x: &[f32], n: usize, y: &mut [f32], unpack: fn(&[u8]) -> [f32; 16]) {
        let out = blocks * 16;
        assert!(x.len() == n * inp && y.len() == n * out);
        let mut wf = vec![0f32; inp * 16];
        for r0 in (0..n).step_by(MC) {
            let r1 = (r0 + MC).min(n);
            for (b, w) in raw.chunks_exact(inp * BPC).enumerate() {
                for (dst, wl) in wf.chunks_exact_mut(16).zip(w.chunks_exact(BPC)) {
                    dst.copy_from_slice(&unpack(wl));
                }
                let s = &scales[b * 16..][..16];
                let mut r = r0;
                while r + RN <= r1 {
                    kern::<RN>(&wf, &x[r * inp..], inp, s, &mut y[r * out + b * 16..], out);
                    r += RN;
                }
                while r < r1 {
                    kern::<1>(&wf, &x[r * inp..], inp, s, &mut y[r * out + b * 16..], out);
                    r += 1;
                }
            }
        }
    }

    pub fn linear4(p: &P4, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<8>(p.p, p.s, p.blocks, p.inp, x, n, y, w16);
    }

    pub fn linear2(p: &P2, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<4>(p.p, p.s, p.blocks, p.inp, x, n, y, w16_p2);
    }

    pub fn linear2_q8(p: &P2K, x: &QuantX, y: &mut [f32]) {
        let (n, inp, out, groups) = (x.n, p.inp, p.out, x.groups);
        assert!(inp == x.inp && y.len() == n * out);
        let blocks128 = inp / 128;
        for r in 0..n {
            let xr = &x.q[r * inp..][..inp];
            for c in 0..out {
                let wr = &p.p[c * blocks128 * 32..][..blocks128 * 32];
                let mut f_acc = 0f32;
                for b in 0..blocks128 {
                    let wb = &wr[b * 32..][..32];
                    let xb = &xr[b * 128..][..128];
                    for h in 0..2 {
                        let mut dot = 0i32;
                        for s in 0..2 {
                            let sh = 2 * (h * 2 + s);
                            let xc = &xb[(h * 2 + s) * 32..][..32];
                            for j in 0..32 {
                                dot += (((wb[j] >> sh) & 3) as i32) * (xc[j] as i32);
                            }
                        }
                        let gi = r * groups + b * 2 + h;
                        f_acc += ((2 * dot - 3 * x.sum[gi]) as f32) * x.scale[gi];
                    }
                }
                y[r * out + c] += f_acc * p.s[c];
            }
        }
    }

    pub fn linear4_q8(p: &P4K, rows: usize, x: &QuantX, y: &mut [f32]) {
        let (n, inp, groups) = (x.n, p.inp, x.groups);
        assert!(inp == x.inp && rows <= p.out && y.len() == n * rows);
        let row_bytes = inp / 2;
        for r in 0..n {
            let xr = &x.q[r * inp..][..inp];
            for c in 0..rows {
                let wr = &p.p[c * row_bytes..][..row_bytes];
                let mut f_acc = 0f32;
                for g in 0..groups {
                    let wh = &wr[g * 32..][..32];
                    let x0 = &xr[g * KGRP..][..32];
                    let x1 = &xr[g * KGRP + 32..][..32];
                    let mut dot = 0i32;
                    for j in 0..32 {
                        let u0 = (wh[j] & 15) as i32;
                        let u1 = (wh[j] >> 4) as i32;
                        dot += u0 * (x0[j] as i32) + u1 * (x1[j] as i32);
                    }
                    let gi = r * groups + g;
                    f_acc += ((dot - 8 * x.sum[gi]) as f32) * x.scale[gi];
                }
                y[r * rows + c] += f_acc * p.s[c];
            }
        }
    }

    pub fn linear2_k_fp32(p: &P2K, x: &[f32], n: usize, y: &mut [f32]) {
        let (inp, out, blocks128) = (p.inp, p.out, p.inp / 128);
        assert!(x.len() == n * inp && y.len() == n * out);
        for r in 0..n {
            let xr = &x[r * inp..][..inp];
            for c in 0..out {
                let wr = &p.p[c * blocks128 * 32..][..blocks128 * 32];
                let mut acc = 0f32;
                for b in 0..blocks128 {
                    let wg = &wr[b * 32..][..32];
                    let xg = &xr[b * 128..][..128];
                    for s in 0..4 {
                        let sh = 2 * s;
                        let xc = &xg[s * 32..][..32];
                        for j in 0..32 {
                            let w = (((wg[j] >> sh) & 3) as i8 * 2 - 3) as f32;
                            acc += xc[j] * w;
                        }
                    }
                }
                y[r * out + c] += acc * p.s[c];
            }
        }
    }

    pub fn linear4_k_fp32(p: &P4K, rows: usize, x: &[f32], n: usize, y: &mut [f32]) {
        let (inp, row_bytes) = (p.inp, p.inp / 2);
        assert!(x.len() == n * inp && rows <= p.out && y.len() == n * rows);
        let halves = inp / 64;
        for r in 0..n {
            let xr = &x[r * inp..][..inp];
            for c in 0..rows {
                let wr = &p.p[c * row_bytes..][..row_bytes];
                let mut acc = 0f32;
                for h in 0..halves {
                    let wh = &wr[h * 32..][..32];
                    let x0 = &xr[h * 64..][..32];
                    let x1 = &xr[h * 64 + 32..][..32];
                    for j in 0..32 {
                        let w0 = ((wh[j] & 15) as i8 - 8) as f32;
                        let w1 = ((wh[j] >> 4) as i8 - 8) as f32;
                        acc += x0[j] * w0 + x1[j] * w1;
                    }
                }
                y[r * rows + c] += acc * p.s[c];
            }
        }
    }

    pub fn rms(x: &[f32], w: &[f32], dim: usize, out: &mut [f32]) {
        assert!(x.len() == out.len() && x.len() % dim == 0 && (w.is_empty() || w.len() == dim));
        for (r, y) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let sc = 1.0 / (dot(r, r) / dim as f32 + EPS).sqrt();
            if w.is_empty() {
                for (a, yv) in r.iter().zip(y) {
                    *yv = a * sc;
                }
            } else {
                for ((a, wv), yv) in r.iter().zip(w).zip(y) {
                    *yv = a * sc * wv;
                }
            }
        }
    }

    pub fn gelu(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
    }

    pub fn gelu_mul(a: &[f32], b: &[f32], out: &mut [f32]) {
        for ((x, y), o) in a.iter().zip(b).zip(out) {
            *o = gelu(*x) * y;
        }
    }

    pub fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, hd: usize, kv: usize, from: usize, out: &mut [f32]) {
        let mut buf = vec![0f32; n];
        for (r, o) in out.chunks_exact_mut(HEADS * hd).enumerate() {
            let i = from + r;
            for h in 0..HEADS {
                let g = h / (HEADS / kv);
                let (kh, vh) = (&k[g * n * hd..][..n * hd], &v[g * n * hd..][..n * hd]);
                let qi = &q[(h * n + i) * hd..][..hd];
                for (sj, kj) in buf.iter_mut().zip(kh.chunks_exact(hd)) {
                    *sj = dot(qi, kj);
                }
                let max = buf.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let mut sum = 0f32;
                for sj in buf.iter_mut() {
                    *sj = (*sj - max).exp();
                    sum += *sj;
                }
                let isum = 1.0 / sum;
                let acc = &mut o[h * hd..][..hd];
                acc.fill(0.0);
                for (sj, vj) in buf.iter().zip(vh.chunks_exact(hd)) {
                    let p = sj * isum;
                    if p > 0.0 {
                        for (a, x) in acc.iter_mut().zip(vj) {
                            *a += p * x;
                        }
                    }
                }
            }
        }
    }

    pub fn dots4(q: &[f32], node: &[u8], out: &mut [f32]) {
        let d = q.len();
        assert!(d % 16 == 0 && node.len() == out.len() * d / 2);
        for (r, o) in node.chunks_exact(d / 2).zip(out) {
            let mut s = [0f32; 16];
            for (x, y) in q.chunks_exact(16).zip(r.chunks_exact(8)) {
                let w = w16(y);
                for j in 0..16 {
                    s[j] += x[j] * w[j];
                }
            }
            *o = hsum([s[0] + s[8], s[1] + s[9], s[2] + s[10], s[3] + s[11], s[4] + s[12], s[5] + s[13], s[6] + s[14], s[7] + s[15]]);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd {
    use super::{QuantX, EPS, HEADS, KGRP, P2, P2K, P4, P4K};
    use core::arch::wasm32::*;

    #[inline]
    unsafe fn hsum_f32x4(v: v128) -> f32 {
        let hi = i32x4_shuffle::<2, 3, 2, 3>(v, v);
        let s = f32x4_add(v, hi);
        let lo = i32x4_shuffle::<1, 1, 1, 1>(s, s);
        f32x4_extract_lane::<0>(f32x4_add(s, lo))
    }

    #[inline]
    unsafe fn hsum4_i32x4(a0: v128, a1: v128, a2: v128, a3: v128) -> v128 {
        let p01 = i32x4_add(u32x4_shuffle::<0, 1, 4, 5>(a0, a1), u32x4_shuffle::<2, 3, 6, 7>(a0, a1));
        let p23 = i32x4_add(u32x4_shuffle::<0, 1, 4, 5>(a2, a3), u32x4_shuffle::<2, 3, 6, 7>(a2, a3));
        i32x4_add(u32x4_shuffle::<0, 2, 4, 6>(p01, p23), u32x4_shuffle::<1, 3, 5, 7>(p01, p23))
    }

    #[inline]
    unsafe fn dot_ptr(a: *const f32, b: *const f32, n: usize) -> f32 {
        let (mut s0, mut s1) = (f32x4_splat(0.0), f32x4_splat(0.0));
        let mut j = 0usize;
        while j + 8 <= n {
            s0 = f32x4_add(s0, f32x4_mul(v128_load(a.add(j) as *const v128), v128_load(b.add(j) as *const v128)));
            s1 = f32x4_add(s1, f32x4_mul(v128_load(a.add(j + 4) as *const v128), v128_load(b.add(j + 4) as *const v128)));
            j += 8;
        }
        while j + 4 <= n {
            s0 = f32x4_add(s0, f32x4_mul(v128_load(a.add(j) as *const v128), v128_load(b.add(j) as *const v128)));
            j += 4;
        }
        let mut sum = hsum_f32x4(f32x4_add(s0, s1));
        while j < n {
            sum += *a.add(j) * *b.add(j);
            j += 1;
        }
        sum
    }

    pub unsafe fn quantize_x_k64(x: &[f32], n: usize, inp: usize) -> QuantX {
        assert!(x.len() == n * inp && inp % KGRP == 0);
        let groups = inp / KGRP;
        let mut q = vec![0i8; n * inp];
        let mut scale = vec![0f32; n * groups];
        let mut sum = vec![0i32; n * groups];
        let lim_pos = f32x4_splat(127.0);
        let lim_neg = f32x4_splat(-127.0);
        let xp = x.as_ptr();
        let qp = q.as_mut_ptr();
        for r in 0..n {
            for g in 0..groups {
                let src = xp.add(r * inp + g * KGRP);
                let dst = qp.add(r * inp + g * KGRP);
                let mut mx0 = f32x4_splat(0.0);
                let mut mx1 = f32x4_splat(0.0);
                for j in (0..KGRP).step_by(8) {
                    mx0 = f32x4_pmax(mx0, f32x4_abs(v128_load(src.add(j) as *const v128)));
                    mx1 = f32x4_pmax(mx1, f32x4_abs(v128_load(src.add(j + 4) as *const v128)));
                }
                let mx = f32x4_pmax(mx0, mx1);
                let amax = f32x4_extract_lane::<0>(mx)
                    .max(f32x4_extract_lane::<1>(mx))
                    .max(f32x4_extract_lane::<2>(mx))
                    .max(f32x4_extract_lane::<3>(mx));
                let sc = (amax / 127.0).max(1e-12);
                let vinv = f32x4_splat(1.0 / sc);
                let mut acc_i = i32x4_splat(0);
                for c in (0..KGRP).step_by(16) {
                    let q0 = i32x4_trunc_sat_f32x4(f32x4_pmin(lim_pos, f32x4_pmax(lim_neg, f32x4_nearest(f32x4_mul(v128_load(src.add(c) as *const v128), vinv)))));
                    let q1 = i32x4_trunc_sat_f32x4(f32x4_pmin(lim_pos, f32x4_pmax(lim_neg, f32x4_nearest(f32x4_mul(v128_load(src.add(c + 4) as *const v128), vinv)))));
                    let q2 = i32x4_trunc_sat_f32x4(f32x4_pmin(lim_pos, f32x4_pmax(lim_neg, f32x4_nearest(f32x4_mul(v128_load(src.add(c + 8) as *const v128), vinv)))));
                    let q3 = i32x4_trunc_sat_f32x4(f32x4_pmin(lim_pos, f32x4_pmax(lim_neg, f32x4_nearest(f32x4_mul(v128_load(src.add(c + 12) as *const v128), vinv)))));
                    acc_i = i32x4_add(acc_i, i32x4_add(i32x4_add(q0, q1), i32x4_add(q2, q3)));
                    let p01 = i16x8_narrow_i32x4(q0, q1);
                    let p23 = i16x8_narrow_i32x4(q2, q3);
                    v128_store(dst.add(c) as *mut v128, i8x16_narrow_i16x8(p01, p23));
                }
                let s = i32x4_extract_lane::<0>(acc_i) + i32x4_extract_lane::<1>(acc_i) + i32x4_extract_lane::<2>(acc_i) + i32x4_extract_lane::<3>(acc_i);
                scale[r * groups + g] = sc;
                sum[r * groups + g] = s;
            }
        }
        QuantX { n, inp, groups, q, scale, sum }
    }

    #[inline]
    unsafe fn dot_u8_k64_c4<const MULT: i32, const OFF: i32>(
        u_buf: *const u8,
        x: &QuantX,
        r0: usize,
        r1: usize,
        s4: *const f32,
        yp: *mut f32,
        rows: usize,
        c: usize,
    ) {
        let (inp, groups) = (x.inp, x.groups);
        let xp = x.q.as_ptr();
        let scp = x.scale.as_ptr();
        let smp = x.sum.as_ptr();
        let sv = v128_load(s4 as *const v128);

        let mut r = r0;
        while r + 2 <= r1 {
            let mut f0 = f32x4_splat(0.0);
            let mut f1 = f32x4_splat(0.0);
            for g in 0..groups {
                let x0p = xp.add(r * inp + g * KGRP);
                let x1p = xp.add((r + 1) * inp + g * KGRP);
                let mut d0 = [i32x4_splat(0); 4];
                let mut d1 = [i32x4_splat(0); 4];
                for s in (0..KGRP).step_by(16) {
                    let x0v = v128_load(x0p.add(s) as *const v128);
                    let x1v = v128_load(x1p.add(s) as *const v128);
                    let x0_lo = i16x8_extend_low_i8x16(x0v);
                    let x0_hi = i16x8_extend_high_i8x16(x0v);
                    let x1_lo = i16x8_extend_low_i8x16(x1v);
                    let x1_hi = i16x8_extend_high_i8x16(x1v);
                    for k in 0..4 {
                        let uv = v128_load(u_buf.add(k * inp + g * KGRP + s) as *const v128);
                        let u_lo = u16x8_extend_low_u8x16(uv);
                        let u_hi = u16x8_extend_high_u8x16(uv);
                        d0[k] = i32x4_add(d0[k], i32x4_add(i32x4_dot_i16x8(u_lo, x0_lo), i32x4_dot_i16x8(u_hi, x0_hi)));
                        d1[k] = i32x4_add(d1[k], i32x4_add(i32x4_dot_i16x8(u_lo, x1_lo), i32x4_dot_i16x8(u_hi, x1_hi)));
                    }
                }
                let dots0 = hsum4_i32x4(d0[0], d0[1], d0[2], d0[3]);
                let dots1 = hsum4_i32x4(d1[0], d1[1], d1[2], d1[3]);
                let (dots0_m, dots1_m) = if MULT == 2 { (i32x4_shl(dots0, 1), i32x4_shl(dots1, 1)) } else { (dots0, dots1) };
                let gi0 = r * groups + g;
                let gi1 = (r + 1) * groups + g;
                let adj0 = i32x4_sub(dots0_m, i32x4_splat(OFF * *smp.add(gi0)));
                let adj1 = i32x4_sub(dots1_m, i32x4_splat(OFF * *smp.add(gi1)));
                f0 = f32x4_add(f0, f32x4_mul(f32x4_convert_i32x4(adj0), f32x4_splat(*scp.add(gi0))));
                f1 = f32x4_add(f1, f32x4_mul(f32x4_convert_i32x4(adj1), f32x4_splat(*scp.add(gi1))));
            }
            let y0 = yp.add(r * rows + c) as *mut v128;
            let y1 = yp.add((r + 1) * rows + c) as *mut v128;
            v128_store(y0, f32x4_add(v128_load(y0), f32x4_mul(f0, sv)));
            v128_store(y1, f32x4_add(v128_load(y1), f32x4_mul(f1, sv)));
            r += 2;
        }
        while r < r1 {
            let mut f0 = f32x4_splat(0.0);
            for g in 0..groups {
                let x0p = xp.add(r * inp + g * KGRP);
                let mut d0 = [i32x4_splat(0); 4];
                for s in (0..KGRP).step_by(16) {
                    let x0v = v128_load(x0p.add(s) as *const v128);
                    let x0_lo = i16x8_extend_low_i8x16(x0v);
                    let x0_hi = i16x8_extend_high_i8x16(x0v);
                    for k in 0..4 {
                        let uv = v128_load(u_buf.add(k * inp + g * KGRP + s) as *const v128);
                        d0[k] = i32x4_add(d0[k], i32x4_add(i32x4_dot_i16x8(u16x8_extend_low_u8x16(uv), x0_lo), i32x4_dot_i16x8(u16x8_extend_high_u8x16(uv), x0_hi)));
                    }
                }
                let dots0 = hsum4_i32x4(d0[0], d0[1], d0[2], d0[3]);
                let dots0_m = if MULT == 2 { i32x4_shl(dots0, 1) } else { dots0 };
                let gi0 = r * groups + g;
                let adj0 = i32x4_sub(dots0_m, i32x4_splat(OFF * *smp.add(gi0)));
                f0 = f32x4_add(f0, f32x4_mul(f32x4_convert_i32x4(adj0), f32x4_splat(*scp.add(gi0))));
            }
            let y0 = yp.add(r * rows + c) as *mut v128;
            v128_store(y0, f32x4_add(v128_load(y0), f32x4_mul(f0, sv)));
            r += 1;
        }
    }

    pub unsafe fn linear2_q8(p: &P2K, x: &QuantX, y: &mut [f32]) {
        const TILE_M: usize = 48;
        let (n, inp, out) = (x.n, p.inp, p.out);
        assert!(inp == x.inp && y.len() == n * out && out % 4 == 0 && inp % 128 == 0);
        let blocks128 = inp / 128;
        let row_bytes = blocks128 * 32;
        let mask3 = i8x16_splat(0x03);
        let wp = p.p.as_ptr();
        let yp = y.as_mut_ptr();
        let mut u_buf = vec![0u8; 4 * inp];
        let ubp = u_buf.as_mut_ptr();

        let mut c = 0usize;
        while c + 4 <= out {
            for k in 0..4 {
                let wr = wp.add((c + k) * row_bytes);
                let dst_r = ubp.add(k * inp);
                for b in 0..blocks128 {
                    let rp = wr.add(b * 32);
                    let r0 = v128_load(rp as *const v128);
                    let r1 = v128_load(rp.add(16) as *const v128);
                    let db = dst_r.add(b * 128);
                    v128_store(db as *mut v128, v128_and(r0, mask3));
                    v128_store(db.add(16) as *mut v128, v128_and(r1, mask3));
                    v128_store(db.add(32) as *mut v128, v128_and(u16x8_shr(r0, 2), mask3));
                    v128_store(db.add(48) as *mut v128, v128_and(u16x8_shr(r1, 2), mask3));
                    v128_store(db.add(64) as *mut v128, v128_and(u16x8_shr(r0, 4), mask3));
                    v128_store(db.add(80) as *mut v128, v128_and(u16x8_shr(r1, 4), mask3));
                    v128_store(db.add(96) as *mut v128, v128_and(u16x8_shr(r0, 6), mask3));
                    v128_store(db.add(112) as *mut v128, v128_and(u16x8_shr(r1, 6), mask3));
                }
            }
            for r0 in (0..n).step_by(TILE_M) {
                let r1 = (r0 + TILE_M).min(n);
                dot_u8_k64_c4::<2, 3>(ubp, x, r0, r1, p.s.as_ptr().add(c), yp, out, c);
            }
            c += 4;
        }
    }

    pub unsafe fn linear4_q8(p: &P4K, rows: usize, x: &QuantX, y: &mut [f32]) {
        const TILE_M: usize = 48;
        let (n, inp, groups) = (x.n, p.inp, x.groups);
        assert!(inp == x.inp && rows <= p.out && y.len() == n * rows && rows % 4 == 0 && inp % 64 == 0);
        let row_bytes = inp / 2;
        let maskf = i8x16_splat(0x0f);
        let wp = p.p.as_ptr();
        let yp = y.as_mut_ptr();
        let mut u_buf = vec![0u8; 4 * inp];
        let ubp = u_buf.as_mut_ptr();

        let mut c = 0usize;
        while c + 4 <= rows {
            for k in 0..4 {
                let wr = wp.add((c + k) * row_bytes);
                let dst_r = ubp.add(k * inp);
                for g in 0..groups {
                    let rp = wr.add(g * 32);
                    let r0 = v128_load(rp as *const v128);
                    let r1 = v128_load(rp.add(16) as *const v128);
                    let dg = dst_r.add(g * KGRP);
                    v128_store(dg as *mut v128, v128_and(r0, maskf));
                    v128_store(dg.add(16) as *mut v128, v128_and(r1, maskf));
                    v128_store(dg.add(32) as *mut v128, v128_and(u16x8_shr(r0, 4), maskf));
                    v128_store(dg.add(48) as *mut v128, v128_and(u16x8_shr(r1, 4), maskf));
                }
            }
            for r0 in (0..n).step_by(TILE_M) {
                let r1 = (r0 + TILE_M).min(n);
                dot_u8_k64_c4::<1, 8>(ubp, x, r0, r1, p.s.as_ptr().add(c), yp, rows, c);
            }
            c += 4;
        }
    }

    #[inline]
    unsafe fn kern2(wf: &[f32], x0: *const f32, x1: *const f32, inp: usize, s: *const f32, y0: *mut f32, y1: *mut f32) {
        let (mut a00, mut a01, mut a02, mut a03) = (f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0));
        let (mut a10, mut a11, mut a12, mut a13) = (f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0));
        let wfp = wf.as_ptr();
        for l in 0..inp {
            let wp = wfp.add(l * 16);
            let (w0, w1, w2, w3) = (
                v128_load(wp as *const v128),
                v128_load(wp.add(4) as *const v128),
                v128_load(wp.add(8) as *const v128),
                v128_load(wp.add(12) as *const v128),
            );
            let xv0 = f32x4_splat(*x0.add(l));
            let xv1 = f32x4_splat(*x1.add(l));
            a00 = f32x4_add(a00, f32x4_mul(xv0, w0));
            a01 = f32x4_add(a01, f32x4_mul(xv0, w1));
            a02 = f32x4_add(a02, f32x4_mul(xv0, w2));
            a03 = f32x4_add(a03, f32x4_mul(xv0, w3));
            a10 = f32x4_add(a10, f32x4_mul(xv1, w0));
            a11 = f32x4_add(a11, f32x4_mul(xv1, w1));
            a12 = f32x4_add(a12, f32x4_mul(xv1, w2));
            a13 = f32x4_add(a13, f32x4_mul(xv1, w3));
        }
        let (s0, s1, s2, s3) = (
            v128_load(s as *const v128),
            v128_load(s.add(4) as *const v128),
            v128_load(s.add(8) as *const v128),
            v128_load(s.add(12) as *const v128),
        );
        for (yp, a) in [(y0, [a00, a01, a02, a03]), (y1, [a10, a11, a12, a13])] {
            v128_store(yp as *mut v128, f32x4_add(v128_load(yp as *const v128), f32x4_mul(a[0], s0)));
            v128_store(yp.add(4) as *mut v128, f32x4_add(v128_load(yp.add(4) as *const v128), f32x4_mul(a[1], s1)));
            v128_store(yp.add(8) as *mut v128, f32x4_add(v128_load(yp.add(8) as *const v128), f32x4_mul(a[2], s2)));
            v128_store(yp.add(12) as *mut v128, f32x4_add(v128_load(yp.add(12) as *const v128), f32x4_mul(a[3], s3)));
        }
    }

    #[inline]
    unsafe fn kern1(wf: &[f32], x: *const f32, inp: usize, s: *const f32, y: *mut f32) {
        let (mut a0, mut a1, mut a2, mut a3) = (f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0));
        let wfp = wf.as_ptr();
        for l in 0..inp {
            let wp = wfp.add(l * 16);
            let xv = f32x4_splat(*x.add(l));
            a0 = f32x4_add(a0, f32x4_mul(xv, v128_load(wp as *const v128)));
            a1 = f32x4_add(a1, f32x4_mul(xv, v128_load(wp.add(4) as *const v128)));
            a2 = f32x4_add(a2, f32x4_mul(xv, v128_load(wp.add(8) as *const v128)));
            a3 = f32x4_add(a3, f32x4_mul(xv, v128_load(wp.add(12) as *const v128)));
        }
        v128_store(y as *mut v128, f32x4_add(v128_load(y as *const v128), f32x4_mul(a0, v128_load(s as *const v128))));
        v128_store(y.add(4) as *mut v128, f32x4_add(v128_load(y.add(4) as *const v128), f32x4_mul(a1, v128_load(s.add(4) as *const v128))));
        v128_store(y.add(8) as *mut v128, f32x4_add(v128_load(y.add(8) as *const v128), f32x4_mul(a2, v128_load(s.add(8) as *const v128))));
        v128_store(y.add(12) as *mut v128, f32x4_add(v128_load(y.add(12) as *const v128), f32x4_mul(a3, v128_load(s.add(12) as *const v128))));
    }

    unsafe fn linear_blocked<const BPC: usize>(raw: &[u8], scales: &[f32], blocks: usize, inp: usize, x: &[f32], n: usize, y: &mut [f32], unpack: fn(&[u8]) -> [f32; 16]) {
        const MC: usize = 48;
        let out = blocks * 16;
        assert!(x.len() == n * inp && y.len() == n * out);
        let mut wf = vec![0f32; inp * 16];
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        for r0 in (0..n).step_by(MC) {
            let r1 = (r0 + MC).min(n);
            for (b, w) in raw.chunks_exact(inp * BPC).enumerate() {
                for (dst, wl) in wf.chunks_exact_mut(16).zip(w.chunks_exact(BPC)) {
                    dst.copy_from_slice(&unpack(wl));
                }
                let s = scales.as_ptr().add(b * 16);
                let mut r = r0;
                while r + 2 <= r1 {
                    kern2(&wf, xp.add(r * inp), xp.add((r + 1) * inp), inp, s, yp.add(r * out + b * 16), yp.add((r + 1) * out + b * 16));
                    r += 2;
                }
                while r < r1 {
                    kern1(&wf, xp.add(r * inp), inp, s, yp.add(r * out + b * 16));
                    r += 1;
                }
            }
        }
    }

    pub unsafe fn linear4(p: &P4, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<8>(p.p, p.s, p.blocks, p.inp, x, n, y, super::portable::w16);
    }

    pub unsafe fn linear2(p: &P2, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<4>(p.p, p.s, p.blocks, p.inp, x, n, y, super::portable::w16_p2);
    }

    pub unsafe fn linear2_k_fp32(p: &P2K, x: &[f32], n: usize, y: &mut [f32]) {
        super::portable::linear2_k_fp32(p, x, n, y);
    }

    pub unsafe fn linear4_k_fp32(p: &P4K, rows: usize, x: &[f32], n: usize, y: &mut [f32]) {
        super::portable::linear4_k_fp32(p, rows, x, n, y);
    }

    pub unsafe fn rms(x: &[f32], w: &[f32], dim: usize, out: &mut [f32]) {
        assert!(x.len() == out.len() && x.len() % dim == 0 && (w.is_empty() || w.len() == dim));
        for (r, y) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let rp = r.as_ptr();
            let yp = y.as_mut_ptr();
            let vsc = f32x4_splat(1.0 / (dot_ptr(rp, rp, dim) / dim as f32 + EPS).sqrt());
            let mut j = 0usize;
            if w.is_empty() {
                while j + 4 <= dim {
                    v128_store(yp.add(j) as *mut v128, f32x4_mul(v128_load(rp.add(j) as *const v128), vsc));
                    j += 4;
                }
            } else {
                let wp = w.as_ptr();
                while j + 4 <= dim {
                    v128_store(yp.add(j) as *mut v128, f32x4_mul(f32x4_mul(v128_load(rp.add(j) as *const v128), vsc), v128_load(wp.add(j) as *const v128)));
                    j += 4;
                }
            }
            while j < dim {
                *yp.add(j) = *rp.add(j) * f32x4_extract_lane::<0>(vsc) * if w.is_empty() { 1.0 } else { w[j] };
                j += 1;
            }
        }
    }

    pub unsafe fn gelu_mul(a: &[f32], b: &[f32], out: &mut [f32]) {
        super::portable::gelu_mul(a, b, out);
    }

    pub unsafe fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, hd: usize, kv: usize, from: usize, out: &mut [f32]) {
        let mut buf = vec![0f32; n];
        for (r, o) in out.chunks_exact_mut(HEADS * hd).enumerate() {
            let i = from + r;
            for h in 0..HEADS {
                let g = h / (HEADS / kv);
                let (kh, vh) = (k.as_ptr().add(g * n * hd), v.as_ptr().add(g * n * hd));
                let qi = q.as_ptr().add((h * n + i) * hd);
                let mut max = f32::NEG_INFINITY;
                for j in 0..n {
                    let s = dot_ptr(qi, kh.add(j * hd), hd);
                    buf[j] = s;
                    max = max.max(s);
                }
                let mut sum = 0f32;
                for sj in buf.iter_mut() {
                    *sj = (*sj - max).exp();
                    sum += *sj;
                }
                let isum = 1.0 / sum;
                let acc = o.as_mut_ptr().add(h * hd);
                o[h * hd..][..hd].fill(0.0);
                for j in 0..n {
                    let p = buf[j] * isum;
                    if p > 0.0 {
                        let pv = f32x4_splat(p);
                        let vrow = vh.add(j * hd);
                        for c in (0..hd).step_by(4) {
                            let ap = acc.add(c) as *mut v128;
                            v128_store(ap, f32x4_add(v128_load(ap), f32x4_mul(pv, v128_load(vrow.add(c) as *const v128))));
                        }
                    }
                }
            }
        }
    }

    pub unsafe fn dots4(q: &[f32], node: &[u8], out: &mut [f32]) {
        let d = q.len();
        assert!(d % 16 == 0 && node.len() == out.len() * d / 2);
        let qp = q.as_ptr();
        for (r, o) in node.chunks_exact(d / 2).zip(out) {
            let (mut s0, mut s1, mut s2, mut s3) = (f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0));
            for j in (0..d).step_by(16) {
                let w = super::portable::w16(&r[j / 2..]);
                let wp = w.as_ptr();
                let qj = qp.add(j);
                s0 = f32x4_add(s0, f32x4_mul(v128_load(qj as *const v128), v128_load(wp as *const v128)));
                s1 = f32x4_add(s1, f32x4_mul(v128_load(qj.add(4) as *const v128), v128_load(wp.add(4) as *const v128)));
                s2 = f32x4_add(s2, f32x4_mul(v128_load(qj.add(8) as *const v128), v128_load(wp.add(8) as *const v128)));
                s3 = f32x4_add(s3, f32x4_mul(v128_load(qj.add(12) as *const v128), v128_load(wp.add(12) as *const v128)));
            }
            *o = hsum_f32x4(f32x4_add(f32x4_add(s0, s1), f32x4_add(s2, s3)));
        }
    }
}

// aarch64 の NEON（128 ビット）。wasm_simd の写しで、形も足し算の順も同じ。命令だけを NEON に替えた。
// 動的 int8 の内積は、重み（0〜15）と入力（-127〜127）の積を 16 ビットの枠に積み（vmlal_s8）、64 個の組ごとに 32 ビットへ広げる（vpaddlq_s16）。
// 1 つの枠に積むのは組ごとに 4 個までで、15 × 127 × 4 = 7,620 なので 16 ビットに収まる。
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{QuantX, EPS, HEADS, KGRP, P2, P2K, P4, P4K};
    use core::arch::aarch64::*;

    // 16 ビットの枠に積む数の上限（組の大きさを変えたら、ここで組み立てが止まる）
    const _: () = assert!(15 * 127 * (KGRP / 16) <= i16::MAX as usize);

    // (v0 + v2) + (v1 + v3)。wasm_simd と同じ順
    #[inline]
    unsafe fn hsum_f32x4(v: float32x4_t) -> f32 {
        let s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
        vget_lane_f32::<0>(s) + vget_lane_f32::<1>(s)
    }

    // 4 本のそれぞれの合計を、1 本の 4 つの枠に並べる
    #[inline]
    unsafe fn hsum4_i32x4(a0: int32x4_t, a1: int32x4_t, a2: int32x4_t, a3: int32x4_t) -> int32x4_t {
        vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3))
    }

    #[inline]
    unsafe fn dot_ptr(a: *const f32, b: *const f32, n: usize) -> f32 {
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut j = 0usize;
        while j + 8 <= n {
            s0 = vaddq_f32(s0, vmulq_f32(vld1q_f32(a.add(j)), vld1q_f32(b.add(j))));
            s1 = vaddq_f32(s1, vmulq_f32(vld1q_f32(a.add(j + 4)), vld1q_f32(b.add(j + 4))));
            j += 8;
        }
        while j + 4 <= n {
            s0 = vaddq_f32(s0, vmulq_f32(vld1q_f32(a.add(j)), vld1q_f32(b.add(j))));
            j += 4;
        }
        let mut sum = hsum_f32x4(vaddq_f32(s0, s1));
        while j < n {
            sum += *a.add(j) * *b.add(j);
            j += 1;
        }
        sum
    }

    // 4 つの値を、目盛りで割って丸め（偶数丸め）、-127〜127 に収めた整数にする
    #[inline]
    unsafe fn quant4(p: *const f32, vinv: float32x4_t) -> int32x4_t {
        vcvtq_s32_f32(vminq_f32(vdupq_n_f32(127.0), vmaxq_f32(vdupq_n_f32(-127.0), vrndnq_f32(vmulq_f32(vld1q_f32(p), vinv)))))
    }

    pub unsafe fn quantize_x_k64(x: &[f32], n: usize, inp: usize) -> QuantX {
        assert!(x.len() == n * inp && inp % KGRP == 0);
        let groups = inp / KGRP;
        let mut q = vec![0i8; n * inp];
        let mut scale = vec![0f32; n * groups];
        let mut sum = vec![0i32; n * groups];
        let xp = x.as_ptr();
        let qp = q.as_mut_ptr();
        for r in 0..n {
            for g in 0..groups {
                let src = xp.add(r * inp + g * KGRP);
                let dst = qp.add(r * inp + g * KGRP);
                let mut mx0 = vdupq_n_f32(0.0);
                let mut mx1 = vdupq_n_f32(0.0);
                for j in (0..KGRP).step_by(8) {
                    mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(src.add(j))));
                    mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(src.add(j + 4))));
                }
                let amax = vmaxvq_f32(vmaxq_f32(mx0, mx1));
                let sc = (amax / 127.0).max(1e-12);
                let vinv = vdupq_n_f32(1.0 / sc);
                let mut acc_i = vdupq_n_s32(0);
                for c in (0..KGRP).step_by(16) {
                    let (q0, q1, q2, q3) = (quant4(src.add(c), vinv), quant4(src.add(c + 4), vinv), quant4(src.add(c + 8), vinv), quant4(src.add(c + 12), vinv));
                    acc_i = vaddq_s32(acc_i, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
                    let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                    let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                    vst1q_s8(dst.add(c), vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
                }
                scale[r * groups + g] = sc;
                sum[r * groups + g] = vaddvq_s32(acc_i);
            }
        }
        QuantX { n, inp, groups, q, scale, sum }
    }

    // 16 バイトぶんの「重み（0〜15）× 入力（int8）」を、16 ビットの枠 2 本（前半・後半）に積む
    #[inline]
    unsafe fn acc16(acc: &mut [int16x8_t; 2], u: int8x16_t, x: int8x16_t) {
        acc[0] = vmlal_s8(acc[0], vget_low_s8(u), vget_low_s8(x));
        acc[1] = vmlal_high_s8(acc[1], u, x);
    }

    // 16 ビットの枠 2 本を、32 ビットの 4 つの枠にまとめる
    #[inline]
    unsafe fn widen(acc: &[int16x8_t; 2]) -> int32x4_t {
        vaddq_s32(vpaddlq_s16(acc[0]), vpaddlq_s16(acc[1]))
    }

    #[inline]
    unsafe fn dot_u8_k64_c4<const MULT: i32, const OFF: i32>(
        u_buf: *const u8,
        x: &QuantX,
        r0: usize,
        r1: usize,
        s4: *const f32,
        yp: *mut f32,
        rows: usize,
        c: usize,
    ) {
        let (inp, groups) = (x.inp, x.groups);
        let xp = x.q.as_ptr();
        let scp = x.scale.as_ptr();
        let smp = x.sum.as_ptr();
        let sv = vld1q_f32(s4);

        let mut r = r0;
        while r + 2 <= r1 {
            let mut f0 = vdupq_n_f32(0.0);
            let mut f1 = vdupq_n_f32(0.0);
            for g in 0..groups {
                let x0p = xp.add(r * inp + g * KGRP);
                let x1p = xp.add((r + 1) * inp + g * KGRP);
                let mut d0 = [[vdupq_n_s16(0); 2]; 4];
                let mut d1 = [[vdupq_n_s16(0); 2]; 4];
                for s in (0..KGRP).step_by(16) {
                    let x0v = vld1q_s8(x0p.add(s));
                    let x1v = vld1q_s8(x1p.add(s));
                    for k in 0..4 {
                        // 重みは 0〜15 なので、符号つきの 8 ビットとして読んでも同じ値
                        let uv = vreinterpretq_s8_u8(vld1q_u8(u_buf.add(k * inp + g * KGRP + s)));
                        acc16(&mut d0[k], uv, x0v);
                        acc16(&mut d1[k], uv, x1v);
                    }
                }
                let dots0 = hsum4_i32x4(widen(&d0[0]), widen(&d0[1]), widen(&d0[2]), widen(&d0[3]));
                let dots1 = hsum4_i32x4(widen(&d1[0]), widen(&d1[1]), widen(&d1[2]), widen(&d1[3]));
                let (dots0_m, dots1_m) = if MULT == 2 { (vshlq_n_s32::<1>(dots0), vshlq_n_s32::<1>(dots1)) } else { (dots0, dots1) };
                let gi0 = r * groups + g;
                let gi1 = (r + 1) * groups + g;
                let adj0 = vsubq_s32(dots0_m, vdupq_n_s32(OFF * *smp.add(gi0)));
                let adj1 = vsubq_s32(dots1_m, vdupq_n_s32(OFF * *smp.add(gi1)));
                f0 = vaddq_f32(f0, vmulq_f32(vcvtq_f32_s32(adj0), vdupq_n_f32(*scp.add(gi0))));
                f1 = vaddq_f32(f1, vmulq_f32(vcvtq_f32_s32(adj1), vdupq_n_f32(*scp.add(gi1))));
            }
            let y0 = yp.add(r * rows + c);
            let y1 = yp.add((r + 1) * rows + c);
            vst1q_f32(y0, vaddq_f32(vld1q_f32(y0), vmulq_f32(f0, sv)));
            vst1q_f32(y1, vaddq_f32(vld1q_f32(y1), vmulq_f32(f1, sv)));
            r += 2;
        }
        while r < r1 {
            let mut f0 = vdupq_n_f32(0.0);
            for g in 0..groups {
                let x0p = xp.add(r * inp + g * KGRP);
                let mut d0 = [[vdupq_n_s16(0); 2]; 4];
                for s in (0..KGRP).step_by(16) {
                    let x0v = vld1q_s8(x0p.add(s));
                    for k in 0..4 {
                        acc16(&mut d0[k], vreinterpretq_s8_u8(vld1q_u8(u_buf.add(k * inp + g * KGRP + s))), x0v);
                    }
                }
                let dots0 = hsum4_i32x4(widen(&d0[0]), widen(&d0[1]), widen(&d0[2]), widen(&d0[3]));
                let dots0_m = if MULT == 2 { vshlq_n_s32::<1>(dots0) } else { dots0 };
                let gi0 = r * groups + g;
                let adj0 = vsubq_s32(dots0_m, vdupq_n_s32(OFF * *smp.add(gi0)));
                f0 = vaddq_f32(f0, vmulq_f32(vcvtq_f32_s32(adj0), vdupq_n_f32(*scp.add(gi0))));
            }
            let y0 = yp.add(r * rows + c);
            vst1q_f32(y0, vaddq_f32(vld1q_f32(y0), vmulq_f32(f0, sv)));
            r += 1;
        }
    }

    pub unsafe fn linear2_q8(p: &P2K, x: &QuantX, y: &mut [f32]) {
        const TILE_M: usize = 48;
        let (n, inp, out) = (x.n, p.inp, p.out);
        assert!(inp == x.inp && y.len() == n * out && out % 4 == 0 && inp % 128 == 0);
        let blocks128 = inp / 128;
        let row_bytes = blocks128 * 32;
        let mask3 = vdupq_n_u8(0x03);
        let wp = p.p.as_ptr();
        let yp = y.as_mut_ptr();
        let mut u_buf = vec![0u8; 4 * inp];
        let ubp = u_buf.as_mut_ptr();

        let mut c = 0usize;
        while c + 4 <= out {
            for k in 0..4 {
                let wr = wp.add((c + k) * row_bytes);
                let dst_r = ubp.add(k * inp);
                for b in 0..blocks128 {
                    let rp = wr.add(b * 32);
                    let r0 = vld1q_u8(rp);
                    let r1 = vld1q_u8(rp.add(16));
                    let db = dst_r.add(b * 128);
                    vst1q_u8(db, vandq_u8(r0, mask3));
                    vst1q_u8(db.add(16), vandq_u8(r1, mask3));
                    vst1q_u8(db.add(32), vandq_u8(vshrq_n_u8::<2>(r0), mask3));
                    vst1q_u8(db.add(48), vandq_u8(vshrq_n_u8::<2>(r1), mask3));
                    vst1q_u8(db.add(64), vandq_u8(vshrq_n_u8::<4>(r0), mask3));
                    vst1q_u8(db.add(80), vandq_u8(vshrq_n_u8::<4>(r1), mask3));
                    vst1q_u8(db.add(96), vshrq_n_u8::<6>(r0));
                    vst1q_u8(db.add(112), vshrq_n_u8::<6>(r1));
                }
            }
            for r0 in (0..n).step_by(TILE_M) {
                let r1 = (r0 + TILE_M).min(n);
                dot_u8_k64_c4::<2, 3>(ubp, x, r0, r1, p.s.as_ptr().add(c), yp, out, c);
            }
            c += 4;
        }
    }

    pub unsafe fn linear4_q8(p: &P4K, rows: usize, x: &QuantX, y: &mut [f32]) {
        const TILE_M: usize = 48;
        let (n, inp, groups) = (x.n, p.inp, x.groups);
        assert!(inp == x.inp && rows <= p.out && y.len() == n * rows && rows % 4 == 0 && inp % 64 == 0);
        let row_bytes = inp / 2;
        let maskf = vdupq_n_u8(0x0f);
        let wp = p.p.as_ptr();
        let yp = y.as_mut_ptr();
        let mut u_buf = vec![0u8; 4 * inp];
        let ubp = u_buf.as_mut_ptr();

        let mut c = 0usize;
        while c + 4 <= rows {
            for k in 0..4 {
                let wr = wp.add((c + k) * row_bytes);
                let dst_r = ubp.add(k * inp);
                for g in 0..groups {
                    let rp = wr.add(g * 32);
                    let r0 = vld1q_u8(rp);
                    let r1 = vld1q_u8(rp.add(16));
                    let dg = dst_r.add(g * KGRP);
                    vst1q_u8(dg, vandq_u8(r0, maskf));
                    vst1q_u8(dg.add(16), vandq_u8(r1, maskf));
                    vst1q_u8(dg.add(32), vshrq_n_u8::<4>(r0));
                    vst1q_u8(dg.add(48), vshrq_n_u8::<4>(r1));
                }
            }
            for r0 in (0..n).step_by(TILE_M) {
                let r1 = (r0 + TILE_M).min(n);
                dot_u8_k64_c4::<1, 8>(ubp, x, r0, r1, p.s.as_ptr().add(c), yp, rows, c);
            }
            c += 4;
        }
    }

    #[inline]
    unsafe fn kern2(wf: &[f32], x0: *const f32, x1: *const f32, inp: usize, s: *const f32, y0: *mut f32, y1: *mut f32) {
        let z = vdupq_n_f32(0.0);
        let (mut a0, mut a1) = ([z; 4], [z; 4]);
        let wfp = wf.as_ptr();
        for l in 0..inp {
            let wp = wfp.add(l * 16);
            let w = [vld1q_f32(wp), vld1q_f32(wp.add(4)), vld1q_f32(wp.add(8)), vld1q_f32(wp.add(12))];
            let xv0 = vdupq_n_f32(*x0.add(l));
            let xv1 = vdupq_n_f32(*x1.add(l));
            for t in 0..4 {
                a0[t] = vaddq_f32(a0[t], vmulq_f32(xv0, w[t]));
                a1[t] = vaddq_f32(a1[t], vmulq_f32(xv1, w[t]));
            }
        }
        for (yp, a) in [(y0, a0), (y1, a1)] {
            for t in 0..4 {
                vst1q_f32(yp.add(t * 4), vaddq_f32(vld1q_f32(yp.add(t * 4)), vmulq_f32(a[t], vld1q_f32(s.add(t * 4)))));
            }
        }
    }

    #[inline]
    unsafe fn kern1(wf: &[f32], x: *const f32, inp: usize, s: *const f32, y: *mut f32) {
        let mut a = [vdupq_n_f32(0.0); 4];
        let wfp = wf.as_ptr();
        for l in 0..inp {
            let wp = wfp.add(l * 16);
            let xv = vdupq_n_f32(*x.add(l));
            for t in 0..4 {
                a[t] = vaddq_f32(a[t], vmulq_f32(xv, vld1q_f32(wp.add(t * 4))));
            }
        }
        for t in 0..4 {
            vst1q_f32(y.add(t * 4), vaddq_f32(vld1q_f32(y.add(t * 4)), vmulq_f32(a[t], vld1q_f32(s.add(t * 4)))));
        }
    }

    unsafe fn linear_blocked<const BPC: usize>(raw: &[u8], scales: &[f32], blocks: usize, inp: usize, x: &[f32], n: usize, y: &mut [f32], unpack: fn(&[u8]) -> [f32; 16]) {
        const MC: usize = 48;
        let out = blocks * 16;
        assert!(x.len() == n * inp && y.len() == n * out);
        let mut wf = vec![0f32; inp * 16];
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        for r0 in (0..n).step_by(MC) {
            let r1 = (r0 + MC).min(n);
            for (b, w) in raw.chunks_exact(inp * BPC).enumerate() {
                for (dst, wl) in wf.chunks_exact_mut(16).zip(w.chunks_exact(BPC)) {
                    dst.copy_from_slice(&unpack(wl));
                }
                let s = scales.as_ptr().add(b * 16);
                let mut r = r0;
                while r + 2 <= r1 {
                    kern2(&wf, xp.add(r * inp), xp.add((r + 1) * inp), inp, s, yp.add(r * out + b * 16), yp.add((r + 1) * out + b * 16));
                    r += 2;
                }
                while r < r1 {
                    kern1(&wf, xp.add(r * inp), inp, s, yp.add(r * out + b * 16));
                    r += 1;
                }
            }
        }
    }

    pub unsafe fn linear4(p: &P4, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<8>(p.p, p.s, p.blocks, p.inp, x, n, y, super::portable::w16);
    }

    pub unsafe fn linear2(p: &P2, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<4>(p.p, p.s, p.blocks, p.inp, x, n, y, super::portable::w16_p2);
    }

    pub unsafe fn linear2_k_fp32(p: &P2K, x: &[f32], n: usize, y: &mut [f32]) {
        super::portable::linear2_k_fp32(p, x, n, y);
    }

    pub unsafe fn linear4_k_fp32(p: &P4K, rows: usize, x: &[f32], n: usize, y: &mut [f32]) {
        super::portable::linear4_k_fp32(p, rows, x, n, y);
    }

    pub unsafe fn rms(x: &[f32], w: &[f32], dim: usize, out: &mut [f32]) {
        assert!(x.len() == out.len() && x.len() % dim == 0 && (w.is_empty() || w.len() == dim));
        for (r, y) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let rp = r.as_ptr();
            let yp = y.as_mut_ptr();
            let sc = 1.0 / (dot_ptr(rp, rp, dim) / dim as f32 + EPS).sqrt();
            let vsc = vdupq_n_f32(sc);
            let mut j = 0usize;
            if w.is_empty() {
                while j + 4 <= dim {
                    vst1q_f32(yp.add(j), vmulq_f32(vld1q_f32(rp.add(j)), vsc));
                    j += 4;
                }
            } else {
                let wp = w.as_ptr();
                while j + 4 <= dim {
                    vst1q_f32(yp.add(j), vmulq_f32(vmulq_f32(vld1q_f32(rp.add(j)), vsc), vld1q_f32(wp.add(j))));
                    j += 4;
                }
            }
            while j < dim {
                *yp.add(j) = *rp.add(j) * sc * if w.is_empty() { 1.0 } else { w[j] };
                j += 1;
            }
        }
    }

    // e^x（avx の exp256 と同じ式・同じ順。積和は 1 命令で行う）
    #[inline]
    unsafe fn exp4(x: float32x4_t) -> float32x4_t {
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3)), vdupq_n_f32(88.3));
        let fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.442_695_f32)));
        let r = vfmsq_f32(x, fx, vdupq_n_f32(0.693_359_4));
        let r = vfmsq_f32(r, fx, vdupq_n_f32(-2.121_944_4e-4));
        let z = vmulq_f32(r, r);
        let mut y = vdupq_n_f32(1.987_569_1e-4);
        for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1] {
            y = vfmaq_f32(vdupq_n_f32(c), y, r);
        }
        y = vaddq_f32(vfmaq_f32(r, y, z), vdupq_n_f32(1.0));
        let e = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f)));
        vmulq_f32(y, vreinterpretq_f32_s32(e))
    }

    // GELU（tanh の近似）× b。avx の gelu_mul と同じ式: tanh(u) = 1 − 2 / (e^(2u) + 1)
    pub unsafe fn gelu_mul(a: &[f32], b: &[f32], out: &mut [f32]) {
        assert!(a.len() == b.len() && a.len() == out.len());
        let n4 = a.len() / 4 * 4;
        let (one, two) = (vdupq_n_f32(1.0), vdupq_n_f32(2.0));
        for j in (0..n4).step_by(4) {
            let x = vld1q_f32(a.as_ptr().add(j));
            let u = vmulq_f32(vdupq_n_f32(0.797_884_6), vfmaq_f32(x, vmulq_f32(vdupq_n_f32(0.044_715), vmulq_f32(x, x)), x));
            let t = vsubq_f32(one, vdivq_f32(two, vaddq_f32(exp4(vmulq_f32(two, u)), one)));
            let g = vmulq_f32(vmulq_f32(vdupq_n_f32(0.5), x), vaddq_f32(one, t));
            vst1q_f32(out.as_mut_ptr().add(j), vmulq_f32(g, vld1q_f32(b.as_ptr().add(j))));
        }
        for j in n4..a.len() {
            out[j] = super::portable::gelu(a[j]) * b[j];
        }
    }

    pub unsafe fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, hd: usize, kv: usize, from: usize, out: &mut [f32]) {
        let mut buf = vec![0f32; n];
        for (r, o) in out.chunks_exact_mut(HEADS * hd).enumerate() {
            let i = from + r;
            for h in 0..HEADS {
                let g = h / (HEADS / kv);
                let (kh, vh) = (k.as_ptr().add(g * n * hd), v.as_ptr().add(g * n * hd));
                let qi = q.as_ptr().add((h * n + i) * hd);
                let mut max = f32::NEG_INFINITY;
                for j in 0..n {
                    let s = dot_ptr(qi, kh.add(j * hd), hd);
                    buf[j] = s;
                    max = max.max(s);
                }
                let mut sum = 0f32;
                for sj in buf.iter_mut() {
                    *sj = (*sj - max).exp();
                    sum += *sj;
                }
                let isum = 1.0 / sum;
                let acc = o.as_mut_ptr().add(h * hd);
                o[h * hd..][..hd].fill(0.0);
                for j in 0..n {
                    let p = buf[j] * isum;
                    if p > 0.0 {
                        let pv = vdupq_n_f32(p);
                        let vrow = vh.add(j * hd);
                        for c in (0..hd).step_by(4) {
                            vst1q_f32(acc.add(c), vaddq_f32(vld1q_f32(acc.add(c)), vmulq_f32(pv, vld1q_f32(vrow.add(c)))));
                        }
                    }
                }
            }
        }
    }

    pub unsafe fn dots4(q: &[f32], node: &[u8], out: &mut [f32]) {
        let d = q.len();
        assert!(d % 16 == 0 && node.len() == out.len() * d / 2);
        let qp = q.as_ptr();
        for (r, o) in node.chunks_exact(d / 2).zip(out) {
            let mut s = [vdupq_n_f32(0.0); 4];
            for j in (0..d).step_by(16) {
                let w = super::portable::w16(&r[j / 2..]);
                let wp = w.as_ptr();
                let qj = qp.add(j);
                for t in 0..4 {
                    s[t] = vaddq_f32(s[t], vmulq_f32(vld1q_f32(qj.add(t * 4)), vld1q_f32(wp.add(t * 4))));
                }
            }
            *o = hsum_f32x4(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::{QuantX, EPS, HEADS, KGRP, P2, P2K, P4, P4K};
    use std::arch::x86_64::*;

    const MC: usize = 96;
    const KC: usize = 256;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hmax_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let m128 = _mm_max_ps(lo, hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        _mm_cvtss_f32(m32)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum_i32(v: __m256i) -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_x_k64(x: &[f32], n: usize, inp: usize) -> QuantX {
        assert!(x.len() == n * inp && inp % KGRP == 0);
        let groups = inp / KGRP;
        let mut q = vec![0i8; n * inp];
        let mut scale = vec![0f32; n * groups];
        let mut sum = vec![0i32; n * groups];
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
        let vmin = _mm256_set1_ps(-127.0);
        let vmax = _mm256_set1_ps(127.0);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let xp = x.as_ptr();
        let qp = q.as_mut_ptr();

        for r in 0..n {
            for g in 0..groups {
                let sptr = xp.add(r * inp + g * KGRP);
                let dptr = qp.add(r * inp + g * KGRP);
                let mut mv0 = _mm256_and_ps(_mm256_loadu_ps(sptr), absmask);
                let mut mv1 = _mm256_and_ps(_mm256_loadu_ps(sptr.add(8)), absmask);
                for k in 1..4 {
                    mv0 = _mm256_max_ps(mv0, _mm256_and_ps(_mm256_loadu_ps(sptr.add(k * 16)), absmask));
                    mv1 = _mm256_max_ps(mv1, _mm256_and_ps(_mm256_loadu_ps(sptr.add(k * 16 + 8)), absmask));
                }
                let amax = hmax_ps(_mm256_max_ps(mv0, mv1));
                let sc = (amax / 127.0).max(1e-12);
                let vinv = _mm256_set1_ps(1.0 / sc);
                let mut sumv = _mm256_setzero_si256();
                for half in 0..2 {
                    let hp = sptr.add(half * 32);
                    let f0 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(hp), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    let f1 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(hp.add(8)), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    let f2 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(hp.add(16)), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    let f3 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(hp.add(24)), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    let i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(f0, vmin), vmax));
                    let i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(f1, vmin), vmax));
                    let i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(f2, vmin), vmax));
                    let i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(f3, vmin), vmax));
                    sumv = _mm256_add_epi32(sumv, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
                    let p01 = _mm256_packs_epi32(i0, i1);
                    let p23 = _mm256_packs_epi32(i2, i3);
                    let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
                    _mm256_storeu_si256(dptr.add(half * 32) as *mut __m256i, packed);
                }
                scale[r * groups + g] = sc;
                sum[r * groups + g] = hsum_i32(sumv);
            }
        }
        QuantX { n, inp, groups, q, scale, sum }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn w16(p: *const u8) -> (__m256, __m256) {
        let v = _mm_loadl_epi64(p as *const __m128i);
        let m = _mm_set1_epi8(0x0f);
        let b = _mm_sub_epi8(_mm_unpacklo_epi8(_mm_and_si128(v, m), _mm_and_si128(_mm_srli_epi16(v, 4), m)), _mm_set1_epi8(8));
        (_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn w16_p2(p: *const u8) -> (__m256, __m256) {
        let raw = _mm256_set1_epi32(std::ptr::read_unaligned(p as *const u32) as i32);
        let b01 = _mm256_shuffle_epi8(
            raw,
            _mm256_setr_epi8(0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1),
        );
        let b23 = _mm256_shuffle_epi8(
            raw,
            _mm256_setr_epi8(2, -1, -1, -1, 2, -1, -1, -1, 2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1),
        );
        let sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let mask3 = _mm256_set1_epi32(3);
        let three = _mm256_set1_epi32(3);
        let c0 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(b01, sh), mask3), 1), three);
        let c1 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(b23, sh), mask3), 1), three);
        (_mm256_cvtepi32_ps(c0), _mm256_cvtepi32_ps(c1))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn linear_blocked<const IS_P2: bool>(raw: &[u8], scales: &[f32], blocks: usize, inp: usize, x: &[f32], n: usize, y: &mut [f32]) {
        let bpc = if IS_P2 { 4 } else { 8 };
        let (out, xp, yp) = (blocks * 16, x.as_ptr(), y.as_mut_ptr());
        assert!(x.len() == n * inp && y.len() == n * out);
        for k0 in (0..inp).step_by(KC) {
            let kc = KC.min(inp - k0);
            for r0 in (0..n).step_by(MC) {
                let r1 = (r0 + MC).min(n);
                for b in 0..blocks {
                    let (w, s) = (raw.as_ptr().add((b * inp + k0) * bpc), scales.as_ptr().add(b * 16));
                    let mut r = r0;
                    while r + 6 <= r1 {
                        kern6::<IS_P2>(kc, xp.add(r * inp + k0), inp, w, s, yp.add(r * out + b * 16), out);
                        r += 6;
                    }
                    while r < r1 {
                        kern1::<IS_P2>(kc, xp.add(r * inp + k0), w, s, yp.add(r * out + b * 16));
                        r += 1;
                    }
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn kern6<const IS_P2: bool>(k: usize, x: *const f32, xs: usize, p: *const u8, s: *const f32, y: *mut f32, ys: usize) {
        let bpc = if IS_P2 { 4 } else { 8 };
        let mut a = [[_mm256_setzero_ps(); 2]; 6];
        for l in 0..k {
            let (w0, w1) = if IS_P2 { w16_p2(p.add(l * bpc)) } else { w16(p.add(l * bpc)) };
            for r in 0..6 {
                let b = _mm256_broadcast_ss(&*x.add(r * xs + l));
                a[r][0] = _mm256_fmadd_ps(b, w0, a[r][0]);
                a[r][1] = _mm256_fmadd_ps(b, w1, a[r][1]);
            }
        }
        let (s0, s1) = (_mm256_loadu_ps(s), _mm256_loadu_ps(s.add(8)));
        for r in 0..6 {
            _mm256_storeu_ps(y.add(r * ys), _mm256_fmadd_ps(a[r][0], s0, _mm256_loadu_ps(y.add(r * ys))));
            _mm256_storeu_ps(y.add(r * ys + 8), _mm256_fmadd_ps(a[r][1], s1, _mm256_loadu_ps(y.add(r * ys + 8))));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn kern1<const IS_P2: bool>(k: usize, x: *const f32, p: *const u8, s: *const f32, y: *mut f32) {
        let bpc = if IS_P2 { 4 } else { 8 };
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for l in 0..k {
            let b = _mm256_broadcast_ss(&*x.add(l));
            let (w0, w1) = if IS_P2 { w16_p2(p.add(l * bpc)) } else { w16(p.add(l * bpc)) };
            a0 = _mm256_fmadd_ps(b, w0, a0);
            a1 = _mm256_fmadd_ps(b, w1, a1);
        }
        _mm256_storeu_ps(y, _mm256_fmadd_ps(a0, _mm256_loadu_ps(s), _mm256_loadu_ps(y)));
        _mm256_storeu_ps(y.add(8), _mm256_fmadd_ps(a1, _mm256_loadu_ps(s.add(8)), _mm256_loadu_ps(y.add(8))));
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear4(p: &P4, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<false>(p.p, p.s, p.blocks, p.inp, x, n, y);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear2(p: &P2, x: &[f32], n: usize, y: &mut [f32]) {
        linear_blocked::<true>(p.p, p.s, p.blocks, p.inp, x, n, y);
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_u8_k64_c4<const MULT: i32, const OFF: i32>(
        u_buf: *const u8,
        x: &QuantX,
        r0: usize,
        r1: usize,
        s4: *const f32,
        yp: *mut f32,
        rows: usize,
        c: usize,
    ) {
        let (inp, groups) = (x.inp, x.groups);
        let ones16 = _mm256_set1_epi16(1);
        let xp = x.q.as_ptr();
        let scp = x.scale.as_ptr();
        let smp = x.sum.as_ptr();
        let sv = _mm_loadu_ps(s4);

        let mut r = r0;
        while r + 2 <= r1 {
            let mut f0 = _mm_setzero_ps();
            let mut f1 = _mm_setzero_ps();
            for g in 0..groups {
                let x0p = xp.add(r * inp + g * KGRP);
                let x1p = xp.add((r + 1) * inp + g * KGRP);
                let x0a = _mm256_loadu_si256(x0p as *const __m256i);
                let x0b = _mm256_loadu_si256(x0p.add(32) as *const __m256i);
                let x1a = _mm256_loadu_si256(x1p as *const __m256i);
                let x1b = _mm256_loadu_si256(x1p.add(32) as *const __m256i);

                let mut d0 = [_mm256_setzero_si256(); 4];
                let mut d1 = [_mm256_setzero_si256(); 4];
                for k in 0..4 {
                    let up = u_buf.add(k * inp + g * KGRP);
                    let ua = _mm256_loadu_si256(up as *const __m256i);
                    let ub = _mm256_loadu_si256(up.add(32) as *const __m256i);
                    d0[k] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(ua, x0a), _mm256_maddubs_epi16(ub, x0b)), ones16);
                    d1[k] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(ua, x1a), _mm256_maddubs_epi16(ub, x1b)), ones16);
                }
                let s0123_0 = _mm256_hadd_epi32(_mm256_hadd_epi32(d0[0], d0[1]), _mm256_hadd_epi32(d0[2], d0[3]));
                let s0123_1 = _mm256_hadd_epi32(_mm256_hadd_epi32(d1[0], d1[1]), _mm256_hadd_epi32(d1[2], d1[3]));
                let dots0 = _mm_add_epi32(_mm256_castsi256_si128(s0123_0), _mm256_extracti128_si256(s0123_0, 1));
                let dots1 = _mm_add_epi32(_mm256_castsi256_si128(s0123_1), _mm256_extracti128_si256(s0123_1, 1));

                let (dots0_m, dots1_m) = if MULT == 2 {
                    (_mm_slli_epi32(dots0, 1), _mm_slli_epi32(dots1, 1))
                } else {
                    (dots0, dots1)
                };
                let gi0 = r * groups + g;
                let gi1 = (r + 1) * groups + g;
                let adj0 = _mm_sub_epi32(dots0_m, _mm_set1_epi32(OFF * *smp.add(gi0)));
                let adj1 = _mm_sub_epi32(dots1_m, _mm_set1_epi32(OFF * *smp.add(gi1)));
                f0 = _mm_fmadd_ps(_mm_cvtepi32_ps(adj0), _mm_set1_ps(*scp.add(gi0)), f0);
                f1 = _mm_fmadd_ps(_mm_cvtepi32_ps(adj1), _mm_set1_ps(*scp.add(gi1)), f1);
            }
            let y0 = yp.add(r * rows + c);
            let y1 = yp.add((r + 1) * rows + c);
            _mm_storeu_ps(y0, _mm_fmadd_ps(f0, sv, _mm_loadu_ps(y0)));
            _mm_storeu_ps(y1, _mm_fmadd_ps(f1, sv, _mm_loadu_ps(y1)));
            r += 2;
        }
        while r < r1 {
            let mut f0 = _mm_setzero_ps();
            for g in 0..groups {
                let x0p = xp.add(r * inp + g * KGRP);
                let x0a = _mm256_loadu_si256(x0p as *const __m256i);
                let x0b = _mm256_loadu_si256(x0p.add(32) as *const __m256i);
                let mut d0 = [_mm256_setzero_si256(); 4];
                for k in 0..4 {
                    let up = u_buf.add(k * inp + g * KGRP);
                    let ua = _mm256_loadu_si256(up as *const __m256i);
                    let ub = _mm256_loadu_si256(up.add(32) as *const __m256i);
                    d0[k] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(ua, x0a), _mm256_maddubs_epi16(ub, x0b)), ones16);
                }
                let s0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(d0[0], d0[1]), _mm256_hadd_epi32(d0[2], d0[3]));
                let dots0 = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
                let dots0_m = if MULT == 2 { _mm_slli_epi32(dots0, 1) } else { dots0 };
                let gi0 = r * groups + g;
                let adj0 = _mm_sub_epi32(dots0_m, _mm_set1_epi32(OFF * *smp.add(gi0)));
                f0 = _mm_fmadd_ps(_mm_cvtepi32_ps(adj0), _mm_set1_ps(*scp.add(gi0)), f0);
            }
            let y0 = yp.add(r * rows + c);
            _mm_storeu_ps(y0, _mm_fmadd_ps(f0, sv, _mm_loadu_ps(y0)));
            r += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear2_q8(p: &P2K, x: &QuantX, y: &mut [f32]) {
        const TILE_M: usize = 48;
        let (n, inp, out) = (x.n, p.inp, p.out);
        assert!(inp == x.inp && y.len() == n * out && out % 4 == 0 && inp % 128 == 0);
        let blocks128 = inp / 128;
        let row_bytes = blocks128 * 32;
        let mask3 = _mm256_set1_epi8(0x03);
        let wp = p.p.as_ptr();
        let yp = y.as_mut_ptr();
        let mut u_buf = vec![0u8; 4 * inp];
        let ubp = u_buf.as_mut_ptr();

        let mut c = 0usize;
        while c + 4 <= out {
            for k in 0..4 {
                let wr = wp.add((c + k) * row_bytes);
                let dst_r = ubp.add(k * inp);
                for b in 0..blocks128 {
                    let raw = _mm256_loadu_si256(wr.add(b * 32) as *const __m256i);
                    let db = dst_r.add(b * 128);
                    _mm256_storeu_si256(db as *mut __m256i, _mm256_and_si256(raw, mask3));
                    _mm256_storeu_si256(db.add(32) as *mut __m256i, _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask3));
                    _mm256_storeu_si256(db.add(64) as *mut __m256i, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask3));
                    _mm256_storeu_si256(db.add(96) as *mut __m256i, _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask3));
                }
            }
            for r0 in (0..n).step_by(TILE_M) {
                let r1 = (r0 + TILE_M).min(n);
                dot_u8_k64_c4::<2, 3>(ubp, x, r0, r1, p.s.as_ptr().add(c), yp, out, c);
            }
            c += 4;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear4_q8(p: &P4K, rows: usize, x: &QuantX, y: &mut [f32]) {
        const TILE_M: usize = 48;
        let (n, inp, groups) = (x.n, p.inp, x.groups);
        assert!(inp == x.inp && rows <= p.out && y.len() == n * rows && rows % 4 == 0 && inp % 64 == 0);
        let row_bytes = inp / 2;
        let maskf = _mm256_set1_epi8(0x0f);
        let wp = p.p.as_ptr();
        let yp = y.as_mut_ptr();
        let mut u_buf = vec![0u8; 4 * inp];
        let ubp = u_buf.as_mut_ptr();

        let mut c = 0usize;
        while c + 4 <= rows {
            for k in 0..4 {
                let wr = wp.add((c + k) * row_bytes);
                let dst_r = ubp.add(k * inp);
                for g in 0..groups {
                    let raw = _mm256_loadu_si256(wr.add(g * 32) as *const __m256i);
                    let dg = dst_r.add(g * KGRP);
                    _mm256_storeu_si256(dg as *mut __m256i, _mm256_and_si256(raw, maskf));
                    _mm256_storeu_si256(dg.add(32) as *mut __m256i, _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf));
                }
            }
            for r0 in (0..n).step_by(TILE_M) {
                let r1 = (r0 + TILE_M).min(n);
                dot_u8_k64_c4::<1, 8>(ubp, x, r0, r1, p.s.as_ptr().add(c), yp, rows, c);
            }
            c += 4;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear2_k_fp32(p: &P2K, x: &[f32], n: usize, y: &mut [f32]) {
        super::portable::linear2_k_fp32(p, x, n, y);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear4_k_fp32(p: &P4K, rows: usize, x: &[f32], n: usize, y: &mut [f32]) {
        super::portable::linear4_k_fp32(p, rows, x, n, y);
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
        let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut j = 0;
        while j < n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(j)), _mm256_loadu_ps(b.add(j)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(j + 8)), _mm256_loadu_ps(b.add(j + 8)), s1);
            j += 16;
        }
        hsum(_mm256_add_ps(s0, s1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp256(x: __m256) -> __m256 {
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3)), _mm256_set1_ps(88.3));
        let fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.442_695_f32)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), r);
        let z = _mm256_mul_ps(r, r);
        let mut y = _mm256_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1] {
            y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
        }
        y = _mm256_add_ps(_mm256_fmadd_ps(y, z, r), _mm256_set1_ps(1.0));
        let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
        _mm256_mul_ps(y, _mm256_castsi256_ps(e))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms(x: &[f32], w: &[f32], dim: usize, out: &mut [f32]) {
        assert!(x.len() == out.len() && x.len() % dim == 0 && dim % 16 == 0 && (w.is_empty() || w.len() == dim));
        for (r, y) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let sc = _mm256_set1_ps(1.0 / (dot(r.as_ptr(), r.as_ptr(), dim) / dim as f32 + EPS).sqrt());
            for j in (0..dim).step_by(8) {
                let v = _mm256_mul_ps(_mm256_loadu_ps(r.as_ptr().add(j)), sc);
                let v = if w.is_empty() { v } else { _mm256_mul_ps(v, _mm256_loadu_ps(w.as_ptr().add(j))) };
                _mm256_storeu_ps(y.as_mut_ptr().add(j), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gelu_mul(a: &[f32], b: &[f32], out: &mut [f32]) {
        assert!(a.len() == b.len() && a.len() == out.len());
        let n8 = a.len() / 8 * 8;
        let (one, two) = (_mm256_set1_ps(1.0), _mm256_set1_ps(2.0));
        for j in (0..n8).step_by(8) {
            let x = _mm256_loadu_ps(a.as_ptr().add(j));
            let u = _mm256_mul_ps(_mm256_set1_ps(0.797_884_6), _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.044_715), _mm256_mul_ps(x, x)), x, x));
            let t = _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(exp256(_mm256_mul_ps(two, u)), one)));
            let g = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x), _mm256_add_ps(one, t));
            _mm256_storeu_ps(out.as_mut_ptr().add(j), _mm256_mul_ps(g, _mm256_loadu_ps(b.as_ptr().add(j))));
        }
        for j in n8..a.len() {
            out[j] = super::portable::gelu(a[j]) * b[j];
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, hd: usize, kv: usize, from: usize, out: &mut [f32]) {
        assert!(hd % 16 == 0);
        let mut buf = vec![0f32; n.div_ceil(8) * 8];
        for (r, o) in out.chunks_exact_mut(HEADS * hd).enumerate() {
            let i = from + r;
            for h in 0..HEADS {
                let g = h / (HEADS / kv);
                let (kh, vh) = (k.as_ptr().add(g * n * hd), v.as_ptr().add(g * n * hd));
                let qi = q.as_ptr().add((h * n + i) * hd);
                let mut max = f32::NEG_INFINITY;
                for j in 0..n {
                    let s = dot(qi, kh.add(j * hd), hd);
                    buf[j] = s;
                    max = max.max(s);
                }
                buf[n..].fill(f32::NEG_INFINITY);
                let (mx, mut sum) = (_mm256_set1_ps(max), _mm256_setzero_ps());
                for j in (0..buf.len()).step_by(8) {
                    let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(buf.as_ptr().add(j)), mx));
                    let e = _mm256_and_ps(e, _mm256_cmp_ps(_mm256_loadu_ps(buf.as_ptr().add(j)), _mm256_set1_ps(f32::NEG_INFINITY), _CMP_GT_OQ));
                    _mm256_storeu_ps(buf.as_mut_ptr().add(j), e);
                    sum = _mm256_add_ps(sum, e);
                }
                let isum = 1.0 / hsum(sum);
                let acc = o.as_mut_ptr().add(h * hd);
                for c in (0..hd).step_by(8) {
                    _mm256_storeu_ps(acc.add(c), _mm256_setzero_ps());
                }
                for j in 0..n {
                    let p = buf[j] * isum;
                    if p > 0.0 {
                        let pv = _mm256_set1_ps(p);
                        for c in (0..hd).step_by(8) {
                            _mm256_storeu_ps(acc.add(c), _mm256_fmadd_ps(pv, _mm256_loadu_ps(vh.add(j * hd + c)), _mm256_loadu_ps(acc.add(c))));
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dots4(q: &[f32], node: &[u8], out: &mut [f32]) {
        let d = q.len();
        assert!(d % 16 == 0 && node.len() == out.len() * d / 2);
        for (r, o) in node.chunks_exact(d / 2).zip(out) {
            let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for j in (0..d).step_by(16) {
                let (w0, w1) = w16(r.as_ptr().add(j / 2));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j)), w0, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 8)), w1, s1);
            }
            *o = hsum(_mm256_add_ps(s0, s1));
        }
    }
}

struct Rope {
    dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    fn new(dim: usize, theta: f64) -> Self {
        let inv: Vec<f32> = (0..dim).step_by(2).map(|i| (1.0 / theta.powf(i as f64 / dim as f64)) as f32).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(MAX_LEN * dim / 2), Vec::with_capacity(MAX_LEN * dim / 2));
        for t in 0..MAX_LEN {
            for f in &inv {
                let v = t as f32 * f;
                cos.push(v.cos());
                sin.push(v.sin());
            }
        }
        Self { dim, cos, sin }
    }

    fn rotate(&self, x: &mut [f32], n: usize) {
        let hf = self.dim / 2;
        for (i, r) in x.chunks_exact_mut(self.dim).enumerate() {
            let t = i % n;
            let (c, s) = (&self.cos[t * hf..][..hf], &self.sin[t * hf..][..hf]);
            let (a, b) = r.split_at_mut(hf);
            for j in 0..hf {
                let (x1, x2) = (a[j], b[j]);
                a[j] = c[j] * x1 - s[j] * x2;
                b[j] = c[j] * x2 + s[j] * x1;
            }
        }
    }
}

enum PleProj {
    B16(P4),
    K64(P4K<'static>),
}

struct Layer {
    hd: usize,
    kv: usize,
    rope: usize,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    pg: Mat,
    pp: Mat,
    n_in: &'static [f32],
    n_q: &'static [f32],
    n_k: &'static [f32],
    n_att: &'static [f32],
    n_pre: &'static [f32],
    n_ff: &'static [f32],
    n_ple: &'static [f32],
    scalar: f32,
}

impl Layer {
    fn pre(&self, x: &[f32], q: &mut [f32], k: &mut [f32], v: &mut [f32]) {
        let n = x.len() / H;
        let mut h = vec![0f32; n * H];
        rms(x, self.n_in, H, &mut h);
        let use_q8 = !fp32_mode() && matches!(self.q, Mat::Q2K(_) | Mat::Q4K(_));
        let qh = if use_q8 { Some(quantize_x_k64(&h, n, H)) } else { None };
        linear_mat_q8(&self.q, qh.as_ref(), &h, n, q);
        linear_mat_q8(&self.k, qh.as_ref(), &h, n, k);
        linear_mat_q8(&self.v, qh.as_ref(), &h, n, v);
    }

    fn post(&self, x: &mut [f32], attn: &[f32], ple: &[f32]) {
        let n = x.len() / H;
        let (mut a, mut b) = (vec![0f32; n * H], vec![0f32; n * H]);
        linear_mat(&self.o, attn, n, &mut a);
        rms(&a, self.n_att, H, &mut b);
        add(x, &b);
        rms(x, self.n_pre, H, &mut a);

        const ROWS: usize = 48;
        let r_max = n.min(ROWS);
        let (mut g, mut u, mut m) = (vec![0f32; r_max * FF], vec![0f32; r_max * FF], vec![0f32; r_max * FF]);
        b.fill(0.0);
        let use_q8 = !fp32_mode() && matches!(self.gate, Mat::Q2K(_) | Mat::Q4K(_));
        for (ac, bc) in a.chunks(ROWS * H).zip(b.chunks_mut(ROWS * H)) {
            let r = ac.len() / H;
            let (g, u, m) = (&mut g[..r * FF], &mut u[..r * FF], &mut m[..r * FF]);
            g.fill(0.0);
            u.fill(0.0);
            let qac = if use_q8 { Some(quantize_x_k64(ac, r, H)) } else { None };
            linear_mat_q8(&self.gate, qac.as_ref(), ac, r, g);
            linear_mat_q8(&self.up, qac.as_ref(), ac, r, u);
            gelu_mul(g, u, m);
            linear_mat(&self.down, m, r, bc);
        }
        drop((g, u, m));
        rms(&b, self.n_ff, H, &mut a);
        add(x, &a);

        a.fill(0.0);
        linear_mat(&self.pg, x, n, &mut a);
        gelu_mul(&a, ple, &mut b);
        a.fill(0.0);
        linear_mat(&self.pp, &b, n, &mut a);
        rms(&a, self.n_ple, H, &mut b);
        for (xv, bv) in x.iter_mut().zip(&b) {
            *xv = (*xv + bv) * self.scalar;
        }
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

// 語の埋め込み（1 行 H ÷ 2 バイト。1 バイトに 2 個）。縮めた本体では、使う語の行だけを展開する
enum Emb {
    Plain(&'static [u8]),
    Rows { huff: crate::huff::Rows, ptr: &'static [u32], data: &'static [u8] },
}

impl Emb {
    fn load(b: &'static Bundle, n: usize) -> Result<Self> {
        let data = b.get::<u8>("g.emb")?;
        let s = &b.man["sections"]["g.emb"];
        let (e, len) = match s["codec"].as_str() {
            None => (Self::Plain(data), data.len()),
            Some("huff8-rows") => {
                let ptr = b.get::<u32>("g.emb.ptr")?;
                if ptr.len() != n + 1 {
                    bail!("語の埋め込みの行の数が合わない");
                }
                (Self::Rows { huff: crate::huff::Rows::new(b.get("g.emb.len")?)?, ptr, data }, s["raw"].as_u64().unwrap_or(0) as usize)
            }
            Some(c) => bail!("語の埋め込みの圧縮の形 {c} を、この版の zeiban では読めない"),
        };
        if len != n * H / 2 {
            bail!("語の埋め込みの大きさが合わない");
        }
        Ok(e)
    }

    fn row<'a>(&'a self, i: usize, buf: &'a mut [u8; H / 2]) -> Result<&'a [u8]> {
        match self {
            Self::Plain(d) => Ok(&d[i * H / 2..][..H / 2]),
            Self::Rows { huff, ptr, data } => {
                let Some(s) = data.get(ptr[i] as usize..ptr[i + 1] as usize) else { bail!("語の埋め込みの行の位置が壊れている") };
                huff.decode(s, buf)?;
                Ok(buf)
            }
        }
    }
}

pub struct Engine {
    emb: Emb,
    emb_s: &'static [f32],
    ple: PleProj,
    ple_norm: &'static [f32],
    layers: Vec<Layer>,
    norm: &'static [f32],
    eproj: P4,
    q_proj: P4,
    q_bias: &'static [f32],
    ropes: [Rope; 2],
}

impl Engine {
    pub fn new(b: &'static Bundle) -> Result<Self> {
        avx_on();
        let nl = b.man["enc"]["layers"].as_u64().context("目録の enc.layers")? as usize;
        let wlayout = b.man["enc"]["weight_layout"].as_str();
        let k128 = wlayout == Some("k128_v1");
        let hybrid = wlayout == Some("hybrid_k128_v1");
        let bits_arr: Vec<usize> = match b.man["enc"]["layer_bits"].as_array() {
            Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(4) as usize).collect(),
            None => vec![b.man["enc"]["bits"].as_u64().unwrap_or(4) as usize; nl],
        };
        let mut full_attn = vec![false; nl];
        if let Some(fa) = b.man["enc"]["full_attn_layers"].as_array() {
            for v in fa {
                if let Some(i) = v.as_u64() {
                    if (i as usize) < nl {
                        full_attn[i as usize] = true;
                    }
                }
            }
        } else if nl > 0 {
            full_attn[nl - 1] = true;
        }
        if bits_arr.len() != nl {
            bail!("enc.layer_bits 長さ {} != {}", bits_arr.len(), nl);
        }

        let mut layers = Vec::with_capacity(nl);
        for i in 0..nl {
            let (hd, kv, rope) = if full_attn[i] { (512, 1, 1) } else { (256, 2, 0) };
            let bits = bits_arr[i];
            let use_k128 = k128 || (hybrid && bits == 2);
            let lin = |k: &str, out: usize, inp: usize| Mat::load(b, &format!("g.l{i}.{k}"), out, inp, bits, use_k128);
            let vec = |k: &str, n: usize| -> Result<&'static [f32]> {
                let v = b.get::<f32>(&format!("g.l{i}.{k}"))?;
                if v.len() != n {
                    bail!("g.l{i}.{k}: 長さが {n} でない");
                }
                Ok(v)
            };
            layers.push(Layer {
                hd,
                kv,
                rope,
                q: lin("q", HEADS * hd, H)?,
                k: lin("k", kv * hd, H)?,
                v: lin("v", kv * hd, H)?,
                o: lin("o", H, HEADS * hd)?,
                gate: lin("gate", FF, H)?,
                up: lin("up", FF, H)?,
                down: lin("down", H, FF)?,
                pg: lin("pg", H, H)?,
                pp: lin("pp", H, H)?,
                n_in: vec("n_in", H)?,
                n_q: vec("n_q", hd)?,
                n_k: vec("n_k", hd)?,
                n_att: vec("n_att", H)?,
                n_pre: vec("n_pre", H)?,
                n_ff: vec("n_ff", H)?,
                n_ple: vec("n_ple", H)?,
                scalar: vec("scalar", 1)?[0],
            });
        }
        let ple = if k128 {
            PleProj::K64(P4K::load(b, "g.ple", nl * H, H)?)
        } else {
            PleProj::B16(P4::load(b, "g.ple", nl * H, H)?)
        };
        let e = Self {
            emb: Emb::load(b, b.get::<f32>("g.emb.s")?.len())?,
            emb_s: b.get("g.emb.s")?,
            ple,
            ple_norm: b.get("g.ple.norm")?,
            layers,
            norm: b.get("g.norm")?,
            eproj: P4::load(b, "g.eproj", STATE, H)?,
            q_proj: P4::load(b, "g.q_proj", 5 * D, STATE)?,
            q_bias: b.get("g.q_proj.b")?,
            ropes: [Rope::new(256, 10000.0), Rope::new(512, 1000000.0)],
        };
        if e.ple_norm.len() != H || e.norm.len() != H || e.q_bias.len() != 5 * D {
            bail!("読み手の区画の形が違う");
        }
        Ok(e)
    }

    // 語の埋め込みの全部の行が同じなら、行の数
    #[cfg(test)]
    pub fn same_emb(&self, other: &Self) -> Result<usize> {
        for i in 0..self.emb_s.len() {
            if self.emb.row(i, &mut [0; H / 2])? != other.emb.row(i, &mut [0; H / 2])? {
                bail!("行 {i} が違う");
            }
        }
        Ok(self.emb_s.len())
    }

    pub fn query(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let n = ids.len();
        assert!(n > 0 && n <= MAX_LEN);
        let root = (H as f32).sqrt();
        let mut buf = [0u8; H / 2];
        let mut x = vec![0f32; n * H];
        for (row, &id) in x.chunks_exact_mut(H).zip(ids) {
            let (r, s) = (self.emb.row(id as usize, &mut buf)?, self.emb_s[id as usize]);
            for (o, b) in row.chunks_exact_mut(16).zip(r.chunks_exact(8)) {
                let w = portable::w16(b);
                for j in 0..16 {
                    o[j] = w[j] * s * root;
                }
            }
        }
        let half = n / 2;
        let ple_w = self.layers.len() * H;
        let mut raw = vec![0f32; n * ple_w];
        match &self.ple {
            PleProj::B16(p) => {
                let ((xa, xb), (ra, rb)) = (x.split_at(half * H), raw.split_at_mut(half * ple_w));
                rayon::join(|| linear4(p, xa, half, ra), || linear4(p, xb, n - half, rb));
            }
            PleProj::K64(p) => {
                let ((xa, xb), (ra, rb)) = (x.split_at(half * H), raw.split_at_mut(half * ple_w));
                if fp32_mode() {
                    rayon::join(
                        || linear4_k_fp32(p, ple_w, xa, half, ra),
                        || linear4_k_fp32(p, ple_w, xb, n - half, rb),
                    );
                } else {
                    let (qxa, qxb) = rayon::join(
                        || if half > 0 { Some(quantize_x_k64(xa, half, H)) } else { None },
                        || quantize_x_k64(xb, n - half, H),
                    );
                    rayon::join(
                        || {
                            if let Some(q) = &qxa {
                                linear4_q8(p, ple_w, q, ra);
                            }
                        },
                        || linear4_q8(p, ple_w, &qxb, rb),
                    );
                }
            }
        }
        let sc = (H as f32).powf(-0.5);
        raw.iter_mut().for_each(|v| *v *= sc);
        let mut ple = vec![0f32; n * ple_w];
        rms(&raw, self.ple_norm, H, &mut ple);
        drop(raw);

        let mut pl = vec![0f32; n * H];
        for (i, l) in self.layers.iter().enumerate() {
            for (dst, src) in pl.chunks_exact_mut(H).zip(ple.chunks_exact(ple_w)) {
                dst.copy_from_slice(&src[i * H..][..H]);
            }
            self.layer(l, &mut x, &pl, n);
        }

        let mut xn = vec![0f32; n * H];
        rms(&x, self.norm, H, &mut xn);
        let mut y = vec![0f32; n * STATE];
        {
            let ((xa, xb), (ya, yb)) = (xn.split_at(half * H), y.split_at_mut(half * STATE));
            rayon::join(|| linear4(&self.eproj, xa, half, ya), || linear4(&self.eproj, xb, n - half, yb));
        }
        let mut state = vec![0f32; STATE];
        for r in y.chunks_exact(STATE) {
            add(&mut state, r);
        }
        state.iter_mut().for_each(|v| *v /= n as f32);
        let mut q = self.q_bias.to_vec();
        linear4(&self.q_proj, &state, 1, &mut q);
        for v in q.chunks_exact_mut(D) {
            let len = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
            v.iter_mut().for_each(|a| *a /= len);
        }
        Ok(q)
    }

    fn layer(&self, l: &Layer, x: &mut [f32], ple: &[f32], n: usize) {
        let (h, hd, kv) = (n / 2, l.hd, l.kv);
        let (qw, kw) = (HEADS * hd, kv * hd);
        let (mut qp, mut kp, mut vp) = (vec![0f32; n * qw], vec![0f32; n * kw], vec![0f32; n * kw]);
        {
            let (xa, xb) = x.split_at(h * H);
            let ((qa, qb), (ka, kb), (va, vb)) = (qp.split_at_mut(h * qw), kp.split_at_mut(h * kw), vp.split_at_mut(h * kw));
            rayon::join(|| l.pre(xa, qa, ka, va), || l.pre(xb, qb, kb, vb));
        }
        let turn = |src: Vec<f32>, heads: usize, w: &[f32]| {
            let mut o = vec![0f32; src.len()];
            for (p, r) in src.chunks_exact(heads * hd).enumerate() {
                for g in 0..heads {
                    rms(&r[g * hd..][..hd], w, hd, &mut o[(g * n + p) * hd..][..hd]);
                }
            }
            o
        };
        let mut q = turn(qp, HEADS, l.n_q);
        let mut k = turn(kp, kv, l.n_k);
        let v = turn(vp, kv, &[]);
        let rope = &self.ropes[l.rope];
        rope.rotate(&mut q, n);
        rope.rotate(&mut k, n);
        let mut attn = vec![0f32; n * qw];
        {
            let (aa, ab) = attn.split_at_mut(h * qw);
            rayon::join(|| attend(&q, &k, &v, n, hd, kv, 0, aa), || attend(&q, &k, &v, n, hd, kv, h, ab));
        }
        drop((q, k, v));
        let ((xa, xb), (aa, ab), (pa, pb)) = (x.split_at_mut(h * H), attn.split_at(h * qw), ple.split_at(h * H));
        rayon::join(|| l.post(xa, aa, pa), || l.post(xb, ab, pb));
    }
}

// 手で書いた命令の経路（x86-64 の avx・aarch64 の neon）を、portable と突き合わせる
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use avx as simd;
    #[cfg(target_arch = "aarch64")]
    use neon as simd;

    #[test]
    fn test_quantize_and_q8_k64_exact() {
        let n = 7usize;
        let inp = 512usize;
        let out = 64usize;
        let mut x = vec![0f32; n * inp];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i % 97) as f32 - 48.0) * 0.03;
        }
        let qp = portable::quantize_x_k64(&x, n, inp);
        let qa = unsafe { simd::quantize_x_k64(&x, n, inp) };
        assert_eq!(qp.q, qa.q);
        assert_eq!(qp.sum, qa.sum);
        for (a, b) in qp.scale.iter().zip(&qa.scale) {
            assert!((a - b).abs() < 1e-7);
        }

        let s: Vec<f32> = (0..out).map(|c| 0.01 + (c % 7) as f32 * 0.005).collect();
        let w2: Vec<u8> = (0..out * (inp / 4)).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let p2 = P2K { out, inp, p: Box::leak(w2.into_boxed_slice()), s: Box::leak(s.clone().into_boxed_slice()) };
        let (mut y2p, mut y2a) = (vec![0f32; n * out], vec![0f32; n * out]);
        portable::linear2_q8(&p2, &qp, &mut y2p);
        unsafe { simd::linear2_q8(&p2, &qa, &mut y2a) };
        let d2 = y2p.iter().zip(&y2a).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d2 < 1e-4, "P2K max diff = {d2}");

        let w4: Vec<u8> = (0..out * (inp / 2)).map(|i| (((i * 37) % 15 + 1) | (((i * 53) % 15 + 1) << 4)) as u8).collect();
        let p4 = P4K { out, inp, p: Box::leak(w4.into_boxed_slice()), s: Box::leak(s.into_boxed_slice()) };
        let (mut y4p, mut y4a) = (vec![0f32; n * out], vec![0f32; n * out]);
        portable::linear4_q8(&p4, out, &qp, &mut y4p);
        unsafe { simd::linear4_q8(&p4, out, &qa, &mut y4a) };
        let d4 = y4p.iter().zip(&y4a).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d4 < 1e-4, "P4K max diff = {d4}");

        let n2 = 48usize;
        let inp2 = 2048usize;
        let out2 = 512usize;
        let mut xb = vec![0f32; n2 * inp2];
        for (i, v) in xb.iter_mut().enumerate() {
            *v = if i % 13 == 0 { 12.7 } else if i % 13 == 1 { -12.7 } else { ((i % 255) as f32 - 127.0) * 0.08 };
        }
        let qbp = portable::quantize_x_k64(&xb, n2, inp2);
        let qba = unsafe { simd::quantize_x_k64(&xb, n2, inp2) };
        assert_eq!(qbp.q, qba.q);
        assert_eq!(qbp.sum, qba.sum);
        let sb: Vec<f32> = (0..out2).map(|c| 0.02 + (c % 5) as f32 * 0.01).collect();
        let wb2: Vec<u8> = (0..out2 * (inp2 / 4)).map(|i| ((i * 97 + 31) & 0xff) as u8).collect();
        let pb2 = P2K { out: out2, inp: inp2, p: Box::leak(wb2.into_boxed_slice()), s: Box::leak(sb.clone().into_boxed_slice()) };
        let (mut y2bp, mut y2ba) = (vec![0f32; n2 * out2], vec![0f32; n2 * out2]);
        portable::linear2_q8(&pb2, &qbp, &mut y2bp);
        unsafe { simd::linear2_q8(&pb2, &qba, &mut y2ba) };
        let d2b = y2bp.iter().zip(&y2ba).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d2b < 1e-3, "P2K 2048 max diff = {d2b}");

        let wb4: Vec<u8> = (0..out2 * (inp2 / 2)).map(|i| (((i * 13) % 15 + 1) | (((i * 29) % 15 + 1) << 4)) as u8).collect();
        let pb4 = P4K { out: out2, inp: inp2, p: Box::leak(wb4.into_boxed_slice()), s: Box::leak(sb.into_boxed_slice()) };
        let (mut y4bp, mut y4ba) = (vec![0f32; n2 * out2], vec![0f32; n2 * out2]);
        portable::linear4_q8(&pb4, out2, &qbp, &mut y4bp);
        unsafe { simd::linear4_q8(&pb4, out2, &qba, &mut y4ba) };
        let d4b = y4bp.iter().zip(&y4ba).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d4b < 1e-3, "P4K 2048 max diff = {d4b}");
    }

    fn close(a: &[f32], b: &[f32], what: &str) {
        let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(a.len() == b.len() && top > 0.0 && d <= 1e-4 * (1.0 + top), "{what}: max diff = {d}（値の大きさ {top}）");
    }

    // 線形（fp32 のまま掛ける 4-bit・2-bit）・正規化・注意・節との内積
    #[test]
    fn test_simd_matches_portable() {
        let (n, inp, out) = (5usize, 512usize, 64usize);
        let x: Vec<f32> = (0..n * inp).map(|i| ((i * 31 % 101) as f32 - 50.0) * 0.02).collect();
        let s: &'static [f32] = Box::leak((0..out).map(|c| 0.01 + (c % 7) as f32 * 0.005).collect::<Vec<f32>>().into_boxed_slice());
        let bytes = |len: usize, mul: usize| -> &'static [u8] { Box::leak((0..len).map(|i| ((i * mul + 11) & 0xff) as u8).collect::<Vec<u8>>().into_boxed_slice()) };

        let p4 = P4 { inp, blocks: out / 16, p: bytes(out / 16 * inp * 8, 37), s };
        let (mut ya, mut yb) = (vec![0f32; n * out], vec![0f32; n * out]);
        portable::linear4(&p4, &x, n, &mut ya);
        unsafe { simd::linear4(&p4, &x, n, &mut yb) };
        close(&ya, &yb, "linear4");

        let p2 = P2 { inp, blocks: out / 16, p: bytes(out / 16 * inp * 4, 73), s };
        let (mut ya, mut yb) = (vec![0f32; n * out], vec![0f32; n * out]);
        portable::linear2(&p2, &x, n, &mut ya);
        unsafe { simd::linear2(&p2, &x, n, &mut yb) };
        close(&ya, &yb, "linear2");

        let w: Vec<f32> = (0..inp).map(|j| 0.5 + (j % 9) as f32 * 0.1).collect();
        for wt in [&w[..], &[][..]] {
            let (mut ya, mut yb) = (vec![0f32; n * inp], vec![0f32; n * inp]);
            portable::rms(&x, wt, inp, &mut ya);
            unsafe { simd::rms(&x, wt, inp, &mut yb) };
            close(&ya, &yb, "rms");
        }

        // 注意: 問い [頭][行][hd]、鍵と値 [kv][行][hd]。出力の行は from から
        let (rows, hd) = (7usize, 128usize);
        for kv in [HEADS, 1] {
            let q: Vec<f32> = (0..HEADS * rows * hd).map(|i| ((i * 17 % 61) as f32 - 30.0) * 0.01).collect();
            let k: Vec<f32> = (0..kv * rows * hd).map(|i| ((i * 29 % 53) as f32 - 26.0) * 0.01).collect();
            let v: Vec<f32> = (0..kv * rows * hd).map(|i| ((i * 13 % 47) as f32 - 23.0) * 0.02).collect();
            for (from, take) in [(0usize, rows), (3, rows - 3)] {
                let (mut oa, mut ob) = (vec![0f32; take * HEADS * hd], vec![0f32; take * HEADS * hd]);
                portable::attend(&q, &k, &v, rows, hd, kv, from, &mut oa);
                unsafe { simd::attend(&q, &k, &v, rows, hd, kv, from, &mut ob) };
                close(&oa, &ob, "attend");
            }
        }

        // GELU × b（長さは 4・8 の倍数でない。端の分も通す）
        let ga: Vec<f32> = (0..1003).map(|i| (i as f32 - 500.0) * 0.02).collect();
        let gb: Vec<f32> = (0..ga.len()).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        let (mut oa, mut ob) = (vec![0f32; ga.len()], vec![0f32; ga.len()]);
        portable::gelu_mul(&ga, &gb, &mut oa);
        unsafe { simd::gelu_mul(&ga, &gb, &mut ob) };
        close(&oa, &ob, "gelu_mul");

        let d = 256usize;
        let qv: Vec<f32> = (0..d).map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05).collect();
        let node = bytes(9 * d / 2, 41);
        let (mut oa, mut ob) = (vec![0f32; 9], vec![0f32; 9]);
        portable::dots4(&qv, node, &mut oa);
        unsafe { simd::dots4(&qv, node, &mut ob) };
        close(&oa, &ob, "dots4");
    }

    // 動的 int8 の経路: 行の数が奇数（2 行ずつの残り）でも、量子化は portable と同じ値、線形は目盛りを掛ける順の差だけ
    #[test]
    fn test_q8_odd_rows() {
        for n in [1usize, 2, 3, 49] {
            let (inp, out) = (256usize, 16usize);
            let x: Vec<f32> = (0..n * inp).map(|i| ((i * 19 % 211) as f32 - 105.0) * 0.011).collect();
            let (qp, qs) = (portable::quantize_x_k64(&x, n, inp), unsafe { simd::quantize_x_k64(&x, n, inp) });
            assert!(qp.q == qs.q && qp.sum == qs.sum, "quantize n = {n}");
            let s: &'static [f32] = Box::leak((0..out).map(|c| 0.02 + (c % 5) as f32 * 0.01).collect::<Vec<f32>>().into_boxed_slice());
            let w2: Vec<u8> = (0..out * (inp / 4)).map(|i| ((i * 97 + 31) & 0xff) as u8).collect();
            let p2 = P2K { out, inp, p: Box::leak(w2.into_boxed_slice()), s };
            let (mut ya, mut yb) = (vec![0f32; n * out], vec![0f32; n * out]);
            portable::linear2_q8(&p2, &qp, &mut ya);
            unsafe { simd::linear2_q8(&p2, &qs, &mut yb) };
            close(&ya, &yb, "P2K");
            let w4: Vec<u8> = (0..out * (inp / 2)).map(|i| ((i * 53 + 7) & 0xff) as u8).collect();
            let p4 = P4K { out, inp, p: Box::leak(w4.into_boxed_slice()), s };
            let (mut ya, mut yb) = (vec![0f32; n * out], vec![0f32; n * out]);
            portable::linear4_q8(&p4, out, &qp, &mut ya);
            unsafe { simd::linear4_q8(&p4, out, &qs, &mut yb) };
            close(&ya, &yb, "P4K");
        }
    }
}
