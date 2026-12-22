// 画像の読み手: SigLIP-2 Base（224 x 224・区画 16・12 層・幅 768）と 5 段の頭 → 5 段の問いのベクトル（5 x 256。段ごとに長さ 1）。
// 画像パック（vision.json・vision.bin。hts/vision_pack.py が作る）の行列は 4 ビットで、huff8 で縮めてある。
// 常駐メモリを増やさないよう、パックはマップせず、行列を 1 つずつ読み、同じ置き場に展開して使う。
use crate::enc::{avx_on, D};
use crate::enc_g::{gelu_mul, linear4_q8, quantize_x_k64, QuantX, P4K};
use crate::huff;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasher, RandomState};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const SIDE: usize = 224;
const PATCH: usize = 16;
const GRID: usize = SIDE / PATCH;
const N: usize = GRID * GRID;
const W: usize = 768;
const FF: usize = 3072;
const HEADS: usize = 12;
const LAYERS: usize = 12;
const EPS: f32 = 1e-6; // SigLIP の LayerNorm
const EPS_HEAD: f32 = 1e-5; // 5 段の頭の LayerNorm

struct Section {
    at: u64,
    size: usize,
    raw: usize, // 展開したあとの大きさ（縮めていない区画では size と同じ）
    crc: u32,   // 中身の CRC-32。読むたびに確かめる（壊れたパックで、黙って違う答えを出さないように）
}

pub struct Vision {
    file: File,
    sections: HashMap<String, Section>,
    pub fusion: Value,
    enc: Vec<u8>, // 縮めたままの行列の置き場
    raw: Vec<u8>, // 展開した行列の置き場
    last: Option<(u64, usize, Vec<f32>)>, // 直前の 1 枚（中身のハッシュ・長さ・結果）。質問に答えた呼び直しで計算し直さない
    hash: RandomState,
}

impl Vision {
    /// core: 組になる本体の sha256（目録の sha256）
    pub fn open(dir: &Path, core: &str) -> Result<Self> {
        let man: Value = serde_json::from_slice(&std::fs::read(dir.join("vision.json"))?).context("vision.json が読めない")?;
        ensure!(man["coreSha256"].as_str() == Some(core), "画像パックと本体の組が違う（同じ版の zeiban と zeiban-vision を使う）");
        let shape = ["image", "patch", "dim", "heads", "layers"].map(|k| man[k].as_u64().unwrap_or(0) as usize);
        ensure!(shape == [SIDE, PATCH, W, HEADS, LAYERS], "vision.json の形に対応していない");
        let file = File::open(dir.join("vision.bin"))?;
        let len = file.metadata()?.len();
        ensure!(man["bytes"].as_u64() == Some(len), "vision.bin の大きさが目録と合わない");
        let mut sections = HashMap::new();
        for (k, s) in man["sections"].as_object().context("vision.json の sections")? {
            let get = |f: &str| s[f].as_u64().with_context(|| format!("vision.json の {k}.{f}"));
            let (at, size) = (get("offset")?, get("size")?);
            ensure!(at.checked_add(size).is_some_and(|e| e <= len), "{k}: 区画がファイルの外にある");
            let raw = match (s["codec"].as_str(), s["layout"].as_str()) {
                (Some("huff8"), Some("k128")) => get("raw")?,
                (None, None) => size,
                _ => bail!("{k}: 知らない形の区画"),
            };
            ensure!(raw <= 1 << 24, "{k}: 区画が大きすぎる");
            sections.insert(k.clone(), Section { at, size: size as usize, raw: raw as usize, crc: get("crc32")? as u32 });
        }
        Ok(Self { file, sections, fusion: man["fusion"].clone(), enc: Vec::new(), raw: Vec::new(), last: None, hash: RandomState::new() })
    }

    // 区画を、そのまま buf に読む
    fn read(file: &mut File, s: &Section, buf: &mut Vec<u8>) -> Result<()> {
        buf.resize(s.size, 0);
        file.seek(SeekFrom::Start(s.at))?;
        file.read_exact(buf)?;
        ensure!(crc32fast::hash(buf) == s.crc, "画像パック（vision.bin）の中身が壊れている。入れ直す");
        Ok(())
    }

    fn section(&self, name: &str) -> Result<&Section> {
        self.sections.get(name).with_context(|| format!("vision.json に {name} が無い"))
    }

    fn f32s(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        let s = self.sections.get(name).with_context(|| format!("vision.json に {name} が無い"))?;
        ensure!(s.size == n * 4 && s.raw == s.size, "{name}: 大きさが合わない");
        Self::read(&mut self.file, s, &mut self.enc)?;
        Ok(self.enc.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    fn f16s(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        let s = self.sections.get(name).with_context(|| format!("vision.json に {name} が無い"))?;
        ensure!(s.size == n * 2 && s.raw == s.size, "{name}: 大きさが合わない");
        Self::read(&mut self.file, s, &mut self.enc)?;
        Ok(self.enc.chunks_exact(2).map(|b| f16(u16::from_le_bytes([b[0], b[1]]))).collect())
    }

    // 行列 name（out x inp）の行 from..from + rows を x に掛け、偏りを足した n x rows を返す
    fn linear(&mut self, name: &str, (out, inp): (usize, usize), (from, rows): (usize, usize), x: &Quant) -> Result<Vec<f32>> {
        let (scale, bias) = (self.f32s(&format!("{name}.s"), out)?, self.f16s(&format!("{name}.b"), out)?);
        ensure!(self.section(name)?.raw == out * inp / 2, "{name}: 大きさが合わない");
        let s = &self.sections[name];
        Self::read(&mut self.file, s, &mut self.enc)?;
        self.raw.resize(s.raw, 0);
        huff::decode(&self.enc, &mut self.raw).with_context(|| name.to_string())?;
        Ok(x.mul(&P4K::new(rows, inp, &self.raw[from * inp / 2..][..rows * inp / 2], &scale[from..][..rows]), &bias[from..][..rows]))
    }

    fn norm(&mut self, name: &str, eps: f32, x: &[f32]) -> Result<Vec<f32>> {
        let w = self.f16s(name, 2 * W)?;
        let mut y = x.to_vec();
        for r in y.chunks_exact_mut(W) {
            let m = r.iter().sum::<f32>() / W as f32;
            let v = r.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / W as f32;
            let s = 1.0 / (v + eps).sqrt();
            for ((a, g), b) in r.iter_mut().zip(&w[..W]).zip(&w[W..]) {
                *a = (*a - m) * s * g + b;
            }
        }
        Ok(y)
    }

    // fc2(gelu(fc1(x)))。GELU は tanh の近似（SigLIP の gelu_pytorch_tanh）
    fn mlp(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let mut h = self.linear(&format!("{name}.fc1"), (FF, W), (0, FF), &Quant::new(x, W))?;
        let one = vec![1f32; h.len()];
        let y = h.clone();
        gelu_mul(&y, &one, &mut h);
        self.linear(&format!("{name}.fc2"), (W, FF), (0, W), &Quant::new(&h, FF))
    }

    /// 224 x 224 の RGB → 5 段の問いのベクトル（5 x 256）
    pub fn embed(&mut self, rgb: &[u8]) -> Result<Vec<f32>> {
        ensure!(rgb.len() == SIDE * SIDE * 3, "画像の大きさが {SIDE} x {SIDE} でない");
        let mut x = self.f16s("v.pos", N * W)?;
        {
            let (w, b) = (self.f16s("v.patch", W * W)?, self.f16s("v.patch.b", W)?);
            // 区画ごとの値を、重みと同じ順（色・行・列）に並べる
            let mut p = vec![0f32; N * W];
            for (i, r) in p.chunks_exact_mut(W).enumerate() {
                let (gy, gx) = (i / GRID * PATCH, i % GRID * PATCH);
                for (j, v) in r.iter_mut().enumerate() {
                    let (c, y, z) = (j / (PATCH * PATCH), j / PATCH % PATCH, j % PATCH);
                    *v = (rgb[((gy + y) * SIDE + gx + z) * 3 + c] as f32 / 255.0 - 0.5) / 0.5;
                }
            }
            halves(&mut x, W, |from, y| dense(&w, &b, &p[from * W..], y));
        }
        for i in 0..LAYERS {
            let l = format!("v.l{i}");
            let h = Quant::new(&self.norm(&format!("{l}.n1"), EPS, &x)?, W);
            let [q, k, v] = ["q", "k", "v"].map(|m| self.linear(&format!("{l}.{m}"), (W, W), (0, W), &h));
            let a = attention(&q?, &k?, &v?);
            add(&mut x, &self.linear(&format!("{l}.o"), (W, W), (0, W), &Quant::new(&a, W))?);
            let h = self.norm(&format!("{l}.n2"), EPS, &x)?;
            add(&mut x, &self.mlp(&l, &h)?);
        }
        let h = Quant::new(&self.norm("v.post", EPS, &x)?, W);
        let probe = Quant::new(&self.f16s("v.probe", W)?, W);
        let q = self.linear("v.pool.qkv", (3 * W, W), (0, W), &probe)?;
        let kv = self.linear("v.pool.qkv", (3 * W, W), (W, 2 * W), &h)?;
        let (mut k, mut v) = (Vec::with_capacity(N * W), Vec::with_capacity(N * W));
        for r in kv.chunks_exact(2 * W) {
            k.extend_from_slice(&r[..W]);
            v.extend_from_slice(&r[W..]);
        }
        let mut f = self.linear("v.pool.o", (W, W), (0, W), &Quant::new(&attention(&q, &k, &v), W))?;
        let h = self.norm("v.pool.n", EPS, &f)?;
        add(&mut f, &self.mlp("v.pool", &h)?);

        let h = Quant::new(&self.norm("v.head.n", EPS_HEAD, &f)?, W);
        let mut z = self.linear("v.head.mlp", (W, W), (0, W), &h)?;
        z.iter_mut().for_each(|a| *a = gelu_erf(*a));
        let z = Quant::new(&z, W);
        let mut out = Vec::with_capacity(5 * D);
        for t in 0..5 {
            let q = self.linear(&format!("v.head.h{t}"), (D, W), (0, D), &z)?;
            let len = q.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
            out.extend(q.iter().map(|a| a / len));
        }
        ensure!(out.iter().all(|a| a.is_finite()), "画像の計算の結果が数でない");
        Ok(out)
    }

    /// 画像ファイルの中身 → 5 段の問いのベクトル。直前と同じ中身なら、計算し直さない
    pub fn image(&mut self, bytes: &[u8], rgb224: impl FnOnce(&[u8]) -> Result<Vec<u8>>) -> Result<Vec<f32>> {
        let key = self.hash.hash_one(bytes);
        if let Some((k, n, q)) = &self.last {
            if (*k, *n) == (key, bytes.len()) {
                return Ok(q.clone());
            }
        }
        let q = self.embed(&rgb224(bytes)?)?;
        self.last = Some((key, bytes.len(), q.clone()));
        Ok(q)
    }
}

// 8 ビットにした入力。行を 2 つに分け、2 スレッドで計算する
struct Quant([Option<QuantX>; 2]);

impl Quant {
    fn new(x: &[f32], inp: usize) -> Self {
        let n = x.len() / inp;
        let (a, b) = x.split_at(n / 2 * inp);
        let q = |x: &[f32]| (!x.is_empty()).then(|| quantize_x_k64(x, x.len() / inp, inp));
        let (a, b) = rayon::join(|| q(a), || q(b));
        Self([a, b])
    }

    fn mul(&self, p: &P4K, bias: &[f32]) -> Vec<f32> {
        let rows = bias.len();
        let n = |q: &Option<QuantX>| q.as_ref().map_or(0, |q| q.n);
        let mut y = bias.repeat(n(&self.0[0]) + n(&self.0[1]));
        let (a, b) = y.split_at_mut(n(&self.0[0]) * rows);
        let run = |q: &Option<QuantX>, y: &mut [f32]| {
            if let Some(q) = q {
                linear4_q8(p, rows, q, y);
            }
        };
        rayon::join(|| run(&self.0[0], a), || run(&self.0[1], b));
        y
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

// y（行の幅 w）を 2 つに分けて f（始まりの行, 行の並び）を 2 スレッドで動かす
fn halves(y: &mut [f32], w: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let h = y.len() / w / 2;
    let (a, b) = y.split_at_mut(h * w);
    rayon::join(|| f(0, a), || f(h, b));
}

// AVX2 のある x86-64 では、同じ計算を AVX2 で組み立てたものを使う（ほかの CPU は、組み立ての既定の命令のまま）
macro_rules! wide {
    ($(fn $f:ident / $avx:ident / $body:ident ($($a:ident: $t:ty),*);)*) => {$(
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $avx($($a: $t),*) {
            $body($($a),*)
        }
        fn $f($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            if avx_on() {
                // SAFETY: avx_on は CPU に AVX2 と FMA があるときだけ真
                return unsafe { $avx($($a),*) };
            }
            $body($($a),*)
        }
    )*};
}
wide! {
    fn dense / dense_avx / dense_body (w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]);
    fn attend / attend_avx / attend_body (q: &[f32], k: &[f32], v: &[f32], from: usize, out: &mut [f32]);
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for j in 0..16 {
            s[j] += x[j] * y[j];
        }
    }
    s.iter().sum()
}

// y += w x + b（fp32。w は幅 x 幅）
#[inline(always)]
fn dense_body(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
    for (r, o) in x.chunks_exact(W).zip(y.chunks_exact_mut(W)) {
        for ((o, wr), b) in o.iter_mut().zip(w.chunks_exact(W)).zip(b) {
            *o += dot(wr, r) + b;
        }
    }
}

// 頭 12 個の注意。q・k・v は 行 x 幅。out は、行 from からの分
#[inline(always)]
fn attend_body(q: &[f32], k: &[f32], v: &[f32], from: usize, out: &mut [f32]) {
    const HD: usize = W / HEADS;
    let norm = 1.0 / (HD as f32).sqrt();
    let mut p = vec![0f32; k.len() / W];
    for (o, q) in out.chunks_exact_mut(W).zip(q[from * W..].chunks_exact(W)) {
        for h in 0..HEADS {
            let at = h * HD;
            let mut mx = f32::NEG_INFINITY;
            for (p, k) in p.iter_mut().zip(k.chunks_exact(W)) {
                *p = dot(&q[at..at + HD], &k[at..at + HD]) * norm;
                mx = mx.max(*p);
            }
            let mut sum = 0f32;
            for p in &mut p {
                *p = (*p - mx).exp();
                sum += *p;
            }
            let o = &mut o[at..at + HD];
            o.fill(0.0);
            for (p, v) in p.iter().zip(v.chunks_exact(W)) {
                let p = p / sum;
                for (o, v) in o.iter_mut().zip(&v[at..at + HD]) {
                    *o += p * v;
                }
            }
        }
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; q.len()];
    halves(&mut out, W, |from, o| attend(q, k, v, from, o));
    out
}

// IEEE 754 の半精度 → 単精度
fn f16(h: u16) -> f32 {
    let (s, e, m) = (((h >> 15) as u32) << 31, (h >> 10 & 31) as u32, (h & 1023) as u32);
    match e {
        0 => f32::from_bits(s | (m as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(s | 0x7f80_0000 | m << 13),
        _ => f32::from_bits(s | (e + 112) << 23 | m << 13),
    }
}

// 正確な GELU: x Φ(x)。erfc は Numerical Recipes の近似（相対誤差 1.2e-7 以下）
fn gelu_erf(x: f32) -> f32 {
    let (x, z) = (x as f64, (x as f64).abs() * std::f64::consts::FRAC_1_SQRT_2);
    let t = 1.0 / (1.0 + 0.5 * z);
    let c = [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368, -1.26551223];
    let erfc = t * (-z * z + c.iter().fold(0.0, |a, b| a * t + b)).exp();
    (x * if x < 0.0 { 0.5 * erfc } else { 1.0 - 0.5 * erfc }) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16() {
        for (h, x) in [(0x0000, 0.0), (0x3c00, 1.0), (0xc000, -2.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0x03ff, 6.097_555_2e-5), (0x7bff, 65504.0)] {
            assert_eq!(f16(h), x);
        }
        assert!(f16(0x7c00).is_infinite() && f16(0x7e00).is_nan());
    }

    #[test]
    fn test_gelu_erf() {
        // PyTorch の nn.GELU()
        for (x, y) in [(0.0f32, 0.0f32), (1.0, 0.841_344_7), (-1.0, -0.158_655_3), (0.3, 0.185_373_4), (-3.0, -0.004_049_7), (4.0, 3.999_873_3)] {
            assert!((gelu_erf(x) - y).abs() < 1e-6, "{x}: {} ≠ {y}", gelu_erf(x));
        }
    }

    #[test]
    fn test_attention_matches_plain() {
        let gen = |m: usize, n: usize| -> Vec<f32> { (0..n * W).map(|i| ((i * m % 211) as f32 - 105.0) * 0.01).collect() };
        let (q, k, v) = (gen(31, 5), gen(37, 7), gen(41, 7));
        let out = attention(&q, &k, &v);
        for (r, h) in [(0, 0), (3, 5), (4, 11)] {
            let s: Vec<f64> = (0..7).map(|j| (0..64).map(|d| q[r * W + h * 64 + d] as f64 * k[j * W + h * 64 + d] as f64).sum::<f64>() / 8.0).collect();
            let z: f64 = s.iter().map(|x| x.exp()).sum();
            for d in [0, 63] {
                let want: f64 = (0..7).map(|j| s[j].exp() / z * v[j * W + h * 64 + d] as f64).sum();
                assert!((out[r * W + h * 64 + d] as f64 - want).abs() < 1e-5);
            }
        }
    }
}
