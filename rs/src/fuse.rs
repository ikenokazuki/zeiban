// 文字と写真の問いのベクトルの合わせ方: q' = 正規化(q + g × q_img)。g は、段ごとに、文字だけの採点の迷い具合から決める。
use crate::enc::D;
use anyhow::{Context, Result};
use serde_json::Value;

/// 写真の重みの係数（画像パックの目録の fusion）。段ごとの θ と、文字だけの確度が tau 以上なら写真を使わない線
pub struct Fusion {
    pub us: [([f64; 5], f64); 5], // 米国の小包を使う要求。5 段とも（コアが 6 桁を決める一式では、8・10 桁の段だけ）
    pub core: [[f64; 4]; 3],      // それ以外。2・4・6 桁の段だけ（確度の項は無い）
}

impl Fusion {
    pub fn new(v: &Value) -> Result<Self> {
        let get = |a: &str, b: &str| serde_json::from_value::<Vec<Value>>(v[a][b].clone()).with_context(|| format!("vision.json の fusion.{a}.{b}"));
        let (th, tau): ([[f64; 5]; 5], [f64; 5]) = (serde_json::from_value(get("us", "theta")?.into())?, serde_json::from_value(get("us", "tau")?.into())?);
        Ok(Self { us: std::array::from_fn(|t| (th[t], tau[t])), core: serde_json::from_value(get("core", "theta")?.into())? })
    }
}

/// 段の対数確率 → エントロピー ÷ ln(節の数)（0 = 迷いなし、1 = 全部同じ）
pub fn entropy(s: &[f32]) -> f64 {
    s.iter().map(|&x| (x as f64).exp().max(1e-9)).map(|p| -p * p.ln()).sum::<f64>() / (s.len() as f64).ln()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// 写真の重み（0〜2.5）。theta の並びは [定数, エントロピー, 文字と写真の内積, ln(1 + トークンの数), 確度のロジット]
pub fn gate(theta: &[f64], h: f64, cos: f64, tokens: usize, conf: Option<(f64, f64)>) -> f64 {
    let mut z = theta[0] + theta[1] * h + theta[2] * cos + theta[3] * (tokens as f64).ln_1p();
    if let Some((c, tau)) = conf {
        if tau < 1.0 && c >= tau {
            return 0.0;
        }
        let c = c.clamp(1e-3, 1.0 - 1e-3);
        z += theta[4] * (c.ln() - (-c).ln_1p());
    }
    2.5 * sigmoid(z)
}

pub fn cos(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

/// q（1 段。長さ 1）に g × qi を足して、長さを 1 に戻す
pub fn add(q: &mut [f32], qi: &[f32], g: f64) {
    debug_assert!(q.len() == D && qi.len() == D);
    if g == 0.0 {
        return;
    }
    q.iter_mut().zip(qi).for_each(|(a, b)| *a += g as f32 * b);
    let n = cos(q, q).sqrt().max(1e-12) as f32;
    q.iter_mut().for_each(|a| *a /= n);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gate() {
        // σ(0) = 0.5 → 1.25。確度が線以上なら写真を使わない。線が 1.0 の段は、確度が高くても使う
        assert_eq!(gate(&[0.0; 5], 0.3, 0.5, 20, Some((0.5, 0.92))), 1.25);
        assert_eq!(gate(&[0.0; 5], 0.3, 0.5, 20, Some((0.92, 0.92))), 0.0);
        assert_eq!(gate(&[0.0; 5], 0.3, 0.5, 20, Some((0.999, 1.0))), 1.25);
        let z: f64 = -0.5 + 0.6 * 0.3 + 0.2 * 0.5 - 0.2 * 21f64.ln();
        assert!((gate(&[-0.5, 0.6, 0.2, -0.2], 0.3, 0.5, 20, None) - 2.5 / (1.0 + (-z).exp())).abs() < 1e-12);
        let want = 2.5 / (1.0 + (-(z - 0.3 * (0.8f64 / 0.2).ln())).exp());
        assert!((gate(&[-0.5, 0.6, 0.2, -0.2, -0.3], 0.3, 0.5, 20, Some((0.8, 0.92))) - want).abs() < 1e-12);
    }

    #[test]
    fn test_entropy_and_add() {
        assert!((entropy(&[(0.25f32).ln(); 4]) - 1.0).abs() < 1e-6 && entropy(&[0.0, -100.0, -100.0]) < 1e-6);
        let (mut q, mut i) = (vec![0f32; D], vec![0f32; D]);
        (q[0], i[1]) = (1.0, 1.0);
        let keep = q.clone();
        add(&mut q, &i, 0.0);
        assert_eq!(q, keep);
        add(&mut q, &i, 1.0);
        assert!((q[0] - 0.5f32.sqrt()).abs() < 1e-6 && (q[1] - 0.5f32.sqrt()).abs() < 1e-6);
    }
}
