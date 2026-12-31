// ans4: 4 ビットの番号の並びの無劣化の圧縮（表で引く ANS）の読み手（書き手と形の説明は hts/ans4.py）。
// 番号 16 個の割り当て（u16 LE。合計 2048）、流れごとの（始めの状態 u16、バイト数 u16）、流れの全部。壊れた中身は Err にする（範囲の外は読まない）。
use anyhow::{bail, Context, Result};

use crate::huff::peek;

const R: u32 = 11;
pub const L: usize = 1 << R;
const LANE: usize = 1 << 13; // 流れ 1 本ぶんの、もとのバイト数

// 状態 → 次の状態の元 << 8 | 読むビット数 << 4 | 番号
pub fn table(q: &[u16; 16]) -> Result<Box<[u32; L]>> {
    if q.iter().map(|&x| x as usize).sum::<usize>() != L {
        bail!("ans4: 割り当ての合計が {L} でない");
    }
    let mut tab = Box::new([0u32; L]);
    let mut at = 0;
    for (s, &n) in q.iter().enumerate() {
        for _ in 0..n {
            tab[at] = s as u32;
            at = (at + (L >> 1) + (L >> 3) + 3) % L;
        }
    }
    let mut next = q.map(u32::from);
    for e in tab.iter_mut() {
        let n = &mut next[*e as usize];
        let nb = R - n.ilog2();
        *e |= ((*n << nb) - L as u32) << 8 | nb << 4;
        *n += 1;
    }
    Ok(tab)
}

// 同じ長さの N 本を並べて進める（1 本ずつより速い）
fn run<const N: usize>(tab: &[u32; L], s: [&[u8]; N], mut x: [usize; N], out: [&mut [u8]; N]) -> bool {
    let (mut at, n) = ([0usize; N], out[0].len());
    for i in (0..n).step_by(2) {
        for k in 0..N {
            // 番号 4 つ（44 ビット以下）ずつ
            let (mut w, mut used) = (peek(s[k], at[k]), 0);
            for b in &mut out[k][i..n.min(i + 2)] {
                *b = 0;
                for shift in [0, 4] {
                    let e = tab[x[k] % L];
                    let nb = e >> 4 & 15;
                    *b |= ((e & 15) as u8) << shift;
                    x[k] = (e >> 8) as usize + (w & ((1 << nb) - 1)) as usize;
                    w >>= nb;
                    used += nb as usize;
                }
            }
            at[k] += used;
        }
    }
    (0..N).all(|k| x[k] == 0 && at[k].div_ceil(8) == s[k].len())
}

/// enc（encode_many の出力の 1 つ）を out に展開する。out の長さは、もとの長さと同じにしておく
pub fn decode(enc: &[u8], out: &mut [u8]) -> Result<()> {
    let lanes = out.len().div_ceil(LANE);
    let (head, mut rest) = enc.split_at_checked(32 + 4 * lanes).context("ans4: 中身が短い")?;
    let mut nums = head.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let q: [u16; 16] = std::array::from_fn(|_| nums.next().unwrap());
    if lanes == 0 {
        return if rest.is_empty() { Ok(()) } else { bail!("ans4: 余分な中身がある") };
    }
    let tab = table(&q)?;
    let mut all = Vec::with_capacity(lanes);
    for o in out.chunks_mut(LANE) {
        let (x, n) = (nums.next().unwrap() as usize, nums.next().unwrap() as usize);
        let (s, r) = rest.split_at_checked(n).context("ans4: 流れが途中で切れている")?;
        all.push((s, x, o));
        rest = r;
    }
    let mut ok = rest.is_empty() && all.iter().all(|a| a.1 < L);
    for g in all.chunks_mut(4) {
        match g {
            [a, b, c, d] if d.2.len() == LANE => ok &= run(&tab, [a.0, b.0, c.0, d.0], [a.1, b.1, c.1, d.1], [&mut *a.2, &mut *b.2, &mut *c.2, &mut *d.2]),
            g => g.iter_mut().for_each(|a| ok &= run(&tab, [a.0], [a.1], [&mut *a.2])),
        }
    }
    if !ok {
        bail!("ans4: 中身が壊れている");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // `python hts/ans4.py` が出す例
    fn sample() -> (Vec<u8>, [u8; 6]) {
        let hex = "ab00aa040002ab0000000000000000000000000000000000000000000000000037040300a6bc02";
        ((0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect(), [0x21, 0x12, 0x11, 0x31, 0x21, 0x10])
    }

    #[test]
    fn test_ans4_reads_the_python_writer() {
        let (e, want) = sample();
        let mut out = [0u8; 6];
        decode(&e, &mut out).unwrap();
        assert_eq!(out, want);
        // 番号が 1 種類だけ（ビットは 1 つも読まない）で、5 本（4 本まとめて ＋ 短い 1 本）
        let mut one = vec![0u8; 32];
        one[7 * 2..7 * 2 + 2].copy_from_slice(&2048u16.to_le_bytes());
        one.extend([0; 5 * 4]);
        let mut out = vec![0u8; 4 * LANE + 3];
        decode(&one, &mut out).unwrap();
        assert!(out.iter().all(|&x| x == 0x77));
        decode(&[0; 32], &mut []).unwrap();
    }

    #[test]
    fn test_ans4_rejects_broken_input() {
        let (e, _) = sample();
        let bad = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut x = e.clone();
            f(&mut x);
            decode(&x, &mut [0u8; 6]).is_err()
        };
        assert!(bad(&|x| x.truncate(20)) && bad(&|x| x.truncate(35)), "頭が短い");
        assert!(bad(&|x| { x.pop(); }) && bad(&|x| x.push(0)), "流れの過不足");
        assert!(bad(&|x| x[0] ^= 1), "割り当ての合計");
        assert!(bad(&|x| x[33] = 255), "始めの状態が大きすぎる");
        assert!(bad(&|x| x[34] = 255), "流れの長さが大きすぎる");
        assert!(decode(&e, &mut [0u8; 5]).is_err() && decode(&e, &mut [0u8; LANE + 1]).is_err(), "もとの長さが違う");
        // でたらめな中身で落ちない（結果は問わない）
        let mut s = 1u64;
        for _ in 0..2000 {
            let mut x = e.clone();
            for _ in 0..3 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let i = (s >> 33) as usize % x.len();
                x[i] = (s >> 20) as u8;
            }
            let _ = decode(&x, &mut [0u8; 6]);
        }
    }
}
