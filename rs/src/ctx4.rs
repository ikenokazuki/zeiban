// ctx4: 前に読んだ値を見て割り当てを切り替える ANS の読み手（書き手と形の説明は hts/ctx4.py）。壊れた中身は Err にする（範囲の外は読まない）。
use std::collections::HashMap;

use anyhow::{ensure, Context, Result};

use crate::ans::{table, L};
use crate::huff::peek;

const NEAR: usize = 13; // near4・near8 の似方の組の数
const GAP: usize = 17 * 17; // post4 の差の場合の数（前の差・その前の差）。続けて、回数の場合が 17 × 16
const BROKEN: &str = "ctx4: 中身が壊れている";

// 1 本の流れ
struct Flow<'a> {
    tabs: Vec<Option<Box<[u32; L]>>>, // 場合ごとの表（使わない場合は None）
    b: &'a [u8],
    at: usize, // 読んだビット数
    w: u64,    // 先に読んだビットと、その数
    left: usize,
    x: usize, // 状態
}

impl<'a> Flow<'a> {
    // → (割り当ての前にある side バイト, 流れ)
    fn open(enc: &'a [u8], side: usize, n_ctx: usize) -> Result<(Vec<u8>, Self)> {
        let (h, rest) = enc.split_first_chunk::<6>().context(BROKEN)?;
        let (z, b) = rest.split_at_checked(u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize).context(BROKEN)?;
        let mut head = inflate(z, side + n_ctx * 32)?;
        ensure!(head.len() == side + n_ctx * 32, BROKEN);
        let q = head.split_off(side);
        let (lo, hi) = q.split_at(n_ctx * 16);
        let tabs = lo
            .chunks_exact(16)
            .zip(hi.chunks_exact(16))
            .map(|(a, b)| {
                let f: [u16; 16] = std::array::from_fn(|i| u16::from_le_bytes([a[i], b[i]]));
                if f == [0; 16] { Ok(None) } else { table(&f).map(Some) }
            })
            .collect::<Result<_>>()?;
        Ok((head, Self { tabs, b, at: 0, w: 0, left: 0, x: u16::from_le_bytes([h[4], h[5]]) as usize }))
    }

    // n ビット（56 まで）
    #[inline(always)]
    fn take(&mut self, n: usize) -> usize {
        if self.left < n {
            (self.w, self.left) = (peek(self.b, self.at), 56);
        }
        let v = self.w & ((1 << n) - 1);
        self.w >>= n;
        self.left -= n;
        self.at += n;
        v as usize
    }

    #[inline(always)]
    fn next(&mut self, c: usize) -> Option<usize> {
        let e = *self.tabs.get(c)?.as_ref()?.get(self.x)?;
        self.x = (e >> 8) as usize + self.take((e >> 4 & 15) as usize);
        Some((e & 15) as usize)
    }

    // 1〜32,767 の数 → (番号, 数)。番号 0〜2 は 1〜3、ほかは 2^(番号 − 1) ＋ 残りのビット
    #[inline(always)]
    fn num(&mut self, c: usize) -> Option<(usize, usize)> {
        let s = self.next(c)?;
        Some((s, if s < 3 { s + 1 } else { (1 << (s - 1)) + self.take(s - 1) }))
    }

    fn end(self) -> Result<()> {
        ensure!(self.x == 0 && self.at.div_ceil(8) == self.b.len(), BROKEN);
        Ok(())
    }
}

fn inflate(z: &[u8], max: usize) -> Result<Vec<u8>> {
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(z, max).ok().context(BROKEN)
}

/// 番号のベクトルの表（1 バイトに値 2 つ。rows 行）
pub fn near4(enc: &[u8], rows: usize, out: &mut [u8]) -> Result<()> {
    ensure!(rows > 0 && !out.is_empty() && out.len() % rows == 0, BROKEN);
    let w = out.len() / rows;
    let (side, mut f) = Flow::open(enc, 3 * rows, NEAR * 16)?;
    let zero = vec![0u8; w];
    for i in 0..rows {
        let (back, c) = (u16::from_le_bytes([side[i], side[rows + i]]) as usize, side[2 * rows + i] as usize);
        ensure!(c < NEAR && back <= i && (back > 0 || i == 0), BROKEN);
        let (done, rest) = out.split_at_mut(i * w);
        let see = if i == 0 { &zero[..] } else { &done[(i - back) * w..][..w] };
        for (o, &s) in rest[..w].iter_mut().zip(see) {
            let a = f.next(c * 16 + (s & 15) as usize).context(BROKEN)?;
            *o = (a | f.next(c * 16 + (s >> 4) as usize).context(BROKEN)? << 4) as u8;
        }
    }
    f.end()
}

/// 1 バイトの番号のベクトルの表（int8。rows 行）
pub fn near8(enc: &[u8], rows: usize, out: &mut [u8]) -> Result<()> {
    ensure!(rows > 0 && !out.is_empty() && out.len() % rows == 0, BROKEN);
    let w = out.len() / rows;
    let (side, mut f) = Flow::open(enc, 3 * rows, NEAR * 6)?;
    let zero = vec![0u8; w];
    for i in 0..rows {
        let (back, c) = (u16::from_le_bytes([side[i], side[rows + i]]) as usize, side[2 * rows + i] as usize);
        ensure!(back <= i, BROKEN);
        let (done, rest) = out.split_at_mut(i * w);
        let see = if back == 0 { &zero[..] } else { &done[(i - back) * w..][..w] };
        for (o, &s) in rest[..w].iter_mut().zip(see) {
            let d = ((f.next(c).context(BROKEN)? as i32 - 8) << (c / NEAR)) + f.take(c / NEAR) as i32;
            *o = i8::try_from(s as i8 as i32 + d).ok().context(BROKEN)? as u8;
        }
    }
    f.end()
}

/// 語の索引 → main.rs の Postings::Packed の並び。語 t の分は ptr[t]..ptr[t + 1]
pub fn post4(enc: &[u8], ptr: &[u32], out: &mut [u8]) -> Result<()> {
    let (_, mut f) = Flow::open(enc, 0, GAP + 17 * 16)?;
    let mut n = 0;
    for &stop in ptr.get(1..).unwrap_or(&[]) {
        let (mut g1, mut g2, mut t1) = (16, 16, 16); // 16 は、その語の始め
        while n < stop as usize {
            let (g, gap) = f.num(g1 * 17 + g2).context(BROKEN)?;
            let (t, tf) = f.num(GAP + t1 * 16 + g).context(BROKEN)?;
            let mut v = (gap - (g1 == 16) as usize) << 1 | (tf != 1) as usize;
            let mut one = |x: u8| out.get_mut(n).map(|o| (*o, n) = (x, n + 1)).context(BROKEN);
            while v > 127 {
                one(v as u8 | 128)?;
                v >>= 7;
            }
            one(v as u8)?;
            if tf > 255 {
                one(0)?;
                (tf as u32).to_le_bytes().into_iter().try_for_each(&mut one)?;
            } else if tf != 1 {
                one(tf as u8)?;
            }
            (g2, g1, t1) = (g1, g, t);
        }
        ensure!(n == stop as usize, BROKEN);
    }
    ensure!(n == out.len(), BROKEN);
    f.end()
}

/// 語の区切りの決まり（1 つは u32 LE が 4 つ: 左・右・順位・つないだ語。左、右の小さい順）。chars は [字の符号位置, 番号] の並び
pub fn splits(enc: &[u8], chars: &[u32], out: &mut [u8]) -> Result<()> {
    let b = inflate(enc, 2 + 4 * (1 << 16))?;
    ensure!(b.len() % 4 == 2, BROKEN);
    let (first, n) = (u16::from_le_bytes([b[0], b[1]]) as usize, b.len() / 4);
    let at = |k: usize, i: usize| u16::from_le_bytes([b[2 + k * 2 * n + i], b[2 + (k * 2 + 1) * n + i]]) as usize;
    let mut text: Vec<String> = vec![String::new(); (first + n).max(chars.iter().skip(1).step_by(2).max().map_or(0, |&x| x as usize + 1)).min(1 << 17)];
    for c in chars.chunks_exact(2) {
        *text.get_mut(c[1] as usize).context(BROKEN)? = char::from_u32(c[0]).context(BROKEN)?.into();
    }
    // 左か右が後ろの番号の語のこともあるので、要るものから順に作る
    for c in first..first + n {
        let mut todo = vec![c];
        while let Some(&k) = todo.last() {
            if !text[k].is_empty() {
                todo.pop();
                continue;
            }
            ensure!((first..first + n).contains(&k) && todo.len() < 1000, BROKEN);
            let (x, y) = (at(0, k - first), at(1, k - first));
            let (a, b) = (text.get(x).context(BROKEN)?, text.get(y).context(BROKEN)?);
            if a.is_empty() || b.is_empty() {
                todo.push(if a.is_empty() { x } else { y });
                continue;
            }
            ensure!(a.len() + b.len() < 1000, BROKEN);
            text[k] = format!("{a}{b}");
        }
    }
    let ids: HashMap<&str, u32> = text.iter().enumerate().filter(|x| !x.1.is_empty()).map(|(i, s)| (&s[..], i as u32)).collect();
    let mut rule = Vec::with_capacity(out.len() / 16);
    for (c, s) in text.iter().enumerate().skip(first).take(n) {
        for (k, _) in s.char_indices().skip(1).collect::<Vec<_>>().into_iter().rev() {
            if let (Some(&a), Some(&b)) = (ids.get(&s[..k]), ids.get(&s[k..])) {
                rule.push([a, b, rule.len() as u32, c as u32]);
            }
        }
    }
    ensure!(rule.len() * 16 == out.len(), BROKEN);
    rule.sort_unstable();
    out.chunks_exact_mut(4).zip(rule.iter().flatten()).for_each(|(o, x)| o.copy_from_slice(&x.to_le_bytes()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // `python hts/ctx4.py rust` が出す見本: (縮めた並び, もとの大きさ, もとの並びの CRC)
    const NEAR4: (&str, usize, u32) = (
        "72010000be0378daed56d16dc23010bd3b9f9310da6e9109d8a152070823f047676006fe9a11ca009598a14c5106a983aa129f8943442826f58b62294f3e2b77f7fc6c4052a89052a68c1f27f914f327388187e924579a596b4dac15e42931048a4d0911\
            63417733cb8d888051f77fb693ccbcb413ae16a1fe7b39efeccdca3c3eeca1dc7ff9975854772cf777b0e5fcba2cacef8f62bdb688c21036b3fbac84469e611b9d2422e2fe204fb7d163f9527bdad9570073f8990a1d675430abedff6d4c57a0a02f34ab\
            df21a213d93566488274ef9088509050df66622222e03afdbf5c330c7cb9ba95b38646f416241cfda306ec9821ff9ddd74dded8e7ec9603a40fe43948c924e49b0d0bf52a2b928021cc2ac218b2cf32706ba45fef1c0eb1f901c2ccd2319778764031011\
            7f01fe79dbfba9c96719e458c6a91583e93537c626d56414d59ed6eae7662a91657f58071cbfe16098d89af31905baad0c9cf658171aa75e64ca41d04b01030a00ebfae3ffdcbcdfa1832410714458147a46afc3dea88d429232fc8316ee9682643df1eb\
            01d5344ea927fc13d8f980bfb669b30e3a32",
        160, 1313204395);
    const POST4: (&str, usize, u32) = (
        "6a010000a20078daed96d171c3200c406559c9f1df51fcd939dc113a42c7e87ffd9101e241f2d3313a48492ed718dce2fa6c5f097d2f39728020484848220000005024eda5ed31c48dbe4d4f4b30df75f2d6a404cae2c9bb4cdfb6698ffa57eed435d2a4\
            1da6972351050000f03defbe941af27a3a7d0cfb0f2f87c7f3efe187f5b17cf1f692d060cfd2155e98f7c705753b000000000000403eb8c90100806c5ea8ec364c62fe33ef3ceeee4dec162e7057cbdd6c98d595ae6981dda5d5c188ee63070af5ffeadf\
            69a6f6ba9a260576c9005209e6ab4aaa3a25501695ffaad739880d8b3c4af38aee65eea2a3e8b760c4df7e9d0897f30ea29b3db9f6eb376ab38c32a98c1b9fd88a0d10b7c1eaf9391cf02a807552a05d5b5bd58b639fb66159e1a9e3be4a30b08fb26a2c\
            efb28fa1b43da23a23eefadb0815de87e69189edfefc9119574ae10946f3aa9a2a7da2ba3dfb37d3cdb6972df2177208005033a32f0000402909cf6cdbfffa045d821e8d803870310c37887f1134c1833e1e3f7c00f359b62931be0ac7e149cd9f357aa5\
            c1ddfb70c7461804355331793604200033838630735e8aac46f927d6510a72f66d77ec395d6c5e0e9dbc83d0e9f6649b690b9880607b0a239fc50d3c27c8f39a2a2c3e1ec513e1d012123b11418b2dbfa709232dd168f715a86cf50a",
        239, 2374482749);
    const SPLITS: (&str, usize, u32) = ("78dae36260e062e461e666e1638003461062e4634488000009520054", 224, 1679522401);
    const NEAR8: (&str, usize, u32) = (
        "b4000000160378daed93c10dc2300c45bf5d24a012cc1025e10e3d83e451328a47c92819a5a3909616d18a7b53294f4aa2efd377be0d30a8213e329f0e9773cbd45ef187eed93d9c77cedfbc75deb6afbbb5281d1d8ee64715950d30222169af10f3d1d0107b\
            138d41c8428c9114a2a4a11031c5f47bef009d9cceaef55b139524b977498a54aefdd1ad2e57067561f601014c54ff6143985791342bcdcbc0f6961737e398cde346b4f44fa5b7c3ab0088097563326f90ee259b4769e86030928ff4cb2edf917d8b8a9926116b5\
            9236ddba96a896c95f8a6ec6d88cb00e2aa578bae63e139472e6b6b71b1fd8c24109b97a8e0bd6a932757b11e7db94d8de991f88336573b166dc446c373f95ac0b0bde5f64a33cc1ad3647306932dadabc0a619ee6d3d9026d794c4f3bec7c9359b0ca40156187c\
            6d02b41fe2b73af062c463383713d77bb617271603986368bfb3b88a681678702733840e107ad56953f9e1e89c6ce780e1a3e8141dbb6c7816b1dc67537bc04870be77357831c75ba2148351f1fd4300",
        320, 2223940587);
    const PTR: &[u32] = &[0, 0, 8, 85, 85, 105, 239, 239];
    const CHARS: &[u32] = &[97, 0, 98, 1, 99, 2, 9601, 3, 39340, 4];

    fn unhex(h: &str) -> Vec<u8> {
        (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect()
    }

    fn read(k: usize, enc: &[u8], size: usize) -> Result<u32> {
        let mut out = vec![0; size];
        match k {
            0 => near4(enc, 20, &mut out)?,
            1 => post4(enc, PTR, &mut out)?,
            2 => splits(enc, CHARS, &mut out)?,
            _ => near8(enc, 20, &mut out)?,
        }
        Ok(crc32fast::hash(&out))
    }

    #[test]
    fn test_ctx4_reads_the_python_writer() {
        let mut s = 1u64;
        for (k, (h, size, crc)) in [NEAR4, POST4, SPLITS, NEAR8].into_iter().enumerate() {
            let e = unhex(h);
            assert_eq!(read(k, &e, size).unwrap(), crc, "{k}");
            // 短い・長い・もとの大きさが違うものは、エラーになる
            assert!(read(k, &e[..e.len() - 1], size).is_err() && read(k, &e[..3], size).is_err() && read(k, &[], size).is_err(), "{k}");
            assert!(read(k, &e, size + 16).is_err() && read(k, &e, size - 16).is_err() && read(k, &e, 0).is_err(), "{k}");
            // でたらめな中身で落ちない（結果は問わない）
            for _ in 0..3000 {
                let mut x = e.clone();
                for _ in 0..2 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let i = (s >> 33) as usize % x.len();
                    x[i] ^= 1 << (s >> 20 & 7);
                }
                let _ = read(k, &x, size);
            }
        }
        // 頭（zlib）の中が壊れているとき: 表の合計・見る行・似方の組・語の番号
        let (mut head, z) = (Vec::new(), |b: &[u8]| miniz_oxide::deflate::compress_to_vec_zlib(b, 6));
        for (k, (h, size, _)) in [(0, NEAR4), (1, POST4), (3, NEAR8)] {
            let e = unhex(h);
            let n = u32::from_le_bytes(e[..4].try_into().unwrap()) as usize;
            head.clear();
            head.extend(inflate(&e[6..6 + n], 1 << 20).unwrap());
            for i in 0..head.len() {
                head[i] ^= 5;
                let y = z(&head);
                let _ = read(k, &[&(y.len() as u32).to_le_bytes()[..], &e[4..6], &y, &e[6 + n..]].concat(), size);
                head[i] ^= 5;
            }
        }
        let b = inflate(&unhex(SPLITS.0), 1 << 20).unwrap();
        for i in 0..b.len() {
            for v in [0, 3, 11, 255] {
                let mut x = b.clone();
                x[i] = v;
                let _ = read(2, &z(&x), SPLITS.1);
            }
        }
    }
}
