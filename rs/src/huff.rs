// huff8: 重みの無劣化の圧縮の読み手（書き手と形の説明は hts/huff8.py）。
// 長さの表 256 バイト、4 本の流れのバイト数（u32 LE が 4 つ）、4 本の流れ。壊れた中身は Err にする（範囲の外は読まない）。
use anyhow::{bail, Result};

const L: usize = 12;
const HEAD: usize = 256 + 16;

// 下の L ビット → (記号 << 8) | 符号の長さ。どの符号でもない並びは 0
fn table(lens: &[u8]) -> Result<Vec<u16>> {
    let mut tab = vec![0u16; 1 << L];
    let mut code = 0usize;
    for n in 1..=L {
        for (i, _) in lens.iter().enumerate().filter(|(_, &x)| x as usize == n) {
            if code >= 1 << n {
                bail!("huff8: 符号の長さの表が壊れている");
            }
            let mut k = code.reverse_bits() >> (usize::BITS as usize - n);
            while k < 1 << L {
                tab[k] = ((i as u16) << 8) | n as u16;
                k += 1 << n;
            }
            code += 1;
        }
        code <<= 1;
    }
    if lens.iter().any(|&x| x as usize > L) {
        bail!("huff8: 符号の長さが {L} を超える");
    }
    Ok(tab)
}

// s のビット at からの 57 ビット以上（終わりの先は 0）
#[inline]
fn peek(s: &[u8], at: usize) -> u64 {
    let i = at >> 3;
    let w = match s.get(i..i + 8) {
        Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
        None => {
            let mut b = [0u8; 8];
            let r = s.get(i..).unwrap_or(&[]);
            b[..r.len()].copy_from_slice(r);
            u64::from_le_bytes(b)
        }
    };
    w >> (at & 7)
}

/// 1 本の流れだけの読み手。表は 1 つで、行ごとの流れを 1 本ずつ展開する（コアの語の埋め込み。書き手は hts/pack_core.py の rows）
pub struct Rows(Vec<u16>);

impl Rows {
    /// lens: 記号ごとの符号の長さ（256 個）
    pub fn new(lens: &[u8]) -> Result<Self> {
        if lens.len() != 256 {
            bail!("huff8: 符号の長さの表が 256 個でない");
        }
        Ok(Self(table(lens)?))
    }

    /// 1 行分の流れ s を out に展開する。流れの長さが合わなければ Err
    pub fn decode(&self, s: &[u8], out: &mut [u8]) -> Result<()> {
        let (mut at, mut bad) = (0usize, false);
        for c in out.chunks_mut(4) {
            let mut w = peek(s, at);
            for x in c {
                let e = self.0[w as usize & ((1 << L) - 1)];
                let n = (e & 255) as usize;
                bad |= n == 0;
                w >>= n;
                at += n;
                *x = (e >> 8) as u8;
            }
        }
        if bad || at.div_ceil(8) != s.len() {
            bail!("huff8: 中身が壊れている");
        }
        Ok(())
    }
}

/// もとの並びを piece バイトずつ encode して並べたもの enc を、out に展開する
pub fn decode_pieces(mut enc: &[u8], out: &mut [u8], piece: usize) -> Result<()> {
    for o in out.chunks_mut(piece.max(1)) {
        let n = enc.get(256..HEAD).map_or(0, |h| h.chunks_exact(4).fold(HEAD, |s, x| s.saturating_add(u32::from_le_bytes(x.try_into().unwrap()) as usize)));
        let Some((a, b)) = enc.split_at_checked(n) else { bail!("huff8: 流れが途中で切れている") };
        decode(a, o)?;
        enc = b;
    }
    if !enc.is_empty() {
        bail!("huff8: 余分な中身がある");
    }
    Ok(())
}

/// enc（encode の出力）を out に展開する。out の長さは、もとの長さと同じにしておく
pub fn decode(enc: &[u8], out: &mut [u8]) -> Result<()> {
    if enc.len() < HEAD || out.len() % 4 != 0 {
        bail!("huff8: 長さが合わない");
    }
    let tab = table(&enc[..256])?;
    let tab: &[u16; 1 << L] = tab.as_slice().try_into()?;
    let mut rest = &enc[HEAD..];
    let mut st: [&[u8]; 4] = [&[]; 4];
    for (s, n) in st.iter_mut().zip(enc[256..HEAD].chunks_exact(4)) {
        let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
        if n > rest.len() {
            bail!("huff8: 流れが途中で切れている");
        }
        (*s, rest) = rest.split_at(n);
    }
    if !rest.is_empty() {
        bail!("huff8: 余分な中身がある");
    }
    let q = out.len() / 4;
    if q == 0 {
        return Ok(());
    }
    let mut o = out.chunks_exact_mut(q);
    let o: [&mut [u8]; 4] = std::array::from_fn(|_| o.next().unwrap());
    let (mut at, mut bad) = ([0usize; 4], false);
    // 4 記号（48 ビット以下）ずつ、4 本を並べて進める
    let whole = q / 4 * 4;
    for i in (0..whole).step_by(4) {
        for k in 0..4 {
            let (mut w, mut used) = (peek(st[k], at[k]), 0usize);
            for x in &mut o[k][i..i + 4] {
                let e = tab[w as usize & ((1 << L) - 1)];
                let n = (e & 255) as usize;
                bad |= n == 0;
                w >>= n;
                used += n;
                *x = (e >> 8) as u8;
            }
            at[k] += used;
        }
    }
    for k in 0..4 {
        for x in &mut o[k][whole..] {
            let e = tab[peek(st[k], at[k]) as usize & ((1 << L) - 1)];
            bad |= e == 0;
            at[k] += (e & 255) as usize;
            *x = (e >> 8) as u8;
        }
        bad |= at[k].div_ceil(8) != st[k].len();
    }
    if bad {
        bail!("huff8: 中身が壊れている");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // 書き手 hts/huff8.py が、記号 5・9・0・200 の 12 個を書いた例（`python hts/huff8.py` が出す）
    fn sample() -> (Vec<u8>, [u8; 12]) {
        let mut e = vec![0u8; 256];
        (e[0], e[5], e[9], e[200]) = (3, 1, 2, 3);
        e.extend([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 25, 28, 2]);
        (e, [5, 5, 5, 9, 5, 0, 5, 5, 200, 5, 9, 5])
    }

    #[test]
    fn test_huff8_reads_the_python_writer() {
        let (e, want) = sample();
        let mut out = [0u8; 12];
        decode(&e, &mut out).unwrap();
        assert_eq!(out, want);
    }

    #[test]
    fn test_pieces() {
        // 12 バイトずつの 2 つと、短い終わりの 1 つ（4 バイト。1 本に 1 記号ずつ）
        let (e, want) = sample();
        let mut t = vec![0u8; 256];
        t[7] = 1;
        t.extend([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        let all = [&e[..], &e, &t].concat();
        let mut out = [0u8; 28];
        decode_pieces(&all, &mut out, 12).unwrap();
        assert_eq!(out, [&want[..], &want, &[7; 4]].concat()[..]);
        for bad in [&all[..all.len() - 1], &all[..e.len()], &all[..300], &[&all[..], &[0]].concat()] {
            assert!(decode_pieces(bad, &mut out, 12).is_err());
        }
        assert!(decode_pieces(&all, &mut out, 0).is_err());
    }

    #[test]
    fn test_rows() {
        // 上の例の 1 本目（5 5 5）。最後のバイトの余りは 0
        let (e, want) = sample();
        let r = Rows::new(&e[..256]).unwrap();
        let mut out = [0u8; 3];
        r.decode(&e[272..273], &mut out).unwrap();
        assert_eq!(out, want[..3]);
        assert!(r.decode(&[], &mut out).is_err() && r.decode(&[0, 0], &mut out).is_err(), "流れの過不足");
        assert!(Rows::new(&e[..255]).is_err() && Rows::new(&[1; 256]).is_err());
        assert!(Rows::new(&[0; 256]).unwrap().decode(&[0], &mut out).is_err(), "符号が無い");
    }

    #[test]
    fn test_huff8_rejects_broken_input() {
        let (e, _) = sample();
        let mut out = [0u8; 12];
        let bad = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut x = e.clone();
            f(&mut x);
            decode(&x, &mut [0u8; 12]).is_err()
        };
        assert!(bad(&|x| x.truncate(100)) && bad(&|x| x.truncate(271)), "頭が短い");
        assert!(bad(&|x| { x.pop(); }) && bad(&|x| x.push(0)), "流れの過不足");
        assert!(bad(&|x| x[256..260].copy_from_slice(&u32::MAX.to_le_bytes())), "流れの長さが大きすぎる");
        assert!(bad(&|x| x[..256].fill(1)), "符号が多すぎる");
        assert!(bad(&|x| x[5] = 13), "長すぎる符号");
        assert!(bad(&|x| x[..256].fill(0)), "符号が無い");
        // もとの長さは目録の値を信じる（1 バイトに収まるずれは、ここでは見分けられない）
        assert!(decode(&e, &mut out[..6]).is_err() && decode(&e, &mut [0u8; 256]).is_err(), "もとの長さが違う");
        // でたらめな中身で落ちない（結果は問わない）
        let mut s = 1u64;
        for _ in 0..2000 {
            let mut x = e.clone();
            for _ in 0..3 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let i = (s >> 33) as usize % x.len();
                x[i] = (s >> 20) as u8;
            }
            let _ = decode(&x, &mut [0u8; 12]);
        }
    }
}
