// 語の部品: 文に出る単語から、2・4・6 桁の節（小包にもあれば、その国の 8・10 桁の節）の点を出し、読み手の点に足す。
//   語 = 単語・長い単語の頭と終わりの 5 文字・隣りあう 2 語・日本語の 2 文字と 3 文字。番号は CRC-32 の頭 24 ビット。
//   文のベクトル h = 8 Σ_知っている語 w v ÷ √(Σ_全部の語 w²)。w は idf（題の語は 2 倍。知らない語は、まれな語と同じ idf）。
//   v は、よく効く語（head）では 2 ビットの 128 次元、残りの語（tail）では「節か代表のベクトルを 1 つ指す番号 × 強さ」。
//   節の点 = 節のベクトル・h ＋ 定数。読み手の点に w 倍して足し、そのあとで段ごとの対数確率にする。
// 書き手は hts/words.py。同じ計算の Python は py/zeiban.py の Words（試験 same_as_py と py/zeiban.py demo は、同じ例と同じ数）。
use crate::{enc_g::dots4, tok::Nfkc, Bundle};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::HashSet;

const DIM: usize = 128;
const CAP: usize = 3000; // 読む文字の数の上限
const TITLE: f32 = 2.0; // 題に出る語の重みの倍率
const GAIN: f32 = 8.0;

// 文字の種類: 1 = 英字・2 = 数字・3 = 日本語・4 = ギリシャ・5 = キリル・0 = 語の切れ目
fn kind(c: char) -> u8 {
    match c {
        'a'..='z' => 1,
        '0'..='9' => 2,
        '\u{3005}' | '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' => 3,
        'α'..='ω' => 4,
        'а'..='я' => 5,
        _ => 0,
    }
}

// 小文字にした文を、記号の付かない字にそろえる（é → e、æ → ae、ά → α、й → и）
fn fold(s: &str, nfkc: &Nfkc) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ß' => out.extend(['s', 's']),
            'æ' => out.extend(['a', 'e']),
            'œ' => out.extend(['o', 'e']),
            'ø' => out.push('o'),
            'ł' => out.push('l'),
            'đ' => out.push('d'),
            'ı' => out.push('i'),
            'ς' => out.push('σ'),
            'ħ' => out.push('h'),
            '\u{c0}'..='\u{24f}' | '\u{370}'..='\u{52f}' | '\u{1e00}'..='\u{1fff}' => out.push(nfkc.base(c)),
            // 語の中に残る見えない字（組み合わせの記号・見えないハイフン・幅の無い字）は落とす。残すと語がそこで切れ、かけらが別の語に当たる
            '\u{ad}' | '\u{300}'..='\u{36f}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}' => {}
            _ => out.push(c),
        }
    }
    out
}

// 語の並び。英字で始まる 2 文字以上・数（小数点と % つきも 1 語）・日本語の文字の並び・ギリシャかキリルの 2 文字以上
fn split(s: &[char]) -> Vec<&[char]> {
    let run = |i: usize, ok: &dyn Fn(u8) -> bool| s[i.min(s.len())..].iter().take_while(|&&c| ok(kind(c))).count();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < s.len() {
        let k = kind(s[i]);
        let mut n = run(i, &|x| x == k && k != 0 || k == 1 && x == 2);
        if k == 2 {
            let m = if s.get(i + n) == Some(&'.') { run(i + n + 1, &|x| x == 2) } else { 0 };
            n += if m > 0 { m + 1 } else { 0 };
            n += usize::from(s.get(i + n) == Some(&'%'));
        } else if k != 3 && n == 1 {
            n = 0;
        }
        if n > 0 {
            out.push(&s[i..i + n]);
        }
        i += n.max(1);
    }
    out
}

// 題か説明の 1 つの文 → 手がかりの文字列（重なりあり）
fn terms(s: &str, nfkc: &Nfkc) -> Vec<String> {
    let c = fold(&nfkc.nfkc(s).to_lowercase(), nfkc);
    let (mut out, mut prev) = (Vec::new(), None::<String>);
    for w in split(&c) {
        if kind(w[0]) == 3 {
            if w.len() == 1 {
                out.push(w[0].to_string());
            }
            for n in [2, 3] {
                out.extend(w.windows(n).map(|x| x.iter().collect::<String>()));
            }
            prev = None;
            continue;
        }
        // 5 文字以上の英字の語の、末尾の s を落とす（ss は残す）
        let cut = kind(w[0]) == 1 && w.len() > 4 && w[w.len() - 1] == 's' && w[w.len() - 2] != 's';
        let c = &w[..w.len() - usize::from(cut)];
        let w: String = c.iter().collect();
        out.push(w.clone());
        if c.len() >= 7 && kind(c[0]) != 2 {
            out.push(['^'].iter().chain(&c[..5]).collect());
            out.push(c[c.len() - 5..].iter().chain(&['$']).collect());
        }
        out.extend(prev.map(|p| format!("{p} {w}")));
        prev = Some(w);
    }
    out
}

// 読み手に渡すのと同じ文 → (語の番号, 題に出る語か)。重なりは最初の 1 つ
fn ids(text: &str, nfkc: &Nfkc) -> Vec<(u32, bool)> {
    let end = text.char_indices().nth(CAP).map_or(text.len(), |x| x.0);
    let t = &text[..end];
    let (title, desc) = match t.strip_prefix("title:") {
        Some(r) => r.split_once("| description:").unwrap_or((r, "")),
        None => ("", t.strip_prefix("description:").unwrap_or(t)),
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (s, in_title) in [(title, true), (desc, false)] {
        out.extend(terms(s, nfkc).iter().map(|x| crc32fast::hash(x.as_bytes())).filter(|&h| seen.insert(h)).map(|h| (h, in_title)));
    }
    out
}

// 節のベクトル（4 ビット × 128。1 バイトに 2 個、下の 4 ビットが先・値 + 8）・目盛り・定数と、足す重み（目録の words.w）。
// コアでは 2・4・6 桁の節、国の小包では 8・10 桁の節。置いてある形のまま計算する
pub struct Nodes {
    q: &'static [u8],
    s: &'static [f32],
    b: &'static [f32],
    w: f32,
}

impl Nodes {
    // 目録に words の無い一式・小包では None。節は n 個。定数のない節（代表）が、その後ろに続いてもよい
    pub fn new(b: &'static Bundle, n: usize) -> Result<Option<Self>> {
        if b.man["words"].is_null() {
            return Ok(None);
        }
        let x = Self { q: b.get("w.node4")?, s: b.get("w.node.s")?, b: b.get("w.node.b")?, w: above0(&b.man["words"]["w"]).context("目録の words.w（0 より大きい数）")? };
        if x.b.len() != n || x.s.len() < n || x.q.len() != x.s.len() * DIM / 2 {
            bail!("語の部品の節の数が合わない");
        }
        if !x.s.iter().chain(x.b).all(|v| v.is_finite()) {
            bail!("語の部品の節に、数でない値がある");
        }
        Ok(Some(x))
    }

    // 節 at.. の点 s に、重み ×（ベクトル・h ＋ 定数）を足す
    pub fn add(&self, h: &[f32], at: usize, s: &mut [f32]) {
        let mut d = vec![0f32; s.len()];
        dots4(h, &self.q[at * DIM / 2..][..s.len() * DIM / 2], &mut d);
        for (i, x) in s.iter_mut().enumerate() {
            *x += self.w * (d[i] * self.s[at + i] + self.b[at + i]);
        }
    }
}

// 目録の、0 より大きい数
fn above0(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32).filter(|x| x.is_finite() && *x > 0.0)
}

// 目盛りの表: 目録の [最小, 比] の等比の n 個
fn steps(m: &Value, k: &str, n: usize) -> Result<Vec<f32>> {
    let (lo, r) = above0(&m[k][0]).zip(above0(&m[k][1])).with_context(|| format!("目録の words.{k}（0 より大きい 2 つの数）"))?;
    let v: Vec<f32> = (0..n).map(|i| (lo as f64 * (r as f64).powi(i as i32)) as f32).collect();
    if !v[n - 1].is_finite() {
        bail!("目録の words.{k} が大きすぎる");
    }
    Ok(v)
}

pub struct Words {
    head: &'static [u32], // よく効く語の番号（CRC-32 の頭 24 ビット）。小さい順
    vec: &'static [u8], // 2 ビット × 128。1 バイトに 4 つ、下のビットから
    code: &'static [[u8; 2]], // よく効く語ごとの idf と目盛りの番号
    tail: &'static [u32], // 残りの語の番号
    to: &'static [u16], // 指す節か代表の番号（下 13 ビット）と強さの番号（上 3 ビット）
    pub node: Nodes,
    idf: Vec<f32>,
    scale: Vec<f32>,
    force: Vec<f32>,
    tidf: f32, // まれな語と知らない語の idf
}

impl Words {
    // 目録に words の無い一式では None。n は 2・4・6 桁の節の数の合計
    pub fn new(b: &'static Bundle, n: usize) -> Result<Option<Self>> {
        let Some(node) = Nodes::new(b, n)? else {
            return Ok(None);
        };
        let m = &b.man["words"];
        let s = Self {
            head: b.get("w.head")?,
            vec: b.get("w.vec")?,
            code: b.get::<u8>("w.code")?.as_chunks().0,
            tail: b.get("w.tail")?,
            to: b.get("w.to")?,
            node,
            idf: steps(m, "idf", 256)?,
            scale: steps(m, "scale", 256)?,
            force: steps(m, "force", 8)?,
            tidf: above0(&m["tidf"]).context("目録の words.tidf（0 より大きい数）")?,
        };
        let (nh, nt, nn) = (s.head.len(), s.tail.len(), s.node.s.len());
        if s.vec.len() != nh * DIM / 4 || s.code.len() != nh || s.to.len() != nt || s.to.iter().any(|&x| (x & 0x1fff) as usize >= nn) {
            bail!("語の部品の区画の大きさが合わない");
        }
        Ok(Some(s))
    }

    // 文のベクトル。知っている語が 1 つも無ければ None
    pub fn read(&self, text: &str, nfkc: &Nfkc) -> Option<Vec<f32>> {
        let (mut h, mut all, mut known) = (vec![0f32; DIM], 0f32, false);
        for (id, title) in ids(text, nfkc) {
            let k = if title { TITLE } else { 1.0 };
            let mut w = k * self.tidf;
            if let Ok(i) = self.head.binary_search(&(id >> 8)) {
                let [idf, scale] = self.code[i];
                w = k * self.idf[idf as usize];
                let s = w * self.scale[scale as usize];
                for (x, &q) in h.chunks_exact_mut(4).zip(&self.vec[i * DIM / 4..][..DIM / 4]) {
                    x.iter_mut().enumerate().for_each(|(j, x)| *x += s * ((q >> (2 * j) & 3) as f32 - 1.5));
                }
                known = true;
            } else if let Ok(i) = self.tail.binary_search(&(id >> 8)) {
                let j = (self.to[i] & 0x1fff) as usize;
                let s = w * self.force[(self.to[i] >> 13) as usize] * self.node.s[j];
                for (x, &q) in h.chunks_exact_mut(2).zip(&self.node.q[j * DIM / 2..][..DIM / 2]) {
                    x[0] += s * ((q & 15) as f32 - 8.0);
                    x[1] += s * ((q >> 4) as f32 - 8.0);
                }
                known = true;
            }
            all += w * w;
        }
        if !known {
            return None;
        }
        let g = GAIN / all.sqrt();
        h.iter_mut().for_each(|x| *x *= g);
        Some(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ascii(s: &str) -> Vec<String> {
        terms(s, &Nfkc::empty())
    }

    #[test]
    fn test_terms() {
        assert_eq!(ascii("Men's 100% cotton T-shirts, 5.5 oz"), ["men", "100%", "men 100%", "cotton", "100% cotton", "shirt", "cotton shirt", "5.5", "shirt 5.5", "oz", "5.5 oz"]);
        assert_eq!(ascii("a 5. x2 b glass 3.a 7%%"), ["5", "x2", "5 x2", "glass", "x2 glass", "3", "glass 3", "7%", "3 7%"]);
        assert_eq!(ascii("綿tシャツ led 灯"), ["綿", "シャ", "ャツ", "シャツ", "led", "灯"]);
        assert_eq!(ascii("Hose clamps stainless 12345678"), ["hose", "clamp", "hose clamp", "stainless", "^stain", "nless$", "clamp stainless", "12345678", "stainless 12345678"]);
        assert_eq!(ascii("памучна риза"), ["памучна", "^памуч", "мучна$", "риза", "памучна риза"]);
        assert_eq!(ascii("Ti\u{ad}tel MİKRO tħin"), ["titel", "mikro", "titel mikro", "thin", "mikro thin"]); // 見えないハイフン・小文字にした İ に残る U+0307 では切らない
        assert!(ascii("").is_empty() && ascii(" a - b ! ").is_empty());
    }

    #[test]
    fn test_ids() {
        let n = Nfkc::empty();
        let flags = |t: &str| ids(t, &n).iter().map(|x| x.1).collect::<Vec<_>>();
        assert_eq!(flags("title: steel bolt | description: a steel hex bolt"), [true, true, true, false, false, false]);
        assert_eq!(flags("steel bolt"), [false; 3]);
        assert_eq!(ids("description: steel", &n), [(crc32fast::hash(b"steel"), false)]);
        assert_eq!(ids(&"綿".repeat(CAP + 5), &n).len(), 2); // 同じ 2 文字・3 文字は 1 つだけ。長い文は途中で切る
    }

    // py/zeiban.py demo と同じ例: 語 9 つ・節 5 つ・代表 2 つの小さな部品。区画 without は入れない。節の定数の 1 つ目に bad を足す。idf の比は ratio
    fn toy(without: &str, bad: f32, ratio: f64) -> Result<Option<Words>> {
        let id = |x: &str| crc32fast::hash(x.as_bytes());
        // 番号の順に並べた語 → (番号, もとの並びでの場所)
        let keys = |w: &[&str]| {
            let mut v: Vec<(u32, usize)> = w.iter().enumerate().map(|(i, x)| (id(x) >> 8, i)).collect();
            v.sort();
            (v.iter().flat_map(|x| x.0.to_le_bytes()).collect::<Vec<u8>>(), v.iter().map(|x| x.1).collect::<Vec<_>>())
        };
        let (h, hi) = keys(&["steel", "bolt", "綿の", "steel hex"]);
        let (t, ti) = keys(&["zinc", "hex bolt", "schlauch", "シャツ", "резина"]);
        let vec: Vec<u8> = hi.iter().flat_map(|&i| (0..DIM / 4).map(move |b| (0..4).fold(0, |a, j| a | ((i * 3 + (4 * b + j) * (4 * b + j + 1)) % 4) << (2 * j)) as u8)).collect();
        let code: Vec<u8> = hi.iter().flat_map(|&i| [40 * i as u8 + 10, 30 * i as u8 + 5]).collect();
        let to: Vec<u16> = ti.iter().map(|&i| (i % 7 | (i + 1) % 8 << 13) as u16).collect();
        let q = |r: usize, c: usize| (r * 7 + c * 5 + r * c) % 15 + 1;
        let node: Vec<u8> = (0..7).flat_map(|r| (0..DIM / 2).map(move |c| (q(r, 2 * c) | q(r, 2 * c + 1) << 4) as u8)).collect();
        let f32s = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let secs = [
            ("w.head", "uint32", h),
            ("w.vec", "uint8", vec),
            ("w.code", "uint8", code),
            ("w.tail", "uint32", t),
            ("w.to", "uint16", to.iter().flat_map(|x| x.to_le_bytes()).collect()),
            ("w.node4", "uint8", node),
            ("w.node.s", "float32", f32s((1..8).map(|r| r as f32 * 0.01).collect())),
            ("w.node.b", "float32", f32s((0..5).map(|r| r as f32 * 0.1 - 0.2 + if r == 0 { bad } else { 0.0 }).collect())),
        ];
        let (mut raw, mut man) = (Vec::<u8>::new(), serde_json::Map::new());
        for (k, t, b) in secs.into_iter().filter(|x| x.0 != without) {
            raw.resize(raw.len().next_multiple_of(64), 0);
            man.insert(k.into(), serde_json::json!({ "offset": raw.len(), "size": b.len(), "dtype": t }));
            raw.extend(b);
        }
        let words = serde_json::json!({ "w": 0.7, "idf": [1.0, ratio], "scale": [0.001, 1.02], "force": [0.5, 1.5], "tidf": 9.0 });
        let map: &'static mut [u64] = vec![0u64; raw.len().div_ceil(8)].leak();
        // SAFETY: u64 の並びを、同じ場所のバイトの並びとして使う
        let map = unsafe { std::slice::from_raw_parts_mut(map.as_mut_ptr().cast::<u8>(), raw.len()) };
        map.copy_from_slice(&raw);
        let map: &'static [u8] = map;
        Words::new(Box::leak(Bundle::from_parts(serde_json::json!({ "bytes": raw.len(), "sections": man, "words": words }), map)?), 5)
    }

    #[test]
    fn same_as_py() {
        let (w, n) = (toy("", 0.0, 1.01).unwrap().unwrap(), Nfkc::empty());
        let near = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-5 * (1.0 + y.abs()));
        for (text, h, s) in PY {
            let t = w.read(text, &n).unwrap();
            let mut p = vec![0f32; 5];
            w.node.add(&t, 0, &mut p[..1]);
            w.node.add(&t, 1, &mut p[1..]);
            assert!(near(&[t[0], t[1], t[127]], &h) && near(&p, &s), "{text}: {:?} {p:?}", [t[0], t[1], t[127]]);
        }
        assert!(w.read("unknown things only", &n).is_none() && w.read("", &n).is_none());
        // 区画が欠けた一式・数でない値のある一式は、止まらずにエラー
        assert!(["w.head", "w.to", "w.node4"].iter().all(|k| toy(k, 0.0, 1.01).is_err()));
        assert!(toy("", f32::NAN, 1.01).is_err() && toy("", f32::INFINITY, 1.01).is_err() && toy("", 0.0, 2.0).is_err());
    }

    // (文, 文のベクトルの 1・2・128 番目, 節の点)
    const PY: [(&str, [f32; 3], [f32; 5]); 5] = [
        ("title: Steel hex bolts | description: a zinc steel bolt, M8", [-0.11709, 0.56480, -0.32667], [0.10492, 3.02559, -0.86449, 0.28499, 3.98441]),
        ("綿のシャツ steel", [-0.32731, 2.29320, -1.64033], [0.36395, 0.12236, 7.24442, 22.17387, -4.40959]),
        ("Schlauch aus резина, steel", [4.21953, -0.14286, -3.79152], [-0.56294, 7.74535, 7.09649, -1.66819, 43.69258]),
        ("title: БОЛТ Kautschuk schlauch | description: zinc zinc bolt резина", [2.24282, -0.14541, -1.94640], [-0.26577, 3.03542, 6.26771, 1.21919, 19.35391]),
        ("unknown steel words in a long text about something else", [-0.00036, 0.00012, -0.00036], [-0.13975, -0.06995, -0.00003, 0.07013, 0.14000]),
    ];
}
