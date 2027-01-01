// zeiban: 商品の文から米国 HTS の 10 桁を出す実行ファイル。
// 一式（zeiban.bin と目録 zeiban.json。リリースで配る）をメモリにマップして読み、1 件ごとに全部を自分で行う:
//   語彙の点（NFKC・小文字 → 語の区切り → BMX の上位 64 葉）→ モデルの語の区切り（256 トークンまで）→ 3 層のエンコーダ
//   → 5 段の点（scale × cos + λ × BMX）→ 葉の点（段ごとの対数確率の和）。計算は、学習のときの Python の実装と同じ。
//   目録・区画で選べる読み方（無ければ上のとおり）:
//     区画 node.bias（節ごとの float32）: 段の点に足す事前の重み。
//     目録の "decode": "hs6": 6 桁を 2・4・6 桁の段だけで決める。8・10 桁の段の点の和は、同じ 6 桁の葉の中だけで正規化する
//       （葉の点 = 2・4・6 桁の対数確率の和 + log p(葉 | 6 桁)。6 桁ごとの確率の和は 2・4・6 桁の点だけで決まる）。
//       1 位は、6 桁ごとの確率の和が最大の 6 桁の中で点が最大の葉。2 位以下は葉の点の順。
//       コアの 6 桁の確度（目録の calib6）は、この読み方のときだけに使う。
//       分けた形の一式では、コアの目録に書けば、どの国の木でもこの読み方になる（同じ品なら、国によらず同じ 6 桁）。木の目録に書けば、その木だけ
//       （木の印は質問の形も決める: 8 桁を先に聞く）。どちらにも無い木（v0.11.0 までの米国の小包）は、6 桁も確度も前の 1 つの一式と同じ。
//       ただし日本語の入力（かな・漢字が文字の JA6_SHARE 以上）は、印が無くてもこの読み方とコアの確度にする。
//     目録の "lamLong": {"terms": 件数, "mul": 倍率}: 語の一致に使う語が terms 個以上の文（日本語の入力を除く）では、5 段とも λ を mul 倍にする。
// 使い方: zeiban <一式のフォルダ> [k | debug | bench | ids | vision]
//   標準入力に 1 行 1 件の JSON。2 通り:
//     {"name": 品名, "material": 素材, "categories": 分類（文か、文の並び）, "description": 説明}（name のほかは無くてよい）
//       → モデルに渡す文は「title: 品名 | material: 素材 | category: 分類 | description: 説明」（学習のときの EC の文と同じ形。素材・分類は品名のすぐ後に置く。
//         長い説明の後ろだと効きが落ちる）。語彙の点に使う文は、印（title: など）を除いて空白でつないだもの。
//     {"text": モデルに渡す文, "lex": 語彙の点に使う文（無ければ text）}（文を自分で組み立てる呼び手・照合用）
//     どちらにも "prefix": "6109" のように、もう分かっている頭の桁（2・4・6・8・10 桁）を足せる（質問に答えたあとの呼び直し。その下の葉だけから選ぶ。答えは、前の要求によらない）。
//     属性表（leaf_attr・attrSchema）を持つ一式では、さらに "attrs": {"material": "textile_cotton"}（不明は null、複数候補は配列）、
//     "questionMode": "guided"（既定。属性→6桁→10桁の3段階、差分ラベル diffLabel つき）| "prefix"（従来の桁質問）、
//     "attrMode": "wsoft"（既定。alpha=0.35）| "soft" | "hard" を指定できる。
//     "skip": ["610910", ...] で、その頭の桁（2・4・6・8・10 桁）の葉を候補から外せる（prefix の逆。6 桁の質問の noneOfThese が選ばれたあとの呼び直し）。
//     "imageBase64": 商品の写真（JPEG・PNG・WebP のファイルの中身の base64）も足せる。画像パック（vision.json・vision.bin。小包と同じ場所から探す）が要り、
//     無ければ {"error", "missingVision": true}。文字だけの採点で写真の重みを決め、問いのベクトルに足して採点し直す（fuse.rs）。パス・URL は受けない。WebAssembly では使えない。
//   → 標準出力に 1 行 1 件の JSON:
//     codes・scores: 上位 k 件（既定 5）の 10 桁と葉の点。
//     hsCode {code, description}・sixDigit・confidenceScore・sixDigitConfidence・dutyRate・units・alternates [{code, description, probabilityMass, dutyRate, units}]・htsRelease。
//     読めない行・不正な行（壊れた JSON・桁の誤った prefix や skip など）は、その行の代わりに {"error": 理由} を 1 行返して、次の行へ進む（止まらない）。
//     confidenceScore は 1 位の 10 桁が正しい確率、sixDigitConfidence は 6 桁までが正しい確率（調整用の行で合わせ込んだ値。目録の calib・calibPrefix）。
//       prefix つきの呼び直しでは、呼び手の答えは正しいとして出す（答えた段の確度は 1）。
//     dutyRate {general, special, other}: 関税表の基本の税率の欄（公式の文字のまま）。第 99 類の追加の関税（232 条・301 条など）・不当廉売の関税・脚注は入らない = 実際に払う額ではない。
//     units: 数量の単位（関税表の「Unit of Quantity」の欄。公式の文字のまま。例 ["doz.", "kg"]）。単位の区画（units・leaf_units）の無い一式では出ない。
//     questions: 質問（0 か 1 個）。確度が tau より低い最初の段を聞く（自信のある段は飛ばす）。候補は、1 位とその上の段まで同じ葉のうち点の高い 30 葉（QN。応答に出す k 件より広い）。
//       どの段も確度が tau 以上なら、上位 30 葉の頭の桁が分かれる最初の段（聞く目安は立たない）。
//       入力に "confirm": true を足すと、自信のある段も飛ばさず、いつも「上位 30 葉の頭の桁が分かれる最初の段」を聞く（上の段から順に全部を確かめたい呼び手のため）。{digits, ask, confidence, options: [{prefix, label, code, probabilityMass, dutyRate}]}。
//       選択肢の文（label）は関税表の公式の文。code は「これを選んだらこのコード」。confidence は 1 位の選択肢が正しい確率、ask は、それが目録の tau より低いとき true（聞く目安）。
//     probabilityMass は、上位 k 件の葉の点の softmax（目録の temp で割る）。候補の中での割合で、合わせ込みをした確率ではない。
//   debug: トークンの番号（ids）・BMX の上位（bmx: [葉の番号, 点]）・語彙の点の前処理をした文（norm）・計算の経路（path）も出す（Python の基準との照合用）。
//     写真つきの要求では、段ごとの写真の重み（photoWeights）と写真のベクトル（photoVector）も出す。
//   vision: 標準入力の 224 x 224 の RGB の生の並びごとに、写真のベクトルを出す（画像の読み手の照合用）。
//   ids: モデルに渡すトークンの番号だけを出す（モデルは動かさない。語の区切りの照合用）。
//   bench: 全部の行を読んでから 1 件ずつ時間を測り、1 行の JSON（読み込みの時間・常駐メモリ・スレッドの数・計算の経路・件ごとの [トークン数, マイクロ秒]）を出す。
// 計算は 2 スレッド（rayon の 2 本の中で全部を動かす）。エンコーダの計算の経路は、CPU に AVX2 と FMA があれば avx2、無ければ portable（どの CPU でも動く。enc.rs）。
// 環境変数 ZEIBAN_PORTABLE を置くと、いつも portable を使う。
// WebAssembly（wasm32-unknown-unknown。rs/build-wasm.sh）では、実行ファイルの代わりに、呼び出す口を出す（下の mod wasm）。
//   ファイルも標準入出力も使わない: 呼び手が、目録と一式の中身を wasm のメモリに書いて渡す。入力と応答は、上の JSON の 1 行と同じ。スレッドは 1 本。
mod ans;
mod ctx4;
mod enc;
mod enc_g;
#[cfg(not(target_arch = "wasm32"))]
mod fuse;
mod huff;
#[cfg(not(target_arch = "wasm32"))]
mod image_in;
mod tok;
#[cfg(not(target_arch = "wasm32"))]
mod vision;
mod words;

use anyhow::{bail, Context, Result};
use enc::D;
use rayon::prelude::*;
use serde_json::{json, Value};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    io::{BufRead, Write},
    path::Path,
    time::Instant,
};
use std::collections::HashMap;

#[cfg(target_endian = "big")]
compile_error!("一式の数はリトルエンディアンで書いてある（マップしたまま読むので、ビッグエンディアンの台では読めない）");

const US: &str = "us"; // 米国の小包の名前。写真は、8・10 桁の段では米国の節だけで学習している
const NONE: u16 = 0xFFFF; // tok.term: 語彙の点に使わない片

pub struct Bundle {
    map: Box<dyn std::ops::Deref<Target = [u8]> + Send + Sync>, // 一式の中身（ファイルのマップか、WebAssembly の呼び手が置いた場所）
    pub man: Value,
    inflated: HashMap<String, Buf>, // 縮めてある区画を、読み込むときに展開したもの
}

// 8 バイトの境界に置いたバイト列（1 は長さ）。区画を、数の型つきで読めるようにする
struct Buf(Vec<u64>, usize);

impl std::ops::Deref for Buf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: u64 の並びを、同じ場所のバイトの並びとして読む（並びは、長さを 8 で割って切り上げた個数で作る）
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.1) }
    }
}

pub trait Num: Copy {
    const DTYPE: &'static str;
}
macro_rules! num {
    ($($t:ty = $n:literal),*) => { $(impl Num for $t { const DTYPE: &'static str = $n; })* };
}
num!(i8 = "int8", u8 = "uint8", u16 = "uint16", u32 = "uint32", f32 = "float32", f64 = "float64");

impl Bundle {
    #[cfg(not(target_arch = "wasm32"))]
    // stem は目録の名前（zeiban・tariff-<国>）。中身のファイルは目録の file
    fn open(dir: &Path, stem: &str) -> Result<Box<Self>> {
        let man: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{stem}.json")))?)?;
        let file = std::fs::File::open(dir.join(man["file"].as_str().context("目録の file")?))?;
        // SAFETY: 読むだけのマップ。動いている間にファイルを書き換えないこと
        let map = || unsafe { memmap2::Mmap::map(&file) };
        // 縮めた区画は別のマップから展開し、すぐに外す（縮めた中身のページを、常駐メモリに残さない）
        let inflated = inflate_all(&man, &map()?)?;
        Ok(Box::new(Self { map: Box::new(map()?), man, inflated }))
    }

    // 目録と、一式の中身（64 バイトの境界にそろえて置いたもの）から作る（WebAssembly と試験）。
    // 使うときは終わりまで解放しない（Box::leak。区画の参照を 'static で持てる）
    #[cfg(any(target_arch = "wasm32", test))]
    fn from_parts(man: Value, map: impl std::ops::Deref<Target = [u8]> + Send + Sync + 'static) -> Result<Box<Self>> {
        let inflated = inflate_all(&man, &map)?;
        Ok(Box::new(Self { map: Box::new(map), man, inflated }))
    }

    // 本体の中身の指紋（国の小包と画像パックの coreSha256 と照らす値）。縮めた本体では、縮める前のもの
    pub fn core_sha(man: &Value) -> &str {
        man["rawSha256"].as_str().or(man["sha256"].as_str()).unwrap_or("")
    }

    fn has(&self, name: &str) -> bool {
        self.man["sections"][name].is_object()
    }

    // 改行で区切った文の区画 → 文の並び。区画の無い一式では空
    fn lines(&'static self, name: &str) -> Result<Vec<&'static str>> {
        if !self.has(name) {
            return Ok(Vec::new());
        }
        Ok(std::str::from_utf8(self.get(name)?).with_context(|| format!("{name} 区画が UTF-8 でない"))?.split('\n').collect())
    }

    // 区画を型つきの並びとして読む（写さない）
    pub fn get<T: Num>(&self, name: &str) -> Result<&[T]> {
        let s = &self.man["sections"][name];
        if s["dtype"] != T::DTYPE {
            bail!("区画 {name} が無いか、型が違う");
        }
        let (at, n) = (s["offset"].as_u64().unwrap() as usize, s["size"].as_u64().unwrap() as usize);
        let raw = self.inflated.get(name).map_or_else(|| &self.map[at..at + n], |x| &x[..]);
        // SAFETY: 数の型はどのビットの並びも有効。前後に余りが出ない（境界がそろっている）ことは下で確かめる
        let (a, b, c) = unsafe { raw.align_to::<T>() };
        if !a.is_empty() || !c.is_empty() {
            bail!("区画 {name} の境界");
        }
        Ok(b)
    }
}

// 縮めてある区画の全部を展開する
fn inflate_all(man: &Value, map: &[u8]) -> Result<HashMap<String, Buf>> {
    if man["bytes"].as_u64() != Some(map.len() as u64) {
        bail!("一式の大きさが目録と合わない");
    }
    // 区画ごとに展開する（スレッドが使えるときは並べて行う）
    let secs: Vec<_> = man["sections"].as_object().context("目録の sections")?.iter().collect();
    let open = |&(k, s): &(&String, &Value)| match s["codec"].as_str() {
        // huff8-rows は、使う行だけを enc_g.rs が展開する
        None | Some("huff8-rows") => match s["offset"].as_u64().zip(s["size"].as_u64()).and_then(|(a, n)| a.checked_add(n)) {
            Some(e) if e <= map.len() as u64 => Ok(None),
            _ => bail!("{k} 区画の位置が、一式の外にある"),
        },
        Some("zlib" | "ans4" | "near4" | "near8" | "post4" | "splits") => Ok(Some((k.clone(), inflate(s, &man["sections"], map).with_context(|| format!("{k} 区画が壊れている"))?))),
        Some(c) => bail!("{k} 区画の圧縮の形 {c} を、この版の zeiban では読めない"),
    };
    secs.par_iter().filter_map(|x| open(x).transpose()).collect()
}

// 縮めた区画の中身。codec が ans4 なら ans.rs の形（書き手は hts/pack_core.py。読み手の重み）、near4・near8・post4・splits なら ctx4.rs の形（ほかの区画 secs を見て戻すものがある）、ほかは zlib（書き手は hts/rev_update.py の zlib_form）。目録の raw = もとの大きさ。shuffle（1 つの数のバイト数）があれば、
// 同じ位のバイトを集めて並べてあるので、数ごとに戻す
fn inflate(s: &Value, secs: &Value, map: &[u8]) -> Result<Buf> {
    let num = |k: &str| s[k].as_u64().map(|x| x as usize).with_context(|| format!("目録の {k}"));
    let (at, n, raw) = (num("offset")?, num("size")?, num("raw")?);
    let z = at.checked_add(n).and_then(|e| map.get(at..e)).context("位置")?;
    if raw >= 1 << 28 {
        bail!("もとの大きさ");
    }
    let mut buf = Buf(vec![0u64; raw.div_ceil(8)], raw);
    // SAFETY: u64 の並びを、同じ場所のバイトの並びとして使う（境界は常にそろい、どのビットの並びも有効）
    let out: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(buf.0.as_mut_ptr().cast(), raw) };
    // 決まりや索引を戻すときに要る、ほかの区画（数の並び）
    let nums = |k: &str| -> Result<Vec<u32>> {
        let s = &secs[k];
        let b = if s["codec"].is_null() { None } else { Some(inflate(s, &Value::Null, map)?) };
        let at = |k: &str| s[k].as_u64().unwrap_or(u64::MAX) as usize;
        let b = b.as_deref().or_else(|| map.get(at("offset")..at("offset").checked_add(at("size"))?)).with_context(|| format!("{k} 区画"))?;
        Ok(b.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect())
    };
    match s["codec"].as_str() {
        Some("ans4") => return ans::decode(z, out).map(|_| buf),
        Some("near4") => return ctx4::near4(z, s["shape"][0].as_u64().unwrap_or(0) as usize, out).map(|_| buf),
        Some("near8") => return ctx4::near8(z, s["shape"][0].as_u64().unwrap_or(0) as usize, out).map(|_| buf),
        Some("post4") => return ctx4::post4(z, &nums("bmx.ptr")?, out).map(|_| buf),
        Some("splits") => return ctx4::splits(z, &nums("g.tok.char")?, out).map(|_| buf),
        _ => {}
    }
    let fill = |to: &mut [u8]| matches!(miniz_oxide::inflate::decompress_slice_iter_to_slice(to, std::iter::once(z), true, false), Ok(k) if k == raw);
    let ok = match s["shuffle"].as_u64().unwrap_or(1) as usize {
        1 => fill(out),
        w if w <= 8 && w > 0 && raw % w == 0 => {
            let mut t = vec![0u8; raw];
            let ok = fill(&mut t);
            let m = raw / w;
            for (i, x) in out.chunks_exact_mut(w).enumerate() {
                x.iter_mut().enumerate().for_each(|(j, y)| *y = t[j * m + i]);
            }
            ok
        }
        _ => false,
    };
    if !ok {
        bail!("展開できない");
    }
    Ok(buf)
}

// numpy の和（pairwise sum）と同じ足し方。BMX の ebar を Python の実装と同じ値にする
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |s, &x| s + x);
    }
    if n > 128 {
        let h = (n / 2) & !7;
        return np_sum(&a[..h]) + np_sum(&a[h..]);
    }
    let mut r = [0f64; 8];
    r.copy_from_slice(&a[..8]);
    for c in a[8..].chunks_exact(8) {
        for j in 0..8 {
            r[j] += c[j];
        }
    }
    a[n - n % 8..].iter().fold(((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])), |s, &x| s + x)
}

// 索引の行の置き方。どちらも、語 w の行は ptr[w]..ptr[w + 1]
enum Postings {
    // もとの形（位置は件数）。回数 tf の 0 は big（位置, 回数）にある（255 を超える回数）
    Plain { doc: &'static [u16], tf: &'static [u8], big: &'static [u32] },
    // 縮めた形（区画 bmx.post。位置はバイト。書き手は hts/pack_core.py の postings）。
    // 1 件は、可変長の数（7 ビットずつ、下から。3 バイトまで）(前の文書の番号との差) * 2 + (回数が 1 でない)。回数が 1 でなければ、続けて回数の 1 バイト。それが 0 なら、続けて u32 の回数
    Packed(&'static [u8]),
}

impl Postings {
    // a..b の行を、文書の番号の小さい順に f(文書, 回数) へ渡す。中身が壊れていれば None
    #[inline]
    fn each(&self, a: usize, b: usize, mut f: impl FnMut(usize, f64) -> Option<()>) -> Option<()> {
        match self {
            Self::Plain { doc, tf, big } => {
                for (p, (&d, &t)) in (a..).zip(doc.get(a..b)?.iter().zip(tf.get(a..b)?)) {
                    f(d as usize, if t == 0 { big.chunks_exact(2).find(|x| x[0] as usize == p).map_or(0.0, |x| x[1] as f64) } else { t as f64 })?;
                }
            }
            Self::Packed(s) => {
                let (mut s, mut d) = (s.get(a..b)?, 0usize);
                while let Some((&x, r)) = s.split_first() {
                    let mut v = x as usize;
                    s = r;
                    if v > 0x7F {
                        let (&x, r) = s.split_first()?;
                        v = v & 0x7F | (x as usize) << 7;
                        s = r;
                        if v > 0x3FFF {
                            let (&x, r) = s.split_first()?;
                            v = v & 0x3FFF | (x as usize) << 14;
                            s = r;
                        }
                    }
                    d += v >> 1;
                    let mut t = 1;
                    if v & 1 == 1 {
                        let (&x, r) = s.split_first()?;
                        t = x as u32;
                        s = r;
                        if t == 0 {
                            let (x, r) = s.split_first_chunk::<4>()?;
                            t = u32::from_le_bytes(*x);
                            s = r;
                        }
                    }
                    f(d, t as f64)?;
                }
            }
        }
        Some(())
    }
}

// BMX の索引（学習のときの Python の実装と同じ式・同じ計算の順。f64）
struct Bmx {
    ptr: &'static [u32],
    post: Postings,
    len: &'static [u32],
    idf: &'static [f64],
    ent: &'static [f64],
    cst: &'static [f64], // avgdl・alpha・beta・norm1
    acc: Vec<[f64; 3]>,  // 文書ごとの (点, 当たった語の数, その語の e の和)
}

impl Bmx {
    // 問いの語の番号（重複なし・出た順）→ 上位 k 件の (葉の番号, 正規化した点)。点の高い順、同じ点は番号の小さい順
    fn top(&mut self, terms: &[u16], k: usize) -> Result<Vec<(u16, f32)>> {
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let (avgdl, a, beta, norm1) = (self.cst[0], self.cst[1], self.cst[2], self.cst[3]);
        let mx = terms.iter().map(|&w| self.ent[w as usize]).fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = terms.iter().map(|&w| if mx > 0.0 { self.ent[w as usize] / mx } else { 0.0 }).collect();
        let m = terms.len() as f64;
        let ebar = np_sum(&e) / m;
        let mut touched = Vec::new();
        for (&w, &ew) in terms.iter().zip(&e) {
            let (idf, len, acc) = (self.idf[w as usize], self.len, &mut self.acc);
            let ok = self.post.each(self.ptr[w as usize] as usize, self.ptr[w as usize + 1] as usize, |d, f| {
                let x = acc.get_mut(d)?;
                if x[1] == 0.0 {
                    touched.push(d as u16);
                }
                x[0] += idf * f * (a + 1.0) / (f + a * len[d] as f64 / avgdl + a * ebar);
                x[1] += 1.0;
                x[2] += ew;
                Some(())
            });
            if ok.is_none() {
                self.acc.fill([0.0; 3]); // 途中まで足した分を、次の要求に残さない
                bail!("語の索引の区画が壊れている");
            }
        }
        let mut out: Vec<(f64, u16)> = Vec::with_capacity(touched.len());
        for d in touched {
            let x = std::mem::take(&mut self.acc[d as usize]);
            out.push((x[0] + beta * x[2] * x[1] / m, d));
        }
        out.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        out.truncate(k);
        Ok(out.into_iter().map(|(s, d)| (d, (s / (m * norm1)) as f32)).collect())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttrMode {
    WSoft,
    Soft,
    Hard,
}

struct AttrValue {
    id: String,
    label: String,
    label_ja: String,
}

struct AttrDef {
    name: String,
    shift: u32,
    mask: u32,
    unspec: u32,
    prompt: String,
    prompt_ja: String,
    values: Vec<AttrValue>,
}

struct AttrSchema {
    alpha: f64,
    ig_min: f64,
    max_options: usize,
    shortlist: usize,
    pool_size: usize,
    attrs: Vec<AttrDef>,
}

struct BestAttr {
    attr_idx: usize,
    ig: f64,
    shown: Vec<u32>,
    other: Vec<u32>,
    mass: Vec<f64>,
}

fn entropy(probs: &[f64]) -> f64 {
    -probs.iter().filter(|&&p| p > 1e-12).map(|&p| p * p.ln()).sum::<f64>()
}

// 空でない文を ' > ' でつなぐ。全部空なら None
fn join_nonempty(parts: &[&str]) -> Option<String> {
    let v: Vec<&str> = parts.iter().copied().filter(|x| !x.is_empty()).collect();
    (!v.is_empty()).then(|| v.join(" > "))
}

// 6 桁の選択肢の日本語の名前: 号の文。空なら（6 桁に分かれていない項）項の文。どちらも空なら None
fn ja_option_label<'a>(l2: &'a str, l1: &'a str) -> Option<&'a str> {
    [l2, l1].into_iter().find(|x| !x.is_empty())
}

struct TariffH6 {
    probs: Vec<(usize, f64)>,
    top1_h: usize,
    conf6: f64,
    ask: bool,
    shortlist: usize,
}

#[derive(Clone, Copy)]
struct MultiH6Opt {
    h: usize,
    max_p: f64,
    sum_p: f64,
    prob: f64,
}

// 単国 Stage 2 の 6 桁候補を合計確率質量降順（同率は 6 桁昇順）で並べ替え、1 位の 6 桁を shortlist 内に保護する
fn rank_single_h6<'a, F: Fn(usize) -> &'a str>(pool: &[(f32, usize)], pw: &[f64], code6: F, shortlist: usize) -> (Vec<(&'a str, usize, f64)>, bool) {
    let mut reps: Vec<(&'a str, usize, f64)> = Vec::new();
    for (x, &q) in pool.iter().zip(pw) {
        let c6 = code6(x.1);
        if let Some(entry) = reps.iter_mut().find(|r| r.0 == c6) {
            entry.2 += q;
        } else {
            reps.push((c6, x.1, q));
        }
    }
    let more = reps.len() > shortlist;
    if reps.len() <= 1 || shortlist == 0 {
        return (Vec::new(), more);
    }
    let top1_c6 = reps[0].0;
    reps.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
    if more {
        if !reps[..shortlist].iter().any(|r| r.0 == top1_c6) {
            if let Some(pos) = reps.iter().position(|r| r.0 == top1_c6) {
                reps[shortlist - 1] = reps[pos];
            }
        }
        reps.truncate(shortlist);
    }
    (reps, more)
}

// 複数国の 6 桁確率を max(p_t) 降順（同率は Σ p_t 降順 → 6 桁昇順）で並べ替え、各国の 1 位 6 桁を shortlist 内に保護する
fn rank_multi_h6_maxp<'a, F: Fn(usize) -> &'a str>(parts: &[TariffH6], code6: F, shortlist: usize) -> (Vec<MultiH6Opt>, bool) {
    let mut union: Vec<MultiH6Opt> = Vec::new();
    for part in parts {
        for &(h, q) in &part.probs {
            if let Some(e) = union.iter_mut().find(|x| x.h == h) {
                if q > e.max_p {
                    e.max_p = q;
                }
                e.sum_p += q;
            } else {
                union.push(MultiH6Opt { h, max_p: q, sum_p: q, prob: 0.0 });
            }
        }
    }
    let more = union.len() > shortlist;
    if union.len() <= 1 || shortlist == 0 {
        return (Vec::new(), more);
    }
    let total_max: f64 = union.iter().map(|x| x.max_p).sum();
    union.sort_by(|a, b| b.max_p.total_cmp(&a.max_p).then_with(|| b.sum_p.total_cmp(&a.sum_p)).then_with(|| code6(a.h).cmp(code6(b.h))));
    let mut shown: Vec<MultiH6Opt> = union[..shortlist.min(union.len())].to_vec();
    let mut protected: Vec<usize> = Vec::new();
    for part in parts {
        let top1_h = part.top1_h;
        if !shown.iter().any(|e| e.h == top1_h) {
            if let Some(cand) = union.iter().find(|e| e.h == top1_h).copied() {
                if let Some(rep_idx) = (0..shown.len()).rev().find(|&idx| !protected.contains(&shown[idx].h)) {
                    shown[rep_idx] = cand;
                }
            }
        }
        if !protected.contains(&top1_h) && shown.iter().any(|e| e.h == top1_h) {
            protected.push(top1_h);
        }
    }
    for e in &mut shown {
        e.prob = if total_max > 0.0 { e.max_p / total_max } else { 0.0 };
    }
    (shown, more)
}

fn diff_labels(seqs: &[Vec<&str>]) -> Vec<String> {
    if seqs.is_empty() {
        return Vec::new();
    }
    if seqs.len() == 1 {
        return vec![seqs[0].join(" > ")];
    }
    let min_l = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let mut lcp = 0usize;
    while lcp < min_l && seqs.iter().all(|s| s[lcp] == seqs[0][lcp]) {
        lcp += 1;
    }
    seqs.iter()
        .map(|s| if lcp < s.len() { s[lcp..].join(" > ") } else { s.last().copied().unwrap_or("").to_string() })
        .collect()
}

fn apply_leaf_attr_filters(leaf: &mut [f32], leaf_attr: &[u32], schema: &AttrSchema, temp: f64, filters: &[(usize, Vec<u32>)], mode: AttrMode) {
    if filters.is_empty() || leaf_attr.len() != leaf.len() {
        return;
    }
    let pen = if mode == AttrMode::WSoft && schema.alpha > 0.0 { (temp * schema.alpha.ln()) as f32 } else { 0.0 };
    for &(a_idx, ref accepted) in filters {
        let def = &schema.attrs[a_idx];
        let any_keep = leaf.iter().enumerate().any(|(i, &s)| {
            s > f32::NEG_INFINITY && {
                let v = (leaf_attr[i] >> def.shift) & def.mask;
                accepted.contains(&v) || (mode != AttrMode::Hard && v == def.unspec)
            }
        });
        if !any_keep {
            continue;
        }
        for (i, s) in leaf.iter_mut().enumerate() {
            if *s == f32::NEG_INFINITY {
                continue;
            }
            let v = (leaf_attr[i] >> def.shift) & def.mask;
            if accepted.contains(&v) {
                continue;
            }
            if mode != AttrMode::Hard && v == def.unspec {
                *s += pen;
            } else {
                *s = f32::NEG_INFINITY;
            }
        }
    }
}

fn pick_best_ig(pool: &[(f32, usize)], pw: &[f64], leaf_attr: &[u32], schema: &AttrSchema, asked: &[usize], mode: AttrMode) -> Option<BestAttr> {
    let h_pool = entropy(pw);
    if h_pool <= 1e-6 || pool.len() <= 1 || leaf_attr.is_empty() {
        return None;
    }
    let mut best: Option<BestAttr> = None;
    let mut sub: Vec<f64> = Vec::with_capacity(pool.len());
    for (a_idx, def) in schema.attrs.iter().enumerate() {
        if asked.contains(&a_idx) {
            continue;
        }
        let n_vals = def.values.len();
        let mut by_val: Vec<Vec<usize>> = vec![Vec::new(); n_vals];
        let mut mass_by_val: Vec<f64> = vec![0.0; n_vals];
        for (pos, &(ref _sc, leaf_i)) in pool.iter().enumerate() {
            let v = ((leaf_attr[leaf_i] >> def.shift) & def.mask) as usize;
            if v < n_vals {
                by_val[v].push(pos);
                mass_by_val[v] += pw[pos];
            }
        }
        let mut exp_vals: Vec<u32> = (0..n_vals as u32).filter(|&v| v != def.unspec && !by_val[v as usize].is_empty()).collect();
        exp_vals.sort_unstable_by(|&a, &b| mass_by_val[b as usize].total_cmp(&mass_by_val[a as usize]).then(a.cmp(&b)));
        if exp_vals.len() < 2 {
            continue;
        }
        let (shown, other) = if exp_vals.len() > schema.max_options {
            let split_at = schema.max_options.saturating_sub(1);
            (exp_vals[..split_at].to_vec(), exp_vals[split_at..].to_vec())
        } else {
            (exp_vals, Vec::new())
        };
        let unspec_pos = &by_val[def.unspec as usize];
        let p_unspec = mass_by_val[def.unspec as usize];
        let mut exp_ent = p_unspec * h_pool;
        let mut eval_group = |pos_iter: &[u32], m_v: f64| {
            if m_v <= 1e-12 {
                return;
            }
            sub.clear();
            for &v in pos_iter {
                for &pos in &by_val[v as usize] {
                    sub.push(pw[pos]);
                }
            }
            if mode == AttrMode::Soft {
                for &pos in unspec_pos {
                    sub.push(pw[pos]);
                }
            } else if mode == AttrMode::WSoft {
                for &pos in unspec_pos {
                    sub.push(pw[pos] * schema.alpha);
                }
            }
            let sum: f64 = sub.iter().sum();
            if sum > 0.0 {
                for x in &mut sub {
                    *x /= sum;
                }
                exp_ent += m_v * entropy(&sub);
            }
        };
        for &v in &shown {
            eval_group(&[v], mass_by_val[v as usize]);
        }
        if !other.is_empty() {
            let m_other: f64 = other.iter().map(|&v| mass_by_val[v as usize]).sum();
            eval_group(&other, m_other);
        }
        let ig = h_pool - exp_ent;
        if ig >= schema.ig_min && best.as_ref().is_none_or(|b| ig > b.ig) {
            best = Some(BestAttr { attr_idx: a_idx, ig, shown, other, mass: mass_by_val });
        }
    }
    best
}

// 目録の attrSchema → 属性表（無ければ None）
fn attr_schema(man: &Value) -> Result<Option<AttrSchema>> {
    let Some(s_val) = man["attrSchema"].as_object() else { return Ok(None) };
        let get_str = |obj: &serde_json::Map<String, Value>, k: &str| obj.get(k).and_then(|x| x.as_str()).map(|s| s.to_string()).with_context(|| format!("attrSchema.{k}"));
        let mut attrs = Vec::new();
        for a_val in s_val.get("attrs").and_then(|x| x.as_array()).context("attrSchema.attrs")? {
            let ao = a_val.as_object().context("attrSchema.attrs[]")?;
            let shift = ao.get("shift").and_then(|x| x.as_u64()).context("attr.shift")? as u32;
            let bits = ao.get("bits").and_then(|x| x.as_u64()).context("attr.bits")? as u32;
            let unspec = ao.get("unspec").and_then(|x| x.as_u64()).context("attr.unspec")? as u32;
            let mut values = Vec::new();
            for vo in ao.get("values").and_then(|x| x.as_array()).context("attr.values")? {
                let vobj = vo.as_object().context("attr.values[]")?;
                values.push(AttrValue { id: get_str(vobj, "id")?, label: get_str(vobj, "label")?, label_ja: get_str(vobj, "labelJa")? });
            }
            if bits == 0 || bits > 32 || shift + bits > 32 || (unspec as usize) >= values.len() {
                bail!("attrSchema のビット幅・unspec が不正");
            }
            let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
            attrs.push(AttrDef { name: get_str(ao, "name")?, shift, mask, unspec, prompt: get_str(ao, "prompt")?, prompt_ja: get_str(ao, "promptJa")?, values });
        }
        return Ok(Some(AttrSchema {
            alpha: s_val.get("alpha").and_then(|x| x.as_f64()).unwrap_or(0.35),
            ig_min: s_val.get("igMin").and_then(|x| x.as_f64()).unwrap_or(0.10),
            max_options: s_val.get("maxOptions").and_then(|x| x.as_u64()).unwrap_or(6) as usize,
            shortlist: s_val.get("shortlist").and_then(|x| x.as_u64()).unwrap_or(5) as usize,
            pool_size: s_val.get("poolSize").and_then(|x| x.as_u64()).unwrap_or(50) as usize,
            attrs,
        }));
}

struct Model {
    tok: tok::Tokenizer,
    nfkc: tok::Nfkc,
    term: &'static [u16], // 片の番号 → 語彙の点の語の番号
    bmx: Bmx,
    enc: Reader,
    node: &'static [i8],  // 2・4・6 桁の節のベクトル（int8）。区画 node4 のある一式では空
    node4: &'static [u8], // 2・4・6 桁の節のベクトル（int4。1 バイトに 2 個）。区画 node4 のある一式だけ
    node_s: &'static [f32], // 節ごとの数: 内積に掛けると、長さ 1 の節のベクトルとの内積になる
    node_bias: &'static [f32], // 2・4・6 桁の節の事前の重み（区画 node.bias の頭の分）。無い一式では空
    n_nodes: [usize; 3],      // 2・4・6 桁の節の数
    scale: &'static [f32],    // 5 段ぶん（8・10 桁の段の分は、木の点に使う）
    lam: &'static [f32],
    lam_long: Option<(usize, f32)>, // 語の多い文での λ の倍率（目録の lamLong = 語の数の下限と倍率）。無い一式では None
    words: Option<words::Words>, // 語の部品（目録の words。無い一式では None）
    hs6: bool, // 目録の "decode": "hs6"。どの木でも、6 桁を 2・4・6 桁の段だけで決める
    doc_path: &'static [u16], // BMX の文書ごとの 2・4・6 桁の節の番号（doc_stride 個おきの頭の 3 つ）。前の 1 つの一式では、葉の道筋（文書 = 葉）
    doc_stride: usize,
    q_len: usize,
    k: usize,
    labels: Vec<&'static str>, // 2・4・6 桁の節ごと（段の順）の公式の文（親から先の分）。古い一式には無い（空）
    labels_ja: Vec<&'static str>, // 2・4・6 桁の節ごとの日本語の文（関税定率法の別表の文。親から先の分）。古い一式には無い（空）
    temp: f64,
    tau: f64,
    calib: Option<Calib>, // 確度の係数（段ごとの a・b・c・d）。[0] は最初の応答、[1] は prefix つきの呼び直し。無ければ、合わせ込みをしない
    calib2: Option<Calib2>, // 最初の応答の確度の、広い候補つきの係数（目録の calib2 = 候補の数 pool と、段ごとの a・b・c・d・e）。あれば、最初の応答はこちらを使う
    alt: Option<Alt>,                  // 日本語の入力を読む 2 つ目の層（目録の route.ja。無い一式では、全部の入力をもとの層で読む）
    code6: Vec<u8>,          // 6 桁の節のコード（6 バイトずつ、節の番号の順）。分けた形のコアは区画 code6、前の 1 つの一式は葉から作る
    hs6_up: Vec<[u16; 2]>,   // 6 桁の節 → その 2・4 桁の節の番号
    calib6: Option<(usize, [[f64; 4]; 3])>, // 6 桁の確度の係数（目録の calib6 = 候補の数 pool と、2・4・6 桁の段ごとの a・b・c・e）。最初の応答だけ（日本語用の 2 つ目の層がある前の一式では、英語の応答だけ）に使う
    core_id: String, // 分けた形のコアの木の指紋（目録の treeId）。小包の coreTreeId と照らす。前の 1 つの一式では空
    trees: Vec<Tree>,                  // 国ごとの木。前の 1 つの一式では、その一式の木 1 つ。分けた形では、要求で初めて名前が出たときに読む
    #[cfg(not(target_arch = "wasm32"))]
    dir: std::path::PathBuf, // 一式のフォルダ（分けた形の小包 tariff-<国>.json・.bin を探す場所）
    core_sha: String, // 本体の中身の sha256（目録の値）。国の小包と画像パックの coreSha256 と照らす
    last: Option<(Vec<u32>, Vec<f32>)>, // 直前の 1 件の文（トークンの番号）と、その問いのベクトル。質問に答えた呼び直しや、国を替えた呼び直しで計算し直さない
    #[cfg(not(target_arch = "wasm32"))]
    vision: Option<vision::Vision>, // 画像パック。写真つきの要求が初めて来たときに読む
}

type Calib = [[[f64; 4]; 5]; 2];
type Calib2 = (usize, [[f64; 5]; 5]);

// 目録の calib・calibPrefix（無ければ None）
fn calib_of(man: &Value) -> Result<Option<Calib>> {
    Ok(match (&man["calib"], &man["calibPrefix"]) {
        (Value::Null, _) => None,
        (a, p) => Some([serde_json::from_value(a.clone()).context("目録の calib（段ごとの 4 つの数が 5 段ぶん）")?, serde_json::from_value(p.clone()).context("目録の calibPrefix")?]),
    })
}

// 目録の decode: 無ければ false、"hs6" なら true
fn decode_hs6(man: &Value) -> Result<bool> {
    match &man["decode"] {
        Value::Null => Ok(false),
        Value::String(x) if x == "hs6" => Ok(true),
        x => bail!("目録の decode が不明: {x}"),
    }
}

// 目録の lamLong（無ければ None）→ (語の数の下限, 倍率)
fn lam_long_of(man: &Value) -> Result<Option<(usize, f32)>> {
    let v = &man["lamLong"];
    if v.is_null() {
        return Ok(None);
    }
    let terms = v["terms"].as_u64().filter(|&n| n > 0).context("目録の lamLong.terms（1 以上の整数）")?;
    let mul = v["mul"].as_f64().map(|x| x as f32).filter(|x| *x > 0.0 && x.is_finite()).context("目録の lamLong.mul（0 より大きい数）")?;
    Ok(Some((terms as usize, mul)))
}

// この文で使う 5 段の λ。terms は、語の一致に使う語（重複なし・索引にある語）の数。日本語の入力には倍率を掛けない
fn lam_of(base: &[f32], long: Option<(usize, f32)>, terms: usize, ja: bool) -> [f32; 5] {
    let mul = long.filter(|l| !ja && terms >= l.0).map_or(1.0, |l| l.1);
    std::array::from_fn(|t| base[t] * mul)
}

// 目録の calib2（無ければ None）
fn calib2_of(man: &Value) -> Result<Option<Calib2>> {
    Ok(match &man["calib2"] {
        Value::Null => None,
        c => Some((c["pool"].as_u64().context("目録の calib2.pool")? as usize, serde_json::from_value(c["coef"].clone()).context("目録の calib2.coef（段ごとの 5 つの数が 5 段ぶん）")?)),
    })
}

// 要求された国の小包が無い（応答は {"error", "missingTariff": 国}。呼び手が取って置けば、次の要求で読む）
#[derive(Debug)]
struct Missing(String);
impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "国 {} の小包（tariff-{}.json・.bin）が無い", self.0, self.0)
    }
}
impl std::error::Error for Missing {}

// 写真つきの要求なのに画像パックが無い（応答は {"error", "missingVision": true}）
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct MissingVision;
#[cfg(not(target_arch = "wasm32"))]
impl std::fmt::Display for MissingVision {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "画像パック（vision.json・vision.bin。pip・npm の zeiban-vision）が無い")
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl std::error::Error for MissingVision {}

// 国ごとの木: 8・10 桁の節と葉。前の 1 つの一式では、その一式の後ろの分（コアと同じファイル）。分けた形では、小包 tariff-<国>.json・.bin
struct Tree {
    id: String,             // 国の名前（目録の tariff）。前の 1 つの一式では空
    release: String,        // 目録の htsRelease
    n_fine: [usize; 2],     // 8・10 桁の節の数
    node: &'static [i8],    // 8・10 桁の節のベクトル（int8）。先頭 6 層の読み手の一式では空
    node4: &'static [u8],   // 8・10 桁の節のベクトル（int4）
    node_s: &'static [f32], // 8・10 桁の節ごとの数
    node_bias: &'static [f32], // 8・10 桁の節の事前の重み。無ければ空
    words: Option<words::Nodes>, // 語の部品の 8・10 桁の節（目録の words）。無い小包では None
    hs6: bool,              // 目録の "decode": "hs6"（6 桁を 2・4・6 桁の段だけで決め、質問は 8 桁を先に聞く）
    leaf_path: &'static [u16], // 葉ごとの 5 段の節の番号（0〜2 段はコアの節、3・4 段はこの木の節）
    leaves: &'static [u8],
    labels: Vec<&'static str>, // 8・10 桁の節の公式の文（8 桁の節、続けて 10 桁の節）。古い一式には無い（空）
    duty: Vec<&'static str>,      // 税率の 3 欄の組（一般・特恵・第 2 欄をタブで区切った行）。古い一式には無い（空）
    leaf_duty: &'static [u16],    // 葉 → duty の行の番号
    units: Vec<&'static str>,     // 数量の単位の組（タブで区切った行。公式の文字のまま）。古い一式には無い（空）
    leaf_units: &'static [u16],   // 葉 → units の行の番号
    leaf_attr: &'static [u32],         // 葉ごとのパック済み属性（18 bit / 32 bit）。古い一式では空
    attr_schema: Option<AttrSchema>,   // 属性定義・日英ラベル・IG/wsoft 設定。古い一式では None
    doc_leaf: &'static [u16], // コアの BMX の文書 → この木の葉（NONE は無し）。空なら、文書の番号 = この木の葉の番号
    calib: Option<Calib>,     // 小包の確度の係数（あればコアの係数の代わりに使う）。前の 1 つの一式では None
    calib2: Option<Calib2>,
}

// 文を読む層。目録の enc.kind が g6 の一式は、先頭 6 層の読み手（int4。語の区切りは BPE。文の頭に決まった文を付ける）。それ以外は、もとの 3 層の読み手
enum Reader {
    Mb(enc::Engine),
    G6 { eng: enc_g::Engine, bpe: tok::Bpe, pre: String },
}

// 2 つ目の層: 文を読む層・問いの射影・目盛り・確度の係数だけが別。語の埋め込み・節のベクトル・索引は、もとの層と同じものを使う
struct Alt {
    enc: enc::Engine,
    scale: &'static [f32],
    lam: &'static [f32],
    calib: Option<[[[f64; 4]; 5]; 2]>,
    share: f64, // 語の一致に使う文の、空白でない字のうち、かな・漢字がこの割合以上なら、この層で読む
}

// 切り替えの決まり: 空白でない字のうち、かな・漢字（ひらがな・カタカナ・半角カタカナ・漢字）が share 以上か
fn is_ja(s: &str, share: f64) -> bool {
    let (mut n, mut ja) = (0usize, 0usize);
    for c in s.chars() {
        if matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{3000}') {
            continue;
        }
        n += 1;
        if matches!(c, '\u{3040}'..='\u{30ff}' | '\u{ff66}'..='\u{ff9f}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}') {
            ja += 1;
        }
    }
    n > 0 && ja as f64 >= share * n as f64
}

// 日本語の入力とみなす、かな・漢字の割合（空白を除いた文字のうち）。分けた形の一式では、日本語の入力は、どの木でも 6 桁をコアの決め方（hs6・calib6）にする。
// 開発用の行で、日本語の入力はコアの決め方の方が 6 桁の 1 位で 0.04 高かった（英語の米国の品は、葉の点の決め方の方が 0.01 弱高い）。
// 開発用の行のかな・漢字の割合は、英語の行で最大 0.034、日本語の行で最小 0.477。中国語の文も、この割合に入る（測っていない）。
const JA6_SHARE: f64 = 0.2;

// 質問を作る候補の葉の数。応答に出す上位 k 件（既定 5）とは別に、点の高い順にこの数まで見て、頭の桁が分かれる最初の段を質問にする。
// 5 件だけから作ると、正解の枝が選択肢に出ないことが多い（新しい判例の文で、質問 3 回までの 10 桁は 5 件 0.70・30 件 0.79）
const QN: usize = 30;

// 葉ごとの値 x を、6 桁の節（leaf_path の段 2）ごとにまとめた (最大, Σ exp(x − 最大))。-inf の葉は数えない（葉の無い 6 桁は (-inf, 0)）
fn group_lse(x: &[f32], leaf_path: &[u16], n6: usize) -> (Vec<f32>, Vec<f64>) {
    let mut mx = vec![f32::NEG_INFINITY; n6];
    for (i, p) in leaf_path.chunks_exact(5).enumerate() {
        mx[p[2] as usize] = mx[p[2] as usize].max(x[i]);
    }
    let mut sm = vec![0f64; n6];
    for (i, p) in leaf_path.chunks_exact(5).enumerate() {
        if x[i] > f32::NEG_INFINITY {
            sm[p[2] as usize] += ((x[i] - mx[p[2] as usize]) as f64).exp();
        }
    }
    (mx, sm)
}

// 葉の点を 6 桁ごとにまとめた候補（Model::six と同じ形: 点の高い順、同点は番号の小さい順）。点は、同じ 6 桁の葉の確率の和の対数。絞りの無い葉の点からは、six と同じ点になる
fn six_of_leaves(leaf: &[f32], leaf_path: &[u16], n6: usize) -> Vec<(f32, usize)> {
    let (mx, sm) = group_lse(leaf, leaf_path, n6);
    let mut v: Vec<(f32, usize)> = (0..n6).filter(|&h| mx[h] > f32::NEG_INFINITY).map(|h| ((mx[h] as f64 + sm[h].ln()) as f32, h)).collect();
    v.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    v
}

// 葉の点（-inf は対象の外）から、keep が真の葉の上位 n 件（点の高い順、同じ点は番号の小さい順）
fn pick(leaf: &[f32], n: usize, keep: impl Fn(usize) -> bool) -> Vec<(f32, usize)> {
    let mut top: Vec<(f32, usize)> = leaf.iter().enumerate().filter(|&(i, x)| *x > f32::NEG_INFINITY && keep(i)).map(|(i, x)| (*x, i)).collect();
    let cmp = |x: &(f32, usize), y: &(f32, usize)| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1));
    let n = n.min(top.len());
    if n < top.len() {
        top.select_nth_unstable_by(n, cmp);
        top.truncate(n);
    }
    top.sort_unstable_by(cmp);
    top
}

// 文を読んだ結果（国によらない分）
struct Read {
    ids: Vec<u32>,
    bmx: Vec<(u16, f32)>,
    q: Vec<f32>,           // 5 段の問いのベクトル
    scale: &'static [f32], // 読んだ層の段の目盛り
    lam: [f32; 5],         // この文で使う段ごとの λ（lam_of）
    ja: bool,
    s: Vec<f32>, // 2・4・6 桁の節の対数確率
    q_text: Option<Vec<f32>>, // 写真を 8・10 桁の段にも足したとき、足す前の q。米国以外の木の 8・10 桁の段は、こちらで採点する
    words: Option<Vec<f32>>, // 語の部品の文のベクトル（部品の無い一式と、知っている語の無い文では None）
}

// 段の点: s（内積）→ scale × 長さ 1 の内積 + λ × BMX + 事前の重み
fn level_scores(s: &mut [f32], node_s: &[f32], bm: &[f32], bias: &[f32], scale: f32, lam: f32) {
    for j in 0..s.len() {
        s[j] = scale * (s[j] * node_s[j]) + lam * bm[j];
        if !bias.is_empty() {
            s[j] += bias[j];
        }
    }
}

// 1 つの段の点 → その段の中での対数確率
fn log_softmax(s: &mut [f32]) {
    let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx as f64 + s.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
    for x in s.iter_mut() {
        *x = (*x as f64 - lse) as f32;
    }
}

impl Model {
    #[cfg(not(target_arch = "wasm32"))]
    fn load(dir: &Path) -> Result<Self> {
        Self::from_bundle(Box::leak(Bundle::open(dir, "zeiban")?), dir.to_path_buf())
    }

    fn from_bundle(b: &'static Bundle, #[cfg(not(target_arch = "wasm32"))] dir: std::path::PathBuf) -> Result<Self> {
        // 目録の format: 無ければもとの形。2〜5 は縮めた形（hts/pack_core.py。3 は、読み手の重みのほかの縮む区画も zlib、4 は、読み手の重みも ans4、5 は、節の表・語の一致の索引・語の区切りの決まりも ctx4.rs の形）
        if !matches!(&b.man["format"], Value::Null) && !matches!(b.man["format"].as_u64(), Some(2..=5)) {
            bail!("この版の zeiban では読めない一式（format {}）。zeiban を新しくする", b.man["format"]);
        }
        let num = |k: &str| b.man[k].as_u64().map(|x| x as usize).with_context(|| format!("目録の {k}"));
        let n_all: Vec<usize> = b.man["n_nodes"].as_array().context("目録の n_nodes")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        // n_nodes が 5 段なら前の 1 つの一式（コアと木 1 つ）、3 段なら分けた形のコア（木は小包）
        let mono = match n_all.len() {
            5 => true,
            3 => false,
            _ => bail!("目録の n_nodes は 5 段か 3 段"),
        };
        let n_nodes = [n_all[0], n_all[1], n_all[2]];
        let base: usize = n_nodes.iter().sum();
        let g6 = matches!(b.man["enc"]["kind"].as_str(), Some("g6" | "g24m"));
        let has = |k: &str| b.has(k);
        let n4 = has("node4");
        let head = |v: Vec<&'static str>| v.into_iter().take(base).collect::<Vec<_>>();
        let n_docs = b.get::<u32>("bmx.len")?.len();
        let mut m = Self {
            tok: tok::Tokenizer::new(b)?,
            nfkc: tok::Nfkc::new(b)?,
            term: b.get("tok.term")?,
            bmx: Bmx {
                ptr: b.get("bmx.ptr")?,
                post: if has("bmx.post") { Postings::Packed(b.get("bmx.post")?) } else { Postings::Plain { doc: b.get("bmx.doc")?, tf: b.get("bmx.tf")?, big: b.get("bmx.big")? } },
                len: b.get("bmx.len")?,
                idf: b.get("bmx.idf")?,
                ent: b.get("bmx.ent")?,
                cst: b.get("bmx.const")?,
                acc: vec![[0.0; 3]; n_docs],
            },
            enc: if g6 {
                Reader::G6 { eng: enc_g::Engine::new(b)?, bpe: tok::Bpe::new(b)?, pre: b.man["enc"]["text_prefix"].as_str().unwrap_or("").to_string() }
            } else {
                Reader::Mb(enc::Engine::new(b)?)
            },
            node: if n4 { &[] } else { b.get::<i8>("node")?.get(..base * D).context("節のベクトルが短い")? },
            node4: if n4 { b.get::<u8>("node4")?.get(..base * D / 2).context("節のベクトルが短い")? } else { &[] },
            node_s: b.get::<f32>(if n4 { "node4.n" } else { "node.s" })?.get(..base).context("節の数が短い")?,
            node_bias: if has("node.bias") { b.get::<f32>("node.bias")?.get(..base).context("node.bias が短い")? } else { &[] },
            n_nodes,
            scale: b.get(if g6 { "g.scale" } else { "scale" })?,
            lam: b.get(if g6 { "g.lam" } else { "lam" })?,
            lam_long: lam_long_of(&b.man)?,
            words: words::Words::new(b, base)?,
            hs6: decode_hs6(&b.man)?,
            doc_path: if mono { b.get("leaf_path")? } else { b.get("doc_path")? },
            doc_stride: if mono { 5 } else { 3 },
            q_len: num("q_len")?,
            k: num("k")?,
            labels: head(b.lines("label")?),
            labels_ja: b.lines("label_ja")?,
            temp: b.man["temp"].as_f64().unwrap_or(2.0),
            tau: b.man["tau"].as_f64().unwrap_or(0.7),
            calib: calib_of(&b.man)?,
            calib2: calib2_of(&b.man)?,
            alt: match &b.man["route"]["ja"] {
                Value::Null => None,
                r => {
                    let pre = r["prefix"].as_str().context("目録の route.ja.prefix")?;
                    Some(Alt {
                        enc: enc::Engine::with_prefix(b, pre)?,
                        scale: b.get(&format!("{pre}scale"))?,
                        lam: b.get(&format!("{pre}lam"))?,
                        calib: match (&r["calib"], &r["calibPrefix"]) {
                            (Value::Null, _) => None,
                            (a, p) => Some([serde_json::from_value(a.clone()).context("目録の route.ja.calib")?, serde_json::from_value(p.clone()).context("目録の route.ja.calibPrefix")?]),
                        },
                        share: r["share"].as_f64().context("目録の route.ja.share")?,
                    })
                }
            },
            code6: Vec::new(),
            hs6_up: Vec::new(),
            calib6: match &b.man["calib6"] {
                Value::Null => None,
                c => Some((c["pool"].as_u64().context("目録の calib6.pool")? as usize, serde_json::from_value(c["coef"].clone()).context("目録の calib6.coef（段ごとの 4 つの数が 3 段ぶん）")?)),
            },
            core_id: if mono { String::new() } else { b.man["treeId"].as_str().context("目録の treeId")?.to_string() },
            trees: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            dir,
            core_sha: Bundle::core_sha(&b.man).to_string(),
            last: None,
            #[cfg(not(target_arch = "wasm32"))]
            vision: None,
        };
        if m.hs6 && !mono && m.calib6.is_none() {
            bail!("目録の decode が hs6 のコアには、6 桁の確度の係数 calib6 が要る");
        }
        if m.scale.len() != 5 || m.lam.len() != 5 || m.doc_path.len() != n_docs * m.doc_stride {
            bail!("段の目盛り・BMX の文書の数が目録と合わない");
        }
        if !m.labels.is_empty() && m.labels.len() != base {
            bail!("公式の文の数が節の数と合わない");
        }
        if !m.labels_ja.is_empty() && m.labels_ja.len() != base {
            bail!("日本語の文の数が 2・4・6 桁の節の数と合わない");
        }
        if m.doc_path.chunks_exact(m.doc_stride).any(|p| (0..3).any(|t| p[t] as usize >= n_nodes[t])) {
            bail!("BMX の文書の道筋が節の数を超える");
        }
        m.hs6_up = vec![[NONE; 2]; n_nodes[2]];
        for p in m.doc_path.chunks_exact(m.doc_stride) {
            m.hs6_up[p[2] as usize] = [p[0], p[1]];
        }
        m.code6 = if has("code6") {
            b.get::<u8>("code6")?.to_vec()
        } else if mono {
            // 前の 1 つの一式: 文書 = 葉なので、葉のコードの頭 6 桁
            let (lv, mut c) = (b.get::<u8>("leaves")?, vec![0u8; n_nodes[2] * 6]);
            for (i, p) in m.doc_path.chunks_exact(5).enumerate() {
                c[p[2] as usize * 6..][..6].copy_from_slice(lv.get(i * 10..i * 10 + 6).context("葉のコードが短い")?);
            }
            c
        } else {
            bail!("コアに code6 区画が無い");
        };
        if m.code6.len() != n_nodes[2] * 6 || !m.code6.iter().all(u8::is_ascii_digit) || m.hs6_up.iter().any(|u| u[0] == NONE) {
            bail!("6 桁の節のコード・道筋が合わない（文書の無い 6 桁の節がある）");
        }
        if mono {
            m.trees.push(Tree::from_bundle(b, &m)?);
        }
        Ok(m)
    }

    // 小包がこのコアのものか（読み込む前に、目録だけで確かめる）
    fn fits(&self, man: &Value) -> Result<()> {
        if self.core_id.is_empty() || man["coreTreeId"].as_str() != Some(self.core_id.as_str()) {
            bail!("小包 {} は、このコアの木（treeId）に合わない", man["tariff"].as_str().unwrap_or("?"));
        }
        // 節のベクトルと係数は、コアの重みに合わせて作ってある。木が同じでも、重みの違う版のコアとは組まない（印のあるコアは、指紋の無い前の版の小包も受けない）
        if man["coreSha256"].as_str().map_or(self.hs6, |x| x != self.core_sha) {
            bail!("小包 {} と本体の版が違う（同じ版の zeiban-bundle と zeiban-tariff を使う）", man["tariff"].as_str().unwrap_or("?"));
        }
        Ok(())
    }

    // 国の木の番号。まだ読んでいない小包は、フォルダの tariff-<国>.json・.bin から読む（WebAssembly では zb_load_tariff で先に渡す）
    fn tree(&mut self, id: &str) -> Result<usize> {
        if let Some(i) = self.trees.iter().position(|t| t.id == id) {
            return Ok(i);
        }
        if !(1..=16).contains(&id.len()) || !id.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) {
            bail!("tariff の名前が不正: {id}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(d) = self.pack_dirs().into_iter().find(|d| d.join(format!("tariff-{id}.json")).is_file()) {
            let stem = format!("tariff-{id}");
            let man = serde_json::from_str(&std::fs::read_to_string(d.join(format!("{stem}.json")))?)?;
            self.fits(&man)?;
            if tariff_of(&man) != id {
                bail!("小包 {stem} の目録の tariff が {}", tariff_of(&man));
            }
            self.trees.push(Tree::open(Bundle::open(&d, &stem)?, self)?);
            return Ok(self.trees.len() - 1);
        }
        Err(Missing(id.to_string()).into())
    }

    // 小包を探すフォルダ: コアのフォルダ、環境変数 ZEIBAN_TARIFFS（OS のパスの並び）の順。前の 1 つの一式では探さない。
    // ZEIBAN_TARIFFS_FIRST は、pip・npm の包みの update が、取ってきた新しい小包の場所を渡すのに使う（コアのフォルダにある小包よりも先に使う）
    #[cfg(not(target_arch = "wasm32"))]
    fn pack_dirs(&self) -> Vec<std::path::PathBuf> {
        if self.core_id.is_empty() {
            return Vec::new();
        }
        let paths = |k| std::env::split_paths(&std::env::var_os(k).unwrap_or_default()).filter(|d| !d.as_os_str().is_empty()).collect::<Vec<_>>();
        [paths("ZEIBAN_TARIFFS_FIRST"), vec![self.dir.clone()], paths("ZEIBAN_TARIFFS")].concat()
    }

    // 使える国（読んだ木と、探すフォルダにある小包）。名前の順
    fn installed(&self) -> Vec<String> {
        let mut v: Vec<String> = self.trees.iter().map(|t| t.id.clone()).collect();
        #[cfg(not(target_arch = "wasm32"))]
        for d in self.pack_dirs() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                if let Some(id) = e.file_name().to_str().and_then(|n| n.strip_prefix("tariff-")?.strip_suffix(".json")) {
                    v.push(id.to_string());
                }
            }
        }
        v.sort();
        v.dedup();
        v
    }

    // tariff の無い要求の木: 前の 1 つの一式ではその木。分けた形では、小包が 1 つならそれ、無ければ None（6 桁だけの答え）、2 つ以上ならエラー
    fn default_tree(&mut self) -> Result<Option<usize>> {
        if self.core_id.is_empty() {
            return Ok(Some(0));
        }
        match self.installed().as_slice() {
            [] => Ok(None),
            [id] => Ok(Some(self.tree(&id.clone())?)),
            ids => bail!("国の小包が 2 つ以上ある（{}）。tariff で選ぶ", ids.join("・")),
        }
    }

    // モデルに渡すトークンの番号（頭と尻の印つき。長い文は後ろを切る）
    fn ids(&self, text: &str) -> Vec<u32> {
        match &self.enc {
            // 先頭 6 層の読み手: 決まった文 ＋ 文 を BPE で区切る
            Reader::G6 { bpe, pre, .. } => bpe.encode(&format!("{pre}{}", tok::calm(&tok::widen(text, &self.nfkc))), self.q_len),
            Reader::Mb(_) => {
                let mut ids = vec![self.tok.bos];
                ids.extend(self.tok.encode(text).into_iter().take(self.q_len - 2));
                ids.push(self.tok.eos);
                ids
            }
        }
    }

    // 6 桁の節 h の段 t（0〜2）の節の番号
    fn node6(&self, h: usize, t: usize) -> usize {
        if t == 2 {
            h
        } else {
            self.hs6_up[h][t] as usize
        }
    }

    fn code6s(&self, h: usize) -> &str {
        std::str::from_utf8(&self.code6[h * 6..][..6]).unwrap_or("")
    }

    // 6 桁の節 h の段 t の公式の文・日本語の文（親から先の分）
    fn label6(&self, h: usize, t: usize, ja: bool) -> &'static str {
        let v = if ja { &self.labels_ja } else { &self.labels };
        v.get(self.n_nodes[..t].iter().sum::<usize>() + self.node6(h, t)).copied().unwrap_or("")
    }

    // 6 桁の候補（点の高い順。同点は番号の小さい順）: 点 = 2・4・6 桁の段の対数確率の和（hs6 の葉の点の、6 桁ごとの LSE と同じ）。prefix・skip の 6 桁までの分で絞る
    fn six(&self, r: &Read, prefix: &[u8], skip: &[String]) -> Vec<(f32, usize)> {
        let (o1, o2) = (self.n_nodes[0], self.n_nodes[0] + self.n_nodes[1]);
        let p6 = &prefix[..prefix.len().min(6)];
        let mut v: Vec<(f32, usize)> = (0..self.n_nodes[2])
            .filter_map(|h| {
                let c = &self.code6[h * 6..][..6];
                if !c.starts_with(p6) || skip.iter().any(|x| x.len() <= 6 && c.starts_with(x.as_bytes())) {
                    return None;
                }
                let [a, b] = self.hs6_up[h];
                Some((r.s[a as usize] + r.s[o1 + b as usize] + r.s[o2 + h], h))
            })
            .collect();
        v.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        v
    }

    // 6 桁の確度（コアの係数 calib6）: 段 t（0〜2）ごとに σ(a + b·logit(上位 5 件の m) + c·1 位の点 + e·logit(上位 pool 件の m))。
    // m は、6 桁の候補の確率（点 / temp の softmax）のうち、1 位と同じ段 t の節の分。上の段の確度は、下の段より低くしない。国によらない
    fn six_conf(&self, cand: &[(f32, usize)]) -> Option<[f64; 3]> {
        let (pool, c) = self.calib6?;
        let &(best, first) = cand.first()?;
        let w: Vec<f64> = cand.iter().take(pool).map(|x| ((x.0 - best) as f64 / self.temp).exp()).collect();
        let lg = |x: f64| {
            let x = x.clamp(1e-3, 1.0 - 1e-3);
            x.ln() - (-x).ln_1p()
        };
        let m = |n: usize, t: usize| {
            let (a, s) = w.iter().zip(cand).take(n).fold((0.0, 0.0), |(a, s), (&q, x)| (if self.node6(x.1, t) == self.node6(first, t) { a + q } else { a }, s + q));
            a / s
        };
        let mut v = [0f64; 3];
        for t in (0..3).rev() {
            let z = c[t][0] + c[t][1] * lg(m(5, t)) + c[t][2] * best as f64 + c[t][3] * lg(m(pool, t));
            let x = 1.0 / (1.0 + (-z).exp());
            v[t] = if t < 2 { x.max(v[t + 1]) } else { x };
        }
        Some(v)
    }

    // 6 桁だけの答え（国の小包が無いとき）: 候補（6 桁）・確度・6 桁までの質問。確率は、候補の点 / temp の softmax
    fn respond6(&self, cand: &[(f32, usize)], k: usize, fixed: usize, c6: Option<[f64; 3]>, o: &mut Value) {
        let head = &cand[..k.min(cand.len())];
        o["codes"] = json!(head.iter().map(|x| self.code6s(x.1)).collect::<Vec<_>>());
        o["scores"] = json!(head.iter().map(|x| x.0).collect::<Vec<_>>());
        let Some(&(best, first)) = head.first() else { return };
        let soft = |c: &[(f32, usize)]| -> Vec<f64> {
            let w: Vec<f64> = c.iter().map(|x| ((x.0 - best) as f64 / self.temp).exp()).collect();
            let sum: f64 = w.iter().sum();
            w.iter().map(|x| x / sum).collect()
        };
        let desc = |h: usize, ja: bool| join_nonempty(&[self.label6(h, 0, ja), self.label6(h, 1, ja), self.label6(h, 2, ja)]);
        let p = soft(head);
        o["hsCode"] = json!({ "code": self.code6s(first), "description": desc(first, false).unwrap_or_default() });
        if let Some(d) = desc(first, true) {
            o["hsCode"]["descriptionJa"] = json!(d);
        }
        o["sixDigit"] = json!(self.code6s(first));
        o["confidenceScore"] = json!(c6.map_or(p[0], |v| v[2]));
        if let Some(v) = c6 {
            o["sixDigitConfidence"] = json!(v[2]);
        }
        o["alternates"] = head
            .iter()
            .zip(&p)
            .skip(1)
            .map(|(x, q)| {
                let mut a = json!({ "code": self.code6s(x.1), "description": desc(x.1, false).unwrap_or_default(), "probabilityMass": q });
                if let Some(d) = desc(x.1, true) {
                    a["descriptionJa"] = json!(d);
                }
                a
            })
            .collect();
        // 質問（respond の prefix の質問と同じ決まり）: 確度が tau より低い最初の段 t0 の、1 位と t0 の上まで同じ候補が分かれる段。無ければ、広い候補が分かれる最初の段
        let wide = &cand[..cand.len().min(QN)];
        let split = |pool: &[(f32, usize)], from: usize| (from..3).find(|&t| pool.iter().any(|x| self.node6(x.1, t) != self.node6(first, t)));
        let focus = c6.and_then(|v| (fixed.min(3)..3).find(|&t| v[t] < self.tau)).and_then(|t0| {
            let pool: Vec<(f32, usize)> = if t0 == 0 { wide.to_vec() } else { cand.iter().filter(|x| self.node6(x.1, t0 - 1) == self.node6(first, t0 - 1)).take(QN).copied().collect() };
            split(&pool, t0).map(|t| (t, pool))
        });
        let mut qs = Vec::new();
        if let Some((t, pool)) = focus.or_else(|| split(wide, 0).map(|t| (t, wide.to_vec()))) {
            let pw = soft(&pool);
            let mut opts: Vec<(usize, f64)> = Vec::new(); // (その選択肢で一番点の高い 6 桁, 確率の合計)
            for (x, q) in pool.iter().zip(&pw) {
                match opts.iter_mut().find(|y| self.node6(y.0, t) == self.node6(x.1, t)) {
                    Some(y) => y.1 += q,
                    None => opts.push((x.1, *q)),
                }
            }
            let d = 2 * t + 2;
            let options: Vec<Value> = opts
                .iter()
                .map(|&(h, q)| {
                    let mut v = json!({ "prefix": &self.code6s(h)[..d], "label": self.label6(h, t, false), "code": self.code6s(h), "probabilityMass": q });
                    if let Some(l) = ja_option_label(self.label6(h, t, true), if t == 2 { self.label6(h, 1, true) } else { "" }) {
                        v["labelJa"] = json!(l);
                    }
                    v
                })
                .collect();
            let c = c6.map_or(opts[0].1, |v| v[t]);
            qs.push(json!({ "digits": d, "ask": c < self.tau, "confidence": c, "options": options }));
        }
        o["questions"] = json!(qs);
    }

    // 文を読む（国によらない分）: 語彙の点・トークン・問いのベクトル・2・4・6 桁の段の対数確率
    fn read(&mut self, text: &str, lex: &str) -> Result<Read> {
        // 語彙の点: 片 → 語（重複は最初の 1 つ）→ BMX の上位の葉
        let mut terms = Vec::new();
        for id in self.tok.encode(&self.nfkc.lex_norm(lex)) {
            let t = self.term[id as usize];
            // shortcut: contains は語の数の 2 乗。何万トークンもの文を受けるなら、見た語の印（語の数の長さの並び）に替える
            if t != NONE && !terms.contains(&t) {
                terms.push(t);
            }
        }
        let bmx = self.bmx.top(&terms, self.k)?;
        let (mut ja, mut scale, mut lam) = (false, self.scale, self.lam);
        let ids = self.ids(text);
        let q = match (&self.enc, &self.last) {
            (Reader::G6 { .. }, Some((i, q))) if *i == ids => q.clone(),
            (Reader::G6 { eng, .. }, _) => eng.query(&ids)?,
            // 日本語の入力は 2 つ目の層で読む（ある一式だけ）。それ以外は、もとの層
            (Reader::Mb(base), _) => {
                ja = self.alt.as_ref().is_some_and(|a| is_ja(lex, a.share));
                match &self.alt {
                    Some(a) if ja => {
                        (scale, lam) = (a.scale, a.lam);
                        a.enc.query(&ids)
                    }
                    _ => base.query(&ids),
                }
            }
        };
        self.last = Some((ids.clone(), q.clone()));
        let lam = lam_of(lam, self.lam_long, terms.len(), is_ja(lex, JA6_SHARE));
        let words = self.words.as_ref().and_then(|w| w.read(text, &self.nfkc));
        let s = self.coarse(&q, &bmx, scale, &lam, words.as_deref());
        Ok(Read { ids, bmx, q, scale, lam, ja, s, q_text: None, words })
    }

    // 2・4・6 桁の段の点 → 対数確率。節の BMX の点は、その下の文書の点の最大（無ければ 0）
    fn coarse(&self, q: &[f32], bmx: &[(u16, f32)], scale: &[f32], lam: &[f32], words: Option<&[f32]>) -> Vec<f32> {
        let base: usize = self.n_nodes.iter().sum();
        let (mut s, mut bm) = (vec![0f32; base], vec![0f32; base]);
        let mut at = 0;
        for t in 0..3 {
            let n = self.n_nodes[t];
            if self.node4.is_empty() {
                enc::dots(&q[t * D..][..D], &self.node[at * D..][..n * D], &mut s[at..at + n]);
            } else {
                enc_g::dots4(&q[t * D..][..D], &self.node4[at * D / 2..][..n * D / 2], &mut s[at..at + n]);
            }
            for &(d, v) in bmx {
                let j = at + self.doc_path[d as usize * self.doc_stride + t] as usize;
                bm[j] = bm[j].max(v);
            }
            let bias = if self.node_bias.is_empty() { &[][..] } else { &self.node_bias[at..at + n] };
            let s = &mut s[at..at + n];
            level_scores(s, &self.node_s[at..at + n], &bm[at..at + n], bias, scale[t], lam[t]);
            if let (Some(w), Some(h)) = (&self.words, words) {
                w.node.add(h, at, s);
            }
            log_softmax(s);
            at += n;
        }
        s
    }

    // 8・10 桁の段の点。norm なら段の中で対数確率にする
    fn fine(&self, r: &Read, tr: &Tree, norm: bool) -> Vec<f32> {
        let q = r.q_text.as_ref().filter(|_| tr.id != US).unwrap_or(&r.q);
        let fine = tr.n_fine[0] + tr.n_fine[1];
        let (mut f, mut bm) = (vec![0f32; fine], vec![0f32; fine]);
        let mut at = 0;
        for u in 0..2 {
            let t = u + 3;
            let n = tr.n_fine[u];
            if tr.node4.is_empty() {
                enc::dots(&q[t * D..][..D], &tr.node[at * D..][..n * D], &mut f[at..at + n]);
            } else {
                enc_g::dots4(&q[t * D..][..D], &tr.node4[at * D / 2..][..n * D / 2], &mut f[at..at + n]);
            }
            // 8・10 桁の節の BMX の点: コアの文書 → この木の葉（doc_leaf。無ければ文書 = 葉）→ その葉の道筋の節
            for &(d, v) in &r.bmx {
                let l = if tr.doc_leaf.is_empty() { d } else { tr.doc_leaf[d as usize] };
                if l == NONE {
                    continue;
                }
                let j = at + tr.leaf_path[l as usize * 5 + t] as usize;
                bm[j] = bm[j].max(v);
            }
            let bias = if tr.node_bias.is_empty() { &[][..] } else { &tr.node_bias[at..at + n] };
            let f = &mut f[at..at + n];
            level_scores(f, &tr.node_s[at..at + n], &bm[at..at + n], bias, r.scale[t], r.lam[t]);
            if let (Some(w), Some(h)) = (&tr.words, &r.words) {
                w.add(h, at, f);
            }
            if norm {
                log_softmax(f);
            }
            at += n;
        }
        f
    }

    // 6 桁を 2・4・6 桁の段だけで決めるか: コアか木の目録の decode が hs6、または分けた形の一式への日本語の入力。
    // ja は、入力が日本語か（is_ja）。前の 1 つの一式では、日本語でも前の版と同じ決め方のまま
    fn by_core(&self, tr: &Tree, ja: bool) -> bool {
        self.hs6 || tr.hs6 || (ja && !self.core_id.is_empty())
    }

    // 国ごとの点: 8・10 桁の段の点 → 葉の点 → 上位の葉（点の高い順に max(k, pool_size) 件）と、葉の点の全部
    // hs6 は、この要求で 6 桁を 2・4・6 桁の段だけで決めるか（by_core）
    fn score(&self, r: &Read, tr: &Tree, hs6: bool, k: usize, prefix: &[u8], skip: &[String], filters: &[(usize, Vec<u32>)], attr_mode: AttrMode, pool_size: usize) -> (Vec<(f32, usize)>, Vec<f32>) {
        let f = self.fine(r, tr, !hs6); // hs6 では 8・10 桁の段は生の点のまま（下で、同じ 6 桁の葉の中で正規化する）
        let offs = [0, self.n_nodes[0], self.n_nodes[0] + self.n_nodes[1]];
        let c = |p: &[u16]| (0..3).fold(0f32, |a, t| a + r.s[offs[t] + p[t] as usize]);
        // 葉の点 = 道の節の対数確率の和。prefix があれば、その頭の桁の葉だけ（質問に答えたあとの呼び直し）
        let mut leaf: Vec<f32> = if hs6 {
            // 葉の点 = 2・4・6 桁の対数確率の和 + log p(葉 | 6 桁)。p(葉 | 6 桁) は、8・10 桁の段の生の点の和 g の、同じ 6 桁の葉の中での softmax
            let g: Vec<f32> = tr.leaf_path.chunks_exact(5).map(|p| f[p[3] as usize] + f[tr.n_fine[0] + p[4] as usize]).collect();
            let (gmx, gsum) = group_lse(&g, tr.leaf_path, self.n_nodes[2]);
            tr.leaf_path
                .chunks_exact(5)
                .enumerate()
                .map(|(i, p)| {
                    if !tr.leaves[i * 10..].starts_with(prefix) {
                        return f32::NEG_INFINITY;
                    }
                    let h = p[2] as usize;
                    c(p) + ((g[i] - gmx[h]) as f64 - gsum[h].ln()) as f32
                })
                .collect()
        } else {
            tr.leaf_path.chunks_exact(5).enumerate().map(|(i, p)| if tr.leaves[i * 10..].starts_with(prefix) { c(p) + f[p[3] as usize] + f[tr.n_fine[0] + p[4] as usize] } else { f32::NEG_INFINITY }).collect()
        };
        // skip の頭の桁の葉は、候補から外す（呼び手が「どれでもない」と答えた分）
        if !skip.is_empty() {
            for (i, x) in leaf.iter_mut().enumerate() {
                if skip.iter().any(|c| tr.leaves[i * 10..].starts_with(c.as_bytes())) {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(schema) = &tr.attr_schema {
            apply_leaf_attr_filters(&mut leaf, tr.leaf_attr, schema, self.temp, filters, attr_mode);
        }
        let mut top = pick(&leaf, k.max(pool_size), |_| true); // 質問を作るために、応答に出す k 件より広く取る（応答の欄は、呼び手の側で頭の k 件だけを使う）
        if hs6 && !top.is_empty() {
            // 1 位は、6 桁ごとの確率の和（葉の点の LSE。絞り・外し・属性の重みのあとの点）が最大の 6 桁の中で、点が最大の葉（同点は番号の小さい方）
            let (mx, sm) = group_lse(&leaf, tr.leaf_path, self.n_nodes[2]);
            let mass = |h: usize| mx[h] as f64 + sm[h].ln();
            let h6 = (0..mx.len()).filter(|&h| mx[h] > f32::NEG_INFINITY).fold(None, |b: Option<usize>, h| if b.is_none_or(|b| mass(h) > mass(b)) { Some(h) } else { b });
            if let Some(h6) = h6 {
                let first = pick(&leaf, 1, |i| tr.leaf_path[i * 5 + 2] as usize == h6)[0];
                if top[0].1 != first.1 {
                    let n = top.len();
                    top.retain(|x| x.1 != first.1);
                    top.insert(0, first);
                    top.truncate(n);
                }
            }
        }
        (top, leaf)
    }
}

// 目録の国の名前。前の 1 つの一式は、目録に tariff が無ければ米国
fn tariff_of(man: &Value) -> &str {
    man["tariff"].as_str().unwrap_or(US)
}

impl Tree {
    // 小包から木を作る。作れなければ、小包に使ったメモリを返す（壊れた小包の国を何度要求されても、メモリが増えない）
    fn open(b: Box<Bundle>, core: &Model) -> Result<Self> {
        let p = Box::into_raw(b);
        // SAFETY: 作れた木は終わりまで使い、小包は解放しない。作れなかったときは、区画を指すものが残らない（理由の文は写し）
        unsafe { Self::from_bundle(&*p, core).inspect_err(|_| drop(Box::from_raw(p))) }
    }

    // 木を読む。前の 1 つの一式（目録の n_nodes が 5 段）では区画の後ろの分（頭の 2・4・6 桁の節の分はコア）。小包（目録の n_fine）では全部
    fn from_bundle(b: &'static Bundle, core: &Model) -> Result<Self> {
        let has = |k: &str| b.has(k);
        let n4 = has("node4");
        let (n_fine, skip) = match b.man["n_fine"].as_array() {
            Some(a) if a.len() == 2 => ([a[0].as_u64().unwrap_or(0) as usize, a[1].as_u64().unwrap_or(0) as usize], 0),
            Some(_) => bail!("目録の n_fine は 2 つ"),
            None => {
                let n: Vec<usize> = b.man["n_nodes"].as_array().context("目録の n_nodes")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
                ([n[3], n[4]], n[0] + n[1] + n[2])
            }
        };
        let fine = n_fine[0] + n_fine[1];
        let pack = skip == 0;
        if pack {
            core.fits(&b.man)?;
        }
        let tr = Self {
            id: tariff_of(&b.man).to_string(),
            release: b.man["htsRelease"].as_str().unwrap_or("").to_string(),
            n_fine,
            node: if n4 { &[] } else { b.get::<i8>("node")?.get(skip * D..).context("節のベクトルが短い")? },
            node4: if n4 { b.get::<u8>("node4")?.get(skip * D / 2..).context("節のベクトルが短い")? } else { &[] },
            node_s: b.get::<f32>(if n4 { "node4.n" } else { "node.s" })?.get(skip..).context("節の数が短い")?,
            node_bias: if has("node.bias") { b.get::<f32>("node.bias")?.get(skip..).context("node.bias が短い")? } else { &[] },
            hs6: decode_hs6(&b.man)?,
            leaf_path: b.get("leaf_path")?,
            leaves: b.get("leaves")?,
            labels: b.lines("label")?.into_iter().skip(skip).collect(),
            duty: b.lines("duty")?,
            leaf_duty: if has("leaf_duty") { b.get("leaf_duty")? } else { &[] },
            units: b.lines("units")?,
            leaf_units: if has("leaf_units") { b.get("leaf_units")? } else { &[] },
            leaf_attr: if has("leaf_attr") { b.get("leaf_attr")? } else { &[] },
            attr_schema: attr_schema(&b.man)?,
            doc_leaf: if has("doc_leaf") { b.get("doc_leaf")? } else { &[] },
            calib: if pack { calib_of(&b.man)? } else { None },
            calib2: if pack { calib2_of(&b.man)? } else { None },
            words: if pack { words::Nodes::new(b, fine)? } else { None },
        };
        let n_leaves = tr.leaves.len() / 10;
        if tr.node.len() + tr.node4.len() * 2 != fine * D || tr.node_s.len() != fine || tr.leaf_path.len() != n_leaves * 5 || n_leaves != n_fine[1] {
            bail!("節・葉の数が目録と合わない");
        }
        if !tr.leaves.iter().all(u8::is_ascii_digit) {
            bail!("葉のコードが数字でない");
        }
        if (0..n_leaves).any(|i| (0..3).any(|t| tr.leaf_path[i * 5 + t] as usize >= core.n_nodes[t]) || tr.leaf_path[i * 5 + 3] as usize >= n_fine[0] || tr.leaf_path[i * 5 + 4] as usize >= n_fine[1]) {
            bail!("葉の道筋が節の数を超える（小包とコアが合わない）");
        }
        if !tr.node_bias.is_empty() && tr.node_bias.len() != fine {
            bail!("node.bias の数が節の数と合わない");
        }
        // doc_leaf の無い木では、BMX の文書がそのまま葉（コアを作ったときの国）
        let n_docs = core.bmx.len.len();
        if tr.doc_leaf.is_empty() && n_leaves != n_docs || !tr.doc_leaf.is_empty() && tr.doc_leaf.len() != n_docs || tr.doc_leaf.iter().any(|&l| l != NONE && l as usize >= n_leaves) {
            bail!("葉か doc_leaf の数がコアの BMX の文書の数と合わない");
        }
        if tr.leaf_attr.is_empty() != tr.attr_schema.is_none() {
            bail!("leaf_attr 区画と attrSchema の片方だけが在る");
        }
        if !tr.leaf_attr.is_empty() && tr.leaf_attr.len() != n_leaves {
            bail!("leaf_attr の数が葉の数と合わない");
        }
        if !tr.labels.is_empty() && tr.labels.len() != fine {
            bail!("公式の文の数が節の数と合わない");
        }
        if !tr.duty.is_empty() && (tr.leaf_duty.len() != n_leaves || tr.leaf_duty.iter().any(|&i| i as usize >= tr.duty.len())) {
            bail!("税率の区画が葉の数と合わない");
        }
        if !tr.units.is_empty() && (tr.leaf_units.len() != n_leaves || tr.leaf_units.iter().any(|&i| i as usize >= tr.units.len())) {
            bail!("数量の単位の区画が葉の数と合わない");
        }
        Ok(tr)
    }
}

// 段 t の確度 = 1 位の段 t までが正しい確率: σ(a + b·logit(m) + c·1 位の点 + d·答えた段の数 [+ e·logit(m2)])。
// m は、応答に出す候補の確率のうち 1 位と同じ節の分。m2 は、広い候補（calib2 の pool 件）で数えた同じもの（calib2 のある一式の、最初の応答だけ）。
// 上の桁の確度は、下の桁より低くしない。呼び手が答えた段は 1（答えは正しいとして出す）
fn level_conf(c: &[[f64; 5]; 5], m: &[f64; 5], m2: Option<&[f64; 5]>, best: f64, fixed: usize) -> [f64; 5] {
    let lg = |x: f64| {
        let x = x.clamp(1e-3, 1.0 - 1e-3);
        x.ln() - (-x).ln_1p()
    };
    let mut v = [0f64; 5];
    for t in (0..5).rev() {
        let z = c[t][0] + c[t][1] * lg(m[t]) + c[t][2] * best + c[t][3] * fixed as f64;
        let z = if let Some(q) = m2 { z + c[t][4] * lg(q[t]) } else { z };
        let x = 1.0 / (1.0 + (-z).exp());
        v[t] = if t < 4 { x.max(v[t + 1]) } else { x };
    }
    v.iter_mut().take(fixed).for_each(|x| *x = 1.0);
    v
}

impl Tree {
    // 上位の候補 cand の確率 pr のうち、1 位と段 t まで同じ節の分（段ごと）
    fn mass(&self, cand: &[(f32, usize)], pr: &[f64]) -> [f64; 5] {
        let first = cand[0].1;
        std::array::from_fn(|t| cand.iter().zip(pr).filter(|(x, _)| self.leaf_path[x.1 * 5 + t] == self.leaf_path[first * 5 + t]).map(|(_, q)| q).sum())
    }

    fn code(&self, leaf: usize) -> &str {
        std::str::from_utf8(&self.leaves[leaf * 10..][..10]).unwrap_or("")
    }

    // 葉の税率の欄（関税表の基本の税率。第 99 類の追加の関税・脚注は入らない）。古い一式では null
    fn duty_rate(&self, leaf: usize) -> Value {
        let Some(line) = self.leaf_duty.get(leaf).and_then(|&i| self.duty.get(i as usize)) else { return Value::Null };
        let mut c = line.split('\t');
        json!({ "general": c.next().unwrap_or(""), "special": c.next().unwrap_or(""), "other": c.next().unwrap_or("") })
    }

    // 葉の数量の単位（関税表の「Unit of Quantity」の欄。公式の文字のまま）。単位の区画の無い一式では None
    fn units(&self, leaf: usize) -> Option<Value> {
        let line = self.leaf_units.get(leaf).and_then(|&i| self.units.get(i as usize))?;
        Some(line.split('\t').filter(|x| !x.is_empty()).collect())
    }
}

impl Model {
    // 候補の葉（点の高い順）の確率: 点 / temp の softmax
    fn leaf_probs(&self, cand: &[(f32, usize)]) -> Vec<f64> {
        let w: Vec<f64> = cand.iter().map(|x| ((x.0 as f64 - cand[0].0 as f64) / self.temp).exp()).collect();
        let sum: f64 = w.iter().sum();
        w.iter().map(|x| x / sum).collect()
    }

    // 段 t の節の公式の文（親から先の分）。2・4・6 桁の段はコアの文、8・10 桁の段は木の文
    fn label(&self, tr: &Tree, leaf: usize, t: usize) -> &'static str {
        let j = tr.leaf_path[leaf * 5 + t] as usize;
        let v = if t < 3 { self.labels.get(self.n_nodes[..t].iter().sum::<usize>() + j) } else { tr.labels.get(if t == 4 { tr.n_fine[0] } else { 0 } + j) };
        v.copied().unwrap_or("")
    }

    // 葉の公式の文（類から 10 桁までの文をつないだもの）
    fn description(&self, tr: &Tree, leaf: usize) -> String {
        (0..5).map(|t| self.label(tr, leaf, t)).filter(|x| !x.is_empty()).collect::<Vec<_>>().join(" > ")
    }

    // 段 t の節の日本語の文（親から先の分）。8・10 桁の段と、日本語の区画の無い一式では空
    fn label_ja(&self, tr: &Tree, leaf: usize, t: usize) -> &'static str {
        if t >= 3 {
            return "";
        }
        let at: usize = self.n_nodes[..t].iter().sum();
        self.labels_ja.get(at + tr.leaf_path[leaf * 5 + t] as usize).copied().unwrap_or("")
    }

    // 葉の 6 桁までの日本語の文（類・項・号の文のうち空でないものをつないだもの）。日本語が無ければ None
    fn description_ja(&self, tr: &Tree, leaf: usize) -> Option<String> {
        join_nonempty(&[self.label_ja(tr, leaf, 0), self.label_ja(tr, leaf, 1), self.label_ja(tr, leaf, 2)])
    }

    // 上位の候補 → 応答の欄（hsCode・sixDigit・confidenceScore・sixDigitConfidence・dutyRate・units・alternates・questions）。
    // 確率（probabilityMass）は、候補の葉の点の softmax（temp で割る）。fixed は、呼び手がもう答えた段の数（prefix の桁 ÷ 2）
    // wide は、質問を作る広い候補（top を頭に含む、点の高い順の QN 葉）。leaf は、葉の点の全部
    // confirm は、自信のある段も飛ばさずに、上の段から順に聞く（呼び手が入力に "confirm": true を足したとき）
    // cpool は、確度の式の m2 を数える広い候補（calib2 の pool 件。calib2 の無い一式・prefix つきの呼び直しでは空）
    // six は、6 桁の確度（prefix の無い応答で、コアに calib6 があり、この要求の 6 桁を hs6 で決めるとき）。あれば 2・4・6 桁の段の確度はこれにし、8・10 桁の段は 6 桁の確度を超えないようにする
    fn respond(&self, tr: &Tree, six: Option<[f64; 3]>, top: &[(f32, usize)], wide: &[(f32, usize)], cpool: &[(f32, usize)], leaf: &[f32], fixed: usize, skip: &[String], ja: bool, confirm: bool, guided: bool, attr_mode: AttrMode, asked_attrs: &[usize], o: &mut Value) -> Option<TariffH6> {
        let Some(&(best, first)) = top.first() else { return None };
        let p = self.leaf_probs(top);
        // 段 t の確度 = 1 位の段 t までが正しい確率: σ(a + b·logit(m) + c·1 位の点 + d·答えた段の数)。m は、候補の確率のうち 1 位と同じ節の分（係数を合わせたときと同じ式）。
        // 上の桁の確度は、下の桁より低くしない。呼び手が答えた段は 1（答えは正しいとして出す）
        // shortcut: 日本語の層の係数はコアのまま（小包の 8・10 桁に合わせていない）。6 桁の係数を作り直すとき（段 4）に見直す
        let calib = if ja { self.alt.as_ref().and_then(|a| a.calib) } else { tr.calib.or(self.calib) };
        let conf = calib.map(|c| {
            let m = tr.mass(top, &p);
            match tr.calib2.or(self.calib2).filter(|_| fixed == 0 && !ja && !cpool.is_empty()) {
                Some((_, c2)) => level_conf(&c2, &m, Some(&tr.mass(cpool, &self.leaf_probs(cpool))), best as f64, fixed),
                None => level_conf(&c[(fixed > 0) as usize].map(|r| [r[0], r[1], r[2], r[3], 0.0]), &m, None, best as f64, fixed),
            }
        });
        let conf = match (conf, six) {
            (Some(mut v), Some(c6)) => {
                v[..3].copy_from_slice(&c6);
                v[3] = v[3].min(v[2]);
                v[4] = v[4].min(v[3]);
                Some(v)
            }
            (c, _) => c,
        };
        o["hsCode"] = json!({ "code": tr.code(first), "description": self.description(tr, first) });
        if let Some(d) = self.description_ja(tr, first) {
            o["hsCode"]["descriptionJa"] = json!(d);
        }
        o["sixDigit"] = json!(&tr.code(first)[..6]);
        o["confidenceScore"] = json!(conf.map_or(p[0], |v| v[4]));
        if let Some(v) = conf {
            o["sixDigitConfidence"] = json!(v[2]);
        }
        if !tr.duty.is_empty() {
            o["dutyRate"] = tr.duty_rate(first);
        }
        if let Some(u) = tr.units(first) {
            o["units"] = u;
        }
        o["alternates"] = top
            .iter()
            .zip(&p)
            .skip(1)
            .map(|(x, q)| {
                let mut a = json!({ "code": tr.code(x.1), "description": self.description(tr, x.1), "probabilityMass": q, "dutyRate": tr.duty_rate(x.1) });
                if let Some(d) = self.description_ja(tr, x.1) {
                    a["descriptionJa"] = json!(d);
                }
                if let Some(u) = tr.units(x.1) {
                    a["units"] = u;
                }
                a
            })
            .collect();
        let mut qs = Vec::new();
        if guided {
            if let Some(schema) = &tr.attr_schema {
                let pool = &wide[..wide.len().min(schema.pool_size)];
                let ww: Vec<f64> = pool.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
                let wsum: f64 = ww.iter().sum();
                let pw: Vec<f64> = ww.iter().map(|x| x / wsum).collect();
                let h6_info = if fixed < 3 && !pool.is_empty() {
                    let mut probs: Vec<(usize, f64)> = Vec::new();
                    for (x, &q) in pool.iter().zip(&pw) {
                        let h = tr.leaf_path[x.1 * 5 + 2] as usize;
                        if let Some(entry) = probs.iter_mut().find(|r| r.0 == h) {
                            entry.1 += q;
                        } else {
                            probs.push((h, q));
                        }
                    }
                    let (top1_h, top1_mass) = probs[0];
                    let conf6 = conf.map_or(top1_mass, |v| v[2]);
                    let ask6 = conf.map_or(top1_mass < self.tau, |v| v[2] < self.tau || v[4] < self.tau);
                    Some(TariffH6 { probs, top1_h, conf6, ask: ask6, shortlist: schema.shortlist })
                } else {
                    None
                };

                // Stage 1: 人間語の属性質問（初回・未回答時のみ最大1回）
                let mut emitted = false;
                // skip つき（6 桁の質問で「どれでもない」が選ばれたあと）は、属性の質問を挟まずに、6 桁の質問の続きを出す
                if fixed == 0 && asked_attrs.is_empty() && skip.is_empty() && pool.len() > 1 {
                    if let Some(best_attr) = pick_best_ig(pool, &pw, tr.leaf_attr, schema, asked_attrs, attr_mode) {
                        let def = &schema.attrs[best_attr.attr_idx];
                        let mut options: Vec<Value> = best_attr
                            .shown
                            .iter()
                            .map(|&vid| {
                                let v = &def.values[vid as usize];
                                json!({ "value": v.id, "label": v.label, "labelJa": v.label_ja, "probabilityMass": best_attr.mass[vid as usize] })
                            })
                            .collect();
                        if !best_attr.other.is_empty() {
                            let ids: Vec<&str> = best_attr.other.iter().map(|&vid| def.values[vid as usize].id.as_str()).collect();
                            let m_other: f64 = best_attr.other.iter().map(|&vid| best_attr.mass[vid as usize]).sum();
                            options.push(json!({ "value": ids, "isOther": true, "label": "Other", "labelJa": "その他", "probabilityMass": m_other }));
                        }
                        let c = conf.map_or(pw[0], |v| v[4]);
                        qs.push(json!({
                            "kind": "attribute",
                            "attr": def.name,
                            "prompt": def.prompt,
                            "promptJa": def.prompt_ja,
                            "informationGain": best_attr.ig,
                            "ask": c < self.tau,
                            "confidence": c,
                            "options": options
                        }));
                        emitted = true;
                    }
                }

                // Stage 2: 6桁絞り込み（合計確率質量降順・1位保護・最大5択・差分ラベル）
                if !emitted && fixed < 3 {
                    let (reps, more) = rank_single_h6(pool, &pw, |lf| &tr.code(lf)[..6], schema.shortlist);
                    if reps.len() > 1 {
                        let seqs: Vec<Vec<&str>> = reps.iter().map(|&(_, lf, _)| (0..=2).map(|t| self.label(tr, lf, t)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs = diff_labels(&seqs);
                        let seqs_ja: Vec<Vec<&str>> = reps.iter().map(|&(_, lf, _)| (0..=2).map(|t| self.label_ja(tr, lf, t)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs_ja = diff_labels(&seqs_ja);
                        let options: Vec<Value> = reps
                            .iter()
                            .zip(&diffs)
                            .zip(seqs_ja.iter().zip(&diffs_ja))
                            .map(|((&(c6, lf, q), diff), (sja, dja))| {
                                let mut v = json!({ "prefix": c6, "label": self.label(tr, lf, 2), "diffLabel": diff, "code": tr.code(lf), "probabilityMass": q, "dutyRate": tr.duty_rate(lf) });
                                if let Some(l) = ja_option_label(self.label_ja(tr, lf, 2), self.label_ja(tr, lf, 1)) {
                                    v["labelJa"] = json!(l);
                                }
                                if !sja.is_empty() && !dja.is_empty() {
                                    v["diffLabelJa"] = json!(dja);
                                }
                                v
                            })
                            .collect();
                        let c = conf.map_or(reps[0].2, |v| v[2]);
                        let ask = conf.map_or(reps[0].2 < self.tau, |v| v[2] < self.tau || v[4] < self.tau);
                        let mut q6 = json!({
                            "kind": "heading6",
                            "digits": 6,
                            "prompt": "Which 6-digit product category best matches?",
                            "promptJa": "最も近い製品区分（6桁）はどれですか？",
                            "ask": ask,
                            "confidence": c,
                            "options": options
                        });
                        // 5 択のどれでもないとき用: この skip を付けて呼び直すと、いま出した 6 桁（と、前に外した分）を除いた次の候補が出る
                        if more {
                            let all: Vec<&str> = skip.iter().map(String::as_str).chain(reps.iter().map(|r| r.0)).collect();
                            q6["noneOfThese"] = json!({ "label": "None of these", "labelJa": "どれでもない", "skip": all });
                        }
                        qs.push(q6);
                        emitted = true;
                    }
                }

                // Stage 3（木の目録に decode の印が無い国。米国の小包・前の 1 つの一式）: v0.7.0 と同じ質問（上位 5 葉・どれでもないは無し）。8 桁を先に聞く形は、3 問までだと 10 桁の当たりが下がった（計画 143）
                if !emitted && fixed < 5 && !tr.hs6 {
                    let leaves5 = &pool[..pool.len().min(schema.shortlist)];
                    if leaves5.len() > 1 {
                        let seqs: Vec<Vec<&str>> = leaves5.iter().map(|&(_, lf)| (0..5).map(|t| self.label(tr, lf, t)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs = diff_labels(&seqs);
                        let options: Vec<Value> = leaves5
                            .iter()
                            .zip(&pw)
                            .zip(&diffs)
                            .map(|((&(_, lf), &q), diff)| json!({ "prefix": tr.code(lf), "label": self.label(tr, lf, 4), "diffLabel": diff, "code": tr.code(lf), "probabilityMass": q, "dutyRate": tr.duty_rate(lf) }))
                            .collect();
                        let c = conf.map_or(pw[0], |v| v[4]);
                        qs.push(json!({
                            "kind": "leaf10",
                            "digits": 10,
                            "prompt": "Which specific 10-digit item description matches?",
                            "promptJa": "最も近い詳細な品目（10桁）はどれですか？",
                            "ask": c < self.tau,
                            "confidence": c,
                            "options": options
                        }));
                    }
                }
                // Stage 3（hs6 の木。EU）: 6 桁が決まったあと（6 桁の質問を出さないとき）。候補は、決まった頭の桁（6 桁。8 桁を答えたあとは 8 桁）の下の葉の全部。
                // その 6 桁の葉が shortlist を超え、8 桁の節が 2 つ以上あるなら、8 桁を先に聞く（8 桁の節が shortlist を超えるなら上位＋「どれでもない」）。そうでなければ葉を聞く（同じく上位＋「どれでもない」）
                if !emitted && fixed < 5 && tr.hs6 {
                    let c1 = tr.code(first).as_bytes();
                    let under = |i: usize, d: usize| tr.leaves[i * 10..].starts_with(&c1[..d]);
                    let six: Vec<usize> = (0..tr.leaves.len() / 10).filter(|&i| under(i, 6)).collect();
                    // 8 桁の節が 1 つだけの 6 桁では、8 桁を聞いても選択肢が 1 つで質問が出ないので、葉を聞く
                    let ask8 = fixed < 4 && six.len() > schema.shortlist && six.iter().any(|&i| tr.leaf_path[i * 5 + 3] != tr.leaf_path[six[0] * 5 + 3]);
                    let cands = pick(leaf, usize::MAX, |i| under(i, if fixed >= 4 { 8 } else { 6 }));
                    let cw: Vec<f64> = cands.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
                    let csum: f64 = cw.iter().sum();
                    let cp: Vec<f64> = cw.iter().map(|x| x / csum).collect();
                    // 選択肢: (代表の葉, 確率の合計)。8 桁なら 8 桁の節ごと（代表は点の一番高い葉）、葉ならそのまま
                    let mut reps: Vec<(usize, f64)> = Vec::new();
                    for (x, &q) in cands.iter().zip(&cp) {
                        match reps.iter_mut().find(|y| ask8 && tr.leaf_path[y.0 * 5 + 3] == tr.leaf_path[x.1 * 5 + 3]) {
                            Some(y) => y.1 += q,
                            None => reps.push((x.1, q)),
                        }
                    }
                    let more = reps.len() > schema.shortlist;
                    reps.truncate(schema.shortlist);
                    if reps.len() > 1 || more {
                        let (t, d) = if ask8 { (3, 8) } else { (4, 10) };
                        let seqs: Vec<Vec<&str>> = reps.iter().map(|&(lf, _)| (0..=t).map(|u| self.label(tr, lf, u)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs = diff_labels(&seqs);
                        let options: Vec<Value> = reps
                            .iter()
                            .zip(&diffs)
                            .map(|(&(lf, q), diff)| json!({ "prefix": &tr.code(lf)[..d], "label": self.label(tr, lf, t), "diffLabel": diff, "code": tr.code(lf), "probabilityMass": q, "dutyRate": tr.duty_rate(lf) }))
                            .collect();
                        let c = conf.map_or(reps[0].1, |v| v[t]);
                        let mut q = if ask8 {
                            json!({ "kind": "heading8", "digits": 8, "prompt": "Which 8-digit subheading best matches?", "promptJa": "最も近い 8 桁の区分はどれですか？" })
                        } else {
                            json!({ "kind": "leaf10", "digits": 10, "prompt": "Which specific 10-digit item description matches?", "promptJa": "最も近い詳細な品目（10桁）はどれですか？" })
                        };
                        // 8 桁の質問は、6 桁の質問と同じく 8 桁か 10 桁の確度が低いとき聞く（8 桁だけで決めると、10 桁が不確かでも止まる）
                        q["ask"] = json!(if ask8 { conf.map_or(c < self.tau, |v| v[3] < self.tau || v[4] < self.tau) } else { c < self.tau });
                        q["confidence"] = json!(c);
                        q["options"] = json!(options);
                        // 選択肢のどれでもないとき用: この skip を付けて呼び直すと、いま出した分（と、前に外した分）を除いた次の候補が出る
                        if more {
                            let all: Vec<&str> = skip.iter().map(String::as_str).chain(reps.iter().map(|&(lf, _)| &tr.code(lf)[..d])).collect();
                            q["noneOfThese"] = json!({ "label": "None of these", "labelJa": "どれでもない", "skip": all });
                        }
                        qs.push(q);
                    }
                }
                o["questions"] = json!(qs);
                return h6_info;
            }
        }
        // 質問: 確度が tau より低い最初の段 t0 を聞く（自信のある段は飛ばす）。候補は、1 位と t0 の上まで同じ葉のうち、点の高い QN 葉。その候補の頭の桁が分かれる最初の段が質問になる。
        // どの段も確度が tau 以上のとき（と、合わせ込みの無い一式）は、広い候補（上位 QN 葉）が分かれる最初の段（聞く目安は、その段の確度で決まる）。
        // 選択肢は、点の高い候補の順。確率は、候補の中での割合
        let split = |pool: &[(f32, usize)], from: usize| (from..5).find(|&t| pool.iter().any(|x| tr.leaf_path[x.1 * 5 + t] != tr.leaf_path[first * 5 + t]));
        let focus = conf.filter(|_| !confirm).and_then(|v| (fixed.min(5)..5).find(|&t| v[t] < self.tau)).and_then(|t0| {
            let pool = if t0 == 0 { wide.to_vec() } else { pick(leaf, QN, |i| tr.leaf_path[i * 5 + t0 - 1] == tr.leaf_path[first * 5 + t0 - 1]) };
            split(&pool, t0).map(|t| (t, pool))
        });
        if let Some((t, wide)) = focus.or_else(|| split(wide, 0).map(|t| (t, wide.to_vec()))) {
            let d = 2 * t + 2;
            let ww: Vec<f64> = wide.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
            let wsum: f64 = ww.iter().sum();
            let pw: Vec<f64> = ww.iter().map(|x| x / wsum).collect();
            let mut opts: Vec<(usize, f64)> = Vec::new(); // (その選択肢で一番点の高い葉, 確率の合計)
            for (x, q) in wide.iter().zip(&pw) {
                match opts.iter_mut().find(|y| tr.leaf_path[y.0 * 5 + t] == tr.leaf_path[x.1 * 5 + t]) {
                    Some(y) => y.1 += q,
                    None => opts.push((x.1, *q)),
                }
            }
            let options: Vec<Value> = opts
                .iter()
                .map(|&(leaf, q)| {
                    let mut v = json!({ "prefix": &tr.code(leaf)[..d], "label": self.label(tr, leaf, t), "code": tr.code(leaf), "probabilityMass": q, "dutyRate": tr.duty_rate(leaf) });
                    // 日本語は 2・4・6 桁の段だけ（6 桁の段で空なら、項の文）
                    if let Some(l) = ja_option_label(self.label_ja(tr, leaf, t), if t == 2 { self.label_ja(tr, leaf, 1) } else { "" }) {
                        v["labelJa"] = json!(l);
                    }
                    v
                })
                .collect();
            // 聞く目安: 1 位の選択肢が正しい確率（確度。合わせ込みが無い一式では、確率の合計）が tau より低い
            let c = conf.map_or(opts[0].1, |v| v[t]);
            qs.push(json!({ "digits": d, "ask": c < self.tau, "confidence": c, "options": options }));
        }
        o["questions"] = json!(qs);
        None
    }
}

// 入力の 1 件 → (モデルに渡す文, 語彙の点に使う文)。text があればそのまま。無ければ name・material・categories・description から組み立てる
fn build(v: &Value) -> Result<(String, String)> {
    let field = |k: &str| v[k].as_str().map(|x| x.trim().to_string()).filter(|x| !x.is_empty());
    if let Some(text) = v["text"].as_str() {
        return Ok((text.to_string(), v["lex"].as_str().unwrap_or(text).to_string()));
    }
    let cats = match &v["categories"] {
        Value::Array(a) => Some(a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" ")).filter(|x| !x.is_empty()),
        _ => field("categories"),
    };
    let name = field("name").context("text か name が要る")?;
    let (mut text, mut lex) = (format!("title: {name}"), name);
    for (k, x) in [("material", field("material")), ("category", cats), ("description", field("description"))] {
        if let Some(x) = x {
            text += &format!(" | {k}: {x}");
            lex += " ";
            lex += &x;
        }
    }
    Ok((text, lex))
}

// /proc/self/status の (VmRSS, VmHWM, RssAnon（kB）, Threads)
#[cfg(not(target_arch = "wasm32"))]
fn status() -> [u64; 4] {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    ["VmRSS:", "VmHWM:", "RssAnon:", "Threads:"].map(|k| s.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.split_whitespace().next()?.parse().ok()).unwrap_or(0))
}

// 要求の questionMode・attrs → (誘導の質問か, 答えた属性, 属性の絞り込み)。属性表は国の木ごと
fn attr_req(v: &Value, tr: &Tree) -> Result<(bool, Vec<usize>, Vec<(usize, Vec<u32>)>)> {
    let guided = match v["questionMode"].as_str() {
        None | Some("guided") => tr.attr_schema.is_some(),
        Some("prefix") => false,
        Some(x) => bail!("不明な questionMode: {x}"),
    };
    let mut asked_attrs = Vec::new();
    let mut attr_filters: Vec<(usize, Vec<u32>)> = Vec::new();
    if let Some(av) = v.get("attrs").filter(|x| !x.is_null()) {
        let obj = av.as_object().context("attrs は JSON オブジェクトである必要がある")?;
        if !obj.is_empty() {
            let schema = tr.attr_schema.as_ref().context("この一式には属性表がない")?;
            for (ak, val) in obj {
                let a_idx = schema.attrs.iter().position(|d| d.name == *ak).with_context(|| format!("不明な属性: {ak}"))?;
                asked_attrs.push(a_idx);
                let def = &schema.attrs[a_idx];
                match val {
                    Value::Null => {}
                    Value::String(s) => {
                        if !s.is_empty() && s != "skip" {
                            let vid = def.values.iter().position(|u| u.id == *s).with_context(|| format!("不明な属性値: {ak}={s}"))? as u32;
                            if vid != def.unspec {
                                attr_filters.push((a_idx, vec![vid]));
                            }
                        }
                    }
                    Value::Array(arr) => {
                        let mut vids = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item.as_str().with_context(|| format!("attrs の値が不正: {ak}"))?;
                            if s.is_empty() || s == "skip" {
                                continue;
                            }
                            let vid = def.values.iter().position(|u| u.id == s).with_context(|| format!("不明な属性値: {ak}={s}"))? as u32;
                            if vid != def.unspec && !vids.contains(&vid) {
                                vids.push(vid);
                            }
                        }
                        if !vids.is_empty() {
                            attr_filters.push((a_idx, vids));
                        }
                    }
                    _ => bail!("attrs の値が不正: {ak}"),
                }
            }
            attr_filters.sort_unstable_by_key(|x| x.0);
        }
    }
    Ok((guided, asked_attrs, attr_filters))
}

#[cfg(not(target_arch = "wasm32"))]
impl Model {
    // 写真（base64）→ 5 段の問いのベクトルと、合わせ方の係数。画像パックは、国の小包と同じ場所から探す
    fn photo(&mut self, b64: &str) -> Result<(Vec<f32>, fuse::Fusion)> {
        if self.vision.is_none() {
            let d = self.pack_dirs().into_iter().find(|d| ["vision.json", "vision.bin"].iter().all(|f| d.join(f).is_file())).ok_or(MissingVision)?;
            self.vision = Some(vision::Vision::open(&d, &self.core_sha)?);
        }
        let v = self.vision.as_mut().context("画像パック")?;
        let f = fuse::Fusion::new(&v.fusion)?;
        Ok((v.image(&image_in::from_base64(b64)?, image_in::rgb224)?, f))
    }

    // 文字を読んだ結果に写真を足す。重みは文字だけの採点（prefix・skip・attrs で絞る前）から決めるので、質問に答えた呼び直しでも変わらない。
    // us は、この要求で使う米国の木。あれば 5 段とも、無ければ 2・4・6 桁の段だけに足す（ほかの国の 8・10 桁の段は、写真で学習していない）
    // コアが 6 桁を決める一式（目録の decode）では、2・4・6 桁の段の重みは国によらず同じにする（写真を付けても、どの国でも同じ 6 桁になる）
    fn fuse(&self, mut r: Read, us: Option<&Tree>, qi: &[f32], f: &fuse::Fusion) -> (Read, Vec<f64>) {
        let n = self.n_nodes;
        let coarse = [&r.s[..n[0]], &r.s[n[0]..n[0] + n[1]], &r.s[n[0] + n[1]..]];
        let cos = |t: usize| fuse::cos(&r.q[t * D..][..D], &qi[t * D..][..D]);
        let core = |t: usize| fuse::gate(&f.core[t], fuse::entropy(coarse[t]), cos(t), r.ids.len(), None);
        let gates: Vec<f64> = match us {
            Some(tr) => {
                let s = self.fine(&r, tr, true);
                // 文字だけの確度: 小包の calib2 の式（係数を合わせたときと同じ。応答の欄のような、6 桁の確度での頭打ちはしない）。上位の件数は、要求の k によらず 5（係数を 5 で合わせた）
                let conf = tr.calib2.or(self.calib2).and_then(|(pool, c2)| {
                    let (wide, _) = self.score(&r, tr, self.by_core(tr, false), 5, b"", &[], &[], AttrMode::WSoft, pool);
                    let top = &wide[..5.min(wide.len())];
                    let best = top.first()?.0 as f64; // 点が全部、数でない（壊れた一式）なら、候補が無い
                    Some(level_conf(&c2, &tr.mass(top, &self.leaf_probs(top)), Some(&tr.mass(&wide, &self.leaf_probs(&wide))), best, 0))
                });
                (0..5)
                    .map(|t| {
                        if t < 3 && self.hs6 {
                            return core(t);
                        }
                        let lv = if t < 3 { coarse[t] } else if t == 3 { &s[..tr.n_fine[0]] } else { &s[tr.n_fine[0]..] };
                        let (th, tau) = &f.us[t];
                        fuse::gate(th, fuse::entropy(lv), cos(t), r.ids.len(), Some((conf.map_or(0.5, |c| c[t]), *tau)))
                    })
                    .collect()
            }
            None => (0..3).map(core).collect(),
        };
        let text = r.q.clone();
        for (t, &g) in gates.iter().enumerate() {
            fuse::add(&mut r.q[t * D..][..D], &qi[t * D..][..D], g);
        }
        r.s = self.coarse(&r.q, &r.bmx, r.scale, &r.lam, r.words.as_deref());
        r.q_text = us.map(|_| text);
        (r, gates)
    }
}

// 1 件の入力（JSON の 1 行）→ 応答（JSON の 1 行）
fn answer(m: &mut Model, line: &str, k: usize, debug: bool) -> Result<String> {
    let v: Value = serde_json::from_str(line)?;
    let (text, lex) = build(&v)?;
    // prefix は文字（無い・null は、付けないのと同じ）。数などは、黙って無視せずに不正とする（呼び手は絞ったつもりでいるため）
    let prefix = match &v["prefix"] {
        Value::Null => "",
        Value::String(s) => s.as_str(),
        _ => bail!("prefix は 2・4・6・8・10 桁の数字"),
    };
    if !matches!(prefix.len(), 0 | 2 | 4 | 6 | 8 | 10) || !prefix.bytes().all(|c| c.is_ascii_digit()) {
        bail!("prefix は 2・4・6・8・10 桁の数字");
    }
    let skip: Vec<String> = match v.get("skip").filter(|x| !x.is_null()) {
        None => Vec::new(),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_str().filter(|c| matches!(c.len(), 2 | 4 | 6 | 8 | 10) && c.bytes().all(|b| b.is_ascii_digit())).map(str::to_string).context("skip は 2・4・6・8・10 桁の数字の並び"))
            .collect::<Result<_>>()?,
        Some(_) => bail!("skip は 2・4・6・8・10 桁の数字の並び"),
    };
    let attr_mode = match v["attrMode"].as_str() {
        None | Some("wsoft") => AttrMode::WSoft,
        Some("soft") => AttrMode::Soft,
        Some("hard") => AttrMode::Hard,
        Some(x) => bail!("不明な attrMode: {x}"),
    };
    // 国: "tariff" は 1 つの名前か並び（並びなら、国ごとの答えを "tariffs" に入れる）。無ければ default_tree
    let named = !v["tariff"].is_null();
    let (tis, multi) = match &v["tariff"] {
        Value::Null => (m.default_tree()?.into_iter().collect::<Vec<_>>(), false),
        Value::String(id) => (vec![m.tree(id)?], false),
        Value::Array(a) if !a.is_empty() => {
            let mut tis = Vec::new();
            for x in a {
                let ti = m.tree(x.as_str().context("tariff は国の名前か、名前の並び")?)?;
                if !tis.contains(&ti) {
                    tis.push(ti);
                }
            }
            (tis, true)
        }
        _ => bail!("tariff は国の名前か、名前の並び"),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let photo = match &v["imageBase64"] {
        Value::Null => None,
        Value::String(b) => Some(m.photo(b)?),
        _ => bail!("imageBase64 は、画像ファイルの中身の base64（文字）"),
    };
    #[cfg(target_arch = "wasm32")]
    if !v["imageBase64"].is_null() {
        bail!("写真（imageBase64）は、WebAssembly では使えない（実行ファイルだけ）");
    }
    let r = m.read(&text, &lex)?;
    #[cfg(not(target_arch = "wasm32"))]
    let (r, gates) = match &photo {
        Some((qi, f)) => m.fuse(r, tis.iter().map(|&i| &m.trees[i]).find(|t| t.id == US), qi, f),
        None => (r, Vec::new()),
    };
    let cand = m.six(&r, prefix.as_bytes(), &skip);
    // shortcut: 6 桁の確度の係数は、prefix の無い応答だけ（日本語用の 2 つ目の層・prefix つきの呼び直しは、国の木の係数のまま）
    let c6 = if prefix.is_empty() && !r.ja { m.six_conf(&cand) } else { None };
    let ja6 = is_ja(&lex, JA6_SHARE);
    let mut outs = serde_json::Map::new();
    let mut h6_parts: Vec<TariffH6> = Vec::new();
    let mut all_guided = true;
    let mut o = json!({});
    if tis.is_empty() {
        m.respond6(&cand, k, prefix.len() / 2, c6, &mut o);
    }
    for &ti in &tis {
        let tr = &m.trees[ti];
        let (guided, asked_attrs, attr_filters) = attr_req(&v, tr)?;
        let pool_size = if guided { tr.attr_schema.as_ref().map_or(QN, |s| s.pool_size.max(QN)) } else { QN };
        let cal = if prefix.is_empty() { tr.calib2.or(m.calib2).map_or(0, |c| c.0) } else { 0 }; // 確度の式が広い候補を使う一式では、その数まで取る
        let hs6 = m.by_core(tr, ja6);
        let (top, leaf) = m.score(&r, tr, hs6, k, prefix.as_bytes(), &skip, &attr_filters, attr_mode, pool_size.max(cal));
        let head = &top[..k.min(top.len())]; // 応答に出すのは上位 k 件
        let wide = &top[..top.len().min(k.max(pool_size))]; // 質問は、広い候補から作る（件数は、calib2 の無い一式と同じ）
        let codes: Vec<&str> = head.iter().map(|&(_, i)| tr.code(i)).collect();
        let mut t = json!({ "codes": codes, "scores": head.iter().map(|x| x.0).collect::<Vec<_>>(), "htsRelease": tr.release });
        // コアの 6 桁の確度は、6 桁をコアと同じ決め方（hs6）で選ぶときだけに使う。葉の点で決めるとき（印の無い一式の米国の木への英語の入力）は、木の係数のまま。
        // 属性の答え・8 桁からの skip で葉を絞ったときと、コアの 1 位の 6 桁が国の表に無いときは、残った葉から出し直す（絞る前の確度を、別の 6 桁に付けない）
        let moved = !attr_filters.is_empty() || skip.iter().any(|x| x.len() > 6) || top.first().zip(cand.first()).is_some_and(|(x, c)| tr.leaf_path[x.1 * 5 + 2] as usize != c.1);
        let six = c6.filter(|_| hs6).and_then(|v| if m.hs6 && moved { m.six_conf(&six_of_leaves(&leaf, tr.leaf_path, m.n_nodes[2])) } else { Some(v) });
        all_guided &= guided;
        if let Some(h6) = m.respond(tr, six, head, wide, &top[..top.len().min(cal)], &leaf, prefix.len() / 2, &skip, r.ja, v["confirm"].as_bool().unwrap_or(false), guided, attr_mode, &asked_attrs, &mut t) {
            h6_parts.push(h6);
        }
        if multi {
            outs.insert(tr.id.clone(), t);
        } else {
            // 国の名前は、要求が挙げたときと分けた形のときに足す（前の 1 つの一式への tariff の無い要求は、前の版と同じ形のまま）
            if named || !m.core_id.is_empty() {
                t["tariff"] = json!(tr.id);
            }
            o = t;
        }
    }
    if multi {
        // 国ごとの答えと、共通の 6 桁の欄（コアの 1 位と確度）、および 6 桁確定前の共通質問（U_noattr_maxp。noneOfThese 対応前提）
        let mut shared_qs = Vec::new();
        if tis.len() >= 2 && prefix.len() < 6 && all_guided && h6_parts.len() == tis.len() {
            let shortlist = h6_parts.iter().map(|p| p.shortlist).min().unwrap_or(5);
            let code6_ref = |h: usize| m.code6s(h);
            let (shown, more) = rank_multi_h6_maxp(&h6_parts, code6_ref, shortlist);
            if shown.len() > 1 {
                let seqs: Vec<Vec<&str>> = shown.iter().map(|e| (0..=2).map(|t| m.label6(e.h, t, false)).filter(|s| !s.is_empty()).collect()).collect();
                let diffs = diff_labels(&seqs);
                let seqs_ja: Vec<Vec<&str>> = shown.iter().map(|e| (0..=2).map(|t| m.label6(e.h, t, true)).filter(|s| !s.is_empty()).collect()).collect();
                let diffs_ja = diff_labels(&seqs_ja);
                let options: Vec<Value> = shown
                    .iter()
                    .zip(&diffs)
                    .zip(seqs_ja.iter().zip(&diffs_ja))
                    .map(|((e, diff), (sja, dja))| {
                        let mut ov = json!({ "prefix": code6_ref(e.h), "label": m.label6(e.h, 2, false), "diffLabel": diff, "probabilityMass": e.prob });
                        if let Some(l) = ja_option_label(m.label6(e.h, 2, true), m.label6(e.h, 1, true)) {
                            ov["labelJa"] = json!(l);
                        }
                        if !sja.is_empty() && !dja.is_empty() {
                            ov["diffLabelJa"] = json!(dja);
                        }
                        ov
                    })
                    .collect();
                let ask = h6_parts.iter().any(|p| p.ask);
                let c = h6_parts.iter().map(|p| p.conf6).fold(f64::INFINITY, f64::min);
                let mut q6 = json!({
                    "kind": "heading6",
                    "digits": 6,
                    "prompt": "Which 6-digit product category best matches?",
                    "promptJa": "最も近い製品区分（6桁）はどれですか？",
                    "ask": ask,
                    "confidence": c,
                    "options": options
                });
                if more {
                    let all: Vec<&str> = skip.iter().map(String::as_str).chain(shown.iter().map(|e| code6_ref(e.h))).collect();
                    q6["noneOfThese"] = json!({ "label": "None of these", "labelJa": "どれでもない", "skip": all });
                }
                shared_qs.push(q6);
            }
        }
        o = json!({ "tariffs": outs, "questions": shared_qs });
        if let Some(&(_, h)) = cand.first() {
            o["sixDigit"] = json!(m.code6s(h));
        }
        if let Some(v) = c6 {
            o["sixDigitConfidence"] = json!(v[2]);
        }
    }
    if r.ja {
        o["reader"] = json!("ja"); // 2 つ目の層（日本語）で読んだ印。もとの層で読んだ応答には、この欄を足さない（前の版と同じ形のまま）
    }
    if debug {
        o["ids"] = json!(r.ids);
        o["bmx"] = json!(r.bmx);
        o["norm"] = json!(m.nfkc.lex_norm(&lex));
        o["path"] = json!(enc::path());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((qi, _)) = &photo {
            o["photoWeights"] = json!(gates); // 段ごとの写真の重み
            o["photoVector"] = json!(qi); // 写真の 5 段の問いのベクトル
        }
    }
    Ok(o.to_string())
}

// WebAssembly の口。呼び手の手順:
//   1. zb_alloc で場所を 2 つ取り、目録（zeiban.json）と一式（zeiban.bin）の中身を書く
//   2. zb_load（0 なら成功。一式の場所は、成功したら持ち続けるので、解放しない。目録の場所と、失敗したときの一式の場所は、zb_free で返す）
//   （分けた形）国の小包は、同じ手順で目録（tariff-<国>.json）と中身を書いて zb_load_tariff（0 なら成功）
//   3. 1 件ごとに: 入力の JSON を zb_alloc した場所に書く → zb_classify（0 なら成功）→ zb_out_ptr・zb_out_len の場所から応答（失敗のときは理由の文）を読む → 入力の場所を zb_free
//      zb_classify が 2 のときは、要求された国の小包がまだ無い（応答の場所には国の名前）。zb_load_tariff で渡してから呼び直す
// 応答の場所は、次に zb_load・zb_classify を呼ぶまで有効。呼び出しは 1 本のスレッドから順に行うこと。
#[cfg(target_arch = "wasm32")]
#[allow(static_mut_refs)]
mod wasm {
    use super::*;
    use std::alloc::{alloc, dealloc, Layout};

    static mut MODEL: Option<Model> = None;
    static mut OUT: Vec<u8> = Vec::new();

    // 一式の区画は 64 バイトの境界に置いてあるので、場所もその境界で取る
    fn layout(n: usize) -> Layout {
        Layout::from_size_align(n.max(1), 64).unwrap()
    }

    #[no_mangle]
    pub extern "C" fn zb_alloc(n: usize) -> *mut u8 {
        unsafe { alloc(layout(n)) }
    }

    /// # Safety
    /// p は、同じ n で zb_alloc が返した場所であること。
    #[no_mangle]
    pub unsafe extern "C" fn zb_free(p: *mut u8, n: usize) {
        dealloc(p, layout(n))
    }

    /// # Safety
    /// man・bin は、zb_alloc で取って中身を書いた場所であること。0 を返したら、bin は解放しないこと。
    #[no_mangle]
    pub unsafe extern "C" fn zb_load(man: *const u8, man_len: usize, bin: *const u8, bin_len: usize) -> i32 {
        let load = || -> Result<Model> {
            let man: Value = serde_json::from_slice(std::slice::from_raw_parts(man, man_len))?;
            Model::from_bundle(Box::leak(Bundle::from_parts(man, std::slice::from_raw_parts(bin, bin_len))?))
        };
        match load() {
            Ok(m) => {
                MODEL = Some(m);
                OUT = Vec::new();
                0
            }
            Err(e) => {
                OUT = format!("{e:#}").into_bytes();
                1
            }
        }
    }

    /// # Safety
    /// man・bin は、zb_alloc で取って中身を書いた場所であること。0 を返したら、bin は解放しないこと。
    #[no_mangle]
    pub unsafe extern "C" fn zb_load_tariff(man: *const u8, man_len: usize, bin: *const u8, bin_len: usize) -> i32 {
        let load = || -> Result<()> {
            let m = MODEL.as_mut().context("zb_load がまだ")?;
            let man: Value = serde_json::from_slice(std::slice::from_raw_parts(man, man_len))?;
            m.fits(&man)?;
            if m.trees.iter().any(|t| t.id == tariff_of(&man)) {
                bail!("国 {} の小包はもう読んである", tariff_of(&man));
            }
            m.trees.push(Tree::open(Bundle::from_parts(man, std::slice::from_raw_parts(bin, bin_len))?, m)?);
            Ok(())
        };
        match load() {
            Ok(()) => {
                OUT = Vec::new();
                0
            }
            Err(e) => {
                OUT = format!("{e:#}").into_bytes();
                1
            }
        }
    }

    /// # Safety
    /// req は、zb_alloc で取って入力の JSON（UTF-8）を書いた場所であること。
    #[no_mangle]
    pub unsafe extern "C" fn zb_classify(req: *const u8, len: usize, k: usize) -> i32 {
        let res = std::str::from_utf8(std::slice::from_raw_parts(req, len)).context("入力が UTF-8 でない").and_then(|line| answer(MODEL.as_mut().context("zb_load がまだ")?, line, k.max(1), false));
        let (code, s) = match res {
            Ok(s) => (0, s),
            Err(e) => match e.downcast_ref::<Missing>() {
                Some(Missing(id)) => (2, id.clone()),
                None => (1, format!("{e:#}")),
            },
        };
        OUT = s.into_bytes();
        code
    }

    #[no_mangle]
    pub extern "C" fn zb_out_ptr() -> *const u8 {
        unsafe { OUT.as_ptr() }
    }

    #[no_mangle]
    pub extern "C" fn zb_out_len() -> usize {
        unsafe { OUT.len() }
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}

// vision: 標準入力の 224 x 224 の RGB（生の並び。1 枚 150,528 バイト）ごとに、5 段の問いのベクトルを 1 行の JSON で出す（Python の基準との照合用）
#[cfg(not(target_arch = "wasm32"))]
fn vision_ref(dir: &Path) -> Result<()> {
    let man: Value = serde_json::from_slice(&std::fs::read(dir.join("zeiban.json"))?)?;
    let mut v = vision::Vision::open(dir, Bundle::core_sha(&man))?;
    let mut rgb = vec![0u8; vision::SIDE * vision::SIDE * 3];
    let mut inp = std::io::stdin().lock();
    while !inp.fill_buf()?.is_empty() {
        std::io::Read::read_exact(&mut inp, &mut rgb)?;
        let t = Instant::now();
        let q = v.embed(&rgb)?;
        println!("{}", json!({ "ms": t.elapsed().as_secs_f64() * 1e3, "q": q, "hwm_kb": status()[1] }));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn run() -> Result<()> {
    let t0 = Instant::now();
    let mut args = std::env::args().skip(1);
    let dir = args.next().context("使い方: zeiban <一式のフォルダ> [k | debug | bench]")?;
    let mode = args.next().unwrap_or_default();
    let k = mode.parse().unwrap_or(5);
    if mode == "vision" {
        return vision_ref(Path::new(&dir));
    }
    let mut m = Model::load(Path::new(&dir))?;
    let (load_ms, st_load) = (t0.elapsed().as_secs_f64() * 1e3, status());
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut reqs = Vec::new();
    for line in std::io::stdin().lock().lines() {
        // 応答を返す使い方（bench・ids 以外）では、読めない行・不正な行で止まらない: その行の代わりに {"error": 理由} を 1 行返して、次の行へ進む
        let line = match line {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData && mode != "bench" && mode != "ids" => {
                writeln!(out, "{}", json!({ "error": "入力が UTF-8 でない" }))?;
                out.flush()?;
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        if line.trim().is_empty() {
            continue;
        }
        if mode == "bench" {
            reqs.push(build(&serde_json::from_str(&line)?)?);
            continue;
        }
        if mode == "ids" {
            // 語の区切りだけ（モデルは動かさない）: モデルに渡すトークンの番号を出す（Python の基準との照合用）
            let (text, _) = build(&serde_json::from_str(&line)?)?;
            writeln!(out, "{}", json!(m.ids(&text)))?;
            continue;
        }
        match answer(&mut m, &line, k, mode == "debug") {
            Ok(o) => writeln!(out, "{o}")?,
            Err(e) => {
                let mut o = json!({ "error": format!("{e:#}") });
                if let Some(Missing(id)) = e.downcast_ref::<Missing>() {
                    o["missingTariff"] = json!(id);
                }
                if e.is::<MissingVision>() {
                    o["missingVision"] = json!(true);
                }
                writeln!(out, "{o}")?
            }
        }
        out.flush()?;
    }
    if mode == "bench" {
        let ti = m.default_tree()?.context("bench には国の小包が要る")?;
        let mut items = Vec::with_capacity(reqs.len());
        for (text, lex) in &reqs {
            m.last = None; // 同じ文が続いても、計算の時間を測る
            let t = Instant::now();
            let r = m.read(text, lex)?;
            let tr = &m.trees[ti];
            m.score(&r, tr, m.by_core(tr, is_ja(lex, JA6_SHARE)), k, b"", &[], &[], AttrMode::WSoft, QN);
            items.push((r.ids.len(), t.elapsed().as_micros() as u64));
        }
        writeln!(out, "{}", json!({ "load_ms": load_ms, "rss_load_kb": st_load[..3], "rss_end_kb": status()[..3], "threads": st_load[3], "path": enc::path(), "items": items }))?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    rayon::ThreadPoolBuilder::new().num_threads(2).build()?.install(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_schema() -> AttrSchema {
        let mk_val = |id: &str| AttrValue { id: id.to_string(), label: id.to_string(), label_ja: id.to_string() };
        let mut mat_vals: Vec<AttrValue> = (0..8).map(|i| mk_val(&format!("m{i}"))).collect();
        mat_vals.push(mk_val("unspecified")); // unspec = 8
        let role_vals = vec![mk_val("complete"), mk_val("parts"), mk_val("unspecified")];
        AttrSchema {
            alpha: 0.35,
            ig_min: 0.10,
            max_options: 6,
            shortlist: 5,
            pool_size: 50,
            attrs: vec![
                AttrDef { name: "material".into(), shift: 0, mask: 15, unspec: 8, prompt: "mat".into(), prompt_ja: "mat".into(), values: mat_vals },
                AttrDef { name: "role".into(), shift: 4, mask: 3, unspec: 2, prompt: "role".into(), prompt_ja: "role".into(), values: role_vals },
            ],
        }
    }

    // 索引の 2 つの置き方が、同じ (文書, 回数) を同じ順で返す。縮めた形の例は hts/pack_core.py の postings が書いたもの
    #[test]
    fn test_postings() {
        let all = |p: &Postings, a, b| {
            let mut v = Vec::new();
            p.each(a, b, |d, f| Some(v.push((d, f)))).map(|_| v)
        };
        let plain = Postings::Plain { doc: &[0, 1, 200, 19999, 7], tf: &[1, 3, 1, 0, 1], big: &[3, 70000] };
        let packed: &'static [u8] = &[0, 3, 3, 0x8E, 3, 0xAF, 0xB5, 2, 0, 0x70, 0x11, 1, 0, 14];
        assert_eq!(all(&plain, 0, 4).unwrap(), [(0, 1.0), (1, 3.0), (200, 1.0), (19999, 70000.0)]);
        assert_eq!(all(&Postings::Packed(packed), 0, 13), all(&plain, 0, 4));
        assert_eq!(all(&Postings::Packed(packed), 13, 14), all(&plain, 4, 5));
        assert_eq!(all(&Postings::Packed(packed), 13, 13), Some(Vec::new()));
        // 途中で切れた行・範囲の外の位置は None
        for (a, b) in [(0, 2), (0, 4), (0, 6), (0, 7), (0, 8), (0, 12), (0, 15), (5, 3)] {
            assert_eq!(all(&Postings::Packed(packed), a, b), None, "{a}..{b}");
        }
    }

    #[test]
    fn test_inflate() {
        let nums: Vec<u32> = (0..1000).map(|i| i * 7).collect();
        let raw: Vec<u8> = nums.iter().flat_map(|x| x.to_le_bytes()).collect();
        let planes: Vec<u8> = (0..4).flat_map(|j| raw.iter().skip(j).step_by(4).copied()).collect();
        let z = |b: &[u8]| miniz_oxide::deflate::compress_to_vec_zlib(b, 6);
        let (a, b) = (z(&raw), z(&planes));
        let map: &'static [u8] = [&a[..], &b[..]].concat().leak();
        let sec = |at: usize, n: usize, raw: usize| json!({ "offset": at, "size": n, "raw": raw });
        assert_eq!(&inflate(&sec(0, a.len(), 4000), &Value::Null, map).unwrap()[..], &raw[..]);
        let mut s = sec(a.len(), b.len(), 4000);
        s["shuffle"] = json!(4);
        let man = json!({ "bytes": map.len(), "sections": { "x": s.clone() } });
        let mut m2 = man.clone();
        for (k, v) in [("codec", json!("zlib")), ("dtype", json!("uint32"))] {
            m2["sections"]["x"][k] = v;
        }
        assert_eq!(Bundle::from_parts(m2.clone(), map).unwrap().get::<u32>("x").unwrap(), &nums[..]);
        // 大きさの違い・割り切れない shuffle・位置の外・壊れた中身・知らない圧縮の形は、エラーになる
        assert!(inflate(&sec(0, a.len(), 3999), &Value::Null, map).is_err() && inflate(&sec(0, a.len(), 4001), &Value::Null, map).is_err());
        assert!(inflate(&sec(map.len(), 8, 4000), &Value::Null, map).is_err() && inflate(&sec(3, a.len(), 4000), &Value::Null, map).is_err());
        s["shuffle"] = json!(3);
        assert!(inflate(&s, &Value::Null, map).is_err());
        m2["sections"]["x"]["codec"] = json!("lz4");
        assert!(Bundle::from_parts(m2, map).is_err());
        // 読み手の重みの区画（ans4）。番号 7 だけの並び
        let mut e = vec![0u8; 36];
        e[15] = 8;
        let map: &'static [u8] = e.leak();
        let man = |raw: usize| json!({ "bytes": map.len(), "sections": { "g": { "offset": 0, "size": map.len(), "raw": raw, "codec": "ans4", "dtype": "uint8" } } });
        assert_eq!(Bundle::from_parts(man(12), map).unwrap().get::<u8>("g").unwrap(), [0x77; 12]);
        assert!(Bundle::from_parts(man(1 << 14), map).is_err());
    }

    // 縮めたコアの全部の語・行・品名が、もとのコアと同じ: ZEIBAN_RAW=<もと> ZEIBAN_PACKED=<縮めた形> cargo test --release packed_core -- --ignored
    #[test]
    #[ignore = "コアのフォルダが 2 つ要る"]
    fn test_packed_core_equals_raw() {
        let dir = |k: &str| std::path::PathBuf::from(std::env::var(k).unwrap());
        let open = |k: &str, stem: &str| -> &'static Bundle { Box::leak(Bundle::open(&dir(k), stem).unwrap()) };
        let (a, b) = (open("ZEIBAN_RAW", "zeiban"), open("ZEIBAN_PACKED", "zeiban"));
        assert_eq!(Bundle::core_sha(&a.man), Bundle::core_sha(&b.man));
        // 形を変えていない区画は、バイト単位で同じ（コアと、両方のフォルダにある小包）
        let bytes = |m: &Bundle, k: &str| {
            let s = &m.man["sections"][k];
            let (at, n) = (s["offset"].as_u64().unwrap() as usize, s["size"].as_u64().unwrap() as usize);
            m.inflated.get(k).map_or(&m.map[at..at + n], |x| &x[..]).to_vec()
        };
        let same = |a: &Bundle, b: &Bundle| {
            let mut n = 0;
            for k in b.man["sections"].as_object().unwrap().keys().filter(|k| !["bmx.ptr", "bmx.post", "g.emb", "g.emb.len", "g.emb.ptr"].contains(&k.as_str())) {
                assert!(bytes(a, k) == bytes(b, k), "{k}");
                n += 1;
            }
            n
        };
        assert!(same(a, b) > 100);
        for t in ["tariff-us", "tariff-eu"] {
            assert!(same(open("ZEIBAN_RAW", t), open("ZEIBAN_PACKED", t)) >= 9);
        }
        let (ma, mb) = (Model::from_bundle(a, dir("ZEIBAN_RAW")).unwrap(), Model::from_bundle(b, dir("ZEIBAN_PACKED")).unwrap());
        for w in 0..ma.bmx.ptr.len() - 1 {
            let row = |m: &Model| {
                let mut v = Vec::new();
                m.bmx.post.each(m.bmx.ptr[w] as usize, m.bmx.ptr[w + 1] as usize, |d, f| Some(v.push((d, f)))).unwrap();
                v
            };
            assert_eq!(row(&ma), row(&mb), "語 {w}");
        }
        let (Reader::G6 { eng: ea, .. }, Reader::G6 { eng: eb, .. }) = (&ma.enc, &mb.enc) else { panic!() };
        assert_eq!(ea.same_emb(eb).unwrap(), a.get::<f32>("g.emb.s").unwrap().len());
    }

    #[test]
    fn test_ja6_share() {
        // 日本語の入力（かな・漢字が 2 割以上）だけを、6 桁をコアの決め方にする。ラテン文字のブランド名・型番が混ざっても日本語
        assert!(is_ja("綿 Tシャツ メンズ", JA6_SHARE));
        assert!(is_ja("SONY ワイヤレスイヤホン WF-1000XM5 ブラック", JA6_SHARE));
        assert!(!is_ja("Mens crew neck t-shirt 100% cotton", JA6_SHARE));
        assert!(!is_ja("Apple iPhone 15 Pro Max case clear 6.7 inch 透明", JA6_SHARE));
        assert!(!is_ja("", JA6_SHARE));
    }

    #[test]
    fn test_lam_long() {
        let b = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(lam_of(&b, None, 99, false), b); // 印の無い一式
        assert_eq!(lam_of(&b, Some((20, 1.5)), 19, false), b); // 語が足りない
        assert_eq!(lam_of(&b, Some((20, 1.5)), 20, false), [1.5, 3.0, 4.5, 6.0, 7.5]); // ちょうど 20 語から
        assert_eq!(lam_of(&b, Some((20, 1.5)), 99, true), b); // 日本語の入力
        assert_eq!(lam_long_of(&json!({})).unwrap(), None);
        assert_eq!(lam_long_of(&json!({ "lamLong": { "terms": 20, "mul": 1.5 } })).unwrap(), Some((20, 1.5)));
        for x in [json!({ "terms": 0, "mul": 1.5 }), json!({ "terms": 20, "mul": -1.0 }), json!({ "terms": 20, "mul": "1.5" }), json!({ "terms": 20 }), json!([20, 1.5])] {
            assert!(lam_long_of(&json!({ "lamLong": x })).is_err());
        }
    }

    #[test]
    fn test_decode_hs6() {
        assert!(!decode_hs6(&json!({})).unwrap());
        assert!(decode_hs6(&json!({ "decode": "hs6" })).unwrap());
        assert!(decode_hs6(&json!({ "decode": "hs8" })).is_err());
    }

    #[test]
    fn test_group_lse() {
        // 葉 3 つ: 6 桁の節 0 に 2 つ、節 1 に 1 つ。-inf の葉は数えない。葉の無い節 2 は (-inf, 0)
        let lp: [u16; 15] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 2];
        let (mx, sm) = group_lse(&[1.0, 3.0, f32::NEG_INFINITY], &lp, 3);
        assert_eq!(mx, vec![3.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert!((sm[0] - (1.0 + (-2f64).exp())).abs() < 1e-12 && sm[1] == 0.0 && sm[2] == 0.0);
    }

    #[test]
    fn test_level_conf() {
        let near = |a: [f64; 5], b: [f64; 5]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12);
        let c = [[0.0, 1.0, 0.0, 0.0, 1.0]; 5];
        let m = [0.2, 0.9, 0.5, 0.6, 0.7];
        assert!(near(level_conf(&c, &m, None, 0.0, 0), [0.9, 0.9, 0.7, 0.7, 0.7])); // 上の桁 ≥ 下の桁
        assert!(near(level_conf(&c, &m, None, 0.0, 3), [1.0, 1.0, 1.0, 0.7, 0.7])); // 答えた段は 1
        // 広い候補の項: logit(0.5) + logit(0.9) → 0.9。e が 0 なら、広い候補を渡しても変わらない
        assert!(near(level_conf(&c, &[0.5; 5], Some(&[0.9; 5]), 0.0, 0), [0.9; 5]));
        let c0 = [[0.3, 0.7, 0.2, 0.1, 0.0]; 5];
        assert!(near(level_conf(&c0, &m, Some(&[0.9; 5]), -1.5, 0), level_conf(&c0, &m, None, -1.5, 0)));
    }

    #[test]
    fn test_join_nonempty() {
        assert_eq!(join_nonempty(&["類", "", "号"]), Some("類 > 号".to_string()));
        assert_eq!(join_nonempty(&["", "", ""]), None);
    }

    #[test]
    fn test_ja_option_label() {
        assert_eq!(ja_option_label("絵画", "印刷物"), Some("絵画"));
        assert_eq!(ja_option_label("", "人髪"), Some("人髪"));
        assert_eq!(ja_option_label("", ""), None);
    }

    #[test]
    fn test_diff_labels() {
        let s = vec![vec!["Ch1", "Sub", "Cotton"], vec!["Ch1", "Sub", "Polyester"]];
        assert_eq!(diff_labels(&s), vec!["Cotton", "Polyester"]);
        let same = vec![vec!["Ch1", "Sub"], vec!["Ch1", "Sub"]];
        assert_eq!(diff_labels(&same), vec!["Sub", "Sub"]);
        let distinct = vec![vec!["Ch1", "A"], vec!["Ch2", "B"]];
        assert_eq!(diff_labels(&distinct), vec!["Ch1 > A", "Ch2 > B"]);
    }

    #[test]
    fn test_entropy() {
        assert!(entropy(&[1.0, 0.0]).abs() < 1e-12);
        assert!((entropy(&[0.5, 0.5]) - 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn test_apply_leaf_attr_filters() {
        let schema = test_schema();
        // leaf0: m0 + complete; leaf1: m1 + complete; leaf2: unspec + parts; leaf3: m2 + parts
        let leaf_attr = vec![0 | (0 << 4), 1 | (0 << 4), 8 | (1 << 4), 2 | (1 << 4)];
        let base = vec![0.0f32, -1.0, -0.5, -2.0];

        let mut wsoft = base.clone();
        apply_leaf_attr_filters(&mut wsoft, &leaf_attr, &schema, 2.0, &[(0, vec![0])], AttrMode::WSoft);
        assert!((wsoft[0] - 0.0).abs() < 1e-6);
        assert_eq!(wsoft[1], f32::NEG_INFINITY);
        assert!((wsoft[2] - (-0.5 + (2.0 * 0.35f64.ln()) as f32)).abs() < 1e-5);
        assert_eq!(wsoft[3], f32::NEG_INFINITY);

        let mut hard = base.clone();
        apply_leaf_attr_filters(&mut hard, &leaf_attr, &schema, 2.0, &[(0, vec![0])], AttrMode::Hard);
        assert_eq!(hard[2], f32::NEG_INFINITY);

        // Multi-value ("Other") filter
        let mut multi = base.clone();
        apply_leaf_attr_filters(&mut multi, &leaf_attr, &schema, 2.0, &[(0, vec![1, 2])], AttrMode::Hard);
        assert_eq!(multi[0], f32::NEG_INFINITY);
        assert!(multi[1].is_finite() && multi[3].is_finite());

        // Contradictory filter safety guard: keeps surviving scores intact
        let mut contra = base;
        apply_leaf_attr_filters(&mut contra, &leaf_attr, &schema, 2.0, &[(0, vec![5])], AttrMode::Hard);
        assert!(contra.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_pick_best_ig_and_other_collapse() {
        let schema = test_schema();
        // 8 leaves with 8 distinct materials (0..7) and same role (0) -> material wins and collapses >6 into 5 + other
        let leaf_attr: Vec<u32> = (0..8u32).collect();
        let pool: Vec<(f32, usize)> = (0..8).map(|i| (-(i as f32) * 0.2, i)).collect();
        let temp = 2.0f64;
        let w: Vec<f64> = pool.iter().map(|&(s, _)| ((s as f64) / temp).exp()).collect();
        let sum: f64 = w.iter().sum();
        let pw: Vec<f64> = w.iter().map(|&x| x / sum).collect();

        let best = pick_best_ig(&pool, &pw, &leaf_attr, &schema, &[], AttrMode::WSoft).expect("should select material");
        assert_eq!(best.attr_idx, 0);
        assert_eq!(best.shown.len(), 5);
        assert_eq!(best.other.len(), 3);
        assert!(best.ig >= schema.ig_min);
    }

    #[test]
    fn test_six_of_leaves_sums_and_drops_removed() {
        // 葉 4 枚: 6 桁 0 に 2 枚・1 に 1 枚（外した葉）・2 に 1 枚。6 桁 3 には葉が無い
        let lp: Vec<u16> = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 1, 1, 2], [0, 0, 2, 2, 3]].concat();
        let v = six_of_leaves(&[0.0, -1.0, f32::NEG_INFINITY, 2.0], &lp, 4);
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), [2, 0]);
        assert!(v[0].0 == 2.0 && (v[1].0 - (1.0 + (-1f32).exp()).ln()).abs() < 1e-6);
    }

    #[test]
    fn test_rank_single_h6_sum_and_top1_protect() {
        let codes = ["300001", "300002", "300002", "300003", "300003", "300004", "300005", "300006", "300007"];
        let pool: Vec<(f32, usize)> = (0..codes.len()).map(|i| (-(i as f32), i)).collect();
        let pw = [0.06, 0.15, 0.15, 0.14, 0.14, 0.10, 0.09, 0.09, 0.08];
        let (reps, more) = rank_single_h6(&pool, &pw, |i| codes[i], 5);
        assert!(more);
        assert_eq!(reps.len(), 5);
        assert_eq!(reps[0].0, "300002");
        assert_eq!(reps[1].0, "300003");
        assert!((reps[0].2 - 0.30).abs() < 1e-12);
        // 葉スコア 1 位（合計確率 0.06 で 6 桁順位では 6 位以下）が 5 択末尾に保護されること
        assert_eq!(reps[4].0, "300001");
        let (empty, more1) = rank_single_h6(&[(0.0, 0)], &[1.0], |_| "300001", 5);
        assert!(empty.is_empty() && !more1);
    }

    #[test]
    fn test_rank_multi_h6_maxp_and_top1_protect() {
        let c6 = ["100001", "100002", "100003", "100005", "100006", "200001"];
        let us = TariffH6 {
            probs: vec![(0, 0.30), (1, 0.24), (2, 0.24), (3, 0.14), (4, 0.08)],
            top1_h: 0,
            conf6: 0.6,
            ask: true,
            shortlist: 5,
        };
        let eu = TariffH6 {
            probs: vec![(1, 0.31), (2, 0.31), (5, 0.30), (4, 0.08)],
            top1_h: 5,
            conf6: 0.8,
            ask: false,
            shortlist: 5,
        };
        let (shown, more) = rank_multi_h6_maxp(&[us, eu], |h| c6[h], 5);
        assert!(more);
        let got: Vec<&str> = shown.iter().map(|e| c6[e.h]).collect();
        // 100005 (max=0.14, sum=0.14) が 100006 (max=0.08, sum=0.16) より優先されること
        assert_eq!(got, vec!["100002", "100003", "100001", "200001", "100005"]);
        let psum: f64 = shown.iter().map(|e| e.prob).sum();
        assert!(shown.iter().all(|e| e.prob > 0.0 && e.prob <= 1.0) && psum <= 1.0 + 1e-12);

        // 両国の 1 位が確率下位でも両方保護されること
        let c6b = ["111111", "222222", "100001", "100002", "100003", "100004", "100005"];
        let us2 = TariffH6 { probs: vec![(0, 0.05), (2, 0.20), (3, 0.20), (4, 0.19), (5, 0.18), (6, 0.18)], top1_h: 0, conf6: 0.5, ask: true, shortlist: 5 };
        let eu2 = TariffH6 { probs: vec![(1, 0.05), (2, 0.20), (3, 0.20), (4, 0.19), (5, 0.18), (6, 0.18)], top1_h: 1, conf6: 0.5, ask: true, shortlist: 5 };
        let (shown2, more2) = rank_multi_h6_maxp(&[us2, eu2], |h| c6b[h], 5);
        assert!(more2);
        let got2: Vec<&str> = shown2.iter().map(|e| c6b[e.h]).collect();
        assert!(got2.contains(&"111111") && got2.contains(&"222222"), "{got2:?}");
    }
}
