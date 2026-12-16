// zeiban: 商品の文から米国 HTS の 10 桁を出す実行ファイル。
// 一式（zeiban.bin と目録 zeiban.json。リリースで配る）をメモリにマップして読み、1 件ごとに全部を自分で行う:
//   語彙の点（NFKC・小文字 → 語の区切り → BMX の上位 64 葉）→ モデルの語の区切り（256 トークンまで）→ 3 層のエンコーダ
//   → 5 段の点（scale × cos + λ × BMX）→ 葉の点（段ごとの対数確率の和）。計算は、学習のときの Python の実装と同じ。
//   目録・区画で選べる読み方（無ければ上のとおり）:
//     区画 node.bias（節ごとの float32）: 段の点に足す事前の重み。
//     目録の "decode": "hs6": 6 桁を 2・4・6 桁の段だけで決める。8・10 桁の段の点の和は、同じ 6 桁の葉の中だけで正規化する
//       （葉の点 = 2・4・6 桁の対数確率の和 + log p(葉 | 6 桁)。6 桁ごとの確率の和は 2・4・6 桁の点だけで決まる）。
//       1 位は、6 桁ごとの確率の和が最大の 6 桁の中で点が最大の葉。2 位以下は葉の点の順。
// 使い方: zeiban <一式のフォルダ> [k | debug | bench | ids]
//   標準入力に 1 行 1 件の JSON。2 通り:
//     {"name": 品名, "material": 素材, "categories": 分類（文か、文の並び）, "description": 説明}（name のほかは無くてよい）
//       → モデルに渡す文は「title: 品名 | material: 素材 | category: 分類 | description: 説明」（学習のときの EC の文と同じ形。素材・分類は品名のすぐ後に置く。
//         長い説明の後ろだと効きが落ちる）。語彙の点に使う文は、印（title: など）を除いて空白でつないだもの。
//     {"text": モデルに渡す文, "lex": 語彙の点に使う文（無ければ text）}（文を自分で組み立てる呼び手・照合用）
//     どちらにも "prefix": "6109" のように、もう分かっている頭の桁（2・4・6・8・10 桁）を足せる（質問に答えたあとの呼び直し。その下の葉だけから選ぶ。状態は持たない）。
//     属性表（leaf_attr・attrSchema）を持つ一式では、さらに "attrs": {"material": "textile_cotton"}（不明は null、複数候補は配列）、
//     "questionMode": "guided"（既定。属性→6桁→10桁の3段階、差分ラベル diffLabel つき）| "prefix"（従来の桁質問）、
//     "attrMode": "wsoft"（既定。alpha=0.35）| "soft" | "hard" を指定できる。
//     "skip": ["610910", ...] で、その頭の桁（2・4・6・8・10 桁）の葉を候補から外せる（prefix の逆。6 桁の質問の noneOfThese が選ばれたあとの呼び直し）。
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
//   ids: モデルに渡すトークンの番号だけを出す（モデルは動かさない。語の区切りの照合用）。
//   bench: 全部の行を読んでから 1 件ずつ時間を測り、1 行の JSON（読み込みの時間・常駐メモリ・スレッドの数・計算の経路・件ごとの [トークン数, マイクロ秒]）を出す。
// 計算は 2 スレッド（rayon の 2 本の中で全部を動かす）。エンコーダの計算の経路は、CPU に AVX2 と FMA があれば avx2、無ければ portable（どの CPU でも動く。enc.rs）。
// 環境変数 ZEIBAN_PORTABLE を置くと、いつも portable を使う。
// WebAssembly（wasm32-unknown-unknown。rs/build-wasm.sh）では、実行ファイルの代わりに、呼び出す口を出す（下の mod wasm）。
//   ファイルも標準入出力も使わない: 呼び手が、目録と一式の中身を wasm のメモリに書いて渡す。入力と応答は、上の JSON の 1 行と同じ。スレッドは 1 本。
mod enc;
mod enc_g;
mod tok;

use anyhow::{bail, Context, Result};
use enc::D;
use serde_json::{json, Value};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    io::{BufRead, Write},
    path::Path,
    time::Instant,
};

#[cfg(target_endian = "big")]
compile_error!("一式の数はリトルエンディアンで書いてある（マップしたまま読むので、ビッグエンディアンの台では読めない）");

const NONE: u16 = 0xFFFF; // tok.term: 語彙の点に使わない片

pub struct Bundle {
    map: &'static [u8],
    pub man: Value,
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
    fn open(dir: &Path) -> Result<&'static Self> {
        let man: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("zeiban.json"))?)?;
        let file = std::fs::File::open(dir.join(man["file"].as_str().context("目録の file")?))?;
        // SAFETY: 読むだけのマップ。動いている間にファイルを書き換えないこと
        let map: &'static [u8] = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&file)? }));
        Self::from_parts(man, map)
    }

    // 目録と、一式の中身（64 バイトの境界にそろえて置いたもの）から作る。WebAssembly では、こちらだけを使う
    fn from_parts(man: Value, map: &'static [u8]) -> Result<&'static Self> {
        if man["bytes"].as_u64() != Some(map.len() as u64) {
            bail!("一式の大きさが目録と合わない");
        }
        Ok(Box::leak(Box::new(Self { map, man }))) // 終わりまで使うので、解放しない（区画の参照を 'static で持てる）
    }

    // 区画を型つきの並びとして読む（写さない）
    pub fn get<T: Num>(&self, name: &str) -> &[T] {
        let s = &self.man["sections"][name];
        assert!(s["dtype"] == T::DTYPE, "区画 {name} が無いか、型が違う");
        let (at, n) = (s["offset"].as_u64().unwrap() as usize, s["size"].as_u64().unwrap() as usize);
        // SAFETY: 数の型はどのビットの並びも有効。前後に余りが出ない（境界がそろっている）ことは下で確かめる
        let (a, b, c) = unsafe { self.map[at..at + n].align_to::<T>() };
        assert!(a.is_empty() && c.is_empty(), "区画 {name} の境界");
        b
    }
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

// BMX の索引（学習のときの Python の実装と同じ式・同じ計算の順。f64）。語 w の行は ptr[w]..ptr[w + 1]
struct Bmx {
    ptr: &'static [u32],
    doc: &'static [u16],
    tf: &'static [u8],   // 回数。0 は big（位置, 回数）にある（255 を超える回数）
    big: &'static [u32],
    len: &'static [u32],
    idf: &'static [f64],
    ent: &'static [f64],
    cst: &'static [f64], // avgdl・alpha・beta・norm1
    acc: Vec<[f64; 3]>,  // 文書ごとの (点, 当たった語の数, その語の e の和)
}

impl Bmx {
    // 問いの語の番号（重複なし・出た順）→ 上位 k 件の (葉の番号, 正規化した点)。点の高い順、同じ点は番号の小さい順
    fn top(&mut self, terms: &[u16], k: usize) -> Vec<(u16, f32)> {
        if terms.is_empty() {
            return Vec::new();
        }
        let (avgdl, a, beta, norm1) = (self.cst[0], self.cst[1], self.cst[2], self.cst[3]);
        let mx = terms.iter().map(|&w| self.ent[w as usize]).fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = terms.iter().map(|&w| if mx > 0.0 { self.ent[w as usize] / mx } else { 0.0 }).collect();
        let m = terms.len() as f64;
        let ebar = np_sum(&e) / m;
        let mut touched = Vec::new();
        for (&w, &ew) in terms.iter().zip(&e) {
            let idf = self.idf[w as usize];
            for p in self.ptr[w as usize] as usize..self.ptr[w as usize + 1] as usize {
                let d = self.doc[p] as usize;
                let f = match self.tf[p] {
                    0 => self.big.chunks_exact(2).find(|x| x[0] as usize == p).map_or(0.0, |x| x[1] as f64),
                    t => t as f64,
                };
                let x = &mut self.acc[d];
                if x[1] == 0.0 {
                    touched.push(d as u16);
                }
                x[0] += idf * f * (a + 1.0) / (f + a * self.len[d] as f64 / avgdl + a * ebar);
                x[1] += 1.0;
                x[2] += ew;
            }
        }
        let mut out: Vec<(f64, u16)> = Vec::with_capacity(touched.len());
        for d in touched {
            let x = std::mem::take(&mut self.acc[d as usize]);
            out.push((x[0] + beta * x[2] * x[1] / m, d));
        }
        out.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        out.truncate(k);
        out.into_iter().map(|(s, d)| (d, (s / (m * norm1)) as f32)).collect()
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

struct Model {
    tok: tok::Tokenizer,
    nfkc: tok::Nfkc,
    term: &'static [u16], // 片の番号 → 語彙の点の語の番号
    bmx: Bmx,
    enc: Reader,
    node: &'static [i8],  // 節のベクトル（int8）。先頭 6 層の読み手の一式では空
    node4: &'static [u8], // 節のベクトル（int4。1 バイトに 2 個）。先頭 6 層の読み手の一式だけ
    node_s: &'static [f32], // 節ごとの数: 内積に掛けると、長さ 1 の節のベクトルとの内積になる
    n_nodes: Vec<usize>,
    scale: &'static [f32],
    lam: &'static [f32],
    node_bias: &'static [f32], // 節ごとの事前の重み（区画 node.bias）。無い一式では空
    hs6: bool,                 // 目録の "decode": "hs6"（6 桁を 2・4・6 桁の段だけで決める）
    leaf_path: &'static [u16],
    leaves: &'static [u8],
    q_len: usize,
    k: usize,
    release: String,
    labels: Vec<&'static str>, // 節ごと（段の順）の公式の文（親から先の分）。古い一式には無い（空）
    labels_ja: Vec<&'static str>, // 2・4・6 桁の節ごとの日本語の文（関税定率法の別表の文。親から先の分）。古い一式には無い（空）
    temp: f64,
    tau: f64,
    duty: Vec<&'static str>,      // 税率の 3 欄の組（一般・特恵・第 2 欄をタブで区切った行）。古い一式には無い（空）
    leaf_duty: &'static [u16],    // 葉 → duty の行の番号
    units: Vec<&'static str>,     // 数量の単位の組（タブで区切った行。公式の文字のまま）。古い一式には無い（空）
    leaf_units: &'static [u16],   // 葉 → units の行の番号
    calib: Option<[[[f64; 4]; 5]; 2]>, // 確度の係数（段ごとの a・b・c・d）。[0] は最初の応答、[1] は prefix つきの呼び直し。無ければ、合わせ込みをしない
    calib2: Option<(usize, [[f64; 5]; 5])>, // 最初の応答の確度の、広い候補つきの係数（目録の calib2 = 候補の数 pool と、段ごとの a・b・c・d・e）。あれば、最初の応答はこちらを使う
    alt: Option<Alt>,                  // 日本語の入力を読む 2 つ目の層（目録の route.ja。無い一式では、全部の入力をもとの層で読む）
    leaf_attr: &'static [u32],         // 葉ごとのパック済み属性（18 bit / 32 bit）。古い一式では空
    attr_schema: Option<AttrSchema>,   // 属性定義・日英ラベル・IG/wsoft 設定。古い一式では None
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

struct Pred {
    ids: Vec<u32>,
    bmx: Vec<(u16, f32)>,
    top: Vec<(f32, usize)>, // (葉の点, 葉の番号)。点の高い順に max(k, QN) 件まで
    leaf: Vec<f32>,         // 葉の点の全部（prefix の外の葉は -inf）。質問の候補を、枝の中から取り直すのに使う
    ja: bool,               // 2 つ目の層（日本語）で読んだか
}

impl Model {
    #[cfg(not(target_arch = "wasm32"))]
    fn load(dir: &Path) -> Result<Self> {
        Self::from_bundle(Bundle::open(dir)?)
    }

    fn from_bundle(b: &'static Bundle) -> Result<Self> {
        let num = |k: &str| b.man[k].as_u64().map(|x| x as usize).with_context(|| format!("目録の {k}"));
        let n_nodes: Vec<usize> = b.man["n_nodes"].as_array().context("目録の n_nodes")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        let g6 = matches!(b.man["enc"]["kind"].as_str(), Some("g6" | "g24m"));
        let m = Self {
            tok: tok::Tokenizer::new(b)?,
            nfkc: tok::Nfkc::new(b),
            term: b.get("tok.term"),
            bmx: Bmx {
                ptr: b.get("bmx.ptr"),
                doc: b.get("bmx.doc"),
                tf: b.get("bmx.tf"),
                big: b.get("bmx.big"),
                len: b.get("bmx.len"),
                idf: b.get("bmx.idf"),
                ent: b.get("bmx.ent"),
                cst: b.get("bmx.const"),
                acc: vec![[0.0; 3]; n_nodes[4]],
            },
            enc: if g6 {
                Reader::G6 { eng: enc_g::Engine::new(b)?, bpe: tok::Bpe::new(b)?, pre: b.man["enc"]["text_prefix"].as_str().unwrap_or("").to_string() }
            } else {
                Reader::Mb(enc::Engine::new(b)?)
            },
            node: if g6 { &[] } else { b.get("node") },
            node4: if g6 { b.get("node4") } else { &[] },
            node_s: b.get(if g6 { "node4.n" } else { "node.s" }),
            scale: b.get(if g6 { "g.scale" } else { "scale" }),
            lam: b.get(if g6 { "g.lam" } else { "lam" }),
            node_bias: if b.man["sections"]["node.bias"].is_object() { b.get("node.bias") } else { &[] },
            hs6: match &b.man["decode"] {
                Value::Null => false,
                Value::String(x) if x == "hs6" => true,
                x => bail!("目録の decode が不明: {x}"),
            },
            leaf_path: b.get("leaf_path"),
            leaves: b.get("leaves"),
            q_len: num("q_len")?,
            k: num("k")?,
            release: b.man["htsRelease"].as_str().unwrap_or("").to_string(),
            labels: if b.man["sections"]["label"].is_object() { std::str::from_utf8(b.get::<u8>("label")).context("label 区画が UTF-8 でない")?.split('\n').collect() } else { Vec::new() },
            labels_ja: if b.man["sections"]["label_ja"].is_object() { std::str::from_utf8(b.get::<u8>("label_ja")).context("label_ja 区画が UTF-8 でない")?.split('\n').collect() } else { Vec::new() },
            temp: b.man["temp"].as_f64().unwrap_or(2.0),
            tau: b.man["tau"].as_f64().unwrap_or(0.7),
            duty: if b.man["sections"]["duty"].is_object() { std::str::from_utf8(b.get::<u8>("duty")).context("duty 区画が UTF-8 でない")?.split('\n').collect() } else { Vec::new() },
            leaf_duty: if b.man["sections"]["leaf_duty"].is_object() { b.get("leaf_duty") } else { &[] },
            units: if b.man["sections"]["units"].is_object() { std::str::from_utf8(b.get::<u8>("units")).context("units 区画が UTF-8 でない")?.split('\n').collect() } else { Vec::new() },
            leaf_units: if b.man["sections"]["leaf_units"].is_object() { b.get("leaf_units") } else { &[] },
            calib: match (&b.man["calib"], &b.man["calibPrefix"]) {
                (Value::Null, _) => None,
                (a, p) => Some([serde_json::from_value(a.clone()).context("目録の calib（段ごとの 4 つの数が 5 段ぶん）")?, serde_json::from_value(p.clone()).context("目録の calibPrefix")?]),
            },
            calib2: match &b.man["calib2"] {
                Value::Null => None,
                c => Some((c["pool"].as_u64().context("目録の calib2.pool")? as usize, serde_json::from_value(c["coef"].clone()).context("目録の calib2.coef（段ごとの 5 つの数が 5 段ぶん）")?)),
            },
            alt: match &b.man["route"]["ja"] {
                Value::Null => None,
                r => {
                    let pre = r["prefix"].as_str().context("目録の route.ja.prefix")?;
                    Some(Alt {
                        enc: enc::Engine::with_prefix(b, pre)?,
                        scale: b.get(&format!("{pre}scale")),
                        lam: b.get(&format!("{pre}lam")),
                        calib: match (&r["calib"], &r["calibPrefix"]) {
                            (Value::Null, _) => None,
                            (a, p) => Some([serde_json::from_value(a.clone()).context("目録の route.ja.calib")?, serde_json::from_value(p.clone()).context("目録の route.ja.calibPrefix")?]),
                        },
                        share: r["share"].as_f64().context("目録の route.ja.share")?,
                    })
                }
            },
            leaf_attr: if b.man["sections"]["leaf_attr"].is_object() { b.get("leaf_attr") } else { &[] },
            attr_schema: None,
            n_nodes,
        };
        if m.leaf_attr.is_empty() != b.man["attrSchema"].is_null() {
            bail!("leaf_attr 区画と attrSchema の片方だけが在る");
        }
        let mut m = m;
        if let Some(s_val) = b.man["attrSchema"].as_object() {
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
            m.attr_schema = Some(AttrSchema {
                alpha: s_val.get("alpha").and_then(|x| x.as_f64()).unwrap_or(0.35),
                ig_min: s_val.get("igMin").and_then(|x| x.as_f64()).unwrap_or(0.10),
                max_options: s_val.get("maxOptions").and_then(|x| x.as_u64()).unwrap_or(6) as usize,
                shortlist: s_val.get("shortlist").and_then(|x| x.as_u64()).unwrap_or(5) as usize,
                pool_size: s_val.get("poolSize").and_then(|x| x.as_u64()).unwrap_or(50) as usize,
                attrs,
            });
        }
        let total: usize = m.n_nodes.iter().sum();
        if m.n_nodes.len() != 5 || m.node.len() + m.node4.len() * 2 != total * D || m.node_s.len() != total || m.leaf_path.len() != m.n_nodes[4] * 5 || m.leaves.len() != m.n_nodes[4] * 10 {
            bail!("節・葉の数が目録と合わない");
        }
        if !m.node_bias.is_empty() && m.node_bias.len() != total {
            bail!("node.bias の数が節の数と合わない");
        }
        if !m.leaf_attr.is_empty() && m.leaf_attr.len() != m.n_nodes[4] {
            bail!("leaf_attr の数が葉の数と合わない");
        }
        if !m.labels.is_empty() && m.labels.len() != total {
            bail!("公式の文の数が節の数と合わない");
        }
        if !m.labels_ja.is_empty() && m.labels_ja.len() != m.n_nodes[..3].iter().sum::<usize>() {
            bail!("日本語の文の数が 2・4・6 桁の節の数と合わない");
        }
        if !m.duty.is_empty() && (m.leaf_duty.len() != m.n_nodes[4] || m.leaf_duty.iter().any(|&i| i as usize >= m.duty.len())) {
            bail!("税率の区画が葉の数と合わない");
        }
        if !m.units.is_empty() && (m.leaf_units.len() != m.n_nodes[4] || m.leaf_units.iter().any(|&i| i as usize >= m.units.len())) {
            bail!("数量の単位の区画が葉の数と合わない");
        }
        Ok(m)
    }

    // モデルに渡すトークンの番号（頭と尻の印つき。長い文は後ろを切る）
    fn ids(&self, text: &str) -> Vec<u32> {
        match &self.enc {
            // 先頭 6 層の読み手: 決まった文 ＋ 文 を BPE で区切る
            Reader::G6 { bpe, pre, .. } => bpe.encode(&format!("{pre}{text}"), self.q_len),
            Reader::Mb(_) => {
                let mut ids = vec![self.tok.bos];
                ids.extend(self.tok.encode(text).into_iter().take(self.q_len - 2));
                ids.push(self.tok.eos);
                ids
            }
        }
    }

    fn predict(&mut self, text: &str, lex: &str, k: usize, prefix: &[u8], skip: &[String], filters: &[(usize, Vec<u32>)], attr_mode: AttrMode, pool_size: usize) -> Pred {
        // 語彙の点: 片 → 語（重複は最初の 1 つ）→ BMX の上位の葉
        let mut terms = Vec::new();
        for id in self.tok.encode(&self.nfkc.lex_norm(lex)) {
            let t = self.term[id as usize];
            // ponytail: contains は語の数の 2 乗。何万トークンもの文を受けるなら、見た語の印（語の数の長さの並び）に替える
            if t != NONE && !terms.contains(&t) {
                terms.push(t);
            }
        }
        let bmx = self.bmx.top(&terms, self.k);
        let (mut ja, mut scale, mut lam) = (false, self.scale, self.lam);
        let ids = self.ids(text);
        let q = match &self.enc {
            Reader::G6 { eng, .. } => eng.query(&ids),
            // 日本語の入力は 2 つ目の層で読む（ある一式だけ）。それ以外は、もとの層
            Reader::Mb(base) => {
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
        // 段ごとの点 → 対数確率。節の BMX の点は、その下の葉の点の最大（無ければ 0）
        let total = self.node_s.len();
        let (mut s, mut bm) = (vec![0f32; total], vec![0f32; total]);
        let mut at = 0;
        let mut offs = [0usize; 5];
        for t in 0..5 {
            let n = self.n_nodes[t];
            offs[t] = at;
            if self.node4.is_empty() {
                enc::dots(&q[t * D..][..D], &self.node[at * D..][..n * D], &mut s[at..at + n]);
            } else {
                enc_g::dots4(&q[t * D..][..D], &self.node4[at * D / 2..][..n * D / 2], &mut s[at..at + n]);
            }
            for &(leaf, v) in &bmx {
                let j = at + self.leaf_path[leaf as usize * 5 + t] as usize;
                bm[j] = bm[j].max(v);
            }
            let mut mx = f32::NEG_INFINITY;
            for j in at..at + n {
                s[j] = scale[t] * (s[j] * self.node_s[j]) + lam[t] * bm[j];
                if !self.node_bias.is_empty() {
                    s[j] += self.node_bias[j];
                }
                mx = mx.max(s[j]);
            }
            if self.hs6 && t >= 3 {
                at += n; // 8・10 桁の段は生の点のまま（下で、同じ 6 桁の葉の中で正規化する）
                continue;
            }
            let lse = mx as f64 + s[at..at + n].iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
            for x in &mut s[at..at + n] {
                *x = (*x as f64 - lse) as f32;
            }
            at += n;
        }
        // 葉の点 = 道の節の対数確率の和。上位 k 件（点の高い順、同じ点は番号の小さい順）
        // prefix があれば、その頭の桁の葉だけ（質問に答えたあとの呼び直し）
        let mut leaf: Vec<f32> = if self.hs6 {
            // 葉の点 = 2・4・6 桁の対数確率の和 + log p(葉 | 6 桁)。p(葉 | 6 桁) は、8・10 桁の段の生の点の和 g の、同じ 6 桁の葉の中での softmax
            let g: Vec<f32> = self.leaf_path.chunks_exact(5).map(|p| s[offs[3] + p[3] as usize] + s[offs[4] + p[4] as usize]).collect();
            let (gmx, gsum) = group_lse(&g, self.leaf_path, self.n_nodes[2]);
            self.leaf_path
                .chunks_exact(5)
                .enumerate()
                .map(|(i, p)| {
                    if !self.leaves[i * 10..].starts_with(prefix) {
                        return f32::NEG_INFINITY;
                    }
                    let h = p[2] as usize;
                    (0..3).fold(0f32, |a, t| a + s[offs[t] + p[t] as usize]) + ((g[i] - gmx[h]) as f64 - gsum[h].ln()) as f32
                })
                .collect()
        } else {
            self.leaf_path.chunks_exact(5).enumerate().map(|(i, p)| if self.leaves[i * 10..].starts_with(prefix) { (0..5).fold(0f32, |a, t| a + s[offs[t] + p[t] as usize]) } else { f32::NEG_INFINITY }).collect()
        };
        // skip の頭の桁の葉は、候補から外す（呼び手が「どれでもない」と答えた分）
        if !skip.is_empty() {
            for (i, x) in leaf.iter_mut().enumerate() {
                if skip.iter().any(|c| self.leaves[i * 10..].starts_with(c.as_bytes())) {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(schema) = &self.attr_schema {
            apply_leaf_attr_filters(&mut leaf, self.leaf_attr, schema, self.temp, filters, attr_mode);
        }
        let mut top = pick(&leaf, k.max(pool_size), |_| true); // 質問を作るために、応答に出す k 件より広く取る（応答の欄は、呼び手の側で頭の k 件だけを使う）
        if self.hs6 && !top.is_empty() {
            // 1 位は、6 桁ごとの確率の和（葉の点の LSE。絞り・外し・属性の重みのあとの点）が最大の 6 桁の中で、点が最大の葉（同点は番号の小さい方）
            let (mx, sm) = group_lse(&leaf, self.leaf_path, self.n_nodes[2]);
            let mass = |h: usize| mx[h] as f64 + sm[h].ln();
            let h6 = (0..mx.len()).filter(|&h| mx[h] > f32::NEG_INFINITY).fold(None, |b: Option<usize>, h| if b.is_none_or(|b| mass(h) > mass(b)) { Some(h) } else { b });
            if let Some(h6) = h6 {
                let first = pick(&leaf, 1, |i| self.leaf_path[i * 5 + 2] as usize == h6)[0];
                if top[0].1 != first.1 {
                    let n = top.len();
                    top.retain(|x| x.1 != first.1);
                    top.insert(0, first);
                    top.truncate(n);
                }
            }
        }
        Pred { ids, bmx, top, leaf, ja }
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

impl Model {
    fn code(&self, leaf: usize) -> &str {
        std::str::from_utf8(&self.leaves[leaf * 10..][..10]).unwrap_or("")
    }

    // 段 t の節の公式の文（親から先の分）
    fn label(&self, leaf: usize, t: usize) -> &str {
        let at: usize = self.n_nodes[..t].iter().sum();
        self.labels.get(at + self.leaf_path[leaf * 5 + t] as usize).copied().unwrap_or("")
    }

    // 葉の公式の文（類から 10 桁までの文をつないだもの）
    fn description(&self, leaf: usize) -> String {
        (0..5).map(|t| self.label(leaf, t)).filter(|x| !x.is_empty()).collect::<Vec<_>>().join(" > ")
    }

    // 段 t の節の日本語の文（親から先の分）。8・10 桁の段と、日本語の区画の無い一式では空
    fn label_ja(&self, leaf: usize, t: usize) -> &str {
        if t >= 3 {
            return "";
        }
        let at: usize = self.n_nodes[..t].iter().sum();
        self.labels_ja.get(at + self.leaf_path[leaf * 5 + t] as usize).copied().unwrap_or("")
    }

    // 葉の 6 桁までの日本語の文（類・項・号の文のうち空でないものをつないだもの）。日本語が無ければ None
    fn description_ja(&self, leaf: usize) -> Option<String> {
        join_nonempty(&[self.label_ja(leaf, 0), self.label_ja(leaf, 1), self.label_ja(leaf, 2)])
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

    // 上位の候補 → 応答の欄（hsCode・sixDigit・confidenceScore・sixDigitConfidence・dutyRate・units・alternates・questions）。
    // 確率（probabilityMass）は、候補の葉の点の softmax（temp で割る）。fixed は、呼び手がもう答えた段の数（prefix の桁 ÷ 2）
    // wide は、質問を作る広い候補（top を頭に含む、点の高い順の QN 葉）。leaf は、葉の点の全部
    // confirm は、自信のある段も飛ばさずに、上の段から順に聞く（呼び手が入力に "confirm": true を足したとき）
    // cpool は、確度の式の m2 を数える広い候補（calib2 の pool 件。calib2 の無い一式・prefix つきの呼び直しでは空）
    fn respond(&self, top: &[(f32, usize)], wide: &[(f32, usize)], cpool: &[(f32, usize)], leaf: &[f32], fixed: usize, skip: &[String], ja: bool, confirm: bool, guided: bool, attr_mode: AttrMode, asked_attrs: &[usize], o: &mut Value) {
        let Some(&(best, first)) = top.first() else { return };
        let w: Vec<f64> = top.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
        let sum: f64 = w.iter().sum();
        let p: Vec<f64> = w.iter().map(|x| x / sum).collect();
        // 段 t の確度 = 1 位の段 t までが正しい確率: σ(a + b·logit(m) + c·1 位の点 + d·答えた段の数)。m は、候補の確率のうち 1 位と同じ節の分（係数を合わせたときと同じ式）。
        // 上の桁の確度は、下の桁より低くしない。呼び手が答えた段は 1（答えは正しいとして出す）
        let calib = if ja { self.alt.as_ref().and_then(|a| a.calib) } else { self.calib };
        let mass = |cand: &[(f32, usize)], pr: &[f64]| -> [f64; 5] { std::array::from_fn(|t| cand.iter().zip(pr).filter(|(x, _)| self.leaf_path[x.1 * 5 + t] == self.leaf_path[first * 5 + t]).map(|(_, q)| q).sum()) };
        let conf = calib.map(|c| {
            let m = mass(top, &p);
            match self.calib2.filter(|_| fixed == 0 && !ja && !cpool.is_empty()) {
                Some((_, c2)) => {
                    let pw: Vec<f64> = cpool.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
                    let psum: f64 = pw.iter().sum();
                    let pw: Vec<f64> = pw.iter().map(|x| x / psum).collect();
                    level_conf(&c2, &m, Some(&mass(cpool, &pw)), best as f64, fixed)
                }
                None => level_conf(&c[(fixed > 0) as usize].map(|r| [r[0], r[1], r[2], r[3], 0.0]), &m, None, best as f64, fixed),
            }
        });
        o["hsCode"] = json!({ "code": self.code(first), "description": self.description(first) });
        if let Some(d) = self.description_ja(first) {
            o["hsCode"]["descriptionJa"] = json!(d);
        }
        o["sixDigit"] = json!(&self.code(first)[..6]);
        o["confidenceScore"] = json!(conf.map_or(p[0], |v| v[4]));
        if let Some(v) = conf {
            o["sixDigitConfidence"] = json!(v[2]);
        }
        if !self.duty.is_empty() {
            o["dutyRate"] = self.duty_rate(first);
        }
        if let Some(u) = self.units(first) {
            o["units"] = u;
        }
        o["alternates"] = top
            .iter()
            .zip(&p)
            .skip(1)
            .map(|(x, q)| {
                let mut a = json!({ "code": self.code(x.1), "description": self.description(x.1), "probabilityMass": q, "dutyRate": self.duty_rate(x.1) });
                if let Some(d) = self.description_ja(x.1) {
                    a["descriptionJa"] = json!(d);
                }
                if let Some(u) = self.units(x.1) {
                    a["units"] = u;
                }
                a
            })
            .collect();
        let mut qs = Vec::new();
        if guided {
            if let Some(schema) = &self.attr_schema {
                let pool = &wide[..wide.len().min(schema.pool_size)];
                let ww: Vec<f64> = pool.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
                let wsum: f64 = ww.iter().sum();
                let pw: Vec<f64> = ww.iter().map(|x| x / wsum).collect();

                // Stage 1: 人間語の属性質問（初回・未回答時のみ最大1回）
                let mut emitted = false;
                // skip つき（6 桁の質問で「どれでもない」が選ばれたあと）は、属性の質問を挟まずに、6 桁の質問の続きを出す
                if fixed == 0 && asked_attrs.is_empty() && skip.is_empty() && pool.len() > 1 {
                    if let Some(best_attr) = pick_best_ig(pool, &pw, self.leaf_attr, schema, asked_attrs, attr_mode) {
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

                // Stage 2: 6桁絞り込み（最大5択・差分ラベル）
                if !emitted && fixed < 3 {
                    let mut reps: Vec<(&str, usize, f64)> = Vec::new();
                    let mut more = false; // 候補に、5 択に入りきらない 6 桁が残っているか
                    for (x, &q) in pool.iter().zip(&pw) {
                        let c6 = &self.code(x.1)[..6];
                        if let Some(entry) = reps.iter_mut().find(|r| r.0 == c6) {
                            entry.2 += q;
                        } else if reps.len() < schema.shortlist {
                            reps.push((c6, x.1, q));
                        } else {
                            more = true;
                        }
                    }
                    if reps.len() > 1 {
                        let seqs: Vec<Vec<&str>> = reps.iter().map(|&(_, lf, _)| (0..=2).map(|t| self.label(lf, t)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs = diff_labels(&seqs);
                        let seqs_ja: Vec<Vec<&str>> = reps.iter().map(|&(_, lf, _)| (0..=2).map(|t| self.label_ja(lf, t)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs_ja = diff_labels(&seqs_ja);
                        let options: Vec<Value> = reps
                            .iter()
                            .zip(&diffs)
                            .zip(seqs_ja.iter().zip(&diffs_ja))
                            .map(|((&(c6, lf, q), diff), (sja, dja))| {
                                let mut v = json!({ "prefix": c6, "label": self.label(lf, 2), "diffLabel": diff, "code": self.code(lf), "probabilityMass": q, "dutyRate": self.duty_rate(lf) });
                                if let Some(l) = ja_option_label(self.label_ja(lf, 2), self.label_ja(lf, 1)) {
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

                // Stage 3: 10桁確定（最大5択・差分ラベル）
                if !emitted && fixed < 5 {
                    let leaves5 = &pool[..pool.len().min(schema.shortlist)];
                    if leaves5.len() > 1 {
                        let seqs: Vec<Vec<&str>> = leaves5.iter().map(|&(_, lf)| (0..5).map(|t| self.label(lf, t)).filter(|s| !s.is_empty()).collect()).collect();
                        let diffs = diff_labels(&seqs);
                        let options: Vec<Value> = leaves5
                            .iter()
                            .zip(&pw)
                            .zip(&diffs)
                            .map(|((&(_, lf), &q), diff)| json!({ "prefix": self.code(lf), "label": self.label(lf, 4), "diffLabel": diff, "code": self.code(lf), "probabilityMass": q, "dutyRate": self.duty_rate(lf) }))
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
                o["questions"] = json!(qs);
                return;
            }
        }
        // 質問: 確度が tau より低い最初の段 t0 を聞く（自信のある段は飛ばす）。候補は、1 位と t0 の上まで同じ葉のうち、点の高い QN 葉。その候補の頭の桁が分かれる最初の段が質問になる。
        // どの段も確度が tau 以上のとき（と、合わせ込みの無い一式）は、広い候補（上位 QN 葉）が分かれる最初の段（聞く目安は、その段の確度で決まる）。
        // 選択肢は、点の高い候補の順。確率は、候補の中での割合
        let split = |pool: &[(f32, usize)], from: usize| (from..5).find(|&t| pool.iter().any(|x| self.leaf_path[x.1 * 5 + t] != self.leaf_path[first * 5 + t]));
        let focus = conf.filter(|_| !confirm).and_then(|v| (fixed.min(5)..5).find(|&t| v[t] < self.tau)).and_then(|t0| {
            let pool = if t0 == 0 { wide.to_vec() } else { pick(leaf, QN, |i| self.leaf_path[i * 5 + t0 - 1] == self.leaf_path[first * 5 + t0 - 1]) };
            split(&pool, t0).map(|t| (t, pool))
        });
        if let Some((t, wide)) = focus.or_else(|| split(wide, 0).map(|t| (t, wide.to_vec()))) {
            let d = 2 * t + 2;
            let ww: Vec<f64> = wide.iter().map(|x| ((x.0 as f64 - best as f64) / self.temp).exp()).collect();
            let wsum: f64 = ww.iter().sum();
            let pw: Vec<f64> = ww.iter().map(|x| x / wsum).collect();
            let mut opts: Vec<(usize, f64)> = Vec::new(); // (その選択肢で一番点の高い葉, 確率の合計)
            for (x, q) in wide.iter().zip(&pw) {
                match opts.iter_mut().find(|y| self.leaf_path[y.0 * 5 + t] == self.leaf_path[x.1 * 5 + t]) {
                    Some(y) => y.1 += q,
                    None => opts.push((x.1, *q)),
                }
            }
            let options: Vec<Value> = opts
                .iter()
                .map(|&(leaf, q)| {
                    let mut v = json!({ "prefix": &self.code(leaf)[..d], "label": self.label(leaf, t), "code": self.code(leaf), "probabilityMass": q, "dutyRate": self.duty_rate(leaf) });
                    // 日本語は 2・4・6 桁の段だけ（6 桁の段で空なら、項の文）
                    if let Some(l) = ja_option_label(self.label_ja(leaf, t), if t == 2 { self.label_ja(leaf, 1) } else { "" }) {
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
    let guided = match v["questionMode"].as_str() {
        None | Some("guided") => m.attr_schema.is_some(),
        Some("prefix") => false,
        Some(x) => bail!("不明な questionMode: {x}"),
    };
    let mut asked_attrs = Vec::new();
    let mut attr_filters: Vec<(usize, Vec<u32>)> = Vec::new();
    if let Some(av) = v.get("attrs").filter(|x| !x.is_null()) {
        let obj = av.as_object().context("attrs は JSON オブジェクトである必要がある")?;
        if !obj.is_empty() {
            let schema = m.attr_schema.as_ref().context("この一式には属性表がない")?;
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
    let pool_size = if guided { m.attr_schema.as_ref().map_or(QN, |s| s.pool_size.max(QN)) } else { QN };
    let cal = if prefix.is_empty() { m.calib2.map_or(0, |c| c.0) } else { 0 }; // 確度の式が広い候補を使う一式では、その数まで取る
    let p = m.predict(&text, &lex, k, prefix.as_bytes(), &skip, &attr_filters, attr_mode, pool_size.max(cal));
    let head = &p.top[..k.min(p.top.len())]; // 応答に出すのは上位 k 件
    let wide = &p.top[..p.top.len().min(k.max(pool_size))]; // 質問は、広い候補から作る（件数は、calib2 の無い一式と同じ）
    let codes: Vec<&str> = head.iter().map(|&(_, i)| m.code(i)).collect();
    let mut o = json!({ "codes": codes, "scores": head.iter().map(|x| x.0).collect::<Vec<_>>(), "htsRelease": m.release });
    m.respond(head, wide, &p.top[..p.top.len().min(cal)], &p.leaf, prefix.len() / 2, &skip, p.ja, v["confirm"].as_bool().unwrap_or(false), guided, attr_mode, &asked_attrs, &mut o);
    if p.ja {
        o["reader"] = json!("ja"); // 2 つ目の層（日本語）で読んだ印。もとの層で読んだ応答には、この欄を足さない（前の版と同じ形のまま）
    }
    if debug {
        o["ids"] = json!(p.ids);
        o["bmx"] = json!(p.bmx);
        o["norm"] = json!(m.nfkc.lex_norm(&lex));
        o["path"] = json!(enc::path());
    }
    Ok(o.to_string())
}

// WebAssembly の口。呼び手の手順:
//   1. zb_alloc で場所を 2 つ取り、目録（zeiban.json）と一式（zeiban.bin）の中身を書く
//   2. zb_load（0 なら成功。一式の場所は、そのまま持ち続けるので、解放しない。目録の場所は zb_free で返してよい）
//   3. 1 件ごとに: 入力の JSON を zb_alloc した場所に書く → zb_classify（0 なら成功）→ zb_out_ptr・zb_out_len の場所から応答（失敗のときは理由の文）を読む → 入力の場所を zb_free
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
    /// man・bin は、zb_alloc で取って中身を書いた場所であること。bin は、このあと解放しないこと。
    #[no_mangle]
    pub unsafe extern "C" fn zb_load(man: *const u8, man_len: usize, bin: *const u8, bin_len: usize) -> i32 {
        let load = || -> Result<Model> {
            let man: Value = serde_json::from_slice(std::slice::from_raw_parts(man, man_len))?;
            Model::from_bundle(Bundle::from_parts(man, std::slice::from_raw_parts(bin, bin_len))?)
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
    /// req は、zb_alloc で取って入力の JSON（UTF-8）を書いた場所であること。
    #[no_mangle]
    pub unsafe extern "C" fn zb_classify(req: *const u8, len: usize, k: usize) -> i32 {
        let res = std::str::from_utf8(std::slice::from_raw_parts(req, len)).context("入力が UTF-8 でない").and_then(|line| answer(MODEL.as_mut().context("zb_load がまだ")?, line, k.max(1), false));
        let (code, s) = match res {
            Ok(s) => (0, s),
            Err(e) => (1, format!("{e:#}")),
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

#[cfg(not(target_arch = "wasm32"))]
fn run() -> Result<()> {
    let t0 = Instant::now();
    let mut args = std::env::args().skip(1);
    let dir = args.next().context("使い方: zeiban <一式のフォルダ> [k | debug | bench]")?;
    let mode = args.next().unwrap_or_default();
    let k = mode.parse().unwrap_or(5);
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
            Err(e) => writeln!(out, "{}", json!({ "error": format!("{e:#}") }))?,
        }
        out.flush()?;
    }
    if mode == "bench" {
        let mut items = Vec::with_capacity(reqs.len());
        for (text, lex) in &reqs {
            let t = Instant::now();
            let p = m.predict(text, lex, k, b"", &[], &[], AttrMode::WSoft, QN);
            items.push((p.ids.len(), t.elapsed().as_micros() as u64));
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
}
