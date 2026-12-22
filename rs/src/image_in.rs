// 画像の読み取り: 要求の base64 → 画像ファイルの中身（JPEG・PNG・WebP）→ 224 x 224 の RGB。
// 縮め方は学習のとき（Pillow の thumbnail((256, 256), BICUBIC) → resize((224, 224), BICUBIC)）と同じ手順にする。
use crate::vision::SIDE;
use anyhow::{bail, ensure, Context, Result};
use image::{metadata::Orientation, ColorType, ImageDecoder, ImageReader, Limits};
use std::io::Cursor;

const MAX_BYTES: usize = 20 << 20;
const MAX_PIXELS: u64 = 25_000_000;
const THUMB: usize = 256;

/// base64（標準・URL 用のどちらの文字でもよい）→ 中身。`data:image/jpeg;base64,` の頭・空白・改行・終わりの = は読み飛ばす
pub fn from_base64(s: &str) -> Result<Vec<u8>> {
    let s = match s.strip_prefix("data:") {
        Some(r) => r.split_once(";base64,").context("imageBase64: data: の形が base64 でない")?.1,
        None => s,
    };
    ensure!(s.len() / 4 * 3 <= MAX_BYTES + MAX_BYTES / 16, "画像が大きすぎる（上限 {} MB）", MAX_BYTES >> 20);
    let (mut out, mut acc, mut n, mut end) = (Vec::with_capacity(s.len() / 4 * 3 + 3), 0u32, 0u32, false);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b' ' | b'\r' | b'\n' | b'\t' => continue,
            b'=' => {
                end = true;
                continue;
            }
            _ => bail!("imageBase64 が base64 でない"),
        };
        ensure!(!end, "imageBase64 が base64 でない");
        acc = acc << 6 | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((acc >> n) as u8);
        }
    }
    ensure!(n < 6 && !out.is_empty(), "imageBase64 が base64 でない（途中で切れている）");
    ensure!(out.len() <= MAX_BYTES, "画像が大きすぎる（上限 {} MB）", MAX_BYTES >> 20);
    Ok(out)
}

struct Rgb {
    w: usize,
    h: usize,
    p: Vec<u8>,
}

/// 画像ファイルの中身 → 224 x 224 の RGB。向きの情報に従って回し、透明な部分は白にする
pub fn rgb224(bytes: &[u8]) -> Result<Vec<u8>> {
    // 画像の部品の中の異常（パニック）で、プロセスごと落ちないようにする
    match std::panic::catch_unwind(|| read(bytes)) {
        Ok(r) => r,
        Err(_) => bail!("画像が読めない"),
    }
}

// JPEG が終わりの印（EOI）まであるか。image は、途中で切れた JPEG の足りない分を灰色で埋めて読めたことにするので、先に確かめる。
// 区切りを頭からたどるので、中に入っている縮小画像の EOI や、終わりのあとに足された中身には惑わされない
fn jpeg_is_whole(b: &[u8]) -> bool {
    let mut i = 2;
    while i < b.len() {
        // 圧縮した中身（SOS のあと）では、次の区切りまで進む
        while i < b.len() && b[i] != 0xff {
            i += 1;
        }
        while i < b.len() && b[i] == 0xff {
            i += 1;
        }
        match b.get(i) {
            Some(0xd9) => return true,
            Some(0x00 | 0x01 | 0xd0..=0xd8) => i += 1,
            Some(_) if i + 2 < b.len() => i += 1 + u16::from_be_bytes([b[i + 1], b[i + 2]]) as usize,
            _ => return false,
        }
    }
    false
}

// WebP の区切り（RIFF のチャンク）b を頭からたどり、どれもファイルの中に収まり、中の絵の大きさが外側（frame）と同じかを見る。
// image-webp は、区切りに書いてある大きさの分だけ先にメモリを取り（4 GB と書いてあれば 4 GB）、中の絵の大きさは展開したあとに比べる。
// メモリを取れないと、パニックではなくプロセスごと落ちるので、渡す前に断る
fn webp_is_sound(b: &[u8], mut frame: Option<(u32, u32)>) -> bool {
    let u24 = |c: &[u8], i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], 0]) + 1;
    let mut rest = b;
    while let Some((head, r)) = rest.split_at_checked(8) {
        let n = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let Some((c, r)) = r.split_at_checked(n) else { return false };
        let size = match &head[..4] {
            b"VP8X" if n >= 10 => {
                frame = Some((u24(c, 4), u24(c, 7)));
                None
            }
            b"ANMF" if n >= 16 => {
                let f = (u24(c, 6), u24(c, 9));
                if !frame.is_some_and(|o| f.0 <= o.0 && f.1 <= o.1) || !webp_is_sound(&c[16..], Some(f)) {
                    return false;
                }
                None
            }
            b"VP8 " if n >= 10 => Some((u16::from_le_bytes([c[6], c[7]]) as u32 & 0x3fff, u16::from_le_bytes([c[8], c[9]]) as u32 & 0x3fff)),
            b"VP8L" if n >= 5 => {
                let v = u32::from_le_bytes([c[1], c[2], c[3], c[4]]);
                Some(((v & 0x3fff) + 1, (v >> 14 & 0x3fff) + 1))
            }
            b"VP8X" | b"ANMF" | b"VP8 " | b"VP8L" => return false,
            _ => None,
        };
        if size.is_some_and(|s| frame.is_some_and(|f| s != f)) {
            return false;
        }
        rest = r.get(n % 2..).unwrap_or(&[]);
    }
    true
}

fn read(bytes: &[u8]) -> Result<Vec<u8>> {
    ensure!(!bytes.starts_with(&[0xff, 0xd8]) || jpeg_is_whole(bytes), "画像が途中で切れている");
    if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        // RIFF の終わりより後ろに足された中身は見ない
        let end = (u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize).saturating_add(8).clamp(12, bytes.len());
        ensure!(webp_is_sound(&bytes[12..end], None), "画像が壊れている");
    }
    let mut dec = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?.into_decoder().context("画像が読めない（JPEG・PNG・WebP だけ）")?;
    let (w, h) = dec.dimensions();
    ensure!(w > 0 && h > 0, "画像の大きさが 0");
    ensure!(w as u64 * h as u64 <= MAX_PIXELS, "画像の画素が多すぎる（{w} x {h}。上限 {} 万画素）", MAX_PIXELS / 10_000);
    let mut lim = Limits::default();
    lim.max_alloc = Some(MAX_PIXELS * 8 + (64 << 20));
    dec.set_limits(lim)?;
    let turn = dec.orientation().unwrap_or(Orientation::NoTransforms).to_exif();
    let color = dec.color_type();
    let mut p = vec![0u8; usize::try_from(dec.total_bytes())?];
    dec.read_image(&mut p).context("画像が読めない")?;
    let p = to_rgb(p, color)?;
    // 縮めてから回す（縦横が入れ替わるだけで、結果は回してから縮めるのと同じ）
    let t = oriented(thumbnail(Rgb { w: w as usize, h: h as usize, p }), turn);
    Ok(resize(&t, SIDE, SIDE, t.w as f64, t.h as f64).p)
}

// 画素の並び → RGB。16 ビットは 8 ビットに丸め、白黒は 3 色に広げ、透明な部分は白にする
// （image の DynamicImage の変換は、色の変換の大きな部品を引き込むので使わない）
fn to_rgb(p: Vec<u8>, color: ColorType) -> Result<Vec<u8>> {
    let (gray, alpha, wide) = match color {
        ColorType::Rgb8 => return Ok(p),
        ColorType::Rgba8 => (false, true, false),
        ColorType::L8 => (true, false, false),
        ColorType::La8 => (true, true, false),
        ColorType::Rgb16 => (false, false, true),
        ColorType::Rgba16 => (false, true, true),
        ColorType::L16 => (true, false, true),
        ColorType::La16 => (true, true, true),
        c => bail!("この色の形の画像は読めない（{c:?}）"),
    };
    let n = if gray { 1 } else { 3 } + alpha as usize;
    let at = |c: &[u8], i: usize| if wide { (u16::from_ne_bytes([c[2 * i], c[2 * i + 1]]) as u32 + 128) / 257 } else { c[i] as u32 };
    let mut out = Vec::with_capacity(p.len() / color.bytes_per_pixel() as usize * 3);
    for c in p.chunks_exact(color.bytes_per_pixel() as usize) {
        let a = if alpha { at(c, n - 1) } else { 255 };
        out.extend([0, 1, 2].map(|i| ((at(c, if gray { 0 } else { i }) * a + 255 * (255 - a) + 127) / 255) as u8));
    }
    Ok(out)
}

// EXIF の向き（1〜8）に従って回す・裏返す
fn oriented(im: Rgb, turn: u8) -> Rgb {
    if turn <= 1 {
        return im;
    }
    let (w, h) = if turn >= 5 { (im.h, im.w) } else { (im.w, im.h) };
    let (r, b) = (im.w - 1, im.h - 1);
    let mut p = Vec::with_capacity(im.p.len());
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = match turn {
                2 => (r - x, y),
                3 => (r - x, b - y),
                4 => (x, b - y),
                5 => (y, x),
                6 => (y, b - x),
                7 => (r - y, b - x),
                _ => (r - y, x),
            };
            p.extend_from_slice(&im.p[(sy * im.w + sx) * 3..][..3]);
        }
    }
    Rgb { w, h, p }
}

// Pillow の Image.thumbnail((256, 256), BICUBIC, reducing_gap=2.0)
fn thumbnail(im: Rgb) -> Rgb {
    if im.w <= THUMB && im.h <= THUMB {
        return im;
    }
    let (w, h, m) = (im.w as f64, im.h as f64, THUMB as f64);
    let aspect = w / h;
    // 縦横比がいちばん近くなる整数（切り捨てか切り上げ。同点は切り捨て）
    let near = |x: f64, d: &dyn Fn(f64) -> f64| if d(x.ceil()) < d(x.floor()) { x.ceil() } else { x.floor() }.max(1.0) as usize;
    let (tw, th) = if 1.0 >= aspect {
        (near(m * aspect, &|n| (aspect - n / m).abs()), THUMB)
    } else {
        (THUMB, near(m / aspect, &|n| if n == 0.0 { 0.0 } else { (aspect - m / n).abs() }))
    };
    // 2 倍より細かい分は、先に整数倍の平均で縮める
    let f = |a: usize, b: usize| ((a as f64 / b as f64 / 2.0) as usize).max(1);
    let (fx, fy) = (f(im.w, tw), f(im.h, th));
    if fx > 1 || fy > 1 {
        let r = reduce(&im, fx, fy);
        return resize(&r, tw, th, w / fx as f64, h / fy as f64);
    }
    resize(&im, tw, th, w, h)
}

// fx x fy 個ごとの平均（端の余りは、ある分だけの平均）
fn reduce(im: &Rgb, fx: usize, fy: usize) -> Rgb {
    let (w, h) = (im.w.div_ceil(fx), im.h.div_ceil(fy));
    let mut p = Vec::with_capacity(w * h * 3);
    let mut sum = vec![0u32; w * 3];
    for rows in im.p.chunks(im.w * 3 * fy) {
        sum.fill(0);
        for r in rows.chunks_exact(im.w * 3) {
            for (s, b) in sum.chunks_exact_mut(3).zip(r.chunks(fx * 3)) {
                for c in b.chunks_exact(3) {
                    s.iter_mut().zip(c).for_each(|(s, c)| *s += *c as u32);
                }
            }
        }
        let ny = rows.len() / (im.w * 3);
        for (i, s) in sum.iter().enumerate() {
            let n = ((im.w - i / 3 * fx).min(fx) * ny) as u32;
            p.push(((s + n / 2) / n) as u8);
        }
    }
    Rgb { w, h, p }
}

// 双三次（a = -0.5）。縮めるときは、範囲を倍率の分だけ広げる。先に横、次に縦（間も 8 ビットに丸める。Pillow と同じ）。
// もとの (0, 0)..(bw, bh) の範囲を w x h にする
fn resize(im: &Rgb, w: usize, h: usize, bw: f64, bh: f64) -> Rgb {
    let x = Rgb { w, h: im.h, p: if w == im.w && bw == w as f64 { im.p.clone() } else { pass(&im.p, im.w, 3, im.h, im.w * 3, w, bw) } };
    let p = if h == im.h && bh == h as f64 { x.p } else { pass(&x.p, x.h, x.w * 3, 1, 0, h, bh) };
    Rgb { w, h, p }
}

// 並び p の、間が step の n 個 → m 個。横: 1 画素（3 色）ずつ・行ごと。縦: 1 行（step 個）ずつ
#[allow(clippy::too_many_arguments)]
fn pass(p: &[u8], n: usize, step: usize, lines: usize, stride: usize, m: usize, span: f64) -> Vec<u8> {
    let scale = span / m as f64;
    let fs = scale.max(1.0);
    let cubic = |x: f64| {
        let x = x.abs();
        if x < 1.0 {
            (1.5 * x - 2.5) * x * x + 1.0
        } else if x < 2.0 {
            ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
        } else {
            0.0
        }
    };
    let coef: Vec<(usize, Vec<f32>)> = (0..m)
        .map(|i| {
            let c = (i as f64 + 0.5) * scale;
            let lo = ((c - 2.0 * fs + 0.5) as isize).max(0) as usize;
            let hi = ((c + 2.0 * fs + 0.5) as usize).min(n);
            let w: Vec<f64> = (lo..hi).map(|j| cubic((j as f64 + 0.5 - c) / fs)).collect();
            let s: f64 = w.iter().sum();
            (lo, w.iter().map(|x| (x / s) as f32).collect())
        })
        .collect();
    let mut out = Vec::with_capacity(lines * m * step);
    let mut acc = vec![0f32; step];
    for l in 0..lines {
        let line = &p[l * stride..];
        for (lo, w) in &coef {
            acc.fill(0.5);
            for (j, k) in w.iter().enumerate() {
                let src = &line[(lo + j) * step..][..step];
                acc.iter_mut().zip(src).for_each(|(a, s)| *a += k * *s as f32);
            }
            out.extend(acc.iter().map(|a| *a as u8)); // 負は 0、255 を超えれば 255
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb as Px, Rgba};

    fn sample(w: usize, h: usize) -> Rgb {
        let p = (0..w * h).flat_map(|i| { let (x, y) = (i % w, i / w); [((x * 7 + y * 3) % 256) as u8, ((x * x / 50 + y) % 256) as u8, if (x / 9 ^ y / 7) & 1 == 1 { 220 } else { 20 }] }).collect();
        Rgb { w, h, p }
    }

    fn file(im: &DynamicImage, f: ImageFormat) -> Vec<u8> {
        let mut b = Cursor::new(Vec::new());
        im.write_to(&mut b, f).unwrap();
        b.into_inner()
    }

    fn png(im: Rgb) -> Vec<u8> {
        file(&DynamicImage::ImageRgb8(ImageBuffer::from_raw(im.w as u32, im.h as u32, im.p).unwrap()), ImageFormat::Png)
    }

    // 期待値は Pillow 12.1.1（thumbnail((256, 256), BICUBIC) → resize((224, 224), BICUBIC)）の、下の 6 か所の値
    #[test]
    fn test_resize_matches_pillow() {
        let at = [(0, 0), (223, 223), (5, 100), (111, 112), (200, 17), (60, 199)];
        for (w, h, size, want) in [
            (640, 480, (256, 192), [[9, 1, 20], [18, 170, 77], [251, 219, 212], [132, 223, 235], [14, 205, 0], [184, 137, 99]]),
            (1500, 1100, (256, 188), [[27, 3, 16], [195, 137, 65], [208, 12, 99], [220, 148, 120], [184, 117, 137], [139, 155, 121]]),
            (90, 60, (90, 60), [[0, 0, 20], [33, 217, 220], [91, 26, 230], [143, 69, 71], [61, 132, 27], [70, 64, 220]]),
            (4000, 10, (256, 1), [[82, 6, 113], [93, 120, 120], [155, 203, 120], [127, 128, 120], [128, 134, 118], [143, 139, 122]]),
            (300, 2100, (37, 256), [[34, 5, 73], [164, 133, 141], [56, 174, 122], [108, 226, 108], [60, 87, 120], [77, 216, 121]]),
        ] {
            let t = thumbnail(sample(w, h));
            assert_eq!((t.w, t.h), size, "{w} x {h}");
            let got = rgb224(&png(sample(w, h))).unwrap();
            assert_eq!(got.len(), 224 * 224 * 3);
            for ((x, y), v) in at.iter().zip(want) {
                for (c, v) in v.iter().enumerate() {
                    let g = got[(y * 224 + x) * 3 + c] as i32;
                    assert!((g - v).abs() <= 2, "{w} x {h} ({x}, {y}) {c}: {g} ≠ {v}");
                }
            }
        }
    }

    #[test]
    fn test_alpha_becomes_white_and_16_bit_is_read() {
        let a: ImageBuffer<Rgba<u8>, _> = ImageBuffer::from_fn(300, 200, |x, _| if x < 150 { Rgba([10, 20, 30, 0]) } else { Rgba([10, 20, 30, 255]) });
        for f in [ImageFormat::Png, ImageFormat::WebP] {
            let p = rgb224(&file(&DynamicImage::ImageRgba8(a.clone()), f)).unwrap();
            assert_eq!((&p[..3], &p[223 * 3..224 * 3]), (&[255u8, 255, 255][..], &[10u8, 20, 30][..]), "{f:?}");
        }
        let d: ImageBuffer<Px<u16>, _> = ImageBuffer::from_pixel(40, 40, Px([65535, 0, 32896]));
        assert_eq!(rgb224(&file(&DynamicImage::ImageRgb16(d), ImageFormat::Png)).unwrap()[..3], [255, 0, 128]);
        let g: ImageBuffer<image::Luma<u8>, _> = ImageBuffer::from_pixel(40, 40, image::Luma([77]));
        assert_eq!(rgb224(&file(&DynamicImage::ImageLuma8(g), ImageFormat::Jpeg)).unwrap()[..3], [77, 77, 77]);
    }

    // 向き 6（右に 90 度回して見る）の JPEG: 左が赤・右が青の横長 → 上が赤・下が青
    #[test]
    fn test_exif_orientation() {
        let a: ImageBuffer<Px<u8>, _> = ImageBuffer::from_fn(320, 160, |x, _| if x < 160 { Px([250, 0, 0]) } else { Px([0, 0, 250]) });
        let j = file(&DynamicImage::ImageRgb8(a), ImageFormat::Jpeg);
        let exif = [&b"\xff\xe1\x00\x22Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0"[..]].concat();
        let p = rgb224(&[&j[..2], &exif, &j[2..]].concat()).unwrap();
        let px = |x: usize, y: usize| (p[(y * 224 + x) * 3] > 200, p[(y * 224 + x) * 3 + 2] > 200);
        assert_eq!([px(5, 5), px(218, 5), px(5, 218), px(218, 218)], [(true, false), (true, false), (false, true), (false, true)]);
    }

    #[test]
    fn test_all_orientations_match_the_image_crate() {
        for turn in 1..=8u8 {
            let s = sample(7, 4);
            let mut d = DynamicImage::ImageRgb8(ImageBuffer::from_raw(7, 4, s.p.clone()).unwrap());
            d.apply_orientation(Orientation::from_exif(turn).unwrap());
            let o = oriented(s, turn);
            assert_eq!((o.w as u32, o.h as u32, o.p), (d.width(), d.height(), d.into_rgb8().into_raw()), "向き {turn}");
        }
    }

    #[test]
    fn test_broken_images_are_errors() {
        let p = png(sample(400, 300));
        assert!(rgb224(&p[..p.len() / 2]).is_err() && rgb224(&p[..20]).is_err() && rgb224(b"").is_err() && rgb224(b"GIF89a\x01\0\x01\0\0\0\0").is_err());
        let mut big = p.clone();
        big[16..24].copy_from_slice(&[0, 0, 0x40, 0, 0, 0, 0x40, 0]); // 16,384 x 16,384 と偽る（検査の和が合わなくても、大きさで断る前に読まない）
        assert!(rgb224(&big).is_err());
        // 途中で切れた JPEG は、灰色で埋めずにエラーにする。終わりのあとの余分と、中の縮小画像（EXIF）の EOI は気にしない
        let j = file(&image::load_from_memory(&p).unwrap(), ImageFormat::Jpeg);
        for n in [j.len() / 50, j.len() / 2, j.len() - 2] {
            assert!(rgb224(&j[..n]).is_err(), "{n} / {}", j.len());
        }
        assert_eq!(rgb224(&[&j[..], b"trailer"].concat()).unwrap(), rgb224(&j).unwrap());
        let thumb = [&j[..2], b"\xff\xe1\x00\x08\xff\xd8\xff\xd9ab", &j[2..]].concat();
        assert!(rgb224(&thumb).is_ok() && rgb224(&thumb[..thumb.len() / 2]).is_err());
        // 細工した WebP: 中の区切りの大きさがファイルより大きい（4 GB を取りに行かせる）・外側と中の絵の大きさが違う（画素の上限を抜ける）
        let vp8 = file(&DynamicImage::ImageRgb8(ImageBuffer::from_pixel(64, 48, Px([9, 9, 9]))), ImageFormat::WebP);
        let vp8 = &vp8[12..];
        let chunk = |t: &[u8], d: &[u8]| [t, &(d.len() as u32).to_le_bytes(), d].concat();
        let riff = |c: &[u8]| [b"RIFF", &(c.len() as u32 + 4).to_le_bytes()[..], b"WEBP", c].concat();
        let head = |flags: u8, w: u8, h: u8| chunk(b"VP8X", &[flags, 0, 0, 0, w - 1, 0, 0, h - 1, 0, 0]);
        assert!(rgb224(&riff(&[&head(0, 64, 48)[..], vp8].concat())).is_ok());
        assert!(rgb224(&riff(&[&head(0, 16, 16)[..], vp8].concat())).unwrap_err().to_string().contains("壊れている"));
        let huge = [&head(8, 64, 48)[..], vp8, b"EXIF\xf0\xff\xff\xffabcd"].concat();
        assert!(rgb224(&riff(&huge)).unwrap_err().to_string().contains("壊れている"));
        let frame = |w: u8, h: u8| chunk(b"ANMF", &[&[0, 0, 0, 0, 0, 0, w - 1, 0, 0, h - 1, 0, 0, 100, 0, 0, 0][..], vp8].concat());
        let anim = |w: u8, h: u8| riff(&[&head(2, 64, 48)[..], &chunk(b"ANIM", &[0; 6]), &frame(w, h)].concat());
        assert!(rgb224(&anim(64, 48)).is_ok());
        for (w, h) in [(8, 8), (65, 48)] {
            assert!(rgb224(&anim(w, h)).unwrap_err().to_string().contains("壊れている"));
        }
        // 途中の 1 バイトを壊しても落ちない（読めることも、エラーになることもある）
        let w = file(&image::load_from_memory(&p).unwrap(), ImageFormat::WebP);
        for f in [&p, &j, &w] {
            for i in (0..f.len()).step_by(f.len() / 60 + 1) {
                let mut b = f.to_vec();
                b[i] ^= 0x5a;
                let _ = rgb224(&b);
                let _ = rgb224(&f[..i]);
            }
        }
    }

    #[test]
    fn test_base64() {
        for s in ["AAEC/f7/", "data:image/png;base64,AAEC/f7/", "AAEC\r\n_f7_", " AAEC/f7/ "] {
            assert_eq!(from_base64(s).unwrap(), [0, 1, 2, 253, 254, 255], "{s}");
        }
        assert_eq!((from_base64("AAE=").unwrap(), from_base64("AA==").unwrap(), from_base64("AAE").unwrap()), (vec![0, 1], vec![0], vec![0, 1]));
        for s in ["", "A", "AA*A", "AA=A", "https://example.com/a.jpg", "/etc/hostname.jpg", "data:image/png,AAEC", "data:image/png;base64,"] {
            assert!(from_base64(s).is_err(), "{s}");
        }
        assert!(from_base64(&"A".repeat(30 << 20)).is_err());
    }
}
