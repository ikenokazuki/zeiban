"""ctx4: 前に読んだ値を見て割り当てを切り替える ANS（表の作り方は hts/ans4.py と同じ）で、3 種類の区画を縮める。どれも無劣化。

near4  番号のベクトルの表（node4・w.node4）。1 行ずつ、それより前の行のうちいちばん似た行を選び、その行の同じ位置の値を見て書く（似た品目の行は、7〜8 割の値が同じ）。
near8  1 バイトの番号のベクトルの表（node）。1 行ずつ、それより前のいちばん似た行（離れていれば 0 だけの行）との差を、上の 16 通りと、そのままの下の何ビットかに分けて書く。
post4  語の索引（bmx.post）。1 件を「前の文書の番号との差」と「回数」の 2 つの番号にし、差は前の 2 件の差、回数は前の回数と今の差を見て書く。
splits 語の区切りの決まり（g.tok.merge）。決まりは「つないでできる語の、2 つへの分け方の全部」なので、語ごとに、左がいちばん長い分け方だけを書く。

near4・near8・post4 の並び: 頭の長さ（u32）、始めの状態（u16）、頭（zlib）、流れ。流れは 1 本で、ビットは下から書く。読み終えたときの状態は 0。
頭の終わりは割り当て（番号 16 個ずつの u16 LE。合計 2048 か、使わない場合は全部 0。下の位のバイト、上の位のバイトの順）。near4 では、その前に、行ごとの
「何行前を見るか」（u16。下の位、上の位の順。始めの行だけ 0 = 0 だけの行を見る）と、似方の組（u8）が入る。near8 も同じで、0 はどの行にもあり、
組は「下のビットの数 × 13 ＋ 似方の組」。下のビットは、その値の番号のすぐあとに入る。
読み手は rs/src/ctx4.rs と py/zeiban.py。`python hts/ctx4.py` で自己試験。
"""
import struct
import zlib

import numpy as np

try:
    import ans4
except ImportError:                         # 包み（hts.ctx4）として読んだとき
    from hts import ans4
L, R = ans4.L, ans4.R

CUT = 2 ** np.array([-3.5, -2.5, -1.8, -1.2, -.6, 0, .6, 1.2, 1.8, 2.5, 3.2, 4])          # near4 の似方の組の境（値の差の 2 乗の、行の平均）
NEAR = len(CUT) + 1                         # 組の数（near4 の場合の数は 組 × 見る行の値 16、near8 は 下のビットの数 0〜5 × 組）
GAP, TF = 17 * 17, 17 * 16                  # post4 の場合の数: 差（前の差・その前の差）、回数（前の回数・今の差）。16 は「その語の始め」


def planes(a) -> bytes:
    """u16 の並び → 下の位のバイトの並び、上の位のバイトの並び"""
    return np.asarray(a).astype('<u2').reshape(-1).view(np.uint8).reshape(-1, 2).T.tobytes()


def bits(n, v) -> bytes:
    """i 番めの数 v[i] を n[i] ビットで、前から順に、下から書いた並び"""
    n = np.asarray(n, np.int64)
    at = np.cumsum(n) - n
    out = np.zeros(int(n.sum()), np.uint8)
    for b in range(int(n.max(initial=0))):
        m = n > b
        out[at[m] + b] = v[m] >> b & 1
    return np.packbits(out, bitorder='little').tobytes()


def code(ctx, sym, n_ctx: int) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """番号 sym（0〜15）を、場合 ctx ごとの割り当てで書く → (割り当て, 始めの状態, 番号ごとのビット数, ビットの中身)。うしろから 1 つずつ進める。"""
    key = np.asarray(ctx, np.int64) * 16 + sym
    freq = np.bincount(key, minlength=n_ctx * 16).reshape(n_ctx, 16)
    q = np.stack([ans4.counts(f) if f.any() else f for f in freq])
    enc = {}
    for c in np.flatnonzero(freq.any(1)):
        t = ans4.table(q[c])[0]
        for s in np.flatnonzero(q[c]):
            enc[int(c) * 16 + int(s)] = (np.flatnonzero(t == s).tolist(), int(q[c, s]), R - int(q[c, s]).bit_length() + 1)
    n, v, x = np.zeros(len(key), np.int64), np.zeros(len(key), np.int64), 0
    ln, lv = n.tolist(), v.tolist()
    for i, k in zip(range(len(key) - 1, -1, -1), key[::-1].tolist()):
        at, m, b = enc[k]
        x += L
        if x >> b < m:
            b -= 1
        ln[i], lv[i], x = b, x & (1 << b) - 1, at[(x >> b) - m]
    return q, x, np.array(ln, np.int64), np.array(lv, np.int64)


def close(side: bytes, q, x: int, body: bytes) -> bytes:
    z = zlib.compress(side + planes(q), 9)
    return struct.pack('<IH', len(z), x) + z + body


def nearest(v: np.ndarray) -> np.ndarray:
    """行ごとに、それより前の行のうち、差の 2 乗がいちばん小さい行（同じなら近いほう）の番号。始めの行の分は使わない"""
    n, f = len(v), v.astype(np.float32)
    assert 0 < n < 1 << 16
    ss = (f * f).sum(1)
    ref = np.zeros(n, np.int64)
    for lo in range(0, n, 256):
        hi = min(lo + 256, n)
        d = ss[lo:hi, None] + ss[:hi] - 2 * (f[lo:hi] @ f[:hi].T)
        d[np.arange(lo, hi)[:, None] <= np.arange(hi)] = np.inf
        ref[lo:hi] = hi - 1 - d[:, ::-1].argmin(1)
    return ref


def near8(a: np.ndarray) -> bytes:
    """int8 [行, 幅] → 縮めた並び"""
    v = a.astype(np.int64)
    n, w = v.shape
    ref = nearest(v)
    see = v[ref]
    far = (v * v).sum(1) <= ((v - see) ** 2).sum(1)
    far[0] = True
    see[far] = 0
    d, s = v - see, np.zeros(n, np.int64)
    while (big := ((h := d >> s[:, None]) > 7).any(1) | (h < -8).any(1)).any():          # 上の桁が −8〜7 に入る、いちばん少ない下のビットの数
        s += big
    c = s * NEAR + np.digitize((d * d).mean(1) / 4.0 ** s, CUT)
    q, x, nb, val = code(np.repeat(c, w), h.reshape(-1) + 8, NEAR * 6)
    low = np.repeat(s, w)
    return close(planes(np.where(far, 0, np.arange(n) - ref)) + c.astype(np.uint8).tobytes(), q, x, bits(np.stack([nb, low], 1).reshape(-1), np.stack([val, d.reshape(-1) & (1 << low) - 1], 1).reshape(-1)))


def near4(a: np.ndarray) -> bytes:
    """uint8 [行, 幅]（1 バイトに値 2 つ。下の 4 ビットが先）→ 縮めた並び"""
    v = np.stack([a & 15, a >> 4], -1).reshape(len(a), -1)
    n, w = v.shape
    ref = nearest(v)
    see = v[ref]
    see[0] = 0                              # 始めの行には、見る行が無い（0 だけの行を見たことにする）
    ref[0] = 0
    cls = np.digitize(((v.astype(np.int64) - see) ** 2).mean(1), CUT)
    q, x, nb, val = code((cls[:, None] * 16 + see).reshape(-1), v.reshape(-1), NEAR * 16)
    return close(planes(np.arange(n) - ref) + cls.astype(np.uint8).tobytes(), q, x, bits(nb, val))


def sym16(x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1〜32,767 → (番号 0〜15、残りのビット数、残り)。1〜3 はそのまま、4 からは桁の大きさ"""
    b = np.floor(np.log2(np.maximum(x, 1))).astype(np.int64)
    big = x > 3
    return np.where(big, b + 1, x - 1), np.where(big, b, 0), np.where(big, x - (1 << b), 0)


def post4(ptr, doc, tf) -> bytes | None:
    """もとの索引（語ごとの始まり・文書の番号・回数）→ 縮めた並び。1〜32,767 に入らない差か回数があれば None。読み手は pack_core.postings の並びに戻す（語の終わりは bmx.ptr で分かる）"""
    ptr, doc, tf = (np.asarray(x).astype(np.int64) for x in (ptr, doc, tf))
    first = np.zeros(len(doc) + 1, bool)
    first[ptr[:-1]] = True
    first = first[:-1]
    gap = np.where(first, doc + 1, np.diff(doc, prepend=0))
    if len(doc) and not (min(gap.min(), tf.min()) > 0 and max(gap.max(), tf.max()) < 1 << 15):
        return None
    (g, gn, gv), (t, tn, tv) = sym16(gap), sym16(tf)
    back = lambda x, k: np.concatenate([np.full(k, 16), x[:-k]])[:len(x)]
    second = first | np.concatenate([[False], first[:-1]])[:len(first)]
    g1, g2, t1 = np.where(first, 16, back(g, 1)), np.where(second, 16, back(g, 2)), np.where(first, 16, back(t, 1))
    q, x, nb, val = code(np.stack([g1 * 17 + g2, GAP + t1 * 16 + g], 1).reshape(-1), np.stack([g, t], 1).reshape(-1), GAP + TF)
    n = np.stack([nb[0::2], gn, nb[1::2], tn], 1).reshape(-1)
    return close(b'', q, x, bits(n, np.stack([val[0::2], gv, val[1::2], tv], 1).reshape(-1)))


def splits(merge, chars) -> bytes | None:
    """決まり [数][4]（左・右・順位・つないだ語。左、右の小さい順）→ 縮めた並び。決まりが「語の順に、左が長い順の、分け方の全部」でなければ None"""
    m = np.asarray(merge).astype(np.int64)
    by = m[np.argsort(m[:, 2])]
    ids = np.unique(m[:, 3])
    if not len(m) or ids[-1] - ids[0] + 1 != len(ids) or m[:, [0, 1, 3]].max() >= 1 << 16 or (np.diff(by[:, 3]) < 0).any():
        return None
    head = by[np.concatenate([[True], np.diff(by[:, 3]) > 0])]
    z = zlib.compress(struct.pack('<H', ids[0]) + planes(head[:, 0]) + planes(head[:, 1]), 9)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'py'))
    from zeiban import read_splits
    try:
        return z if np.array_equal(read_splits(z, np.asarray(chars), len(m)), m) else None
    except ValueError:
        return None


def toy():
    """試験用の、似た行のある表・語の索引・語の区切りの決まり（rs/src/ctx4.rs の試験の見本も、これから作る）"""
    r = np.random.default_rng(5)
    v = np.clip(np.round(r.normal(8, 2.4, (5, 16))), 1, 15).astype(np.uint8)[r.integers(5, size=20)]
    v = np.where(r.random(v.shape) < .2, np.clip(v + r.integers(-2, 3, v.shape), 0, 15), v).astype(np.uint8)
    n = np.array([0, 1, 30, 0, 7, 60, 0])
    doc, tf = np.concatenate([np.sort(r.choice(20000 if k < 100 else 400, k, replace=False)) for k in n]), r.geometric(.5, n.sum())
    doc[0], tf[[0, 3, 9]] = 19999, [70000 & 32767, 255, 256]
    text = {i: c for i, c in enumerate('abc▁馬')} | {10 + i: s for i, s in enumerate(['ab', 'aba', 'ba', 'bab', '▁a', 'abab', '馬▁a', '▁ab', 'aa'])}
    ids = {s: i for i, s in text.items()}
    m = [(ids[s[:k]], ids[s[k:]], c) for c, s in text.items() for k in range(len(s) - 1, 0, -1) if s[:k] in ids and s[k:] in ids]
    merge = np.array(sorted((a, b, i, c) for i, (a, b, c) in enumerate(m)), np.uint32)
    return v[:, 0::2] | v[:, 1::2] << 4, np.concatenate([[0], np.cumsum(n)]).astype(np.uint32), doc.astype(np.uint16), tf, merge, np.array(sorted((ord(s), i) for i, s in text.items() if len(s) == 1), np.uint32)


def wide(a) -> np.ndarray:
    """near8 の試験用: near4 の試験の表を 1 バイトの番号に広げて、細かい違いを足したもの"""
    v = (np.stack([a & 15, a >> 4], -1).reshape(len(a), -1).astype(np.int64) - 8) * 12
    return (v + np.random.default_rng(6).integers(-3, 4, v.shape)).clip(-127, 127).astype(np.int8)


def demo() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'py'))
    import zeiban as Z
    from pack_core import postings
    a, ptr, doc, tf, merge, chars = toy()
    big = np.flatnonzero(tf > 255)
    at, post = postings(ptr, doc, np.where(tf > 255, 0, tf), np.stack([big, tf[big]], 1))
    v = wide(a)
    z = near4(a), post4(ptr, doc, tf), splits(merge, chars), near8(v)
    many = np.flatnonzero(np.bincount(merge[:, 3])[merge[:, 3]] > 1)[0]         # 分け方が 2 つ以上ある語の、決まりの 1 つ
    read = lambda x, y, s, t: (Z.read_near4(x, a.shape), Z.read_post4(y, at, len(post)), Z.read_splits(s, chars, len(merge)), Z.read_near8(t, v.shape))
    assert all(np.array_equal(x, y) for x, y in zip(read(*z), (a, post, merge, v)))
    assert near4(np.zeros((1, 4), np.uint8)) and np.array_equal(Z.read_near8(near8(e := np.array([[-128, 127, 0, 5], [127, -128, 1, 5]], np.int8)), e.shape), e) and splits(np.delete(merge, many, 0), chars) is None and splits(merge[::-1], chars) is None
    r, bad = np.random.default_rng(0), 0
    for _ in range(300):                    # 壊れた中身は、ValueError か zlib.error で止まるか、違う値になる（ほかの落ち方をしない）
        x = [bytearray(y) for y in z]
        for y in x:
            y[int(r.integers(len(y)))] ^= 1 << int(r.integers(8))
        for f in (lambda: Z.read_near4(x[0], a.shape), lambda: Z.read_post4(x[1], at, len(post)), lambda: Z.read_splits(x[2], chars, len(merge)), lambda: Z.read_near8(x[3], v.shape)):
            try:
                f()
            except (ValueError, zlib.error):
                bad += 1
    assert bad > 800, bad
    print('ctx4 demo ok', [len(x) for x in z], '壊れた中身で止まった', bad, '/ 1200')
    if sys.argv[1:] == ['rust']:            # rs/src/ctx4.rs の試験の見本（縮めた並びの 16 進と、戻した並びの大きさ・CRC）
        for x, y in zip(z, (a, post, merge, v)):
            print(x.hex(), y.nbytes, zlib.crc32(y.tobytes()))
        print(at.tolist(), chars.reshape(-1).tolist(), len(a))


if __name__ == '__main__':
    demo()
