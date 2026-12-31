"""ans4: 4 ビットの番号の並びの無劣化の圧縮。表で引く ANS（tANS。zstd の FSE と同じ考え）で、番号 1 つあたりの長さが、ほぼ理論の下限になる（huff8 は端数のぶん 1〜2% 長い）。

並び: 番号 0〜15 の割り当て（u16 LE が 16 個。合計 2048）、流れごとの（始めの状態 u16、バイト数 u16）、流れの全部。
もとのバイトの並びは、下の 4 ビット・上の 4 ビットの順に番号 2 つ。番号 16,384 個（8 KB）ごとに 1 本の流れにする（最後は短くてもよい）。ビットは下から書く。
流れを読み終えたときの状態は、必ず 0（壊れていないかの確かめに使う）。
読み手は rs/src/ans.rs と py/zeiban.py。`python hts/ans4.py` で自己試験。
"""
import struct

import numpy as np

R = 11                       # 状態の数は 2^R
L = 1 << R
LANE = 1 << 13               # 流れ 1 本ぶんの、もとのバイト数


def counts(freq) -> np.ndarray:
    """出現の数 → 合計 2^R の割り当て（出る番号は 1 以上。合計の長さがいちばん短くなるように、1 つずつ足し引きする）。"""
    f = np.asarray(freq, float)
    q = np.where(f > 0, np.maximum(1, np.floor(f / f.sum() * L)), 0).astype(np.int64)
    while d := L - int(q.sum()):
        with np.errstate(divide='ignore', invalid='ignore'):
            cost = f * np.log2((q + 1) / q) if d > 0 else np.where(q > 1, -f * np.log2(q / (q - 1)), -np.inf)
        q[int(np.argmax(np.where(q > 0, cost, -np.inf)))] += 1 if d > 0 else -1
    return q


def table(q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """割り当て → 状態ごとの（番号、読むビット数、次の状態の元）。"""
    sym = np.empty(L, np.int64)
    sym[np.arange(L) * ((L >> 1) + (L >> 3) + 3) % L] = np.repeat(np.arange(16), q)
    n = np.empty(L, np.int64)
    for s in np.flatnonzero(q):
        n[sym == s] = q[s] + np.arange(q[s])
    nb = R - np.floor(np.log2(n)).astype(np.int64)
    return sym, nb, (n << nb) - L


def encode_many(raws) -> list[bytes]:
    """もとの並びごとに 1 つずつ、割り当てを数えて書く。全部の流れを同時に、うしろから 1 つずつ進める。"""
    qs, heads, lane = [], [], []
    for t, raw in enumerate(raws):
        a = np.frombuffer(raw, np.uint8)
        q = counts(np.bincount(np.concatenate([a & 15, a >> 4]), minlength=16)) if a.size else np.zeros(16, np.int64)
        qs.append(q)
        heads.append(q.astype('<u2').tobytes())
        lane += [(t, a[i:i + LANE]) for i in range(0, a.size, LANE)]
    if not lane:
        return heads
    lane = [(k, t, np.stack([b & 15, b >> 4], 1).reshape(-1)) for k, (t, b) in enumerate(lane)]
    order = sorted(lane, key=lambda x: -len(x[2]))                  # 長い流れから（短い流れは、うしろの番号の間は休む）
    Q = np.stack(qs)
    m = R - np.floor(np.log2(np.maximum(Q, 1))).astype(np.int64)
    cum = np.cumsum(Q, 1) - Q
    where = np.stack([np.argsort(table(q)[0], kind='stable') if q.sum() else np.zeros(L, np.int64) for q in qs])
    size = np.array([len(x[2]) for x in order])
    D = np.zeros((len(order), size[0]), np.uint8)
    for k, x in enumerate(order):
        D[k, :len(x[2])] = x[2]
    tid = np.array([x[1] for x in order])
    val, nbit, X = np.zeros(D.shape, np.uint16), np.zeros(D.shape, np.uint8), np.full(len(order), L)
    for j in range(size[0] - 1, -1, -1):
        n = np.searchsorted(-size, -j, side='left')
        t, s, x = tid[:n], D[:n, j], X[:n]
        q, b = Q[t, s], m[t, s]
        b = b - (x >> b < q)
        val[:n, j], nbit[:n, j] = x & (1 << b) - 1, b
        X[:n] = L + where[t, cum[t, s] + (x >> b) - q]
    done = {}
    for k, x in enumerate(order):
        v, b = val[k, :size[k]].astype(np.int64), nbit[k, :size[k]].astype(np.int64)
        at = np.cumsum(b) - b
        bits = np.zeros(int(b.sum()), np.uint8)
        for i in range(R):
            w = b > i
            bits[at[w] + i] = v[w] >> i & 1
        done[x[0]] = (x[1], int(X[k]) - L, np.packbits(bits, bitorder='little').tobytes())
    out = []
    for t, h in enumerate(heads):
        mine = [done[k] for k in range(len(lane)) if lane[k][1] == t]
        out.append(h + b''.join(struct.pack('<2H', x, len(b)) for _, x, b in mine) + b''.join(b for *_, b in mine))
    return out


def main():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'py'))
    from zeiban import ans_many
    rng = np.random.default_rng(0)
    gauss = np.clip(np.round(rng.normal(0, 1.8, 200001 * 2)), -7, 7).astype(np.int64) + 8
    cases = [
        bytes([0x77]) * 64,                                            # 番号が 1 種類だけ
        rng.integers(0, 256, 4096, np.uint8).tobytes(),               # どの番号も同じくらい出る
        (gauss[0::2] | gauss[1::2] << 4).astype(np.uint8).tobytes(),        # 重みと同じ形（最後の流れは短い）
        bytes([1] * 40000 + [0x21]),                                       # めったに出ない番号
        b'\x5a',
    ]
    enc = encode_many(cases)
    assert [x.tobytes() for x in ans_many([np.frombuffer(e, np.uint8) for e in enc], [len(c) for c in cases])] == cases
    p = np.bincount(gauss, minlength=16) / len(gauss)
    low = -(p[p > 0] * np.log2(p[p > 0])).sum() * len(gauss) / 8
    assert low < len(enc[2]) < low * 1.002, (low, len(enc[2]))
    print('ans4: ok', [(len(c), len(e)) for c, e in zip(cases, enc)], '下限との比', round(len(enc[2]) / low, 5))
    print('rs/src/ans.rs の試験の例:', encode_many([bytes([0x21, 0x12, 0x11, 0x31, 0x21, 0x10])])[0].hex())


if __name__ == '__main__':
    main()
