"""huff8: 重みの無劣化の圧縮。1 バイトを 1 つの記号とみなす、長さの上限つき（12 ビット）の正準 Huffman。

並び: 符号の長さの表 256 バイト（0 は使わない記号）、4 本の流れのバイト数（u32 LE が 4 つ）、4 本の流れ。
もとの並びを 4 等分し、それぞれを 1 本の流れにする（長さは 4 の倍数）。符号は（長さ、記号）の順に割り当て、下のビットから書く。
読み手は rs/src/huff.rs。`python hts/huff8.py` で自己試験。
"""
import struct

import numpy as np

MAX_LEN = 12


def lengths(freq) -> np.ndarray:
    """出現の数 → 符号の長さ（package-merge。どれも MAX_LEN 以下で、合計の長さが最小）。"""
    syms = sorted((int(f), (i,)) for i, f in enumerate(freq) if f)
    out = np.zeros(256, np.uint8)
    if len(syms) == 1:
        out[syms[0][1][0]] = 1
        return out
    prev = []
    for _ in range(MAX_LEN):
        pairs = [(a[0] + b[0], a[1] + b[1]) for a, b in zip(prev[::2], prev[1::2])]
        prev = sorted(syms + pairs, key=lambda x: x[0])
    for _, s in prev[:2 * len(syms) - 2]:
        for i in s:
            out[i] += 1
    return out


def codes(lens: np.ndarray) -> np.ndarray:
    """符号の長さ → 下のビットから読む順に並べ直した符号。"""
    out, code, last = np.zeros(256, np.int64), 0, 0
    for n, i in sorted((int(n), i) for i, n in enumerate(lens) if n):
        code <<= n - last
        last = n
        out[i] = int(format(code, f'0{n}b')[::-1], 2)
        code += 1
    return out


def encode(raw: bytes) -> bytes:
    a = np.frombuffer(raw, np.uint8)
    assert a.size % 4 == 0, '長さが 4 の倍数でない'
    lens = lengths(np.bincount(a, minlength=256)) if a.size else np.zeros(256, np.uint8)
    code, parts = codes(lens), []
    for s in a.reshape(4, -1):
        n = lens[s].astype(np.int64)
        at = np.concatenate([[0], np.cumsum(n)])
        bits = np.zeros(int(at[-1]), np.uint8)
        for b in range(MAX_LEN):
            m = n > b
            bits[at[:-1][m] + b] = (code[s[m]] >> b) & 1
        parts.append(np.packbits(bits, bitorder='little').tobytes())
    return lens.tobytes() + struct.pack('<4I', *map(len, parts)) + b''.join(parts)


def decode_many(items) -> list[bytes]:
    """[(encode の出力, もとの長さ)] → もとの並び。全部の流れを同時に 1 記号ずつ進める（1 つずつ読むより速い）。"""
    tabs, bufs, start, cnt, tid = [], [], [], [], []
    at = 0
    for t, (enc, n) in enumerate(items):
        lens = np.frombuffer(enc, np.uint8, 256)
        code, tab = codes(lens), np.zeros(1 << MAX_LEN, np.int64)
        for i in np.flatnonzero(lens):
            tab[code[i]::1 << int(lens[i])] = (i << 8) | int(lens[i])
        tabs.append(tab)
        p = 272
        for size in struct.unpack_from('<4I', enc, 256):
            bufs.append(enc[p:p + size] + b'\0\0\0')
            start.append(at * 8)
            cnt.append(n // 4)
            tid.append(t)
            at += size + 3
            p += size
        assert p == len(enc), '流れの長さが合わない'
    buf = np.frombuffer(b''.join(bufs), np.uint8).astype(np.int64)
    tab, pos, cnt, tid = np.stack(tabs), np.array(start), np.array(cnt), np.array(tid)
    order = np.argsort(-cnt, kind='stable')
    out = np.zeros((len(cnt), int(cnt.max()) if len(cnt) else 0), np.uint8)
    for j in range(out.shape[1]):
        live = order[:np.searchsorted(-cnt[order], -j, side='left')]
        q = pos[live]
        w = (buf[q >> 3] | buf[(q >> 3) + 1] << 8 | buf[(q >> 3) + 2] << 16) >> (q & 7) & ((1 << MAX_LEN) - 1)
        e = tab[tid[live], w]
        out[live, j] = e >> 8
        pos[live] = q + (e & 255)
    return [b''.join(out[4 * t + k, :n // 4].tobytes() for k in range(4)) for t, (_, n) in enumerate(items)]


def main():
    rng = np.random.default_rng(0)
    cases = [
        b'',
        bytes([7]) * 64,
        bytes([1, 2]) * 32,
        rng.integers(0, 256, 4096, np.uint8).tobytes(),
        np.clip(rng.normal(128, 9, 40000), 0, 255).astype(np.uint8).tobytes(),
        b''.join(bytes([i]) * (1 << min(i, 14)) for i in range(20)).ljust(1 << 17, b'\0'),   # 上限 12 ビットが効く偏り
    ]
    enc = [encode(c) for c in cases]
    assert decode_many([(e, len(c)) for e, c in zip(enc, cases)]) == cases
    assert max(max(e[:256]) for e in enc) == MAX_LEN and len(enc[4]) < 0.75 * len(cases[4])
    print('huff8: ok', [(len(c), len(e)) for c, e in zip(cases, enc)])
    print('rs/src/huff.rs の試験の例:', encode(bytes([5, 5, 5, 9, 5, 0, 5, 5, 200, 5, 9, 5]))[256:].hex())


if __name__ == '__main__':
    main()
