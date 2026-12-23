"""コア（zeiban.bin・zeiban.json）を、答えを変えずに縮めて配布の形（目録の "format": 2）にする。もとの形にも戻せる。

    python hts/pack_core.py <もとのコアのフォルダ> <出力のフォルダ>
    python hts/pack_core.py unpack <配布の形のコアのフォルダ> <出力のフォルダ>
    python hts/pack_core.py demo

縮めるのは 3 つ。ほかの区画は、そのまま置く:
  語の索引（bmx.doc・bmx.tf・bmx.big → bmx.post）: 語ごとに、文書の番号の差を可変長で並べる。bmx.ptr は、件数ではなくバイトの位置になる。
  語の埋め込み（g.emb）: 1 語（1 行）ずつの Huffman の流れ。符号の長さの表は全体で 1 つ（g.emb.len）、行の位置は g.emb.ptr。使う語だけを展開できる。
  品名（label・label_ja）: zlib。
目録の sha256・bytes は縮めたあとのファイルのもの。rawSha256・rawBytes は、もとの zeiban.bin のもの（画像パックの coreSha256 は、こちらと照らす）。
書いたあとに読み直し、もとの zeiban.bin とバイト単位で同じものに戻ることを確かめる（戻らなければ、何も残さずに止まる）。
道具（split.py・rev_update.py など）は、もとの形を作る。改訂の小包は、どちらの形のコアからも同じものができる。
読み手: rs/src/main.rs・rs/src/enc_g.rs・py/zeiban.py（read_sections）。
"""
import hashlib
import json
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / 'py')]
import huff8  # noqa: E402
from rev_update import read_all, write_sections  # noqa: E402

PACKED_KEYS = ('format', 'rawSha256', 'rawBytes')


def postings(ptr, doc, tf, big) -> tuple[np.ndarray, np.ndarray]:
    """もとの索引 → (語ごとのバイトの位置, 並び)。形の説明は py/zeiban.py の read_postings。"""
    ptr, doc, tf = ptr.astype(np.int64), doc.astype(np.int64), tf.astype(np.int64)
    assert ptr[0] == 0 and ptr[-1] == len(doc) == len(tf)
    first = np.zeros(len(doc) + 1, bool)
    first[ptr[:-1]] = True
    first = first[:-1]
    gap = np.where(first, doc, np.diff(doc, prepend=0))
    assert (gap[~first] > 0).all(), '同じ語の文書の番号が、小さい順でない'
    v = gap << 1 | (tf != 1)
    assert not len(v) or v.max() < 1 << 21
    nb = 1 + (v >= 1 << 7) + (v >= 1 << 14)
    size = nb + (tf != 1) + 4 * (tf == 0)
    at = np.concatenate([[0], np.cumsum(size)])
    out, p = np.zeros(at[-1], np.uint8), at[:-1]
    out[p] = v & 127 | (nb > 1) << 7
    q = nb > 1
    out[p[q] + 1] = v[q] >> 7 & 127 | (nb[q] > 2) << 7
    q = nb > 2
    out[p[q] + 2] = v[q] >> 14
    q = tf != 1
    out[p[q] + nb[q]] = tf[q]
    assert (np.flatnonzero(tf == 0) == big[:, 0]).all(), 'bmx.big の位置が、回数 0 の所と合わない'
    for j in range(4):
        out[p[tf == 0] + nb[tf == 0] + 1 + j] = big[:, 1] >> 8 * j & 255
    return at[ptr].astype(np.uint32), out


def rows(emb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """uint8 [行, 幅] → (符号の長さの表, 行の位置, 並び)。行はバイトの境界から始まる。"""
    lens = huff8.lengths(np.bincount(emb.reshape(-1), minlength=256))
    code = huff8.codes(lens)
    n = lens[emb].astype(np.int64)
    ptr = np.concatenate([[0], np.cumsum((n.sum(1) + 7) // 8)])
    at = ptr[:-1, None] * 8 + np.cumsum(n, 1) - n
    bits = np.zeros(int(ptr[-1]) * 8, np.uint8)
    for b in range(huff8.MAX_LEN):
        m = n > b
        bits[at[m] + b] = code[emb[m]] >> b & 1
    return lens, ptr.astype(np.uint32), np.packbits(bits, bitorder='little')


def pack(src: Path, out: Path) -> dict:
    man = json.loads((src / 'zeiban.json').read_text(encoding='utf-8'))
    raw = (src / man['file']).read_bytes()
    assert 'format' not in man, 'もう配布の形になっている'
    assert hashlib.sha256(raw).hexdigest() == man['sha256'] and len(raw) == man['bytes'], 'もとのコアが目録と合わない'
    assert len(man['n_nodes']) == 3, '分けた形のコアだけ'
    sec, S, extra = read_all(man, raw), {}, {}
    for k, a in sec.items():
        if k == 'g.emb':
            S['g.emb.len'], S['g.emb.ptr'], S[k] = rows(a)
            extra[k] = {'codec': 'huff8-rows', 'raw': a.size}
        elif k == 'bmx.ptr':
            S[k], S['bmx.post'] = postings(a, sec['bmx.doc'], sec['bmx.tf'], sec['bmx.big'])
        elif k in ('label', 'label_ja'):
            S[k] = np.frombuffer(zlib.compress(a.tobytes(), 9), np.uint8)
            extra[k] = {'codec': 'zlib', 'raw': a.size}
        elif k not in ('bmx.doc', 'bmx.tf', 'bmx.big'):
            S[k] = a
    assert src.resolve() != out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    part = out / (man['file'] + '.part')
    try:
        ss, size, sha = write_sections(part, S)
        for k, x in extra.items():
            ss[k].update(x)
        new = {**man, 'format': 2, 'bytes': size, 'sha256': sha, 'rawBytes': len(raw), 'rawSha256': man['sha256'], 'sections': ss}
        with tempfile.TemporaryDirectory(dir=out) as td:
            write_raw(new, part.read_bytes(), Path(td) / 'back')
        part.replace(out / man['file'])
    finally:
        part.unlink(missing_ok=True)
    (out / 'zeiban.json').write_text(json.dumps(new, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {'bytes': size, 'rawBytes': len(raw), 'sha256': sha, 'rawSha256': man['sha256']}


def write_raw(man: dict, raw: bytes, path: Path) -> dict:
    """配布の形 → もとの zeiban.bin を path に書く。もとの sha256 と違えば止まる。戻り値は、もとの目録の sections。"""
    ss, size, sha = write_sections(path, read_all(man, raw))
    assert (size, sha) == (man['rawBytes'], man['rawSha256']), 'もとの zeiban.bin に戻らない'
    return ss


def unpack(src: Path, out: Path) -> dict:
    man = json.loads((src / 'zeiban.json').read_text(encoding='utf-8'))
    assert man.get('format') == 2, '配布の形のコアでない'
    raw = (src / man['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == man['sha256'], 'コアが目録と合わない'
    assert src.resolve() != out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ss = write_raw(man, raw, out / man['file'])
    new = {**{k: v for k, v in man.items() if k not in PACKED_KEYS}, 'bytes': man['rawBytes'], 'sha256': man['rawSha256'], 'sections': ss}
    (out / 'zeiban.json').write_text(json.dumps(new, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {'bytes': new['bytes'], 'sha256': new['sha256']}


def demo() -> None:
    import zeiban
    rng = np.random.default_rng(0)
    n_docs = 20000
    lists = [np.sort(rng.choice(n_docs, k, replace=False)) for k in (0, 1, 3000, 0, 17, 9000)] + [np.array([0, 1, n_docs - 1]), np.zeros(0, int)]
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.uint32)
    doc, cnt = np.concatenate(lists).astype(np.uint16), rng.geometric(0.6, ptr[-1])
    cnt[[0, 5, 4000]] = [256, 70000, 255]
    pos = np.flatnonzero(cnt > 255)
    S = {
        'g.emb': np.clip(rng.normal(128, 30, (300, 256)), 0, 255).astype(np.uint8), 'g.emb.s': rng.random(300, np.float32),
        'label': np.frombuffer('馬\nHorses > Other\n'.encode() * 50, np.uint8), 'label_ja': np.frombuffer('生きている動物\n'.encode() * 50, np.uint8),
        'bmx.ptr': ptr, 'bmx.doc': doc, 'bmx.tf': np.where(cnt > 255, 0, cnt).astype(np.uint8), 'bmx.big': np.stack([pos, cnt[pos]], 1).astype(np.uint32),
        'bmx.len': np.arange(n_docs, dtype=np.uint32),
    }
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (Path(td) / x for x in 'abc')
        a.mkdir()
        ss, size, sha = write_sections(a / 'zeiban.bin', S)
        (a / 'zeiban.json').write_text(json.dumps({'file': 'zeiban.bin', 'n_nodes': [1, 1, 1], 'bytes': size, 'sha256': sha, 'sections': ss}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        r = pack(a, b)
        assert r['bytes'] < size and sorted(p.name for p in b.iterdir()) == ['zeiban.bin', 'zeiban.json']
        unpack(b, c)
        assert all((a / f).read_bytes() == (c / f).read_bytes() for f in ('zeiban.bin', 'zeiban.json'))
        man, raw = json.loads((b / 'zeiban.json').read_text(encoding='utf-8')), (b / 'zeiban.bin').read_bytes()
        broken = 0
        for k in ('g.emb', 'g.emb.len', 'g.emb.ptr', 'bmx.ptr', 'bmx.post', 'label'):       # 壊れた区画は、ValueError か zlib.error で止まるか、違う値になる（ほかの落ち方をしない）
            for _ in range(20):
                x, s = bytearray(raw), man['sections'][k]
                x[s['offset'] + int(rng.integers(s['size']))] ^= 1 << int(rng.integers(8))
                try:
                    sec = zeiban.read_sections(man, bytes(x))
                    [sec(n) for n in sec.names]
                except (ValueError, zlib.error):
                    broken += 1
        assert broken > 60, broken
    print('pack_core demo ok', {'size': (size, r['bytes']), 'broken': broken})


def main():
    a = sys.argv[1:]
    if a == ['demo']:
        demo()
    elif len(a) == 3 and a[0] == 'unpack':
        print(json.dumps(unpack(Path(a[1]), Path(a[2]))))
    elif len(a) == 2:
        print(json.dumps(pack(Path(a[0]), Path(a[1]))))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
