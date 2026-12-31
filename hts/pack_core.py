"""配る一式（コア zeiban.json・.bin と、国の小包 tariff-<国>.json・.bin）を、答えを変えずに縮める。もとの形にも戻せる。

    python hts/pack_core.py <もとのフォルダ> <出力のフォルダ>        （コアと、同じフォルダにある小包）
    python hts/pack_core.py unpack <縮めた一式のフォルダ> <出力のフォルダ>
    python hts/pack_core.py demo

コア（目録の "format": 5）:
  語の索引（bmx.doc・bmx.tf・bmx.big → bmx.post）: 語ごとに、文書の番号の差を可変長で並べ、ctx4.py の post4 で縮める。bmx.ptr は、件数ではなくバイトの位置になる（縮める前の並びでの位置）。
  語の区切りの決まり（g.tok.merge）: 語ごとに、左がいちばん長い分け方だけ（ctx4.py の splits）。
  語の埋め込み（g.emb）: 1 語（1 行）ずつの Huffman の流れ。符号の長さの表は全体で 1 つ（g.emb.len）、行の位置は g.emb.ptr。使う語だけを展開できる。
  読み手の層の重み（g.l<層>.<行列>）と、層ごとの入力の行列（g.ple）: 番号 1 つずつの ANS（ans4.py）。読み込むときに全部を展開する。
番号のベクトルの表（node4・w.node4。小包も）: 似た行を見て書く ANS（ctx4.py の near4）。
コアの残りの区画と小包: 縮むものだけ zlib（rev_update.py の zlib_form）。読み込むときに 1 回だけ展開する。読み手の行ごとの目盛り（*.s）と正規化の重み（g.l<層>.n_*）も、ここに入る。
目録の sha256・bytes は縮めたあとのファイルのもの。rawSha256・rawBytes は、もとの .bin のもの（小包と画像パックの coreSha256 は、こちらと照らす）。
書いたあとに読み直し、もとの .bin とバイト単位で同じものに戻ることを確かめる（戻らなければ、何も残さずに止まる）。
道具（split.py・rev_update.py など）は、もとの形を作る。改訂の小包（split.py の write_pack）は、合わせるコアの format に応じて縮める。
読み手: rs/src/main.rs・rs/src/enc_g.rs・rs/src/ctx4.rs・py/zeiban.py（read_sections）。
"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / 'py')]
import ans4  # noqa: E402
import ctx4  # noqa: E402
import huff8  # noqa: E402
from rev_update import read_all, write_sections, zlib_form  # noqa: E402

PACKED_KEYS = ('format', 'rawSha256', 'rawBytes')
CODED = re.compile(r'g\.(l\d+\.(q|k|v|o|gate|up|down|pg|pp)|ple)')          # ans4 で縮める区画（読み手の 4 ビットの行列）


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


def pack(src: Path, out: Path, stem: str = 'zeiban') -> dict:
    """目録 <stem>.json と中身を縮めて out に書く。"""
    man = json.loads((src / f'{stem}.json').read_text(encoding='utf-8'))
    raw = (src / man['file']).read_bytes()
    assert not [k for k in PACKED_KEYS if k in man and man[k] != 'zeiban-tariff'], 'もう縮めた形になっている'
    assert hashlib.sha256(raw).hexdigest() == man['sha256'] and len(raw) == man['bytes'], '中身が目録と合わない'
    assert stem != 'zeiban' or len(man['n_nodes']) == 3, '分けた形のコアだけ'
    sec, S, extra, coded = read_all(man, raw), {}, {}, {}
    ks = [k for k in sec if CODED.fullmatch(k)]
    for i in range(0, len(ks), 16):                 # まとめて書くと速いが、もとの 10 倍ほどのメモリを使うので、区画 16 個ずつ
        coded.update(zip(ks[i:i + 16], ans4.encode_many([sec[k].tobytes() for k in ks[i:i + 16]])))

    def put(k, a, codec, z):
        """z で縮むほうが小さければ、その形で置く（そうでなければ、もとのまま write_sections へ）"""
        if z is not None and len(z) < len((zlib_form(k, a) or (a.tobytes(),))[0]):
            S[k], extra[k] = np.frombuffer(z, np.uint8), {'codec': codec, 'raw': a.nbytes, 'dtype': a.dtype.name, 'shape': list(a.shape)}
        else:
            S[k] = a

    for k, a in sec.items():
        if k == 'g.emb':
            S['g.emb.len'], S['g.emb.ptr'], S[k] = rows(a)
            extra[k] = {'codec': 'huff8-rows', 'raw': a.size}
        elif k in coded:
            S[k] = np.frombuffer(coded[k], np.uint8)
            extra[k] = {'codec': 'ans4', 'raw': a.nbytes, 'shape': list(a.shape)}
        elif k == 'bmx.ptr':
            S[k], post = postings(a, sec['bmx.doc'], sec['bmx.tf'], sec['bmx.big'])
            tf = sec['bmx.tf'].astype(np.int64)
            tf[sec['bmx.big'][:, 0]] = sec['bmx.big'][:, 1]
            put('bmx.post', post, 'post4', ctx4.post4(a, sec['bmx.doc'], tf))
        elif k == 'g.tok.merge':
            put(k, a, 'splits', ctx4.splits(a, sec['g.tok.char']))
        elif k not in ('bmx.doc', 'bmx.tf', 'bmx.big'):
            S[k] = a
    assert src.resolve() != out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    part = out / (man['file'] + '.part')
    try:
        ss, size, sha = write_sections(part, S, squeeze=5, coded=extra)
        for k, x in extra.items():
            ss[k].update(x)
        new = {**man, **({'format': 5} if stem == 'zeiban' else {}), 'bytes': size, 'sha256': sha, 'rawBytes': len(raw), 'rawSha256': man['sha256'], 'sections': ss}
        with tempfile.TemporaryDirectory(dir=out) as td:
            write_raw(new, part.read_bytes(), Path(td) / 'back')
        part.replace(out / man['file'])
    finally:
        part.unlink(missing_ok=True)
    (out / f'{stem}.json').write_text(json.dumps(new, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {'bytes': size, 'rawBytes': len(raw), 'sha256': sha, 'rawSha256': man['sha256']}


def write_raw(man: dict, raw: bytes, path: Path) -> dict:
    """縮めた形 → もとの .bin を path に書く。もとの sha256 と違えば止まる。戻り値は、もとの目録の sections。"""
    ss, size, sha = write_sections(path, read_all(man, raw))
    assert (size, sha) == (man['rawBytes'], man['rawSha256']), 'もとの .bin に戻らない'
    return ss


def unpack(src: Path, out: Path, stem: str = 'zeiban') -> dict:
    man = json.loads((src / f'{stem}.json').read_text(encoding='utf-8'))
    raw = (src / man['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == man['sha256'], '中身が目録と合わない'
    assert src.resolve() != out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if 'rawSha256' not in man:                 # 縮めていない小包（v0.11.0 まで）は、そのまま写す
        for f in (f'{stem}.json', man['file']):
            shutil.copy2(src / f, out / f)
        return {'bytes': man['bytes'], 'sha256': man['sha256']}
    ss = write_raw(man, raw, out / man['file'])
    new = {**{k: v for k, v in man.items() if k not in PACKED_KEYS or v == 'zeiban-tariff'}, 'bytes': man['rawBytes'], 'sha256': man['rawSha256'], 'sections': ss}
    (out / f'{stem}.json').write_text(json.dumps(new, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {'bytes': new['bytes'], 'sha256': new['sha256']}


def demo() -> None:
    import zeiban
    rng = np.random.default_rng(0)
    n_docs = 20000
    lists = [np.sort(rng.choice(n_docs, k, replace=False)) for k in (0, 1, 3000, 0, 17, 9000)] + [np.array([0, 1, n_docs - 1]), np.zeros(0, int)]
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.uint32)
    doc, cnt = np.concatenate(lists).astype(np.uint16), rng.geometric(0.6, ptr[-1])
    cnt[[0, 5, 4000]] = [256, 30000, 255]
    pos = np.flatnonzero(cnt > 255)
    S = {
        'g.emb': np.clip(rng.normal(128, 30, (300, 256)), 0, 255).astype(np.uint8), 'g.emb.s': rng.random(300, np.float32),
        'label': np.frombuffer('馬\nHorses > Other\n'.encode() * 50, np.uint8), 'label_ja': np.frombuffer('生きている動物\n'.encode() * 50, np.uint8),
        'bmx.ptr': ptr, 'bmx.doc': doc, 'bmx.tf': np.where(cnt > 255, 0, cnt).astype(np.uint8), 'bmx.big': np.stack([pos, cnt[pos]], 1).astype(np.uint32),
        'g.l0.q': np.clip(rng.normal(128, 9, (32, 256)), 0, 255).astype(np.uint8), 'g.l0.q.s': rng.random(32, np.float32), 'g.l1.down': np.clip(rng.normal(99, 5, (64, 2, 32)), 0, 255).astype(np.uint8),
        'g.l1.down.s': (np.round(rng.random(512) * 128 + 128) / 9999).astype(np.float32), 'g.l1.n_in': (np.round(rng.random(512) * 127 + 128) / 128).astype(np.float32),
        'bmx.len': np.arange(n_docs, dtype=np.uint32), 'tok.score': np.linspace(-20, 0, 4000).astype(np.float32).astype(np.float64), 'g.q_proj': np.zeros((200, 100), np.uint8),
        'g.tok.merge': ctx4.toy()[4], 'g.tok.char': ctx4.toy()[5],
    }
    near = np.clip(rng.normal(8, 2.4, (9, 128)).round(), 1, 15).astype(np.uint8)[rng.integers(9, size=400)]
    near = np.where(rng.random(near.shape) < .2, 8, near).astype(np.uint8)
    T = {'node4': np.zeros((500, 128), np.uint8), 'w.node4': near[:, 0::2] | near[:, 1::2] << 4, 'node4.n': rng.random(500, np.float32), 'leaf_path': np.arange(10000, dtype=np.uint16).reshape(2000, 5), 'units': np.zeros(0, np.uint8)}
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (Path(td) / x for x in 'abc')
        a.mkdir()
        ss, size, sha = write_sections(a / 'zeiban.bin', S)
        (a / 'zeiban.json').write_text(json.dumps({'file': 'zeiban.bin', 'n_nodes': [1, 1, 1], 'bytes': size, 'sha256': sha, 'sections': ss}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        ss, tb, th = write_sections(a / 'tariff-xx.bin', T)
        (a / 'tariff-xx.json').write_text(json.dumps({'format': 'zeiban-tariff', 'file': 'tariff-xx.bin', 'bytes': tb, 'sha256': th, 'sections': ss}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        r = both(pack, a, b)['zeiban']
        assert r['bytes'] < size and sorted(p.name for p in b.iterdir()) == ['tariff-xx.bin', 'tariff-xx.json', 'zeiban.bin', 'zeiban.json']
        both(unpack, b, c)
        assert all(p.read_bytes() == (c / p.name).read_bytes() for p in a.iterdir())
        ms = {f: json.loads((b / f'{f}.json').read_text(encoding='utf-8'))['sections'] for f in ('zeiban', 'tariff-xx')}
        assert ms['zeiban']['tok.score']['shuffle'] == 8 and ms['zeiban']['g.l1.n_in']['size'] < 700 and ms['tariff-xx']['leaf_path']['codec'] == 'zlib' and (ms['tariff-xx']['w.node4']['codec'], ms['zeiban']['bmx.post']['codec'], ms['zeiban']['g.tok.merge']['codec']) == ('near4', 'post4', 'splits') and not [k for k in ('g.q_proj', 'units') if 'codec' in {**ms['zeiban'], **ms['tariff-xx']}[k]]
        man, raw = json.loads((b / 'zeiban.json').read_text(encoding='utf-8')), (b / 'zeiban.bin').read_bytes()
        broken = 0
        for k in ('g.l0.q', 'g.l1.down', 'g.emb', 'g.emb.len', 'g.emb.ptr', 'bmx.ptr', 'bmx.post', 'g.tok.merge', 'label', 'tok.score'):       # 壊れた区画は、ValueError か zlib.error で止まるか、違う値になる（ほかの落ち方をしない）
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


def both(f, src: Path, out: Path) -> dict:
    """コアと、同じフォルダにある小包の全部に f を当てる。"""
    return {p.stem: f(src, out, p.stem) for p in [*src.glob('zeiban.json'), *sorted(src.glob('tariff-*.json'))]}


def main():
    a = sys.argv[1:]
    if a == ['demo']:
        demo()
    elif len(a) == 3 and a[0] == 'unpack':
        print(json.dumps(both(unpack, Path(a[1]), Path(a[2]))))
    elif len(a) == 2:
        print(json.dumps(both(pack, Path(a[0]), Path(a[1]))))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
