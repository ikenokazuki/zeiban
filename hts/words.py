"""語の部品（文に出る単語 → 節の点）を、コアと国の小包に入れる。前の部品があれば入れ替える。

    python hts/words.py <一式のフォルダ（もとの形。縮めるのは、このあとの pack_core.py）> <出力のフォルダ> <コアの部品.npz> [<国>=<国の節.npz> …]
    python hts/words.py demo

点の出し方（読み手: rs/src/words.rs・py/zeiban.py の Words）:
  語 = 単語・長い単語の頭と終わりの 5 文字・隣りあう 2 語・日本語の 2 文字と 3 文字（取り出し方は py/zeiban.py の word_terms）。番号は CRC-32 の頭 24 ビット（下の 8 ビットは使わない）。
  文のベクトル h = 8 Σ_知っている語 w v ÷ √(Σ_全部の語 w²)。w は idf（題の語は 2 倍。知らない語は、まれな語と同じ tidf）。
  節の点 = 節のベクトル・h ＋ 定数。読み手の点に、目録の words.w を掛けて足し、そのあとで段ごとの対数確率（8・10 桁は、同じ 6 桁の葉の中の確率）にする。
  2・4・6 桁の節はコア、8・10 桁の節は小包に置く。h は国によらないので、国を足すときは小包だけでよい。

コアの部品（npz。n = 2・4・6 桁の節の数。その後ろに、残りの語が指すための代表を足してよい。節と代表の合計は 8,192 まで）:
  head [H] u32・vec [H, 128] 0〜3・scale [H]・idf [H]   よく効く語の番号（CRC-32）と、ベクトル =（vec − 1.5）× scale
  tail [T] u32・to [T]・force [T] 0〜7・force_steps [2]   残りの語の番号と、ベクトル = 節か代表 to のベクトル × 強さ。強さは [最小, 比] の等比の 8 段
  node [n ＋ 代表, 128] −7〜7・node_s [n ＋ 代表]・bias [n]   節のベクトル = node × node_s と、節の定数
  tidf・w                                               まれな語の idf と、足す重み
国の節（npz）: node [8 桁の節 ＋ 10 桁の節, 128]・node_s・bias・w

区画（コア）: w.head・w.vec・w.code・w.tail・w.to・w.node4・w.node.s・w.node.b、（小包）: w.node4・w.node.s・w.node.b。
w.head・w.tail = 語の番号（小さい順）。w.code = 語ごとの (idf の番号, 目盛りの番号)。
目録の words: w・tidf と、idf・目盛り（scale）・強さ（force）の等比の表 [最小, 比]。
"""
import json
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / 'py')]
import zeiban  # noqa: E402
from rev_update import read_all, write_sections  # noqa: E402

DIM = zeiban.W_DIM


def keys(ids) -> tuple[np.ndarray, np.ndarray]:
    """語の番号（CRC-32）→ (並べ替えの順, 頭 24 ビット)"""
    ids = np.asarray(ids, np.uint32) >> 8
    o = np.argsort(ids)
    assert (np.diff(ids[o].astype(np.int64)) > 0).all(), '番号の頭 24 ビットが同じ語がある'
    return o, ids[o]


def table(v) -> tuple[list[float], np.ndarray]:
    """0 より大きい数の並び → (等比の 256 段の表 [最小, 比], いちばん近い段の番号)"""
    lo, hi = float(v.min()), float(v.max())
    assert 0 < lo and np.isfinite(hi)
    r = max((hi / lo) ** (1 / 255), 1 + 1e-6)
    return [lo, r], np.clip(np.round(np.log(v / lo) / np.log(r)), 0, 255).astype(np.uint8)


def nodes(p) -> dict:
    """節のベクトル・目盛り・定数 → 区画"""
    q = np.asarray(p['node']).astype(np.int64)
    assert q.shape[1] == DIM and abs(q).max() <= 7 and len(p['node_s']) == len(q) >= len(p['bias'])
    q, s, b = (q + 8).astype(np.uint8), np.asarray(p['node_s'], np.float32), np.asarray(p['bias'], np.float32)
    assert np.isfinite(s).all() and np.isfinite(b).all(), '節の目盛りか定数に、数でない値がある'
    return {'w.node4': q[:, 0::2] | q[:, 1::2] << 4, 'w.node.s': s, 'w.node.b': b}


def core_sections(p, n: int) -> tuple[dict, dict]:
    """コアの部品（npz）→ (区画, 目録の words)。n = 2・4・6 桁の節の数"""
    (oh, h), (ot, t) = keys(p['head']), keys(p['tail'])
    assert not len(np.intersect1d(p['head'] >> 8, p['tail'] >> 8)), 'よく効く語と残りの語に、同じ番号がある'
    assert len(p['bias']) == n and len(p['node']) <= 1 << 13 and p['to'].max(initial=0) < len(p['node']) and p['force'].max(initial=0) < 8 and p['vec'].max() < 4
    (idf, ci), (scale, cs) = table(p['idf'][oh]), table(p['scale'][oh])
    v = p['vec'][oh].astype(np.uint8)
    S = {
        'w.head': h, 'w.vec': v[:, 0::4] | v[:, 1::4] << 2 | v[:, 2::4] << 4 | v[:, 3::4] << 6, 'w.code': np.stack([ci, cs], 1),
        'w.tail': t, 'w.to': (p['to'][ot].astype(np.int64) | p['force'][ot].astype(np.int64) << 13).astype(np.uint16),
        **nodes(p),
    }
    return S, {'w': round(float(p['w']), 6), 'idf': idf, 'scale': scale, 'force': [float(x) for x in p['force_steps']], 'tidf': float(p['tidf'])}


def put(src: Path, out: Path, core, packs: dict) -> dict:
    """src のコアと小包に部品を入れて out に書く。core・packs の値は npz（か、同じ名前の並びの辞書）。小包の coreSha256 は、新しいコアのものにする。"""
    assert src.resolve() != out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sizes, sha, was = {}, '', ''
    for f in [src / 'zeiban.json', *sorted(src.glob('tariff-*.json'))]:
        man = json.loads(f.read_text(encoding='utf-8'))
        assert 'rawSha256' not in man, 'もとの形の一式を渡す（pack_core.py unpack）'
        S = {k: a for k, a in read_all(man, (src / man['file']).read_bytes()).items() if not k.startswith('w.')}
        man.pop('words', None)
        ss, meta = man.pop('sections'), None
        if not sha:
            was, (add, meta) = man['sha256'], core_sections(core, sum(man['n_nodes']))
        else:
            assert man['coreSha256'] == was, f"小包 {man['tariff']} は、このコアのものでない"
            man['coreSha256'] = sha
            p = packs.get(man['tariff'])
            if p is not None:
                add, meta = nodes(p), {'w': round(float(p['w']), 6)}
                assert len(p['node']) == len(p['bias']) == sum(man['n_fine']), f"小包 {man['tariff']} の節の数"
        if meta:
            S.update(add)
            man['words'] = meta
        ss, man['bytes'], man['sha256'] = write_sections(out / man['file'], S)
        sha = sha or man['sha256']
        (out / f.name).write_text(json.dumps({**man, 'sections': ss}, ensure_ascii=False, indent=1, allow_nan=False) + '\n', encoding='utf-8')
        sizes[f.stem] = {'bytes': man['bytes'], 'words': sum(x['size'] for k, x in ss.items() if k.startswith('w.'))}
    missing = [t for t in packs if f'tariff-{t}' not in sizes]
    assert not missing, f'小包が無い: {missing}'
    return sizes


def demo() -> None:
    rng = np.random.default_rng(0)
    words = [f'word{i}' for i in range(3000)]
    ids = np.array([zlib.crc32(w.encode()) for w in words], np.uint32)
    words = [words[i] for i in np.sort(np.unique(ids >> 8, return_index=True)[1])]
    ids, H, T, n, x = np.array([zlib.crc32(w.encode()) for w in words], np.uint32), 400, len(words) - 400, 60, 20
    P = {
        'head': ids[:H], 'vec': rng.integers(0, 4, (H, DIM)), 'scale': rng.lognormal(-3, 1, H), 'idf': rng.uniform(1.5, 12, H),
        'tail': ids[H:], 'to': rng.integers(0, n + x, T), 'force': rng.integers(0, 8, T), 'force_steps': [0.1, 1.4],
        'node': rng.integers(-7, 8, (n + x, DIM)), 'node_s': rng.uniform(0.01, 0.05, n + x), 'bias': rng.normal(0, 1, n), 'tidf': 11.0, 'w': 0.7,
    }
    U = {'node': rng.integers(-7, 8, (30, DIM)), 'node_s': rng.uniform(0.01, 0.05, 30), 'bias': rng.normal(0, 1, 30), 'w': 0.5}
    V = np.concatenate([(P['vec'] - 1.5) * P['scale'][:, None], (P['node'] * P['node_s'][:, None])[P['to']] * (0.1 * 1.4 ** P['force'])[:, None]])
    idf = np.concatenate([P['idf'], np.full(T, 11.0)])
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (Path(td) / k for k in 'abc')
        a.mkdir()
        ss, size, sha = write_sections(a / 'zeiban.bin', {'x': np.arange(9, dtype=np.uint16)})
        (a / 'zeiban.json').write_text(json.dumps({'file': 'zeiban.bin', 'n_nodes': [10, 20, 30], 'bytes': size, 'sha256': sha, 'sections': ss}), encoding='utf-8')
        for t in ('xx', 'yy'):
            ss, size, th = write_sections(a / f'tariff-{t}.bin', {'node4': np.ones((3, 4), np.uint8)})
            (a / f'tariff-{t}.json').write_text(json.dumps({'format': 'zeiban-tariff', 'tariff': t, 'n_fine': [10, 20], 'file': f'tariff-{t}.bin', 'bytes': size, 'sha256': th, 'coreSha256': sha, 'sections': ss}), encoding='utf-8')
        put(a, b, P, {'xx': U})
        put(b, c, P, {'xx': U})                    # 入れ直しても同じもの
        assert all(f.read_bytes() == (c / f.name).read_bytes() for f in b.iterdir()) and len(list(c.iterdir())) == 6
        def refused(core, packs):
            try:
                put(a, Path(td) / 'd', core, packs)
            except (AssertionError, ValueError):
                return True
        assert refused({**P, 'bias': np.r_[np.nan, P['bias'][1:]]}, {}) and refused({**P, 'tidf': np.inf}, {}) and refused(P, {'xx': {**U, 'node_s': U['node_s'] * np.inf}}), '数でない値を通した'
        x = json.loads((a / 'tariff-xx.json').read_text(encoding='utf-8'))
        (a / 'tariff-xx.json').write_text(json.dumps({**x, 'coreSha256': '0' * 64}), encoding='utf-8')
        assert refused(P, {}), 'ほかのコアの小包を通した'
        man, sec = zeiban.open_bundle(b, 'zeiban')
        (xm, xs), (ym, ys) = zeiban.open_bundle(b, 'tariff-xx'), zeiban.open_bundle(b, 'tariff-yy')
        assert list(sec('x')) == list(range(9)) and xm['coreSha256'] == ym['coreSha256'] == man['sha256'] != sha and 'words' not in ym and ys.names == ['node4']
        w, wx = zeiban.Words(man, sec, n), zeiban.WordNodes(xm, xs, 30)
        for _ in range(30):
            k = rng.choice(len(words), 25, replace=False)
            m = np.where(np.arange(25) < 8, 2.0, 1.0) * idf[k]
            i, title, desc = ' unknown1 , ', ' , '.join(words[j] for j in k[:8]), ' , '.join(words[j] for j in k[8:])
            m, k = np.concatenate([m, [11.0]]), np.append(k, -1)          # 知らない語は、長さそろえにだけ入る
            want = 8 * (m[:-1, None] * V[k[:-1]]).sum(0) / np.sqrt((m ** 2).sum())
            # 2 語の並びは知らない語なので、その分も長さそろえに入る
            pairs = [t for t in zeiban.word_ids(f'title: {title} | description: {desc}{i}').items() if w.find(t[0]) is None]
            want *= np.sqrt((m ** 2).sum() / (((m[:-1]) ** 2).sum() + sum((11.0 * (2 if t else 1)) ** 2 for _, t in pairs)))
            h = w.read(f'title: {title} | description: {desc}{i}')
            assert np.abs(h - want).max() < 0.03 * np.abs(want).max(), np.abs(h - want).max() / np.abs(want).max()
            assert np.allclose(w.add(h, 10, 50), 0.7 * ((P['node'] * P['node_s'][:, None])[10:60] @ h + P['bias'][10:]), atol=1e-4)
            assert np.allclose(wx.add(h, 0, 30), 0.5 * ((U['node'] * U['node_s'][:, None]) @ h + U['bias']), atol=1e-4)
    print('words demo ok', {'head': H, 'tail': T})


def main():
    a = sys.argv[1:]
    if a == ['demo']:
        demo()
    elif len(a) >= 3:
        packs = dict(x.split('=', 1) for x in a[3:])
        print(json.dumps(put(Path(a[0]), Path(a[1]), np.load(a[2]), {t: np.load(f) for t, f in packs.items()})))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
