"""前の 1 つの一式（zeiban.json・zeiban.bin。n_nodes が 5 段）を、コア（2・4・6 桁）と国の小包（8・10 桁）に分ける。

使い方:
  python hts/split.py <一式のフォルダ> <出力のフォルダ> [国の名前（既定 us）]
  python hts/split.py pin <コアのフォルダ> <リリースのタグ>   （小包を取るときに確かめる sha256 をコアの目録に書く）
  python hts/split.py pack <別の国の 1 つの一式> <コアのフォルダ> <コアのもとの一式> <コアのもとの木> <別の国の木> <国の名前>
    [前の版の小包の目録（Other の重みと確度の係数を引き継ぐ）]
    （別の国の一式は rev_update.py update で作ったもの。小包はコアのフォルダに書く）

コアは zeiban.json・zeiban.bin、小包は tariff-<国>.json・tariff-<国>.bin。ほかのファイルは硬いリンク（できなければ写し）。
コアの BMX の文書は、もとの一式の葉のまま（doc_path に道筋の頭の 3 段）。この国の小包は doc_leaf なし（文書 = 葉）。
確度の係数（calib・calib2）は、コアにも小包にも置く（6 桁の係数を別に作るまでの間、小包の係数を使う）。
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_update as RU  # noqa: E402
from rev_update import write_sections  # noqa: E402

NONE = 0xFFFF

FINE_ONLY = {'leaf_path', 'leaves', 'duty', 'leaf_duty', 'units', 'leaf_units', 'leaf_attr', 'doc_leaf'}
TREE_KEYS = ('htsRelease', 'decode', 'attrSchema', 'calib', 'calibPrefix', 'calib2', 'nodeBias')


def load(d: Path) -> tuple[dict, dict]:
    man = json.loads((d / 'zeiban.json').read_text(encoding='utf-8'))
    raw = (d / man['file']).read_bytes()
    sec = {k: np.frombuffer(raw, s['dtype'], int(np.prod(s['shape'])), s['offset']).reshape(s['shape']) for k, s in man['sections'].items()}
    return man, sec


def tree_id(code6: np.ndarray, doc_path: np.ndarray) -> str:
    """コアの木の指紋: 6 桁の節のコード（節の番号の順）と、BMX の文書ごとの 2・4・6 桁の道筋。小包の葉の道筋・doc_leaf は、この番号で書く。"""
    h = hashlib.sha256(np.ascontiguousarray(code6).tobytes())
    h.update(np.ascontiguousarray(doc_path).tobytes())
    return h.hexdigest()


def node_codes(lp: np.ndarray, leaves: np.ndarray, nn: list[int]) -> list[list[str]]:
    """段 0〜2 の節の番号 → コード（2・4・6 桁）。同じ節の下の葉は、頭の桁が全部同じこと。"""
    out = []
    for t, d in ((0, 2), (1, 4), (2, 6)):
        c = np.zeros((nn[t], d), np.uint8)
        c[lp[:, t]] = leaves[:, :d]
        assert len(np.unique(lp[:, t])) == nn[t] and (c[lp[:, t]] == leaves[:, :d]).all(), f'段 {t} の節とコードが合わない'
        out.append(c)
    return out


def fine_sections(sec: dict, nn: list[int]) -> tuple[dict, dict]:
    """1 つの一式の区画 → (コアの分, 小包の分)。節のベクトル・node.bias・文は頭の 2・4・6 桁の節と後ろで分ける（node.bias は 0 だけなら置かない）。"""
    base, fine = sum(nn[:3]), nn[3] + nn[4]
    labels = sec['label'].tobytes().decode('utf-8').split('\n')
    assert len(labels) == base + fine
    vec, vs = ('node4', 'node4.n') if 'node4' in sec else ('node', 'node.s')
    core, pack = {}, {}
    for k, a in sec.items():
        if k in FINE_ONLY:
            continue
        if k in (vec, vs, 'node.bias'):
            a = a.reshape(base + fine, -1) if a.ndim > 1 else a
            if k != 'node.bias' or a[:base].any():
                core[k] = a[:base]
            if k != 'node.bias' or a[base:].any():
                pack[k] = a[base:]
        elif k == 'label':
            core[k] = np.frombuffer('\n'.join(labels[:base]).encode('utf-8'), np.uint8)
            pack[k] = np.frombuffer('\n'.join(labels[base:]).encode('utf-8'), np.uint8)
        else:
            core[k] = a
    for k in ('leaf_path', 'leaves', 'duty', 'leaf_duty', 'units', 'leaf_units', 'leaf_attr'):
        if k in sec:
            pack[k] = sec[k]
    return core, pack


def write_pack(out: Path, tariff: str, man: dict, pack: dict, tid: str) -> int:
    ps, pb, ph = write_sections(out / f'tariff-{tariff}.bin', pack)
    pman = {'format': 'zeiban-tariff', 'tariff': tariff, 'file': f'tariff-{tariff}.bin', 'bytes': pb, 'sha256': ph, 'coreTreeId': tid, 'n_fine': man['n_nodes'][3:]}
    pman.update({k: man[k] for k in TREE_KEYS if k in man})
    pman['sections'] = ps
    (out / f'tariff-{tariff}.json').write_text(json.dumps(pman, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return pb


def other_bias(pack: dict, n_fine: list[int], b8: float, b10: float) -> np.ndarray:
    """Other の重み（区画 node.bias の値）: 自分の段の文が Other で始まる 8 桁の節に b8、同じく Other の葉で、その 8 桁の節に葉が 2 つ以上あるもの（選ぶ余地がある）に b10。
    文の無い暗黙の 8 桁の節（8 桁で細分されていない 6 桁の、唯一の節）には置かない（6 桁の中では定数で、選ぶのに効かず、確度だけを動かす）。"""
    import collections
    labels = pack['label'].tobytes().decode('utf-8').split('\n')
    assert len(labels) == n_fine[0] + n_fine[1]
    other = lambda t: t.split(' > ')[-1].startswith('Other')
    lp, leaves = pack['leaf_path'], [bytes(r).decode('ascii') for r in pack['leaves']]
    kids = collections.Counter(c[:8] for c in leaves)
    b = np.zeros(n_fine[0] + n_fine[1], np.float32)
    for i, c in enumerate(leaves):
        if other(labels[lp[i, 3]]):
            b[lp[i, 3]] = b8
        if other(labels[n_fine[0] + lp[i, 4]]) and kids[c[:8]] > 1:
            b[n_fine[0] + lp[i, 4]] = b10
    return b


def pack_other(tree_dir: Path, core_dir: Path, us_dir: Path, us_tree: Path, new_tree: Path, tariff: str, like: Path | None = None) -> dict:
    """別の国の 1 つの一式から、コアに合わせた小包を作る。葉の道筋の 0〜2 列はコアの節の番号に付け替える（2・4・6 桁のコードで引く）。
    doc_leaf: コアの BMX の文書（コアのもとの一式の葉）ごとに、頭 6 桁が同じこの国の葉のうち、公式の文の語がいちばん重なる 1 つ（rev_update の b2 と同じ）。
    like: 前の版の小包の目録。あれば、その Other の重み（nodeBias）と確度の係数（calib・calibPrefix・calib2）を引き継ぐ（改訂のたびに当てはめ直さない）。"""
    man, sec = load(tree_dir)
    uman, usec = load(us_dir)
    cman = json.loads((core_dir / 'zeiban.json').read_text(encoding='utf-8'))
    nn, un = man['n_nodes'], uman['n_nodes']
    ucodes = node_codes(usec['leaf_path'], usec['leaves'], un)
    tid = tree_id(ucodes[2], usec['leaf_path'][:, :3])
    assert tid == cman['treeId'], 'コアのもとの一式が、このコアと合わない'
    lp, leaves = sec['leaf_path'].copy(), sec['leaves']
    for t, d in ((0, 2), (1, 4), (2, 6)):
        idx = {bytes(c).decode('ascii'): i for i, c in enumerate(ucodes[t])}
        lp[:, t] = [idx[bytes(c[:d]).decode('ascii')] for c in leaves]     # KeyError なら、コアに無い 2・4・6 桁（HS の版が違う）
    _, pack = fine_sections(sec, nn)
    pack['leaf_path'] = lp
    # コアの文書 → この国の葉
    old_leaves = [bytes(r).decode('ascii') for r in usec['leaves']]
    new_leaves = [bytes(r).decode('ascii') for r in leaves]
    titles = dict(zip(sorted({c[:2] for c in old_leaves}), usec['label'].tobytes().decode('utf-8').split('\n')))
    ulv = RU.build_canonical_levels(*RU.load_usitc_records(us_tree), titles)
    nlv = RU.build_canonical_levels(*RU.load_usitc_records(new_tree), titles)
    assert ulv['leaves'] == old_leaves and nlv['leaves'] == new_leaves, '木と一式の葉が合わない'
    terms = RU.bmx_terms(us_dir, uman, usec['tok.term'], len(usec['bmx.ptr']) - 1)
    pairs = RU.b2_pairs(old_leaves, dict(zip(ulv['leaves'], ulv['leaf_texts_bmx'])), new_leaves, nlv['leaf_texts_bmx'], terms)
    doc_leaf = np.full(len(old_leaves), NONE, np.uint16)
    for oi, ni in pairs:
        doc_leaf[oi] = ni
    pack['doc_leaf'] = doc_leaf
    if like:
        prev = json.loads(Path(like).read_text(encoding='utf-8'))
        man = {**man, **{k: prev[k] for k in ('nodeBias', 'calib', 'calibPrefix', 'calib2') if k in prev}}
        if prev.get('nodeBias'):
            pack.pop('node.bias', None)
            b = other_bias(pack, nn[3:], prev['nodeBias']['other8'], prev['nodeBias']['other10'])
            if b.any():
                pack['node.bias'] = b
    pb = write_pack(core_dir, tariff, man, pack, tid)
    return {'pack_bytes': pb, 'docs_mapped': len(pairs), 'leaves_with_docs': int(len(np.unique(doc_leaf[doc_leaf != NONE]))), 'leaves': len(new_leaves)}


def split(src: Path, out: Path, tariff: str = 'us') -> dict:
    man, sec = load(src)
    nn = man['n_nodes']
    assert len(nn) == 5, '前の 1 つの一式（n_nodes が 5 段）だけ'
    lp, leaves = sec['leaf_path'], sec['leaves']
    assert len(leaves) == nn[4] == len(sec['bmx.len']), 'BMX の文書 = 葉'
    code6 = node_codes(lp, leaves, nn)[2]
    core, pack = fine_sections(sec, nn)
    core['doc_path'] = np.ascontiguousarray(lp[:, :3])
    core['code6'] = code6
    tid = tree_id(code6, core['doc_path'])

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and f.name not in ('zeiban.json', man['file']):
            try:
                os.link(f, out / f.name)
            except OSError:
                shutil.copy2(f, out / f.name)
    cs, cb, ch = write_sections(out / 'zeiban.bin', core)
    cman = {k: v for k, v in man.items() if k not in ('sections', 'bytes', 'sha256', 'attrSchema', 'decode', 'nodeBias', 'htsRelease')}
    cman.update({'file': 'zeiban.bin', 'bytes': cb, 'sha256': ch, 'n_nodes': nn[:3], 'treeId': tid, 'sections': cs})
    (out / 'zeiban.json').write_text(json.dumps(cman, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    pb = write_pack(out, tariff, man, pack, tid)
    return {'core_bytes': cb, 'pack_bytes': pb, 'treeId': tid}


def pin(core_dir: Path, release: str) -> dict:
    """コアの目録の tariffs に、フォルダにある小包ごとの (リリース, 小包の目録の sha256) を書く。包み（pip・npm）が、明示されたときに小包を取って確かめるのに使う。"""
    p = core_dir / 'zeiban.json'
    man = json.loads(p.read_text(encoding='utf-8'))
    man['tariffs'] = {f.name[len('tariff-'):-len('.json')]: {'release': release, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(core_dir.glob('tariff-*.json'))}
    tmp = p.with_suffix('.json.part')
    tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, p)                  # 硬いリンクの先は書き換えない（別のファイルにしてから置き換える）
    return man['tariffs']


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'pin':
        print(json.dumps(pin(Path(a[1]), a[2])))
    elif a[0] == 'pack':
        print(json.dumps(pack_other(*map(Path, a[1:6]), a[6], Path(a[7]) if len(a) > 7 else None)))
    else:
        print(json.dumps(split(Path(a[0]), Path(a[1]), a[2] if len(a) > 2 else 'us')))
