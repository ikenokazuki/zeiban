"""前の 1 つの一式（zeiban.json・zeiban.bin。n_nodes が 5 段）を、コア（2・4・6 桁）と国の小包（8・10 桁）に分ける。

使い方:
  python hts/split.py demo   （学習済み EU 小包の rebuild を含む自己確認）
  python hts/split.py <一式のフォルダ> <出力のフォルダ> [国の名前（既定 us）]
  python hts/split.py pin <コアのフォルダ> <リリースのタグ>   （小包を取るときに確かめる sha256 をコアの目録に書く）
  python hts/split.py rebuild <もとのリリースのフォルダ（コアと小包）> <国の名前> <新しい木.json.gz> <出力のフォルダ> [版の JSON の置き場（既定 releases/）]
    （改訂の小包。出力のフォルダに、コアのファイル（硬いリンク）と新しい小包を置く）
  python hts/split.py join <コアのフォルダ> <国の名前> <出力のフォルダ>   （コアとコアを作ったときの国の小包から、前の 1 つの一式を組み直す。split の逆）
  python hts/split.py pack <別の国の 1 つの一式> <コアのフォルダ> <コアのもとの一式> <コアのもとの木> <別の国の木> <国の名前>
    [前の版の小包の目録（Other の重みと確度の係数を引き継ぐ）] [--same-codes（コアを作ったときの国の改訂: 番号が同じ葉を引き継ぐ）]
    （別の国の一式は rev_update.py update で作ったもの。小包はコアのフォルダに書く）

コアは zeiban.json・zeiban.bin、小包は tariff-<国>.json・tariff-<国>.bin。ほかのファイルは硬いリンク（できなければ写し）。
コアの BMX の文書は、もとの一式の葉のまま（doc_path に道筋の頭の 3 段）。この国の小包は doc_leaf なし（文書 = 葉）。
確度の係数（calib・calib2）は、コアにも小包にも置く（6 桁の係数を別に作るまでの間、小包の係数を使う）。
"""
import collections
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_diff as RD  # noqa: E402
import rev_update as RU  # noqa: E402
from rev_update import write_sections  # noqa: E402

NONE = 0xFFFF

FINE_ONLY = {'leaf_path', 'leaves', 'duty', 'leaf_duty', 'units', 'leaf_units', 'leaf_attr', 'doc_leaf'}
TREE_KEYS = ('htsRelease', 'decode', 'attrSchema', 'calib', 'calibPrefix', 'calib2', 'nodeBias', 'q146', 'words')


def load(d: Path) -> tuple[dict, dict]:
    man = json.loads((d / 'zeiban.json').read_text(encoding='utf-8'))
    raw = (d / man['file']).read_bytes()
    return man, RU.read_all(man, raw)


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


def write_pack(out: Path, tariff: str, man: dict, pack: dict, core: dict) -> int:
    """国の小包を書く。core はコアの目録: 木の指紋（coreTreeId）と、重みの指紋（coreSha256。縮めたコアでは、縮める前のもの）を小包に残す。実行系は、違うコアと組もうとすると止まる。
    縮めるのは、小包も縮めて配る版（コアの format 3 から）に合わせるときだけで、縮め方も、そのコアの版が読めるものにする（前の版の実行ファイルは、新しい縮め方を読めない）。"""
    f, raw = out / f'tariff-{tariff}.bin', {}
    ps, pb, ph = write_sections(f, pack)
    if core.get('format') in (3, 4, 5):
        raw = {'rawBytes': pb, 'rawSha256': ph}          # 縮める前の値（pack_core.py unpack が使う）
        ps, pb, ph = write_sections(f, pack, squeeze=core['format'])
    pman = {'format': 'zeiban-tariff', 'tariff': tariff, 'file': f.name, 'bytes': pb, 'sha256': ph, **raw, 'coreTreeId': core['treeId'], 'coreSha256': core.get('rawSha256', core['sha256']), 'n_fine': man['n_nodes'][3:]}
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


def renamed(diff: dict) -> dict:
    """改訂の差分（rev_diff.diff）から、番号だけ替わった葉の 新しい番号 → もとの番号"""
    return {to[0]: c for c, to in diff['remap'].items() if to[2] == '番号だけ替わった'}


def carry_words(prev: dict, pack: dict, n_fine: list[int], rename: dict | None = None, rows: dict | None = None, w: float = 1.0) -> dict:
    """語の部品の 8・10 桁の節（hts/words.py の w.*）を、前の版の小包 prev から番号で引き継いだ区画。rename は、番号だけ替わった葉（renamed）。
    前に無い番号の節は、前の小包の仲間（同じ 8 桁、無ければ同じ 6 桁の下の、同じ段の節）の平均。仲間も無ければ 0。
    rows（rev_update.py の stats の rows。増えた番号 → もとの番号・跡継ぎか・足す定数）に在る番号は、もとの節に定数を足したもの。w は、実行系がこの部品に掛ける倍率。"""
    old, kin, at = {}, collections.defaultdict(list), 0
    for u, d in enumerate((8, 10)):
        code = {int(p[3 + u]): bytes(c[:d]).decode('ascii') for c, p in zip(prev['leaves'], prev['leaf_path'])}
        for j, c in sorted(code.items()):
            old[c] = at + j
            for k in (8, 6):
                kin[d, c[:k]].append(at + j)
        at += len(code)
    q, s, b = prev['w.node4'], prev['w.node.s'], prev['w.node.b']
    assert at == len(q) == len(s) == len(b), '前の小包の、語の部品の節の数が木と合わない'
    v = np.concatenate([RU.unpack_node4(q) * s[:, None], b[:, None]], 1)
    nq, ns, nb, at = np.full((sum(n_fine), q.shape[1]), 0x88, np.uint8), np.zeros(sum(n_fine), np.float32), np.zeros(sum(n_fine), np.float32), 0
    for u, d in enumerate((8, 10)):
        for c, p in zip(pack['leaves'], pack['leaf_path']):
            c, i = bytes(c[:d]).decode('ascii'), at + int(p[3 + u])
            o, _, more = (rows or {}).get(c, ((rename or {}).get(c, c), True, 0.0))
            o = old.get(o)
            near = kin.get((d, c[:8])) or kin.get((d, c[:6]))
            if o is not None:
                nq[i], ns[i], nb[i] = q[o], s[o], b[o] + more / w
            elif near:
                m = v[near].mean(0)
                ns[i], nb[i] = max(abs(m[:-1]).max() / 7, 1e-12), m[-1]
                x = (np.round(m[:-1] / ns[i]) + 8).astype(np.uint8)
                nq[i] = x[0::2] | x[1::2] << 4
        at += n_fine[u]
    return {'w.node4': nq, 'w.node.s': ns, 'w.node.b': nb}


def pack_other(tree_dir: Path, core_dir: Path, us_dir: Path, us_tree: Path, new_tree: Path, tariff: str, like: Path | None = None, same_codes: bool = False, rows: dict | None = None) -> dict:
    """別の国の 1 つの一式から、コアに合わせた小包を作る。葉の道筋の 0〜2 列はコアの節の番号に付け替える（2・4・6 桁のコードで引く）。
    doc_leaf: コアの BMX の文書（コアのもとの一式の葉）ごとに、頭 6 桁が同じこの国の葉のうち、公式の文の語がいちばん重なる 1 つ（rev_update の b2 と同じ）。
    like: 前の版の小包の目録。あれば、その読み方（decode）・Other の重み（nodeBias）・確度の係数（calib・calibPrefix・calib2）を引き継ぐ（改訂のたびに当てはめ直さない）。
      読み方は国の小包のもの: もとの一式（join で戻したコアの国の一式）の decode は使わない。
    same_codes: コアを作ったときの国の改訂（番号の意味が同じ）。番号が新しい木にもある文書は、その葉に付ける。消えた葉の文書は、跡継ぎ（rows）があればその葉、無ければ語の重なりで選ぶ。
      全部の文書がそのままの葉に付くなら doc_leaf を置かない（split で作った小包と同じ形。join で組み直せる）。"""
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
    ut, nt = RU.load_usitc_records(us_tree), RU.load_usitc_records(new_tree)
    ulv, nlv = RU.build_canonical_levels(*ut, titles), RU.build_canonical_levels(*nt, titles)
    assert ulv['leaves'] == old_leaves and nlv['leaves'] == new_leaves, '木と一式の葉が合わない'
    terms = RU.bmx_terms(us_dir, uman, usec['tok.term'], len(usec['bmx.ptr']) - 1)
    pairs = RU.b2_pairs(old_leaves, dict(zip(ulv['leaves'], ulv['leaf_texts_bmx'])), new_leaves, nlv['leaf_texts_bmx'], terms, same_codes)
    doc_leaf = np.full(len(old_leaves), NONE, np.uint16)
    for oi, ni in pairs:
        doc_leaf[oi] = ni
    if same_codes:
        at = {c: i for i, c in enumerate(new_leaves)}
        heir = {o: c for c, (o, main, _) in (rows or {}).items() if main and (rows or {}).get(c[:8], ('', True))[1]}     # 8 桁も増えたなら、跡継ぎの 8 桁の下の葉だけ
        for oi, c in enumerate(old_leaves):
            if heir.get(c, c) in at:
                doc_leaf[oi] = at[heir.get(c, c)]
    if not (same_codes and old_leaves == new_leaves):
        pack['doc_leaf'] = doc_leaf
    if like:
        prev = json.loads(Path(like).read_text(encoding='utf-8'))
        man = {**{k: v for k, v in man.items() if k != 'decode'}, **{k: prev[k] for k in ('decode', 'nodeBias', 'calib', 'calibPrefix', 'calib2', 'words') if k in prev}}
        if 'words' in prev:
            pack.update(carry_words(RU.read_all(prev, (Path(like).parent / prev['file']).read_bytes()), pack, nn[3:], renamed(RD.diff(ut[0], nt[0])) if same_codes else None, rows, prev['words']['w']))
        if prev.get('nodeBias'):
            pack.pop('node.bias', None)
            b = other_bias(pack, nn[3:], prev['nodeBias']['other8'], prev['nodeBias']['other10'])
            if b.any():
                pack['node.bias'] = b
    pb = write_pack(core_dir, tariff, man, pack, cman)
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
    pb = write_pack(out, tariff, man, pack, cman)
    return {'core_bytes': cb, 'pack_bytes': pb, 'treeId': tid}


def join(core_dir: Path, tariff: str, out: Path) -> dict:
    """コアと、コアを作ったときの国の小包（doc_leaf なし = 文書が葉）から、前の 1 つの一式を組み直す（改訂で小包を作り直すときの、rev_update.py update のもと）。
    split の逆。コアの calib6・treeId・tariffs と、語の部品（words・w.*）は落とす（1 つの一式に無い）。コアの decode も落とす（1 つの一式の decode は、木の印）。"""
    cman = json.loads((core_dir / 'zeiban.json').read_text(encoding='utf-8'))
    pman = json.loads((core_dir / f'tariff-{tariff}.json').read_text(encoding='utf-8'))
    craw, praw = (core_dir / cman['file']).read_bytes(), (core_dir / pman['file']).read_bytes()
    core, pack = RU.read_all(cman, craw), RU.read_all(pman, praw)
    assert pman['coreTreeId'] == cman['treeId'], '小包がこのコアのものでない'
    assert 'doc_leaf' not in pack, 'コアを作ったときの国の小包だけ（doc_leaf のある小包は、コアの文書と葉が別）'
    nn = cman['n_nodes'] + pman['n_fine']
    base = sum(nn[:3])
    assert len(core['doc_path']) == nn[4] and (core['doc_path'] == pack['leaf_path'][:, :3]).all(), 'コアの文書と小包の葉の道筋が合わない'
    if 'node' in core and 'node4' in pack:          # コアの節だけが 1 バイトの一式（format 5 から）: 4 ビットにそろえてつなぐ。改訂で要るのは小包の節だけで、コアのファイルは変えない
        core['node4'], core['node4.n'] = RU.pack_node4(np.stack([RU.quant_int4_vec(v) for v in core.pop('node').reshape(base, -1)]))
    sec = {}
    for k, a in core.items():
        if k in ('doc_path', 'code6', *(('node.s',) if 'node4' in core else ())) or k.startswith('w.'):
            continue
        if k in ('node4', 'node4.n', 'node', 'node.s'):
            a = np.concatenate([a, pack[k]])
        elif k == 'label':
            a = np.frombuffer(a.tobytes() + b'\n' + pack[k].tobytes(), np.uint8)
        sec[k] = a
    if 'node.bias' in core or 'node.bias' in pack:
        b = np.zeros(sum(nn), np.float32)
        if 'node.bias' in core:
            b[:base] = core['node.bias']
        if 'node.bias' in pack:
            b[base:] = pack['node.bias']
        sec['node.bias'] = b
    for k, a in pack.items():
        if k not in sec and k not in ('node4', 'node4.n', 'node', 'node.s', 'label', 'node.bias') and not k.startswith('w.'):
            sec[k] = a
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in core_dir.iterdir():
        if f.is_file() and f.name not in ('zeiban.json', cman['file']) and not f.name.startswith('tariff-'):
            try:
                os.link(f, out / f.name)
            except OSError:
                shutil.copy2(f, out / f.name)
    ms, mb, mh = write_sections(out / 'zeiban.bin', sec)
    man = {k: v for k, v in cman.items() if k not in ('sections', 'bytes', 'sha256', 'treeId', 'calib6', 'decode', 'tariffs', 'n_nodes', 'file', 'format', 'rawSha256', 'rawBytes', 'words')}
    man.update({k: pman[k] for k in TREE_KEYS if k in pman and k != 'words'})
    man.update({'file': 'zeiban.bin', 'bytes': mb, 'sha256': mh, 'n_nodes': nn, 'sections': ms})
    (out / 'zeiban.json').write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {'bytes': mb, 'n_nodes': nn, 'htsRelease': man.get('htsRelease')}


def _structure_masks(labels: list[str], lp: np.ndarray, leaves: list[str], n8: int, n10: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """8・10 桁の節について、Other と同じ親の下の最後の枝を示すブールマスク (o8, l8, o10, l10) を返す。"""
    other = lambda t: t.split(' > ')[-1].startswith('Other')
    kids = collections.Counter(c[:8] for c in leaves)
    o8 = np.zeros(n8, bool)
    o10 = np.zeros(n10, bool)
    by6_8 = collections.defaultdict(set)
    by8_10 = collections.defaultdict(set)
    for i, c in enumerate(leaves):
        j6, j8, j10 = int(lp[i, 2]), int(lp[i, 3]), int(lp[i, 4])
        if other(labels[j8]):
            o8[j8] = True
        if other(labels[n8 + j10]) and kids[c[:8]] > 1:
            o10[j10] = True
        by6_8[j6].add(j8)
        by8_10[j8].add(j10)
    l8 = np.zeros(n8, bool)
    for s in by6_8.values():
        if len(s) > 1:
            l8[max(s)] = True
    l10 = np.zeros(n10, bool)
    for s in by8_10.values():
        if len(s) > 1:
            l10[max(s)] = True
    return o8, l8, o10, l10


def _bias_priors(bias: np.ndarray, o_mask: np.ndarray, l_mask: np.ndarray) -> dict[tuple[bool, bool], float]:
    """(is_other, is_last) の 4 区分について node.bias の中央値から構造バイアス事前分布を復元する。"""
    priors = {}
    for o in (False, True):
        for l in (False, True):
            m = (o_mask == o) & (l_mask == l)
            if m.any():
                priors[(o, l)] = float(np.median(bias[m]))
    priors.setdefault((False, False), 0.0)
    priors.setdefault((False, True), 0.0)
    priors.setdefault((True, False), 0.0)
    priors.setdefault((True, True), priors[(True, False)] + priors[(False, True)])
    return priors


def rebuild_trained_pack(
    base: Path,
    tariff: str,
    old_tree: Path,
    new_tree: Path,
    out: Path,
    strategy: str = 'blend',
    encoder_fn=None,
) -> dict:
    """学習済み小包（q146 メタデータ付き）の改訂再構築: コアを変更せず、存続・改番節の学習済みベクトル（alpha スケール込み）・
    node.bias・doc_leaf 無効化・calib2 を保持する。分かれた行（rev_update.py の heirs）は、跡継ぎがもとの行の学習した中身をそのまま受け継ぎ、ほかはもとの行に文の違いの分を足す。
    もとの行の無い新設節だけ、ゼロショット（既定 blend）と構造事前バイアスで初期化する。"""
    assert strategy in ('parent', 'encoder', 'blend'), f'未対応の strategy: {strategy}'
    cman = json.loads((base / 'zeiban.json').read_text(encoding='utf-8'))
    pman = json.loads((base / f'tariff-{tariff}.json').read_text(encoding='utf-8'))
    assert pman['coreTreeId'] == cman['treeId'], '小包がこのコアのものでない'
    q146 = pman.get('q146')
    assert q146, 'q146 メタデータが無い小包では使えない'

    craw = (base / cman['file']).read_bytes()
    praw = (base / pman['file']).read_bytes()
    core, old_pack = RU.read_all(cman, craw), RU.read_all(pman, praw)
    assert 'doc_leaf' in old_pack, '学習済み小包に doc_leaf 区画が無い'
    alpha8, alpha10 = float(q146['alpha8']), float(q146['alpha10'])
    assert q146.get('docLeafDisabled') or bool((old_pack['doc_leaf'] == NONE).all()), 'docLeafDisabled でない学習済み小包は未対応'

    idx2 = {bytes(core['code6'][j]).decode('ascii'): j for j in range(len(core['code6']))}
    idx0, idx1 = {}, {}
    for j0, j1, j2 in core['doc_path']:
        c6 = bytes(core['code6'][int(j2)]).decode('ascii')
        idx0[c6[:2]] = int(j0)
        idx1[c6[:4]] = int(j1)
    assert [len(idx0), len(idx1), len(idx2)] == cman['n_nodes'], 'コアの 2・4・6 桁節数が合わない'
    core_labels = core['label'].tobytes().decode('utf-8').split('\n')
    titles = {c2: core_labels[j0] for c2, j0 in idx0.items()}

    old_tr, _ = RU.load_usitc_records(old_tree)
    new_tr, new_recs = RU.load_usitc_records(new_tree)
    diff_obj = RD.diff(old_tr, new_tr)
    new_lv = RU.build_canonical_levels(new_tr, new_recs, titles)
    new_n8, new_n10 = new_lv['n_nodes'][3], new_lv['n_nodes'][4]

    lp = new_lv['leaf_path'].copy()
    for t, (d, idx) in enumerate(((2, idx0), (4, idx1), (6, idx2))):
        lp[:, t] = [idx[c[:d]] for c in new_lv['leaves']]

    old_n8, old_n10 = pman['n_fine']
    old_leaves = [bytes(r).decode('ascii') for r in old_pack['leaves']]
    old_lp = old_pack['leaf_path'].astype(np.int64)
    old_labels = old_pack['label'].tobytes().decode('utf-8').split('\n')
    old_c8_idx = {}
    for i, c in enumerate(old_leaves):
        c8, j8 = c[:8], int(old_lp[i, 3])
        if c8 in old_c8_idx:
            assert old_c8_idx[c8] == j8
        else:
            old_c8_idx[c8] = j8
    assert len(old_c8_idx) == old_n8
    old_c10_idx = {c: int(old_lp[i, 4]) for i, c in enumerate(old_leaves)}
    assert len(old_c10_idx) == old_n10
    rename_rev = renamed(diff_obj)
    kin = RU.heirs(old_tr, new_tr, docs=False) if strategy == 'blend' and 'words' in pman else {}      # 足す定数は語の部品に入れるので、部品のある小包だけ
    old_row = lambda c: old_c8_idx[c] if len(c) == 8 else old_n8 + old_c10_idx[c]

    old_q = RU.unpack_node4(old_pack['node4'])
    old_u = old_q.astype(np.float64) / np.maximum(np.linalg.norm(old_q.astype(np.float64), axis=1, keepdims=True), 1e-12)
    pool8 = collections.defaultdict(list)
    for c8, j8 in old_c8_idx.items():
        for anc in (6, 4, 2):
            pool8[c8[:anc]].append(old_u[j8])
    pool10 = collections.defaultdict(list)
    for c10, j10 in old_c10_idx.items():
        for anc in (8, 6, 4, 2):
            pool10[c10[:anc]].append(old_u[old_n8 + j10])
    global_mean = old_u[old_n8:].mean(axis=0)
    global_mean = global_mean / max(float(np.linalg.norm(global_mean)), 1e-12)

    def parent_vec_for(lv: int, code: str) -> np.ndarray:
        if lv == 3:
            order = ((6, pool8), (4, pool8), (2, pool8), (6, pool10), (4, pool10), (2, pool10))
        else:
            order = ((8, pool10), (6, pool10), (4, pool10), (2, pool10), (8, pool8), (6, pool8), (4, pool8), (2, pool8))
        for anc, pool in order:
            cand = pool.get(code[:anc])
            if cand:
                v = np.mean(cand, axis=0)
                return v / max(float(np.linalg.norm(v)), 1e-12)
        return global_mean

    missing = []
    for j, c8 in enumerate(new_lv['codes'][3]):
        if c8 not in old_c8_idx and not (c8 in kin and kin[c8][1]):
            missing.append((3, j, new_lv['texts'][3][j]))
    for j, c10 in enumerate(new_lv['codes'][4]):
        src_c = rename_rev.get(c10, c10)
        if src_c not in old_c10_idx and not (c10 in kin and kin[c10][1]):
            missing.append((4, j, new_lv['texts'][4][j]))
    for t, j, txt in missing[:]:                                              # 分かれた行は、もとの行と共通の段までの文も読む
        c = new_lv['codes'][t][j]
        if c in kin:
            missing.append((t, c, ' > '.join(txt.split(' > ')[:kin[c][2]])))

    enc_vecs = {}
    if missing and strategy in ('encoder', 'blend'):
        by_txt = {}
        if encoder_fn is not None:
            for _, _, txt in missing:
                if txt not in by_txt:
                    by_txt[txt] = np.asarray(encoder_fn(txt), dtype=np.float64)
        else:
            py_dir = str(Path(__file__).resolve().parent.parent / 'py')
            if py_dir not in sys.path:
                sys.path.insert(0, py_dir)
            import zeiban as ZB  # noqa: E402
            z = ZB.Zeiban(base)
            r = z.base
            pre = z.g6['text_prefix']
            for _, _, txt in missing:
                if txt not in by_txt:
                    raw = np.asarray(z.gtk.encode(pre + txt).ids, np.int64)
                    ids = np.searchsorted(z.gid, raw)
                    q = (r['q_w'].astype(np.float64) @ r['state'](ids) + r['q_b']).reshape(5, 256)
                    by_txt[txt] = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        for lv, j, txt in missing:
            enc_vecs[(lv, j)] = by_txt[txt][lv]

    new_node4 = np.empty((new_n8 + new_n10, old_pack['node4'].shape[1]), dtype=np.uint8)
    new_node4_n = np.empty(new_n8 + new_n10, dtype=np.float32)
    src_pos8, src_pos10 = {}, {}
    copied = zeroshot = 0
    made = {}

    def from_kin(t: int, j: int, c: str, at: int) -> None:
        o, main, _, n = kin[c]
        i, const = old_row(o), 0.0
        new_node4[at], new_node4_n[at] = old_pack['node4'][i], old_pack['node4.n'][i]
        if not main:
            size = float(old_pack['node4.n'][i]) * float(np.linalg.norm(old_q[i]))
            qv, size, const = RU.split_row(old_u[i], size, enc_vecs[(t, j)] - enc_vecs[(t, c)], float(core['g.scale'][t]), n, RU.KIN_EVEN if main is None else RU.KIN_BARE[t])
            pr, nr = RU.pack_node4(qv[None, :])
            new_node4[at], new_node4_n[at] = pr[0], np.float32(nr[0] * size)
        made[c] = [o, main, const]

    for j, c8 in enumerate(new_lv['codes'][3]):
        if c8 in old_c8_idx:
            oi = old_c8_idx[c8]
            new_node4[j] = old_pack['node4'][oi]
            new_node4_n[j] = old_pack['node4.n'][oi]
            src_pos8[j] = oi
            copied += 1
        elif c8 in kin:
            from_kin(3, j, c8, j)
        else:
            vf = parent_vec_for(3, c8) if strategy == 'parent' else enc_vecs[(3, j)] if strategy == 'encoder' else (0.5 * parent_vec_for(3, c8) + 0.5 * enc_vecs[(3, j)])
            qv = RU.quant_int4_vec(vf)
            pr, nr = RU.pack_node4(qv[None, :])
            new_node4[j] = pr[0]
            new_node4_n[j] = np.float32(nr[0] * alpha8)
            zeroshot += 1

    for j, c10 in enumerate(new_lv['codes'][4]):
        src_c = rename_rev.get(c10, c10)
        if c10 in kin:
            from_kin(4, j, c10, new_n8 + j)
        elif src_c in old_c10_idx:
            oi = old_c10_idx[src_c]
            new_node4[new_n8 + j] = old_pack['node4'][old_n8 + oi]
            new_node4_n[new_n8 + j] = old_pack['node4.n'][old_n8 + oi]
            src_pos10[j] = oi
            copied += 1
        else:
            vf = parent_vec_for(4, c10) if strategy == 'parent' else enc_vecs[(4, j)] if strategy == 'encoder' else (0.5 * parent_vec_for(4, c10) + 0.5 * enc_vecs[(4, j)])
            qv = RU.quant_int4_vec(vf)
            pr, nr = RU.pack_node4(qv[None, :])
            new_node4[new_n8 + j] = pr[0]
            new_node4_n[new_n8 + j] = np.float32(nr[0] * alpha10)
            zeroshot += 1

    new_labels_fine = new_lv['label_bytes'].decode('utf-8').split('\n')[sum(new_lv['n_nodes'][:3]):]
    assert len(new_labels_fine) == new_n8 + new_n10

    new_bias = None
    if 'node.bias' in old_pack:
        old_o8, old_l8, old_o10, old_l10 = _structure_masks(old_labels, old_lp, old_leaves, old_n8, old_n10)
        new_o8, new_l8, new_o10, new_l10 = _structure_masks(new_labels_fine, lp, new_lv['leaves'], new_n8, new_n10)
        old_b = old_pack['node.bias']
        p8 = _bias_priors(old_b[:old_n8], old_o8, old_l8)
        p10 = _bias_priors(old_b[old_n8:], old_o10, old_l10)
        new_bias = np.zeros(new_n8 + new_n10, dtype=np.float32)
        for j in range(new_n8):
            nk = (bool(new_o8[j]), bool(new_l8[j]))
            if j in src_pos8:
                oi = src_pos8[j]
                ok = (bool(old_o8[oi]), bool(old_l8[oi]))
                new_bias[j] = old_b[oi] if nk == ok else np.float32(float(old_b[oi]) - p8[ok] + p8[nk])
            elif new_lv['codes'][3][j] in made:
                new_bias[j] = old_b[old_row(made[new_lv['codes'][3][j]][0])]
            else:
                new_bias[j] = np.float32(p8[nk])
        for j in range(new_n10):
            nk = (bool(new_o10[j]), bool(new_l10[j]))
            if j in src_pos10:
                oi = src_pos10[j]
                ok = (bool(old_o10[oi]), bool(old_l10[oi]))
                new_bias[new_n8 + j] = old_b[old_n8 + oi] if nk == ok else np.float32(float(old_b[old_n8 + oi]) - p10[ok] + p10[nk])
            elif new_lv['codes'][4][j] in made:
                new_bias[new_n8 + j] = old_b[old_row(made[new_lv['codes'][4][j]][0])]
            else:
                new_bias[new_n8 + j] = np.float32(p10[nk])

    pack = {
        'node4': new_node4,
        'node4.n': new_node4_n,
        'label': np.frombuffer('\n'.join(new_labels_fine).encode('utf-8'), np.uint8),
        'leaf_path': lp,
        'leaves': np.frombuffer(''.join(new_lv['leaves']).encode('ascii'), np.uint8).reshape(-1, 10),
        'duty': np.frombuffer(new_lv['duty_bytes'], np.uint8),
        'leaf_duty': new_lv['leaf_duty'],
        'units': np.frombuffer(new_lv['units_bytes'], np.uint8),
        'leaf_units': new_lv['leaf_units'],
        'leaf_attr': RU.build_leaf_attr(new_lv),
        'doc_leaf': np.full(len(core['doc_path']), NONE, np.uint16),
    }
    if new_bias is not None and new_bias.any():
        pack['node.bias'] = new_bias
    if 'words' in pman:
        pack.update(carry_words(old_pack, pack, [new_n8, new_n10], rename_rev, made, pman['words']['w']))

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in base.iterdir():
        if f.is_file() and not f.name.startswith('tariff-'):
            try:
                os.link(f, out / f.name)
            except OSError:
                shutil.copy2(f, out / f.name)

    new_man = {k: pman[k] for k in TREE_KEYS if k in pman and k != 'nodeBias'}
    new_man['htsRelease'] = new_lv['release']
    new_man['n_nodes'] = new_lv['n_nodes']
    pb = write_pack(out, tariff, new_man, pack, cman)

    own_list = [p.name[len('tariff-'):-len('.json')] for p in sorted(base.glob('tariff-*.json')) if 'doc_leaf' not in json.loads(p.read_text(encoding='utf-8'))['sections']]
    return {
        'tariff': tariff,
        'own': own_list[0] if len(own_list) == 1 else '',
        'old': pman['htsRelease'],
        'strategy': ['--trained-pack', '--strategy', strategy],
        'update': {
            'born_leaves': len(diff_obj['born']),
            'gone_leaves': len(diff_obj['gone']),
            'copied_nodes': copied + sum(bool(m) for _, m, _ in made.values()),
            'zeroshot_nodes': zeroshot + sum(not m for _, m, _ in made.values()),
            **({'rows': made} if made else {}),
        },
        'pack': {'pack_bytes': pb, 'docs_mapped': 0, 'leaves_with_docs': 0, 'leaves': new_n10},
    }


def rebuild(base: Path, tariff: str, new_tree: Path, out: Path, trees: Path = Path(__file__).resolve().parent.parent / 'releases') -> dict:
    """改訂の小包: もとのリリースのコアと小包（base）から、新しい木（new_tree）の tariff の小包を作り、out にコアのファイル（硬いリンク）と一緒に置く。
    学習済みの小包（q146 と doc_leaf がある EU など）は rebuild_trained_pack で直接引き継ぐ。
    それ以外はコアを作ったときの国の小包（doc_leaf なし）を join で前の 1 つの一式に戻し、rev_update.py update で新しい木へ移してから pack する。
      同じ国の改訂: --strategy blend（番号で引き継ぎ、増えた節は親と公式の文から）・same_codes。
      未学習の別の国: --strategy parent --fresh-levels 8,10 --bmx-hs6 b2（番号で引き継がない）。
    Other の重みと確度の係数は、もとの小包から引き継ぐ。trees は、もとの版の JSON の置き場。"""
    import subprocess
    import tempfile
    pman_path = base / f'tariff-{tariff}.json'
    assert pman_path.exists(), f'もとのリリースに {tariff} の小包が無い'
    pman = json.loads(pman_path.read_text(encoding='utf-8'))
    if pman.get('q146') and 'doc_leaf' in pman['sections']:
        old_rel = pman['htsRelease']
        old = trees / tariff / f'{old_rel}.json.gz'
        if not old.exists():
            old = trees / f'{old_rel}.json.gz'
        assert old.exists(), f'{tariff} のもとの版の JSON が無い: {old}'
        return rebuild_trained_pack(base, tariff, old, new_tree, out)

    own = [p.name[len('tariff-'):-len('.json')] for p in sorted(base.glob('tariff-*.json')) if 'doc_leaf' not in json.loads(p.read_text(encoding='utf-8'))['sections']]
    assert len(own) == 1, f'コアを作ったときの国の小包（doc_leaf なし）が 1 つでない: {own}'
    own = own[0]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix='rebuild-', dir=out.parent))
    try:
        src = work / 'src'
        rel = join(base, own, src)['htsRelease']
        old = trees / f'{rel}.json.gz'
        assert old.exists(), f'コアを作ったときの版の JSON が無い: {old}'
        args = ['--strategy', 'blend'] if tariff == own else ['--strategy', 'parent', '--fresh-levels', '8,10', '--bmx-hs6', 'b2']
        p = subprocess.run([sys.executable, '-I', str(Path(__file__).resolve().parent / 'rev_update.py'), 'update', str(src), str(old), str(new_tree), str(work / 'one'), *args],
                           check=True, stdout=subprocess.PIPE, text=True)     # 途中の知らせと失敗の理由は標準エラーにそのまま出す
        stats = json.loads(p.stdout)
        for f in base.iterdir():
            if f.is_file() and not f.name.startswith('tariff-'):
                try:
                    os.link(f, out / f.name)
                except OSError:
                    shutil.copy2(f, out / f.name)
        r = pack_other(work / 'one', out, src, old, new_tree, tariff, like=base / f'tariff-{tariff}.json', same_codes=tariff == own, rows=stats.get('rows'))
    finally:
        shutil.rmtree(work)
    return {'tariff': tariff, 'own': own, 'old': rel, 'strategy': args, 'update': stats, 'pack': r}


def pin(core_dir: Path, release: str) -> dict:
    """コアの目録の tariffs に、フォルダにある小包ごとの (リリース, 小包の目録の sha256) を書く。包み（pip・npm）が、明示されたときに小包を取って確かめるのに使う。"""
    p = core_dir / 'zeiban.json'
    man = json.loads(p.read_text(encoding='utf-8'))
    man['tariffs'] = {f.name[len('tariff-'):-len('.json')]: {'release': release, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(core_dir.glob('tariff-*.json'))}
    tmp = p.with_suffix('.json.part')
    tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, p)                  # 硬いリンクの先は書き換えない（別のファイルにしてから置き換える）
    return man['tariffs']


def demo() -> None:
    import gzip
    import tempfile

    def unit(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base, trees = root / 'base', root / 'trees'
        base.mkdir()
        (trees / 'eu').mkdir(parents=True)

        old_recs = [
            {'htsno': '0101', 'indent': '0', 'description': 'Horses'},
            {'htsno': '0101.21.00', 'indent': '1', 'description': 'Purebred'},
            {'htsno': '0101.21.00', 'indent': '2', 'description': 'Mares'},
            {'htsno': '0101.21.00.10', 'indent': '3', 'description': 'Arabian'},
            {'htsno': '0101.21.00.90', 'indent': '3', 'description': 'Other'},
            {'htsno': '0101.21.05.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0101.21.10.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201', 'indent': '0', 'description': 'Beef'},
            {'htsno': '0201.10.00', 'indent': '1', 'description': 'Carcasses'},
            {'htsno': '0201.10.10', 'indent': '2', 'description': 'Boneless'},
            {'htsno': '0201.10.10.10', 'indent': '3', 'description': 'Veal'},
            {'htsno': '0201.10.20', 'indent': '2', 'description': 'Bone-in'},
            {'htsno': '0201.10.20.10', 'indent': '3', 'description': 'Kept line'},
            {'htsno': '0201.10.20.20', 'indent': '3', 'description': 'Dropped line'},
            {'htsno': '0201.10.90.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.20.00', 'indent': '1', 'description': 'Other cuts'},
            {'htsno': '0201.20.10.00', 'indent': '2', 'description': 'With bone'},
            {'htsno': '0201.20.90.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.40.00', 'indent': '1', 'description': 'Minced'},
            {'htsno': '0201.40.10.00', 'indent': '2', 'description': 'Fresh'},
            {'htsno': '0201.40.20.00', 'indent': '2', 'description': 'Frozen'},
            {'htsno': '0201.50.00', 'indent': '1', 'description': 'Offal'},
            {'htsno': '0201.50.00.10', 'indent': '2', 'description': 'For pharmacy'},
            {'htsno': '0201.50.00.90', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.60.00.00', 'indent': '1', 'description': 'Tongues'},
        ]
        new_recs = [
            {'htsno': '0101', 'indent': '0', 'description': 'Horses'},
            {'htsno': '0101.21.00', 'indent': '1', 'description': 'Purebred'},
            {'htsno': '0101.21.00', 'indent': '2', 'description': 'Mares'},
            {'htsno': '0101.21.00.10', 'indent': '3', 'description': 'Arabian'},
            {'htsno': '0101.21.00.20', 'indent': '3', 'description': 'Yearling'},
            {'htsno': '0101.21.00.90', 'indent': '3', 'description': 'Other'},
            {'htsno': '0101.21.05.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0101.21.10.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0101.21.90.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201', 'indent': '0', 'description': 'Beef'},
            {'htsno': '0201.10.00', 'indent': '1', 'description': 'Carcasses'},
            {'htsno': '0201.10.10', 'indent': '2', 'description': 'Boneless'},
            {'htsno': '0201.10.10.15', 'indent': '3', 'description': 'Veal'},
            {'htsno': '0201.10.20', 'indent': '2', 'description': 'Bone-in'},
            {'htsno': '0201.10.20.10', 'indent': '3', 'description': 'Kept line'},
            {'htsno': '0201.10.90.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.20.00', 'indent': '1', 'description': 'Other cuts'},
            {'htsno': '0201.20.10.00', 'indent': '2', 'description': 'With bone'},
            {'htsno': '0201.20.90.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.40.00', 'indent': '1', 'description': 'Minced'},
            {'htsno': '0201.40.10.00', 'indent': '2', 'description': 'Fresh'},
            {'htsno': '0201.40.20.00', 'indent': '2', 'description': 'Frozen'},
            {'htsno': '0201.40.90.00', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.50.00', 'indent': '1', 'description': 'Offal'},
            {'htsno': '0201.50.10', 'indent': '2', 'description': 'Livers'},
            {'htsno': '0201.50.10.10', 'indent': '3', 'description': 'For pharmacy'},
            {'htsno': '0201.50.10.90', 'indent': '3', 'description': 'Other'},
            {'htsno': '0201.50.90', 'indent': '2', 'description': 'Other'},
            {'htsno': '0201.50.90.10', 'indent': '3', 'description': 'For pharmacy'},
            {'htsno': '0201.50.90.90', 'indent': '3', 'description': 'Other'},
            {'htsno': '0201.60.00', 'indent': '1', 'description': 'Tongues'},
            {'htsno': '0201.60.00.10', 'indent': '2', 'description': 'Salted'},
            {'htsno': '0201.60.00.20', 'indent': '2', 'description': 'Smoked'},
        ]
        old_tree = trees / 'eu' / 'XI-20261216.json.gz'
        new_tree = root / 'XI-20270102.json.gz'
        old_tree.write_bytes(gzip.compress(json.dumps({'release': 'XI-20261216', 'records': old_recs}).encode('utf-8')))
        new_tree.write_bytes(gzip.compress(json.dumps({'release': 'XI-20270102', 'records': new_recs}).encode('utf-8')))

        titles = {'01': 'Live animals', '02': 'Meat'}
        tr_old, recs_old = RU.load_usitc_records(old_tree)
        lv_old = RU.build_canonical_levels(tr_old, recs_old, titles)
        base_n = sum(lv_old['n_nodes'][:3])
        n8, n10 = lv_old['n_nodes'][3], lv_old['n_nodes'][4]
        core_doc_path = lv_old['leaf_path'][:, :3].copy()
        core_code6 = np.frombuffer(''.join(lv_old['codes'][2]).encode('ascii'), np.uint8).reshape(-1, 6)
        core_labels = lv_old['label_bytes'].decode('utf-8').split('\n')[:base_n]
        core_sec = {
            'code6': core_code6,
            'doc_path': core_doc_path,
            'label': np.frombuffer('\n'.join(core_labels).encode('utf-8'), np.uint8),
            'g.scale': np.full(5, 50, np.float32),
        }
        cs, cb, ch = write_sections(base / 'zeiban.bin', core_sec)
        tid = tree_id(core_code6, core_doc_path)
        cman = {'file': 'zeiban.bin', 'bytes': cb, 'sha256': ch, 'n_nodes': lv_old['n_nodes'][:3], 'treeId': tid, 'sections': cs}
        (base / 'zeiban.json').write_text(json.dumps(cman, indent=1) + '\n', encoding='utf-8')

        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(n8 + n10, 256))
        q_old = np.stack([RU.quant_int4_vec(v) for v in vecs])
        n4_old, n4n_old = RU.pack_node4(q_old)
        a8, a10 = 0.065, 0.128
        n4n_old[:n8] *= a8
        n4n_old[n8:] *= a10
        n4n_old = n4n_old.astype(np.float32)

        fine_labels = lv_old['label_bytes'].decode('utf-8').split('\n')[base_n:]
        o8, l8, o10, l10 = _structure_masks(fine_labels, lv_old['leaf_path'], lv_old['leaves'], n8, n10)
        p8_map = {(False, False): 0.0, (False, True): 0.2, (True, False): 0.9, (True, True): 1.1}
        p10_map = {(False, False): 0.0, (False, True): 1.4, (True, False): 0.6, (True, True): 2.0}
        b_old = np.zeros(n8 + n10, dtype=np.float32)
        for j in range(n8):
            b_old[j] = np.float32(p8_map[(bool(o8[j]), bool(l8[j]))])
        for j in range(n10):
            b_old[n8 + j] = np.float32(p10_map[(bool(o10[j]), bool(l10[j]))])
        b_old[2] = np.float32(float(b_old[2]) + 0.35)     # 01012110（元 is_last=True）への残差
        b_old[n8] = np.float32(float(b_old[n8]) - 0.25)   # 0101210010 への残差

        pack_old = {
            'node4': n4_old,
            'node4.n': n4n_old,
            'label': np.frombuffer('\n'.join(fine_labels).encode('utf-8'), np.uint8),
            'leaf_path': lv_old['leaf_path'],
            'leaves': np.frombuffer(''.join(lv_old['leaves']).encode('ascii'), np.uint8).reshape(-1, 10),
            'duty': np.frombuffer(lv_old['duty_bytes'], np.uint8),
            'leaf_duty': lv_old['leaf_duty'],
            'units': np.frombuffer(lv_old['units_bytes'], np.uint8),
            'leaf_units': lv_old['leaf_units'],
            'leaf_attr': RU.build_leaf_attr(lv_old),
            'doc_leaf': np.full(len(core_doc_path), NONE, np.uint16),
            'node.bias': b_old,
            'w.node4': rng.integers(1, 16, (n8 + n10, 64)).astype(np.uint8) * 17,
            'w.node.s': rng.uniform(0.01, 0.05, n8 + n10).astype(np.float32),
            'w.node.b': rng.normal(0, 1, n8 + n10).astype(np.float32),
        }
        pman_old = {
            'htsRelease': 'XI-20261216',
            'decode': 'hs6',
            'nodeBias': {'other8': 6.0, 'other10': 3.5},
            'q146': {'model': 'demo', 'alpha8': a8, 'alpha10': a10, 'docLeafDisabled': True},
            'n_nodes': lv_old['n_nodes'],
            'words': {'w': 0.5},
        }
        core = json.loads((base / 'zeiban.json').read_text(encoding='utf-8'))
        write_pack(base, 'eu', pman_old, pack_old, core)
        # 縮めて書いた小包（format 3・5 のコアに合わせるとき）は、縮めずに書いたものに戻せる。小さい区画は縮めないので、大きいものを 1 つ足す
        import pack_core
        for d, c in (('raw', core), ('f3', {**core, 'format': 3}), ('f5', {**core, 'format': 5})):
            (root / d).mkdir()
            write_pack(root / d, 'eu', pman_old, {**pack_old, 'zero': np.zeros(9000, np.uint8)}, c)
        for d in ('f3', 'f5'):
            pack_core.unpack(root / d, root / f'back-{d}', 'tariff-eu')
            assert (root / d / 'tariff-eu.bin').stat().st_size < (root / 'raw/tariff-eu.bin').stat().st_size
            assert all((root / f'back-{d}' / f).read_bytes() == (root / 'raw' / f).read_bytes() for f in ('tariff-eu.bin', 'tariff-eu.json'))

        # コアを作ったときの国の小包（doc_leaf なし）は、コアの節が 1 バイトでも、4 ビットの 1 つの一式に戻せる（米国の改訂の rebuild の 1 歩目）
        (root / 'us').mkdir()
        v6 = rng.normal(size=(base_n, 256))
        q6 = np.round(v6 / np.abs(v6).max(1, keepdims=True) * 127).astype(np.int8)
        cs, cb, ch = write_sections(root / 'us/zeiban.bin', {**core_sec, 'node': q6, 'node.s': (1 / np.linalg.norm(q6.astype(float), axis=1)).astype(np.float32)})
        cus = {**cman, 'bytes': cb, 'sha256': ch, 'sections': cs}
        (root / 'us/zeiban.json').write_text(json.dumps(cus), encoding='utf-8')
        write_pack(root / 'us', 'us', {'htsRelease': 'US', 'n_nodes': lv_old['n_nodes']}, {k: v for k, v in pack_old.items() if k != 'doc_leaf'}, cus)
        join(root / 'us', 'us', root / 'one')
        one = load(root / 'one')[1]
        assert one['node4'].shape == (base_n + n8 + n10, 128) and 'node' not in one and 'node.s' not in one
        assert np.array_equal(one['node4'][base_n:], n4_old) and np.array_equal(one['node4.n'][base_n:], n4n_old)
        assert ((RU.unpack_node4(one['node4'][:base_n]) * one['node4.n'][:base_n, None] * v6).sum(1) / np.linalg.norm(v6, axis=1) > 0.98).all()

        # 1. 同一木での rebuild: tariff-eu.bin がバイト列まで一致し、q146 を保持・旧 nodeBias を除去
        out1 = root / 'out1'
        r1 = rebuild(base, 'eu', old_tree, out1, trees)
        assert (out1 / 'tariff-eu.bin').read_bytes() == (base / 'tariff-eu.bin').read_bytes()
        assert r1['update'] == {'born_leaves': 0, 'gone_leaves': 0, 'copied_nodes': n8 + n10, 'zeroshot_nodes': 0}
        m1 = json.loads((out1 / 'tariff-eu.json').read_text(encoding='utf-8'))
        assert m1['q146'] == pman_old['q146'] and 'nodeBias' not in m1
        assert m1['coreSha256'] == json.loads((out1 / 'zeiban.json').read_text(encoding='utf-8'))['sha256']      # コアの重みの指紋

        # 2. 差分木での rebuild_trained_pack: 存続・改番・新設・is_last 反転・alpha スケール・doc_leaf 無効化
        read = {}

        def mock_enc(txt: str) -> np.ndarray:
            arr = rng.normal(size=(5, 256))
            read[txt] = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            return read[txt]

        out2 = root / 'out2'
        r2 = rebuild_trained_pack(base, 'eu', old_tree, new_tree, out2, strategy='blend', encoder_fn=mock_enc)
        assert r2['update']['born_leaves'] == 10 and r2['update']['gone_leaves'] == 5     # 改番先も rev_diff の born に入る
        assert r2['update']['zeroshot_nodes'] == 7 and r2['pack'] == {'pack_bytes': (out2 / 'tariff-eu.bin').stat().st_size, 'docs_mapped': 0, 'leaves_with_docs': 0, 'leaves': 20}, r2
        m2 = json.loads((out2 / 'tariff-eu.json').read_text(encoding='utf-8'))
        assert m2['htsRelease'] == 'XI-20270102' and m2['q146'] == pman_old['q146']
        raw2 = (out2 / 'tariff-eu.bin').read_bytes()
        s2 = {k: np.frombuffer(raw2, s['dtype'], int(np.prod(s['shape'])), s['offset']).reshape(s['shape']) for k, s in m2['sections'].items()}
        assert (s2['doc_leaf'] == NONE).all()
        nn2 = m2['n_fine']
        new_c8 = ['01012100', '01012105', '01012110', '01012190', '02011010', '02011020', '02011090', '02012010', '02012090', '02014010', '02014020', '02014090', '02015010', '02015090', '02016000']
        new_c10 = ['0101210010', '0101210020', '0101210090', '0101210500', '0101211000', '0101219000', '0201101015', '0201102010', '0201109000', '0201201000', '0201209000', '0201401000', '0201402000', '0201409000', '0201501010', '0201501090', '0201509010', '0201509090', '0201600010', '0201600020']
        assert len(new_c8) == nn2[0] and len(new_c10) == nn2[1]
        # 存続 8d (01012100 -> 0) は vector, norm, bias すべて不変
        assert np.array_equal(s2['node4'][0], n4_old[0]) and s2['node4.n'][0] == n4n_old[0] and s2['node.bias'][0] == b_old[0]
        # 元 last だった 01012110 (old 2 -> new 2) は is_last が外れ、残差 +0.35 を保ったまま last prior が引かれる
        assert abs(float(s2['node.bias'][2]) - (0.9 + 0.35)) < 1e-5
        # もとの行の無い新設 8d（02014090。残る行に Other が無い）は alpha8 スケールと (Other=True, Last=True) 事前分布
        q2 = RU.unpack_node4(s2['node4'])
        un2 = 1.0 / np.maximum(np.sqrt((q2.astype(np.float64) ** 2).sum(1)), 1e-12)
        at2 = {c: i for i, c in enumerate(new_c8)} | {c: nn2[0] + i for i, c in enumerate(new_c10)}
        at0 = {c: i for i, c in enumerate(lv_old['codes'][3])} | {c: n8 + i for i, c in enumerate(lv_old['codes'][4])}
        assert abs(float(s2['node4.n'][at2['02014090']] / un2[at2['02014090']]) - a8) < 1e-6
        assert abs(float(s2['node.bias'][at2['02014090']]) - 1.1) < 1e-5
        # 改番葉 (0201101010 -> 0201101015, new leaf idx 6, old leaf idx 4) はベクトル・norm・bias を継承
        assert np.array_equal(s2['node4'][nn2[0] + 6], n4_old[n8 + 4])
        assert s2['node4.n'][nn2[0] + 6] == n4n_old[n8 + 4]
        assert s2['node.bias'][nn2[0] + 6] == b_old[n8 + 4]
        # その下の新設 10d 葉は alpha10 スケール。8d 配下が単一葉なので Other10 対象外
        assert abs(float(s2['node4.n'][at2['0201409000']] / un2[at2['0201409000']]) - a10) < 1e-6 and abs(float(s2['node.bias'][at2['0201409000']])) < 1e-5
        # 0101210010 (leaf idx 0) は残差 -0.25 を保持
        assert np.array_equal(s2['node4'][nn2[0]], n4_old[n8]) and abs(float(s2['node.bias'][nn2[0]]) - (-0.25)) < 1e-5
        # 語の部品の節: 存続・改番はそのまま。新設は、同じ 8 桁（無ければ同じ 6 桁）の仲間の平均
        old_w = [pack_old[k] for k in ('w.node4', 'w.node.s', 'w.node.b')]
        new_w = [s2[k] for k in ('w.node4', 'w.node.s', 'w.node.b')]
        assert m2['words'] == pman_old['words'] and all(np.array_equal(a[[0, nn2[0], nn2[0] + 6]], b[[0, n8, n8 + 4]]) for a, b in zip(new_w, old_w))
        new8, kin8 = at2['02014090'], [at0['02014010'], at0['02014020']]
        assert abs(new_w[2][at2['0201409000']] - old_w[2][[at0['0201401000'], at0['0201402000']]].mean()) < 1e-6 and abs(new_w[2][new8] - old_w[2][kin8].mean()) < 1e-6
        vec = lambda w: ((w[0] & 15).astype(float) - 8) * w[1][:, None]
        assert abs(vec(new_w)[new8] - vec(old_w)[kin8].mean(0)).max() <= new_w[1][new8] / 2 + 1e-6
        # 8 桁が分かれた（02015000 → 02015010・02015090）: 跡継ぎの 8 桁と、文が同じ 10 桁は、もとの行の中身（節・大きさ・バイアス・語の部品）のまま
        same = lambda c, o: all(np.array_equal(s2[k][at2[c]], pack_old[k][at0[o]]) for k in ('node4', 'node4.n', 'node.bias', 'w.node4', 'w.node.s', 'w.node.b'))
        assert same('02015090', '02015000') and all(same(c, o) for o in ('0201500010', '0201500090') for c in ('020150' + x + o[8:] for x in ('10', '90')))
        # 跡継ぎでない 8 桁: もとの行 ＋ 文の違いの向き。足す定数は語の部品に
        i, o = at2['02015010'], at0['02015000']
        u0 = unit(RU.unpack_node4(pack_old['node4'][[o]])[0].astype(float))
        d = unit(read['Beef > Offal > Livers'][3] - read['Beef > Offal'][3])
        k, mean, off, many = RU.KIN_BARE[3]
        want = a8 * u0 + k * d
        assert unit(q2[i].astype(float)) @ unit(want) > 0.97 and abs(float(s2['node4.n'][i] / un2[i]) / np.linalg.norm(want) - 1) < 1e-6 and s2['node.bias'][i] == b_old[o]
        assert np.array_equal(new_w[0][i], old_w[0][o]) and abs(float(new_w[2][i]) - (float(old_w[2][o]) + (-k * 50 * mean * float(d @ u0) - off) / 0.5)) < 1e-3
        # Other の無い分かれ方（0201600000 → 塩漬け・燻製）: 跡継ぎを決めず、どちらも もとの行 ＋ 文の違いの向き。引きは無い
        o, (k, mean, _, _) = at0['0201600000'], RU.KIN_EVEN
        u0 = unit(RU.unpack_node4(pack_old['node4'][[o]])[0].astype(float))
        for c, x in (('0201600010', 'Salted'), ('0201600020', 'Smoked')):
            i, d = at2[c], unit(read[f'Beef > Tongues > {x}'][4] - read['Beef > Tongues'][4])
            assert unit(q2[i].astype(float)) @ unit(a10 * u0 + k * d) > 0.97 and s2['node.bias'][i] == b_old[o] and r2['update']['rows'][c][:2] == ['0201600000', None]
            assert abs(float(new_w[2][i]) - (float(old_w[2][o]) - k * 50 * mean * float(d @ u0) / 0.5)) < 1e-3
        # 分かれた行（rev_update.py の rows）: もとの葉の節を写し、跡継ぎでない葉には、定数 ÷ 部品の倍率を足す
        kin_w = carry_words(pack_old, s2, nn2, None, {'0101210020': ['0101210010', False, -4.0], '0201101015': ['0201101010', True, 0.0]}, 0.5)
        assert np.array_equal(kin_w['w.node4'][[nn2[0] + 1, nn2[0] + 6]], old_w[0][[n8, n8 + 4]]) and np.allclose(kin_w['w.node.b'][[nn2[0] + 1, nn2[0] + 6]], old_w[2][[n8, n8 + 4]] - [8, 0])
    print('demo ok')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'demo':
        demo()
    elif a[0] == 'pin':
        print(json.dumps(pin(Path(a[1]), a[2])))
    elif a[0] == 'rebuild':
        print(json.dumps(rebuild(Path(a[1]), a[2], Path(a[3]), Path(a[4]), *(Path(x) for x in a[5:6]))))
    elif a[0] == 'join':
        print(json.dumps(join(Path(a[1]), a[2], Path(a[3]))))
    elif a[0] == 'pack':
        same = '--same-codes' in a
        a = [x for x in a if x != '--same-codes']
        print(json.dumps(pack_other(*map(Path, a[1:6]), a[6], Path(a[7]) if len(a) > 7 else None, same)))
    else:
        print(json.dumps(split(Path(a[0]), Path(a[1]), a[2] if len(a) > 2 else 'us')))
