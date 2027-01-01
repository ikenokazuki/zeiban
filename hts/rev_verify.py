#!/usr/bin/env python3
"""rev_update.py で組み立て直した一式の確かめ（下書きのリリースを作る前の関門。標準ライブラリだけ）。

確かめること:
  1. 目録: htsRelease が新しい版・zeiban.bin の大きさと sha256 が目録と同じ
  2. 葉: 一式の葉の並びが、新しい版の木の葉と同じ。類・項の文が空でない
  3. 動くこと: 実行ファイルと WASM が、合成の品（FIXTURES）の全部に、新しい木にある番号で答える
  4. もとの一式との比べ（同じ実行ファイルどうし）: 葉の増減が無ければ、答え・点・説明の文は同じ。あれば、1 位が保たれた割合を出す
  5. 実行ファイルと WASM の 1 位の一致（点は、int8 の丸めの境目で 0.2 ほどずれることがあるので比べない）

使い方:
  python3 hts/rev_verify.py demo
  python3 hts/rev_verify.py check <もとの一式> <新しい一式> <新しい版.json.gz> --bin <zeiban> --wasm <zeiban.wasm> [--stats stats.json]
  python3 hts/rev_verify.py pack <国> <もとのリリース（コアと小包）> <新しいコアと小包> <新しい版.json.gz> --bin <zeiban> --wasm <zeiban.wasm> [--stats rebuild.json] [--hold hold.txt]
    → 標準出力に報告（Markdown）。関門を通らなければ、終了コード 1。hold.txt には、人が見るまで公開しないほうがよい理由を書く（空なら、自動で公開してよい）
"""
import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hts import watch as W  # noqa: E402

FIXTURES = [
    {'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'},
    {'name': 'Plastic storage box with lid', 'material': 'polypropylene'},
    {'name': 'Stainless steel hex bolt M8', 'material': 'stainless steel'},
    {'name': 'Cordless electric hand drill 18V', 'description': 'lithium battery powered'},
    {'name': 'Womens leather ankle boots', 'material': 'leather upper, rubber sole'},
    {'name': 'Ceramic coffee mug', 'material': 'porcelain'},
    {'name': 'Wooden dining chair', 'material': 'oak wood'},
    {'name': 'Childrens plastic building blocks toy', 'material': 'ABS plastic'},
    {'name': 'Automatic drip coffee maker 900W', 'categories': 'kitchen appliances'},
    {'name': 'Cotton canvas travel backpack', 'material': 'cotton'},
]
KINDS = {'attribute', 'heading6', 'heading8', 'leaf10'}
SAME_SCORE = 1e-5                                          # 葉の増減が無いときの、もとの一式との点の差の上限
MOVED_MAX, GONE_MAX = 0.05, 0.25                            # 自動で公開してよい変化の上限: 替わった葉の割合・1 つの類で消えた葉の割合（米国 2025〜2026 年と EU の改訂 58 組の最大は 0.027・0.11）
KEEP_MIN, AGREE_MIN = 0.5, 0.8                              # 1 位が保たれた割合・実行ファイルと WASM の 1 位の一致の、下限（大きな壊れを止めるための線）
KIN_MIN = 0.9                                              # 消えた葉の公式の文で尋ねて、中身を引き継いだ葉が返る割合の下限（kin_lines）


def section(raw, s):
    """区画の中身のバイト列。zlib で縮めた区画は展開する（shuffle = 同じ位のバイトを集めて並べてあるので、数ごとに戻す）。"""
    assert s.get('codec') in (None, 'zlib'), f"この関数では読めない圧縮の形: {s['codec']}"
    b = raw[s['offset']:s['offset'] + s['size']]
    if s.get('codec') == 'zlib':
        b, w = zlib.decompress(b), s.get('shuffle', 1)
        n = len(b) // w
        b = bytes(b[j * n + i] for i in range(n) for j in range(w)) if w > 1 else b
    return b


def leaves_of(raw, man):
    """葉の番号の並び"""
    b, (n, w) = section(raw, man['sections']['leaves']).decode('ascii'), man['sections']['leaves']['shape']
    return [b[i * w:(i + 1) * w] for i in range(n)]


def bundle_leaves(d):
    """一式のフォルダ → (目録, 葉の番号の並び)。目録の大きさと sha256 が zeiban.bin と合わない・類か項の文が空なら止める。"""
    man = json.loads((d / 'zeiban.json').read_text(encoding='utf-8'))
    raw = (d / man['file']).read_bytes()
    assert len(raw) == man['bytes'], f"大きさが目録と違う: {len(raw)} != {man['bytes']}"
    assert hashlib.sha256(raw).hexdigest() == man['sha256'], 'sha256 が目録と違う'
    s = man['sections'].get('label')
    if s:                                                   # label は 1 行 1 節（類・項・号・8 桁・10 桁の順）。類と項には必ず文がある
        head = section(raw, s).decode('utf-8').split('\n')[:sum(man['n_nodes'][:2])]
        assert all(head), f"類か項の文が空: {sum(not x for x in head)} 行"
    return man, leaves_of(raw, man)


def bundle_units(d, man):
    """一式 → 葉ごとの数量の単位の並び（単位の区画の無い一式では None）。"""
    if 'units' not in man['sections']:
        return None
    raw = (d / man['file']).read_bytes()
    s, t = (section(raw, man['sections'][k]) for k in ('units', 'leaf_units'))
    kinds = [tuple(u for u in line.split('\t') if u) for line in s.decode('utf-8').split('\n')]
    return [kinds[int.from_bytes(t[i:i + 2], 'little')] for i in range(0, len(t), 2)]


def tree_units(recs):
    """版の JSON の行の並び → 10 桁の番号 → 数量の単位（その行に無ければ、単位の書いてある一番近い上の行）。
    更新の台本（木をたどる）とは別の数え方（字下げを積む）で出して、突き合わせる。"""
    out, stack = {}, []
    for r in recs:
        own = tuple(' '.join(str(u).split()) for u in (r.get('units') or []) if str(u).strip())
        stack = stack[:int(r.get('indent') or 0)] + [own]
        code = re.sub(r'\D', '', r.get('htsno') or '')
        if len(code) >= 8:
            out.setdefault(code.ljust(10, '0'), next((u for u in reversed(stack) if u), ()))
    return out


def ask(cmd, d, reqs=FIXTURES):
    p = subprocess.run([*cmd, str(d)], input='\n'.join(json.dumps(r) for r in reqs) + '\n', text=True, capture_output=True, check=True)
    return [json.loads(x) for x in p.stdout.splitlines() if x.strip()]


def sane(outs, release, leaves):
    """答えの並びの形の確かめ → 通らない理由の並び（空なら通った）。"""
    bad = []
    if len(outs) != len(FIXTURES):
        return [f'答えの数が違う: {len(outs)}']
    for i, o in enumerate(outs):
        if o.get('htsRelease') != release:
            bad.append(f'{i}: 版が違う')
        if len(o.get('codes', [])) != 5 or not all(c in leaves for c in o['codes']):
            bad.append(f'{i}: 木に無い番号、または 5 件でない')
        if not 0.0 <= o.get('confidenceScore', -1.0) <= 1.0:
            bad.append(f'{i}: 確度が 0〜1 でない')
        if any(q.get('kind') not in KINDS for q in o.get('questions', [])):
            bad.append(f'{i}: 知らない種類の質問')
    return bad


def compare(base, new, same_tree):
    """もとの一式の答えと、新しい一式の答え（同じ実行ファイル）→ (1 位が保たれた割合, 点の差の最大, 通らない理由の並び)。"""
    keep = sum(a['codes'][0] == b['codes'][0] for a, b in zip(base, new)) / len(base)
    diff = max((abs(x - y) for a, b in zip(base, new) if a['codes'] == b['codes'] for x, y in zip(a['scores'], b['scores'])), default=0.0)
    bad = []
    text = lambda o: (o.get('hsCode') or {}).get('description')
    if same_tree and (any(a['codes'] != b['codes'] or text(a) != text(b) for a, b in zip(base, new)) or diff > SAME_SCORE):
        bad.append(f'葉の増減が無いのに、答え・説明の文・点のどれかが変わった（点の差の最大 {diff:.2e}）')
    if keep < KEEP_MIN:
        bad.append(f'1 位が保たれた割合が低い: {keep:.2f}')
    return keep, diff, bad


def ja_line(stats):
    """報告の、日本語の品名の 1 行（stats に無ければ書かない）。"""
    if 'ja_missing6' not in stats:
        return []
    m = stats['ja_missing6']
    head = '、'.join(m[:20]) + (f' ほか {len(m) - 20} 件' if len(m) > 20 else '')
    return [f'- 日本語の品名（6 桁まで）: 日本語の無い 6 桁 {len(m)} 件' + (f'（{head}）' if m else '')]


def check(a):
    man0, leaves0 = bundle_leaves(a.base)
    man, leaves = bundle_leaves(a.new)
    tree = set(W.load(a.tree).leaf_of)
    release = a.tree.name.split('.')[0]
    bad = []
    if man['htsRelease'] != release:
        bad.append(f"目録の版が違う: {man['htsRelease']}")
    if leaves != sorted(tree):
        bad.append(f'葉の並びが新しい版の木と違う（一式 {len(leaves)}・木 {len(tree)}）')
    units = bundle_units(a.new, man)
    if units is None:
        bad += ['もとの一式にある数量の単位が、新しい一式に無い'] if 'units' in man0['sections'] else []
    else:
        j = json.loads(gzip.open(a.tree, 'rt', encoding='utf-8').read())
        want = tree_units(j['records'] if isinstance(j, dict) else j)
        wrong = sum(want.get(c) != u for c, u in zip(leaves, units))
        bad += [f'数量の単位が版の JSON と違う葉: {wrong}'] if wrong else []
    native, wasm = [str(a.bin)], ['node', str(ROOT / 'js/zeiban.mjs'), str(a.wasm)]
    n_new, w_new = ask(native, a.new), ask(wasm, a.new)
    if units is not None and not bad:                      # 応答の units が、一式の中身と同じ
        of = dict(zip(leaves, units))
        bad += [f'{who} {i}: 応答の数量の単位が一式と違う' for who, outs in (('実行ファイル', n_new), ('WASM', w_new)) for i, o in enumerate(outs) if o.get('codes') and o.get('units') != list(of.get(o['codes'][0], ()))]
    bad += [f'実行ファイル {x}' for x in sane(n_new, release, tree)] + [f'WASM {x}' for x in sane(w_new, release, tree)]
    keep = diff = agree = None
    if not bad:
        keep, diff, b = compare(ask(native, a.base), n_new, leaves == leaves0)
        agree = sum(x['codes'][0] == y['codes'][0] for x, y in zip(n_new, w_new)) / len(n_new)
        bad += b + ([f'実行ファイルと WASM の 1 位の一致が低い: {agree:.2f}'] if agree < AGREE_MIN else [])
    stats = json.loads(a.stats.read_text(encoding='utf-8')) if a.stats else {}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    fmt = lambda x, f: '—' if x is None else format(x, f)
    md = [f"# 一式の組み立て直し: {man0['htsRelease']} → {release}", '',
          f"**確かめ: {'通らなかった' if bad else '通った'}**", '',
          f"- 葉の数: {len(leaves0)} → {len(leaves)}（増えた {stats.get('born_leaves', '—')}・消えた {stats.get('gone_leaves', '—')}。公式の文から作ったベクトルの節 {stats.get('zeroshot_nodes', '—')}・そのまま写した節 {stats.get('copied_nodes', '—')}）",
          f"- 合成の品 {len(FIXTURES)} 件: 実行ファイルと WASM の 1 位の一致 {fmt(agree, '.0%')}・もとの一式から 1 位が保たれた割合 {fmt(keep, '.0%')}・番号の並びが同じ品での点の差の最大 {fmt(diff, '.2e')}",
          *ja_line(stats),
          f"- `zeiban.bin` {man['bytes']} B・sha256 `{man['sha256']}`", f"- `zeiban.json` sha256 `{sha(a.new / 'zeiban.json')}`"]
    md += ['', '## 通らなかった理由', ''] + [f'- {x}' for x in bad] if bad else []
    md += ['', '学習はし直していない。増えた葉のベクトルは、親のベクトルと公式の文から作ったもの（`hts/rev_update.py` の `blend`）。公開の前に、README の版・sha256 の記述を直すこと。']
    print('\n'.join(md))
    return 1 if bad else 0


def pack_leaves(d, tariff):
    """コアと小包のフォルダ → (コアの目録, 小包の目録, 小包の葉の番号の並び)。大きさと sha256 が目録と合わない・小包がこのコアのものでないなら止める。"""
    cman = json.loads((d / 'zeiban.json').read_text(encoding='utf-8'))
    man = json.loads((d / f'tariff-{tariff}.json').read_text(encoding='utf-8'))
    for m in (cman, man):
        raw = (d / m['file']).read_bytes()
        assert len(raw) == m['bytes'] and hashlib.sha256(raw).hexdigest() == m['sha256'], f"{m['file']} の大きさか sha256 が目録と違う"
    assert man['coreTreeId'] == cman['treeId'], '小包がこのコアのものでない（coreTreeId）'
    return cman, man, leaves_of(raw, man)


def word_rows(d, man, leaves):
    """小包 → 8・10 桁の番号 → 語の部品の節（hts/words.py の w.node4・w.node.s・w.node.b）のバイト。部品の無い小包なら空。"""
    if 'words' not in man:
        return {}
    from hts.rev_update import read_all         # numpy が要る。節の表は near4 でも縮めてあるので、展開してから比べる
    s, n8 = read_all(man, (d / man['file']).read_bytes()), man['n_fine'][0]
    row = lambda j: [s[k][j].tobytes() for k in ('w.node4', 'w.node.s', 'w.node.b')]
    out = {}
    for c, (j8, j10) in zip(leaves, s['leaf_path'][:, 3:].tolist()):    # 葉の道筋 = 2・4・6・8・10 桁の節の番号
        out[c[:8]], out[c] = row(j8), row(n8 + j10)
    return out


def kin_lines(tree, rows):
    """分かれた行の確かめの問い: 消えた葉 → (葉, その中身を引き継いだ葉の集まり, 公式の道筋の文の下の 3 段)。rows は split.py rebuild の stats の rows（増えた番号 → もとの番号・跡継ぎか・足した定数）。
    もとの小包がその葉を返す文なら、新しい小包は引き継いだ葉を返すはず。文だけから作った行が強すぎると、まわりの具体的な行に取られて、ここで落ちる。"""
    kin = {}
    for c, (o, main, _) in rows.items():
        if main and len(c) == 10:
            kin.setdefault(o, set()).add(c)
    text = lambda i: ' '.join(tree.nodes[i].text.split()).strip(' :')
    return [(o, kin[o], ', '.join([x for i in [*tree.ancestors(tree.leaf_of[o]), tree.leaf_of[o]] if (x := text(i))][-3:])) for o in sorted(kin)]


def too_big(old, new):
    """配布元のデータの欠けを疑うほど大きい変化 → 理由の並び（空なら、自動で公開してよい）"""
    old, new = set(old), set(new)
    n, gone, moved = Counter(c[:2] for c in old), Counter(c[:2] for c in old - new), len(old ^ new) / len(old)
    return [f'類 {k} の葉が {n[k]} のうち {g} 消えた' for k, g in sorted(gone.items()) if n[k] >= 10 and g / n[k] > GONE_MAX] + ([f'葉の {moved:.1%} が替わった'] if moved > MOVED_MAX else [])


def check_pack(a):
    """split.py rebuild で作った改訂の小包の確かめ。もとのリリース（コアと小包）と比べる。上の 1〜5 に加えて:
    コアのファイルがもとのリリースと同じ・小包の印（decode）と語の部品の重み（words）がもとの小包と同じ・両方の版にある番号の、語の部品の節がもとの小包と同じ・消えた葉の公式の文で、その中身を引き継いだ葉が返る（kin_lines）・6 桁をコアが決める小包（コアか小包の目録が decode: hs6）では、6 桁の答えと確度が、もとの小包の答えと 1 文字も違わない。
    どちらにも印の無い小包（v0.11.0 までのコアの米国。6 桁も葉の点で決める）は、版の葉の増減で 6 桁も動きうるので、この確かめはしない（1 位が保たれた割合は見る）。"""
    t = a.tariff
    cman0, man0, leaves0 = pack_leaves(a.base, t)
    cman, man, leaves = pack_leaves(a.new, t)
    tree = set(W.load(a.tree).leaf_of)
    release = a.tree.name.split('.')[0]
    bad = []
    if cman['sha256'] != cman0['sha256'] or (a.new / 'zeiban.json').read_bytes() != (a.base / 'zeiban.json').read_bytes():
        bad.append('コアがもとのリリースと違う')
    if man['htsRelease'] != release:
        bad.append(f"小包の目録の版が違う: {man['htsRelease']}")
    for k in ('decode', 'words'):
        if man.get(k) != man0.get(k):
            bad.append(f'小包の {k} がもとの小包と違う: {man0.get(k)} → {man.get(k)}')
    if leaves != sorted(tree):
        bad.append(f'葉の並びが新しい版の木と違う（小包 {len(leaves)}・木 {len(tree)}）')
    w0, w1 = word_rows(a.base, man0, leaves0), word_rows(a.new, man, leaves)
    same = w0.keys() & w1.keys()
    wrong = sum(w0[c] != w1[c] for c in same)
    bad += [f'語の部品の節が、もとの小包と違う番号: {wrong} / {len(same)}'] if wrong else []
    units = bundle_units(a.new, man)
    if units is None:
        bad += ['もとの小包にある数量の単位が、新しい小包に無い'] if 'units' in man0['sections'] else []
    else:
        j = json.loads(gzip.open(a.tree, 'rt', encoding='utf-8').read())
        want = tree_units(j['records'] if isinstance(j, dict) else j)
        wrong = sum(want.get(c) != u for c, u in zip(leaves, units))
        bad += [f'数量の単位が版の JSON と違う葉: {wrong}'] if wrong else []
    reqs = [{**r, 'tariff': t} for r in FIXTURES]
    native, wasm = [str(a.bin)], ['node', str(ROOT / 'js/zeiban.mjs'), str(a.wasm)]
    n_new, w_new = ask(native, a.new, reqs), ask(wasm, a.new, reqs)
    bad += [f'実行ファイル {x}' for x in sane(n_new, release, tree)] + [f'WASM {x}' for x in sane(w_new, release, tree)]
    stats = json.loads(a.stats.read_text(encoding='utf-8')) if a.stats else {}
    up, pk = stats.get('update', {}), stats.get('pack', {})
    keep = diff = agree = six = None
    asked = kept = 0
    hs6 = 'hs6' in (cman.get('decode'), man.get('decode'))
    if not bad:
        n_base = ask(native, a.base, reqs)
        six = sum(x.get('sixDigit') != y.get('sixDigit') or x.get('sixDigitConfidence') != y.get('sixDigitConfidence') for x, y in zip(n_base, n_new)) if hs6 else None
        bad += [f'6 桁の答えか確度が、もとの小包と違う品: {six}'] if six else []
        keep, diff, b = compare(n_base, n_new, leaves == leaves0)
        agree = sum(x['codes'][0] == y['codes'][0] for x, y in zip(n_new, w_new)) / len(n_new)
        bad += b + ([f'実行ファイルと WASM の 1 位の一致が低い: {agree:.2f}'] if agree < AGREE_MIN else [])
        if up.get('rows'):
            old = next(p for p in (ROOT / 'releases' / t / f"{man0['htsRelease']}.json.gz", ROOT / 'releases' / f"{man0['htsRelease']}.json.gz") if p.exists())
            lines = kin_lines(W.load(old), up['rows'])
            q = [{'name': x, 'prefix': o[:6], 'tariff': t} for o, _, x in lines]
            hit = [y['codes'][0] in cs for (o, cs, _), x, y in zip(lines, ask(native, a.base, q), ask(native, a.new, q)) if x['codes'][0] == o] if q else []
            asked, kept = len(hit), sum(hit)
            bad += [f'消えた葉の公式の文で、その中身を引き継いだ葉が返る割合が低い: {kept} / {asked}'] if kept < KIN_MIN * asked else []
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    fmt = lambda x, f: '—' if x is None else format(x, f)
    md = [f"# 国の小包 {t} の組み立て直し: {man0['htsRelease']} → {release}", '',
          f"**確かめ: {'通らなかった' if bad else '通った'}**", '',
          f"- 葉の数: {len(leaves0)} → {len(leaves)}（増えた {up.get('born_leaves', '—')}・消えた {up.get('gone_leaves', '—')}。公式の文から作ったベクトルの節 {up.get('zeroshot_nodes', '—')}・そのまま写した節 {up.get('copied_nodes', '—')}）",
          ('- コアの BMX（8・10 桁の doc_leaf）は無効のまま引き継いだ'
           if man.get('q146', {}).get('docLeafDisabled')
           else f"- コアの BMX の文書 {pk.get('docs_mapped', '—')} 件を、この小包の葉 {pk.get('leaves_with_docs', '—')} 個に付けた"),
          f"- 合成の品 {len(FIXTURES)} 件: {'6 桁の答えと確度はもとの小包と同じ・' if six == 0 else ''}実行ファイルと WASM の 1 位の一致 {fmt(agree, '.0%')}・もとの小包から 1 位が保たれた割合 {fmt(keep, '.0%')}・番号の並びが同じ品での点の差の最大 {fmt(diff, '.2e')}",
          *([f'- 分かれた行: 消えた葉の公式の文のうち、もとの小包がその葉を返す {asked} 件で、中身を引き継いだ葉が返る {kept} 件'] if asked else []),
          f"- コアはもとのリリースのまま（`zeiban.bin` sha256 `{cman['sha256']}`）",
          f"- `tariff-{t}.bin` {man['bytes']} B・sha256 `{man['sha256']}`", f"- `tariff-{t}.json` sha256 `{sha(a.new / f'tariff-{t}.json')}`"]
    md += ['', '## 通らなかった理由', ''] + [f'- {x}' for x in bad] if bad else []
    note = (f"学習はし直していない。存続する 8・10 桁の学習済みベクトル・バイアス・確度の係数（および doc_leaf 無効化）はもとの小包から引き継ぎ、増えた節だけ親と公式の文から補った（`hts/split.py rebuild`。`{' '.join(stats.get('strategy', []))}`）。"
            if man.get('q146')
            else f"学習はし直していない。Other の重みと確度の係数は、もとの小包のものを引き継いだ（`hts/split.py rebuild`。`{' '.join(stats.get('strategy', []))}`）。")
    md += ['', note]
    if a.hold:
        a.hold.write_text(''.join(f'- {x}\n' for x in too_big(leaves0, leaves)), encoding='utf-8')
    print('\n'.join(md))
    return 1 if bad else 0


def demo():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        raw = b'\0' * 64 + b'01012100000101290010'
        man = {'file': 'zeiban.bin', 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'htsRelease': 'X', 'sections': {'leaves': {'offset': 64, 'size': 20, 'shape': [2, 10]}}}
        (d / 'zeiban.bin').write_bytes(raw)
        (d / 'zeiban.json').write_text(json.dumps(man), encoding='utf-8')
        assert bundle_leaves(d)[1] == ['0101210000', '0101290010']
        # 縮めた区画も同じ並びになる（2 バイトの数は、下の位のバイトを先に集めた形）
        z = [zlib.compress(x) for x in (raw[64:], b'kg\tNo.\n\nkg', b'\2\0\1' + b'\0\0\0')]
        zm = {'file': 'z.bin', 'sections': {k: {'codec': 'zlib', 'offset': sum(map(len, z[:i])), 'size': len(z[i]), **x} for i, (k, x) in enumerate((('leaves', {'shape': [2, 10]}), ('units', {}), ('leaf_units', {'shuffle': 2})))}}
        (d / 'z.bin').write_bytes(b''.join(z))
        assert leaves_of(b''.join(z), zm) == ['0101210000', '0101290010'] and bundle_units(d, zm) == [('kg',), ('kg', 'No.'), ()]
        # 語の部品の節は、番号で引く（節の並びと圧縮の形が変わっても同じ・1 行ずれれば違う）
        import numpy as np
        from hts.rev_update import write_sections
        lv, g = ['0101210000', '0101290010', '0101290090'], np.random.default_rng(0)
        half = np.clip(g.integers(0, 16, 4096) + g.integers(-1, 2, (5, 4096)), 0, 15).astype(np.uint8)       # 似た 5 行（near4 がいちばん小さくなる）
        node, size = half[:, ::2] | half[:, 1::2] << 4, np.arange(5, dtype=np.float32)
        def rows(path, order, squeeze, codec):
            sec, *_ = write_sections(d / 'p.bin', {'leaf_path': np.array([(0, 0, 0, *p) for p in path], np.uint16), 'w.node4': node[order], 'w.node.s': size[order], 'w.node.b': -size[order]}, squeeze)
            assert sec['w.node4'].get('codec') == codec
            return word_rows(d, {'file': 'p.bin', 'words': {'w': 1.0}, 'n_fine': [2, 3], 'sections': sec}, lv)
        one = rows([(0, 0), (1, 1), (1, 2)], [0, 1, 2, 3, 4], 0, None)
        assert one == {c: [node[i].tobytes(), size[i].tobytes(), (-size[i]).tobytes()] for i, c in enumerate(('01012100', '01012900', '0101210000', '0101290010', '0101290090'))}
        assert one == rows([(1, 2), (0, 0), (0, 1)], [1, 0, 3, 4, 2], 5, 'near4') and one != rows([(0, 0), (1, 1), (1, 2)], [0, 1, 4, 2, 3], 5, 'near4') and word_rows(d, {}, lv) == {}
        (d / 'zeiban.bin').write_bytes(raw[:-1] + b'9')         # 中身が変われば、sha256 で止まる
        try:
            bundle_leaves(d)
            raise SystemExit('sha256 の違いを見逃した')
        except AssertionError:
            pass
    recs = [{'htsno': '0101', 'indent': '0'}, {'htsno': '0101.21.00', 'indent': '1', 'units': ['No.']}, {'htsno': '0101.21.00.10', 'indent': '2', 'units': None},
            {'htsno': '', 'indent': '1', 'units': []}, {'htsno': '0101.29.00.10', 'indent': '2', 'units': ['No.', 'kg']}]
    assert tree_units(recs) == {'0101210000': ('No.',), '0101210010': ('No.',), '0101290010': ('No.', 'kg')}      # 無ければ上の行から。上にも無ければ空
    tree = W.T.parse_export([{'description': '', **r} for r in (recs[0], {**recs[1], 'description': 'Mares'}, {**recs[2], 'description': 'Arabian:'}, {**recs[4], 'description': 'Other', 'indent': '1'})], 'x')
    assert kin_lines(tree, {'0101210020': ['0101210010', True, 0.0], '0101210030': ['0101210010', False, -4.0], '01012200': ['01012100', True, 0.0], '0101290020': ['0101290010', None, 0.0]}) == [('0101210010', {'0101210020'}, 'Mares, Arabian')]
    ok = {'htsRelease': 'X', 'codes': ['a'] * 5, 'scores': [0.0] * 5, 'confidenceScore': 0.5, 'questions': [{'kind': 'leaf10'}]}
    outs = [dict(ok) for _ in FIXTURES]
    assert sane(outs, 'X', {'a'}) == [] and len(sane(outs, 'Y', {'a'})) == len(FIXTURES) and len(sane(outs, 'X', {'b'})) == len(FIXTURES) and sane(outs[:1], 'X', {'a'})
    moved = [dict(o, scores=[0.1] * 5) for o in outs]
    assert compare(outs, outs, True) == (1.0, 0.0, []) and compare(outs, moved, True)[2] and compare(outs, moved, False)[2] == []
    retold = [dict(o, hsCode={'description': 'x'}) for o in outs]
    assert compare(outs, retold, True)[2] and compare(outs, retold, False)[2] == []        # 葉が同じなら、説明の文も同じはず
    assert ja_line({}) == [] and ja_line({'ja_missing6': []}) == ['- 日本語の品名（6 桁まで）: 日本語の無い 6 桁 0 件']
    assert ja_line({'ja_missing6': ['271600']}) == ['- 日本語の品名（6 桁まで）: 日本語の無い 6 桁 1 件（271600）']
    assert ja_line({'ja_missing6': [str(i) for i in range(25)]})[0].endswith('19 ほか 5 件）')    # 多いときは頭の 20 件だけ並べる
    other = [dict(o, codes=['b'] * 5) for o in outs]
    assert compare(outs, other, False)[0] == 0.0 and compare(outs, other, False)[2]
    few = [f'{c:02d}{i:08d}' for c in (1, 2) for i in range(200)]
    assert too_big(few, few) == [] and too_big(few, few[3:] + ['0100009999']) == [] and too_big(few, few[:200]) == ['類 02 の葉が 200 のうち 200 消えた', '葉の 50.0% が替わった']
    assert len(too_big(few + ['0300000001'] * 1, few)) == 0 and too_big(few, few + [f'03{i:08d}' for i in range(30)]) == ['葉の 7.5% が替わった']      # 葉の少ない類が消えただけなら止めない
    print('demo ok')


def main():
    ap = argparse.ArgumentParser(description='組み立て直した一式の確かめ')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo')
    c = sub.add_parser('check')
    for name in ('base', 'new', 'tree'):
        c.add_argument(name, type=Path)
    c.add_argument('--bin', type=Path, required=True)
    c.add_argument('--wasm', type=Path, required=True)
    c.add_argument('--stats', type=Path)
    k = sub.add_parser('pack')
    k.add_argument('tariff')
    for name in ('base', 'new', 'tree'):
        k.add_argument(name, type=Path)
    k.add_argument('--bin', type=Path, required=True)
    k.add_argument('--wasm', type=Path, required=True)
    k.add_argument('--stats', type=Path, help='split.py rebuild の出力（JSON）')
    k.add_argument('--hold', type=Path, help='自動で公開しないほうがよい理由を書くファイル')
    a = ap.parse_args()
    sys.exit(demo() if a.cmd == 'demo' else check(a) if a.cmd == 'check' else check_pack(a))


if __name__ == '__main__':
    main()
