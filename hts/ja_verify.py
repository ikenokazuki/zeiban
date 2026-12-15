#!/usr/bin/env python3
"""日本語の品名（区画 label_ja）を足した一式の確かめ。標準ライブラリだけ。

確かめること:
  1. 新しい一式で、実行ファイル・WASM（--py があれば参照用の実装も）の日本語の欄が、同じ番号・同じ選択肢の並びどうしで同じ
     （実行系の間では、元から確率の下の桁が違い、僅差で並びが替わることがあるので、応答の全体は比べない）
     --old-wasm があれば、新しい一式 × 新しい WASM から日本語の欄を除いたものが、元の一式 × 元の WASM と同じ
  2. 新しい一式 × 新しい実行ファイルの応答から日本語の欄を除くと、元の一式 × 元の実行ファイルの応答と同じ
  3. 元の一式 × 新しい実行ファイルの応答が、元の一式 × 元の実行ファイルと同じ（欄が足されない）
  4. 新しい一式 × 元の実行ファイルが止まらず、元の一式 × 元の実行ファイルと同じ応答
  5. ステッカーと人髪の descriptionJa
  6. 10 桁の質問の選択肢に日本語の欄が無い
  7. descriptionJa を持つ応答の割合が 0.99 以上

使い方:
  python3 hts/ja_verify.py <新しい一式> --base-bundle <元の一式> --bin <新しい実行ファイル> --wasm <新しい wasm> --old-bin <元の実行ファイル> [--old-wasm <元の wasm>] [--py <python>]
  python3 hts/ja_verify.py demo
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STICKER = {'name': 'Asamimichan message sticker', 'material': 'paper with plastic film laminated surface, self-adhesive, printed'}
EXTRA = [STICKER, {'name': 'Human hair, unworked'}, {'name': 'Mens crew neck t-shirt', 'prefix': '610910'}, {'name': 'メンズ 半袖 Tシャツ', 'material': '綿100%'}]
STICKER_JA = ('印刷した書籍、新聞、絵画その他の印刷物並びに手書き文書、タイプ文書、設計図及び図案 > その他の印刷物（印刷した絵画及び写真を含む。） > '
              'その他のもの（広告、商業用カタログその他これらに類する物品以外） > その他のもの（絵画、デザイン及び写真以外）')
COVERAGE_MIN = 0.99                                 # 27.16 も類の題名だけの descriptionJa が付くので、ふつうは 100%


def inputs():
    rows = [json.loads(x) for x in (ROOT / 'bench' / 'inputs.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    return rows + EXTRA


def ask(cmd, bundle, rows):
    """実行系に 1 行 1 件で渡して、応答の並びを返す。止まったら（終了コードが 0 でない・数が合わない）例外。"""
    p = subprocess.run([*map(str, cmd), str(bundle)], input=''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                       text=True, capture_output=True, check=True)
    outs = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    if len(outs) != len(rows):
        raise RuntimeError(f'応答の数が違う: {len(outs)} != {len(rows)}')
    return outs


def strip_ja(o):
    """応答から、今回足した日本語の欄（descriptionJa・6 桁と prefix の選択肢の labelJa・diffLabelJa）を除いたもの。
    属性の質問の labelJa と noneOfThese.labelJa は元からあるので残す。"""
    o = copy.deepcopy(o)
    for a in [o.get('hsCode') or {}] + o.get('alternates', []):
        a.pop('descriptionJa', None)
    for q in o.get('questions', []):
        if q.get('kind') == 'attribute':
            continue
        for x in q.get('options', []):
            x.pop('labelJa', None)
            x.pop('diffLabelJa', None)
    return o


def ja_view(o):
    """応答の日本語の欄だけ（番号ごと。選択肢は、質問の選択肢の並びごと。diffLabelJa は並びで変わるため）。
    実行系どうしの突き合わせに使う（点の僅差で並びが替わることがあるため）。"""
    v = {}
    for a in [o.get('hsCode') or {}] + o.get('alternates', []):
        v[a.get('code')] = a.get('descriptionJa')
    for q in o.get('questions', []):
        if q.get('kind') == 'attribute':
            continue
        keys = tuple(x.get('prefix') for x in q.get('options', []))
        for x in q.get('options', []):
            v[(q.get('kind') or q.get('digits'), keys, x.get('prefix'))] = (x.get('labelJa'), x.get('diffLabelJa'))
    return v


def ja_differs(a, b):
    """2 つの応答の、同じ鍵（番号・選択肢の並び）の日本語の欄が違うか。"""
    va, vb = ja_view(a), ja_view(b)
    return any(vb[k] != x for k, x in va.items() if k in vb)


def check(nn, nw, on, no, oo, py=None, ow=None):
    """応答の並び（新しい一式 × 新しい実行ファイル・新しい一式 × 新しい WASM・元の一式 × 新しい実行ファイル・
    新しい一式 × 元の実行ファイル・元の一式 × 元の実行ファイル・新しい一式 × 参照用の実装・元の一式 × 元の WASM）→ (通らない理由の並び, 割合)。"""
    rows, bad = inputs(), []
    diff = lambda a, b: [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    for who, other in (('WASM', nw), ('参照用の実装', py)):
        if other is not None and (d := [i for i, (x, y) in enumerate(zip(nn, other)) if ja_differs(x, y)]):
            bad.append(f'1: 実行ファイルと{who}で、同じ番号の日本語の欄が違う行 {d[:10]}')
    if ow is not None and (d := diff([strip_ja(x) for x in nw], ow)):
        bad.append(f'1: 日本語の欄を除いた WASM の応答が、元の WASM と違う行 {d[:10]}')
    if d := diff([strip_ja(x) for x in nn], oo):
        bad.append(f'2: 日本語の欄を除いた応答が、元と違う行 {d[:10]}')
    if d := diff(on, oo):
        bad.append(f'3: 元の一式で、新しい実行ファイルの応答が元と違う行 {d[:10]}')
    if d := diff(no, oo):
        bad.append(f'4: 新しい一式で、元の実行ファイルの応答が元と違う行 {d[:10]}')
    by = {json.dumps(r, sort_keys=True, ensure_ascii=False): o for r, o in zip(rows, nn)}
    got = (by[json.dumps(STICKER, sort_keys=True, ensure_ascii=False)].get('hsCode') or {}).get('descriptionJa')
    if got != STICKER_JA:
        bad.append(f'5: ステッカーの descriptionJa が違う: {got}')
    hair = by[json.dumps(EXTRA[1], sort_keys=True, ensure_ascii=False)]
    if hair['codes'][0].startswith('0501') and (hair['hsCode'].get('descriptionJa') or '').count(' > ') != 1:
        bad.append(f"5: 人髪（0501）の descriptionJa が 2 段でない: {hair['hsCode'].get('descriptionJa')}")
    if any('labelJa' in x or 'diffLabelJa' in x for o in nn for q in o.get('questions', []) if q.get('kind') == 'leaf10' for x in q['options']):
        bad.append('6: 10 桁の質問の選択肢に日本語の欄がある')
    if not any(q.get('kind') == 'leaf10' for o in nn for q in o.get('questions', [])):
        bad.append('6: 10 桁の質問が 1 つも出ていない（確かめにならない）')
    cov = sum(bool((o.get('hsCode') or {}).get('descriptionJa')) for o in nn) / len(nn)
    if cov < COVERAGE_MIN:
        bad.append(f'7: descriptionJa を持つ応答の割合が低い: {cov:.3f}')
    return bad, cov


def demo():
    o = {'hsCode': {'code': '4911998000', 'description': 'x', 'descriptionJa': 'あ'}, 'alternates': [{'code': '1', 'descriptionJa': 'い'}],
         'questions': [{'kind': 'attribute', 'options': [{'value': 'a', 'labelJa': '綿'}]},
                       {'kind': 'heading6', 'options': [{'prefix': '491199', 'labelJa': 'う', 'diffLabelJa': 'え'}], 'noneOfThese': {'labelJa': 'どれでもない'}},
                       {'digits': 2, 'options': [{'prefix': '49', 'labelJa': 'お'}]}]}
    s = strip_ja(o)
    assert s == {'hsCode': {'code': '4911998000', 'description': 'x'}, 'alternates': [{'code': '1'}],
                 'questions': [{'kind': 'attribute', 'options': [{'value': 'a', 'labelJa': '綿'}]},
                               {'kind': 'heading6', 'options': [{'prefix': '491199'}], 'noneOfThese': {'labelJa': 'どれでもない'}},
                               {'digits': 2, 'options': [{'prefix': '49'}]}]}, s
    assert o['hsCode']['descriptionJa'] == 'あ'                                     # もとの応答は変えない
    assert ja_view(o) == {'4911998000': 'あ', '1': 'い', ('heading6', ('491199',), '491199'): ('う', 'え'), (2, ('49',), '49'): ('お', None)}
    other = copy.deepcopy(o)
    other['questions'][1]['options'].append({'prefix': '482110', 'labelJa': 'か', 'diffLabelJa': 'き'})
    other['questions'][1]['options'][0]['diffLabelJa'] = 'く'                       # 選択肢の並びが違えば、差分の名前が違ってよい
    assert not ja_differs(o, other)
    other['hsCode']['descriptionJa'] = 'け'
    assert ja_differs(o, other)
    print('demo ok')


def main():
    ap = argparse.ArgumentParser(description='日本語の品名を足した一式の確かめ')
    ap.add_argument('new', help='新しい一式のフォルダ。demo と書くと自己確認だけ')
    ap.add_argument('--base-bundle', type=Path)
    ap.add_argument('--bin', type=Path)
    ap.add_argument('--wasm', type=Path)
    ap.add_argument('--old-bin', type=Path)
    ap.add_argument('--old-wasm', type=Path, help='元の wasm（あれば、WASM の応答も日本語の欄のほかは元と同じかを確かめる）')
    ap.add_argument('--py', type=Path, help='参照用の実装（py/zeiban.py）を走らせる python')
    a = ap.parse_args()
    if a.new == 'demo':
        return demo()
    if not (a.base_bundle and a.bin and a.wasm and a.old_bin):
        ap.error('--base-bundle・--bin・--wasm・--old-bin が要る')
    new, rows = Path(a.new), inputs()
    wasm = ['node', ROOT / 'js' / 'zeiban.mjs', a.wasm]
    nn, nw = ask([a.bin], new, rows), ask(wasm, new, rows)
    on, oo = ask([a.bin], a.base_bundle, rows), ask([a.old_bin], a.base_bundle, rows)
    no = ask([a.old_bin], new, rows)
    py = ask([a.py, ROOT / 'py' / 'zeiban.py'], new, rows) if a.py else None
    ow = ask(['node', ROOT / 'js' / 'zeiban.mjs', a.old_wasm], a.base_bundle, rows) if a.old_wasm else None
    bad, cov = check(nn, nw, on, no, oo, py, ow)
    print(f'入力 {len(rows)} 件・descriptionJa を持つ応答 {cov:.1%}')
    print('\n'.join(['確かめ: 通らなかった'] + [f'- {x}' for x in bad]) if bad else '確かめ: 通った')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
