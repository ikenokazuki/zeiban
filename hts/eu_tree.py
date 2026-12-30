#!/usr/bin/env python3
"""EU の関税表（CN 8 桁・TARIC 10 桁）を、HMRC の Trade Tariff API の北アイルランド版から取り、USITC の JSON の形に直す。

北アイルランド版（/xi）は、EU の TARIC を英国が写したもの。英国の関税表（/xi なし）も同じ形で取れる。
直し方: 枝番（producline_suffix）80 の行だけ番号つき。申告できる行は 10 桁、ほかは末尾の 00 を落とした 8・6・4 桁。
枝番 80 以外は番号なしの題の行。字下げは number_indents。類の行は落とす。説明の '|' は空白の代わり。

使い方:
  python3 hts/eu_tree.py demo
  python3 hts/eu_tree.py fetch {xi|uk} <raw_dir>            # 類ごとの JSON を <raw_dir>/<kind>/chNN.json に（あれば取り直さない）
  python3 hts/eu_tree.py build {xi|uk} <raw_dir> <out.json.gz> [--release NAME]
  python3 hts/eu_tree.py check-cn <tree.json.gz> [--cn cn2026]   # 葉の頭 8 桁と EU 出版局の CN の 8 桁を突き合わせる
  python3 hts/eu_tree.py canon <tree.json.gz> <out.json>        # 段ごとの {番号: 道筋の文}（一式の節の文と同じ作り）
  python3 hts/eu_tree.py watch                                   # 北アイルランド版を取り直し、商品の行が変わっていれば releases/eu/ に保存（watch.yml）
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hts import tree as T  # noqa: E402

API = {'xi': 'https://www.trade-tariff.service.gov.uk/xi/api/v2', 'uk': 'https://www.trade-tariff.service.gov.uk/api/v2'}
SPARQL = 'https://publications.europa.eu/webapi/rdf/sparql'
UA = {'User-Agent': 'zeiban-research', 'Accept': 'application/json'}
WAIT = 1.0
CHAPTERS = [f'{n:02d}' for n in range(1, 98) if n != 77]


def get(url, accept=None):
    req = urllib.request.Request(url, headers={**UA, **({'Accept': accept} if accept else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fetch(kind, raw):
    d = Path(raw) / kind
    d.mkdir(parents=True, exist_ok=True)
    for ch in CHAPTERS:
        p = d / f'ch{ch}.json'
        if p.exists():
            continue
        body = get(f'{API[kind]}/goods_nomenclatures/chapter/{ch}')
        json.loads(body)                                  # 壊れた応答は書かない
        p.write_bytes(body)
        time.sleep(WAIT)


SUP, SUB = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻'), str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')


def clean(s):
    s = re.sub(r'<br\s*/?>', ' ', s or '', flags=re.I).replace('|', ' ')
    s = s.replace('!x!', '×').replace('!o!', '°').replace('!1!', ' ')          # 表の書き方の記号。!1! は箇条書きの改行
    s = re.sub(r'\$([0-9-])', lambda m: m[1].translate(SUP), s)                # $3 = 上付きの 3
    s = re.sub(r'@([0-9a-z])', lambda m: m[1].translate(SUB), s)               # @2 = 下付きの 2。英字（M@w）は記号だけ落とす
    return ' '.join(re.sub(r'</?[a-zA-Z]+[^>]*>', '', s).split())


def htsno(code, declarable):
    """10 桁の番号 → USITC の書き方。申告できる行は 10 桁、ほかは末尾の 00 を落とす（8・6・4 桁まで）。"""
    c = code
    if not declarable:
        for n in (8, 6, 4):
            if code[n:] == '0' * (10 - n):
                c = code[:n]
    parts = [c[:4]] + [c[i:i + 2] for i in range(4, len(c), 2)]
    return '.'.join(parts)


def to_records(items):
    """API の goods_nomenclature の属性の並び（番号・枝番の順）→ USITC の JSON の行。"""
    out = []
    for a in items:
        code, pls, ind = a['goods_nomenclature_item_id'], a['producline_suffix'], int(a['number_indents'])
        if code[2:] == '0' * 8:                           # 類の行
            continue
        if pls != '80':
            out.append({'htsno': '', 'indent': str(ind), 'description': clean(a['description'])})
        else:
            out.append({'htsno': htsno(code, bool(a['declarable'])), 'indent': str(ind), 'description': clean(a['description'])})
    return out


def build(kind, raw, out, release=None):
    items = []
    for ch in CHAPTERS:
        d = json.loads((Path(raw) / kind / f'ch{ch}.json').read_text(encoding='utf-8'))['data']
        items += sorted((x['attributes'] for x in d), key=lambda a: (a['goods_nomenclature_item_id'], a['producline_suffix']))
    recs = to_records(items)
    rel = release or f'{kind.upper()}-{time.strftime("%Y%m%d")}'
    tr = T.parse_export(recs, rel)
    n_decl = sum(1 for a in items if a['declarable'])
    assert len(tr.leaf_of) == n_decl, f'葉の数 {len(tr.leaf_of)} が申告できる行の数 {n_decl} と違う'
    with gzip.open(out, 'wt', encoding='utf-8') as f:
        json.dump({'release': rel, 'records': recs}, f, ensure_ascii=False)
    print(json.dumps({'release': rel, 'records': len(recs), 'leaves': len(tr.leaf_of)}, ensure_ascii=False))


def cn8(scheme):
    q = ('SELECT ?n WHERE { ?s <http://www.w3.org/2004/02/skos/core#inScheme> <http://data.europa.eu/xsp/%s/%s> ; '
         '<http://www.w3.org/2004/02/skos/core#notation> ?n . FILTER(REGEX(STR(?n), "^[0-9]{4} [0-9]{2} [0-9]{2}$")) }') % (scheme, scheme)
    body = get(SPARQL + '?' + urllib.parse.urlencode({'query': q}), accept='text/csv').decode('utf-8')
    return {line.strip('"').replace(' ', '') for line in body.splitlines()[1:] if line.strip()}


def check_cn(tree_path, scheme='cn2026'):
    j = json.loads(gzip.open(tree_path, 'rt', encoding='utf-8').read())
    tr = T.parse_export(j['records'], j['release'])
    a = {c[:8] for c in tr.leaf_of if c[:2] not in T.NON_PRODUCT}
    b = {c for c in cn8(scheme) if c[:2] not in T.NON_PRODUCT}
    r = {'tree_cn8': len(a), scheme: len(b), 'only_tree': len(a - b), 'only_cn': len(b - a),
         'share_only_tree': len(a - b) / len(a), 'share_only_cn': len(b - a) / len(b),
         'examples_only_tree': sorted(a - b)[:10], 'examples_only_cn': sorted(b - a)[:10]}
    r['pass'] = r['share_only_tree'] <= 0.01 and r['share_only_cn'] <= 0.01
    print(json.dumps(r, ensure_ascii=False))
    return r


def canon(tree_path, out):
    from hts import rev_update as RU
    tr, recs = RU.load_usitc_records(Path(tree_path))
    lv = RU.build_canonical_levels(tr, recs)
    Path(out).write_text(json.dumps([dict(zip(lv['codes'][t], lv['texts'][t])) for t in range(5)], ensure_ascii=False), encoding='utf-8')


def watch(rel=ROOT / 'releases/eu', diffs=ROOT / 'diffs/eu'):
    """版の見張り（EU）: 北アイルランド版を全部取り直して木にし、releases/eu/ の最後の版と商品の行（葉・文・道筋）を比べる。
    変わっていれば（型 B・C）、XI-<取った日（UTC）>.json.gz と差分を保存し、索引に足す。型 A（変化なし）なら何も書かない（日付だけの版は作らない）。
    GitHub Actions の中では、結果を $GITHUB_OUTPUT（new・kind）と summary.md にも書く。"""
    from hts import rev_diff as D, watch as W
    index = json.loads((rel / 'index.json').read_text(encoding='utf-8'))
    name = 'XI-' + time.strftime('%Y%m%d', time.gmtime())
    if any(e['name'] == name for e in index):
        print(f'今日の版は保存済み（{name}）')
        return
    with tempfile.TemporaryDirectory() as td:
        fetch('xi', td)
        tmp = Path(td) / f'{name}.json.gz'
        build('xi', td, tmp, release=name)
        prev = index[-1]
        old, new = W.load(rel / prev['file']), W.load(tmp)
        assert len(new.leaf_of) > 12000, f'商品の葉が少なすぎる: {len(new.leaf_of)}'
        d = D.diff(old, new)
        d['old'], d['new'] = prev['name'], name
        k = W.kind(d)
        if k == 'A':
            print(f"商品の行の変化なし（{prev['name']} と同じ。葉 {len(new.leaf_of)}）")
            return
        p = rel / tmp.name
        shutil.copyfile(tmp, p)
    diffs.mkdir(parents=True, exist_ok=True)
    (diffs / f"{prev['name']}__{name}.json").write_text(json.dumps(W.record(d, k, []), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    index.append({'name': name, 'date': f'{name[3:7]}-{name[7:9]}-{name[9:]}', 'file': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                  'source': 'HMRC Trade Tariff API (xi) goods_nomenclatures/chapter', 'leaves': len(new.leaf_of), 'kind': k})
    (rel / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    text = W.summary(d, k, [], old, new)
    (ROOT / 'summary.md').write_text(text, encoding='utf-8')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as f:
            f.write(f'new={name}\nkind={k}\n')
    print(text)


def demo():
    A = lambda code, pls, ind, decl, text: {'goods_nomenclature_item_id': code, 'producline_suffix': pls, 'number_indents': ind, 'declarable': decl, 'description': text}
    items = [A('8500000000', '80', 0, False, 'ELECTRICAL MACHINERY'),
             A('8501000000', '80', 0, False, 'Electric motors'),
             A('8501100000', '80', 1, False, 'Motors of an output not exceeding 37,5|W'),
             A('8501101000', '80', 2, False, 'Synchronous motors'),
             A('8501101010', '80', 3, True, 'For use in certain types of aircraft'),
             A('8501101090', '80', 3, True, 'Other'),
             A('8501109100', '10', 2, False, 'Other'),
             A('8501109100', '80', 3, True, 'Universal AC/DC motors'),
             A('8501109900', '80', 3, True, 'Other<br>motors')]
    recs = to_records(items)
    assert [r['htsno'] for r in recs] == ['8501', '8501.10', '8501.10.10', '8501.10.10.10', '8501.10.10.90', '', '8501.10.91.00', '8501.10.99.00'], recs
    assert recs[1]['description'] == 'Motors of an output not exceeding 37,5 W' and recs[-1]['description'] == 'Other motors'
    tr = T.parse_export(recs, 'demo')
    assert sorted(tr.leaf_of) == ['8501101010', '8501101090', '8501109100', '8501109900'], sorted(tr.leaf_of)
    assert tr.path_text(tr.leaf_of['8501109100']) == 'Electric motors > Motors of an output not exceeding 37,5 W > Other > Universal AC/DC motors'
    assert clean('0,08 cm$3/cm$2/s, 5 !x! 10$-$6, P@2O@5, (M@w), 50!o! Brix, aircraft :!1!Pumps') == '0,08 cm³/cm²/s, 5 × 10⁻⁶, P₂O₅, (Mw), 50° Brix, aircraft : Pumps'
    assert htsno('8517130000', True) == '8517.13.00.00' and htsno('8517690000', False) == '8517.69'
    print('eu_tree demo: OK')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('demo')
    sp.add_parser('watch')
    f = sp.add_parser('fetch')
    f.add_argument('kind', choices=sorted(API))
    f.add_argument('raw')
    b = sp.add_parser('build')
    b.add_argument('kind', choices=sorted(API))
    b.add_argument('raw')
    b.add_argument('out')
    b.add_argument('--release')
    c = sp.add_parser('check-cn')
    c.add_argument('tree')
    c.add_argument('--cn', default='cn2026')
    n = sp.add_parser('canon')
    n.add_argument('tree')
    n.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'demo':
        demo()
    elif a.cmd == 'watch':
        watch()
    elif a.cmd == 'fetch':
        fetch(a.kind, a.raw)
    elif a.cmd == 'build':
        build(a.kind, a.raw, a.out, a.release)
    elif a.cmd == 'canon':
        canon(a.tree, a.out)
    else:
        sys.exit(0 if check_cn(a.tree, a.cn)['pass'] else 1)


if __name__ == '__main__':
    main()
