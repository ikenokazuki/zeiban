"""日本の関税率表（関税定率法の別表）の 2・4・6 桁の品名を、zeiban の応答に付ける日本語の元にする（標準ライブラリだけ）。

取り先は e-Gov 法令 API v2 の関税定率法（法令 ID 143AC0000000054）の JSON。法令は著作権の目的にならない（著作権法 13 条）。
品名は法令の表記のまま使う（訳さない・書き換えない・古い仮名づかいも直さない）。

  python3 hts/ja_labels.py demo                      自己確かめ（通信しない）
  python3 hts/ja_labels.py build <e-Gov の JSON> <出力の表>
  python3 hts/ja_labels.py update --input <e-Gov の JSON> --table hts/ja/hs6_ja.json --releases releases
      取り直し（毎週の workflow）。終わりの番号: 0 変わらない・10 変わって書いた・2 関門を通らない（表は書かない）
"""
import gzip
import json
import re
import sys
import unicodedata
from pathlib import Path

KANJI = str.maketrans('〇一二三四五六七八九', '0123456789')
RX_CODE = re.compile(r'[〇一二三四五六七八九]{2,4}(・[〇一二三四五六七八九]{2})?')
RX_CHAPTER = re.compile(r'第([〇一二三四五六七八九]{1,2})類\u3000(.+)')
RX_NATIONAL = re.compile(r'[^\s]{1,5}\u3000')      # 日本独自の細分の行（「一　豚のもの」「（二）　…」「Ａ　…」）と類の中の節の題（「第一節　…」）。印と全角の空白で始まる。使わない


def _texts(node):
    """節の下の文（Sentence の中の文字列）をつないだもの。"""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return ''.join(_texts(x) for x in node)
    if node.get('tag') == 'Rt':                 # ふりがな（「家禽」の「きん」）は品名に入れない
        return ''
    return _texts(node.get('children', []))


def _rows(node, out):
    """表の行を文書の順に集める → [列ごとの Sentence の文の並び]。"""
    if isinstance(node, list):
        for x in node:
            _rows(x, out)
    elif isinstance(node, dict):
        if node.get('tag') == 'TableRow':
            cols = [c for c in node.get('children', []) if isinstance(c, dict) and c.get('tag') == 'TableColumn']
            out.append([[_texts(x).strip(' \u3000') for x in c.get('children', []) if isinstance(x, dict) and x.get('tag') == 'Sentence'] for c in cols])
            return
        _rows(node.get('children', []), out)
    return out


def parse_law(law: dict) -> dict:
    """e-Gov の関税定率法の JSON → 番号ごとの表。
    headings の文は表の項の行のまま（6 桁に分かれていない項では空。品名は <項>00 の号の行にある）。
    号の group は、号の上にある番号の無い行（HS の 1 段目のまとめ）。すぐ後ろに続く号のうち、5 桁目までが同じあいだに付く。"""
    li, ri = law['law_info'], law['revision_info']
    table = {
        'meta': {'lawId': li['law_id'], 'lawNum': li['law_num'], 'enforced': ri['amendment_enforcement_date'], 'revisionId': ri['law_revision_id']},
        'chapters': {}, 'headings': {}, 'subheadings': {},
    }
    group, prefix = None, None                  # 番号の無い行の文と、それが付く号の頭の 5 桁（まだ決まっていなければ None）
    for cols in _rows(law['law_full_text'], []):
        # 品目の行は 3 列（番号・品名・税率）。番号の無い行は 2 列（品名・税率）や 1 列のこともある。
        # 品名の欄に文が 2 つ以上あるときは、2 つ目からが、その後ろに続く 1 段目のまとめ（または日本独自の細分）の行
        if len(cols) == 1:                      # 類の題名の行（部の題名・注のあとに来ることもある）
            m = next((m for x in cols[0] if (m := RX_CHAPTER.fullmatch(x))), None)
            if m:
                table['chapters'][m[1].translate(KANJI).zfill(2)] = m[2].strip()
                group = prefix = None
                continue
            code, texts = '', cols[0]           # 1 列の行は、1 段目のまとめのこともある（注の行なら、次の項の行で消える）
        elif len(cols) == 3:
            code, texts = ''.join(cols[0]), cols[1]
        elif len(cols) == 2:
            code, texts = '', cols[0]
        else:
            continue
        rest = texts
        if RX_CODE.fullmatch(code):
            code, text, rest = code.translate(KANJI).replace('・', ''), (texts[0] if texts else ''), texts[1:]
            if len(code) == 4:
                table['headings'][code] = text
                group = prefix = None
            elif len(code) == 6:
                if group is not None and prefix is None:
                    prefix = code[:5] if code[5] != '0' else None   # 1 段目のまとめの下は 2 段目の号（6 桁目が 0 でない）
                    if prefix is None:
                        group = None
                if group is not None and code[:5] != prefix:
                    group = prefix = None
                table['subheadings'][code] = {'text': text, 'group': group}
        elif code:
            continue                            # 関税率表でない表の行
        for x in rest:
            if x and not RX_NATIONAL.match(x):
                group, prefix = x, None
    return table


def _dumps(table: dict) -> str:
    return json.dumps(table, ensure_ascii=False, indent=1, sort_keys=True) + '\n'


def save(table: dict, path: Path) -> None:
    """表を書く。取得日は入れない（中身が同じなら同じバイトになるように）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dumps(table), encoding='utf-8')


MINS = (96, 1200, 5500)                         # 関門: 類・項・号の数の下限（2026-06-01 施行の表は 96・1,227・5,611）
META_KEYS = ('lawId', 'lawNum', 'enforced', 'revisionId')


def us6(releases: Path) -> set[str]:
    """最新の米国の版（releases/index.json で日付の一番新しいもの）の 6 桁の番号。"""
    idx = json.loads((releases / 'index.json').read_text(encoding='utf-8'))
    latest = max(enumerate(idx), key=lambda e: (e[1]['date'], e[0]))[1]
    j = json.loads(gzip.open(releases / latest['file'], 'rt', encoding='utf-8').read())
    recs = j['records'] if isinstance(j, dict) else j
    return {d[:6] for r in recs if len(d := re.sub(r'\D', '', r.get('htsno') or '')) >= 6}


def update_from(law: dict, table_path: Path, releases: Path, mins: tuple = MINS) -> tuple[int, str]:
    """e-Gov の JSON → 表の取り直し。(0 変わらない | 10 変わって書いた | 2 関門を通らない, 知らせの文)。
    関門を通らなければ表は書かない（形の変わった JSON から、黙って少ない表を作らない）。"""
    try:
        new = parse_law(law)
    except Exception as e:                      # 目録の欄が無いなど、JSON の形が変わった
        return 2, f'関門: e-Gov の JSON を読めない（{type(e).__name__}: {e}）'
    old = json.loads(table_path.read_text(encoding='utf-8')) if table_path.exists() else None
    bad = []
    n = (len(new['chapters']), len(new['headings']), len(new['subheadings']))
    if any(x < m for x, m in zip(n, mins)):
        bad.append(f'類・項・号の数が少ない（{n[0]}・{n[1]}・{n[2]}。下限 {mins[0]}・{mins[1]}・{mins[2]}）')
    if not all(new['meta'].get(k) for k in META_KEYS):
        bad.append('目録の欄（法令 ID・法令番号・施行日・改正の ID）が欠けた')
    texts = [*new['chapters'].values(), *new['headings'].values(), *(x for v in new['subheadings'].values() for x in (v['text'], v['group'] or ''))]
    if any(unicodedata.category(ch) == 'Cc' for x in texts for ch in x):
        bad.append('品名に改行などの制御文字がある（一式の 1 行 1 節がずれる）')
    if old is not None:
        # 形の変わった JSON は、番号を残したまま文の一部（まとめの行・項の文）を落とすことがある。前の表より減ったら止める
        size = lambda t: (len(t['chapters']), sum(bool(x) for x in t['headings'].values()), sum(bool(v['group']) for v in t['subheadings'].values()))
        for name, x, y in zip(('類', '文のある項', 'まとめの付いた号'), size(old), size(new)):
            if y < x:
                bad.append(f'{name}の数が減った（{x} → {y}）')
        codes6 = us6(releases)
        has = lambda t: {c for c in codes6 if (t['subheadings'].get(c) or {}).get('text')}
        if len(has(new)) < len(has(old)):
            lost = sorted(has(old) - has(new))
            bad.append(f"米国の最新の版の 6 桁で日本語のあるものが減った（{len(has(old))} → {len(has(new))}。消えた番号 {'、'.join(lost[:20])}{' ほか' if len(lost) > 20 else ''}）")
    if bad:
        return 2, '関門を通らない: ' + ' / '.join(bad)
    if old is not None and _dumps(old) == _dumps(new):
        return 0, f"変わらない（施行日 {new['meta']['enforced']}）"
    moved = 0 if old is None else sum(old[k].get(c) != new[k].get(c) for k in ('chapters', 'headings', 'subheadings') for c in set(old[k]) | set(new[k]))
    save(new, table_path)
    return 10, f"書いた: 施行日 {new['meta']['enforced']}・類 {n[0]}・項 {n[1]}・号 {n[2]}・変わった番号 {moved}"


OTHER = 'その他のもの'
OTHER_MAX = 240                                 # rev_update.py と同じ。兄弟の品名をつないだ部分の上限


def _other(name: str, siblings: list[str]) -> str:
    """品名がちょうど「その他のもの」なら、兄弟の品名を並べて「その他のもの（…以外）」にする。"""
    names = list(dict.fromkeys(s for s in siblings if s and s != OTHER))   # 同じ品名の兄弟は 1 回だけ並べる
    if name != OTHER or not names:
        return name
    joined = '、'.join(names)
    if len(joined) > OTHER_MAX:
        joined = joined[:OTHER_MAX] + '…'
    return f'{OTHER}（{joined}以外）'


def labels_ja(table: dict, codes: list[list[str]], en_labels: list[str]) -> list[str]:
    """2・4・6 桁の節ごとの日本語の行（英語の label と同じ順・同じ長さ）。
    段 0 は類の題名、段 1 は項の文（空なら <項>00 の号の文）、段 2 は「[まとめ > ]号の文」。
    英語の段 2 の行が空なら日本語も空。表に無い番号は空。"""
    subs = table['subheadings']
    peers = {}
    for c in sorted(subs):
        peers.setdefault(c[:4], []).append(c)

    def key(c):                                 # 項の中の 1 段目: まとめ（頭の 5 桁と文）か、まとめに入らない号
        return (c[:5], subs[c]['group']) if subs[c]['group'] else c

    def level2(c):
        s = subs.get(c)
        if not s or not s['text']:
            return ''
        k, items = key(c), {}
        for d in peers[c[:4]]:
            items.setdefault(key(d), subs[d]['group'] or subs[d]['text'])
        level1_others = [n for kk, n in items.items() if kk != k]
        if not s['group']:
            return _other(s['text'], level1_others)
        members = [subs[d]['text'] for d in peers[c[:4]] if d != c and key(d) == k]
        return _other(s['group'], level1_others) + ' > ' + _other(s['text'], members)

    lines = [table['chapters'].get(c, '') for c in codes[0]]
    lines += [table['headings'].get(c) or (subs.get(c + '00') or {}).get('text', '') for c in codes[1]]
    off = len(lines)
    lines += [level2(c) if en_labels[off + i] else '' for i, c in enumerate(codes[2])]
    if len(lines) != len(en_labels):
        raise ValueError(f'節の数 {len(lines)} と英語の行の数 {len(en_labels)} が合わない')
    return lines


def missing6(table: dict, codes6: list[str]) -> list[str]:
    """日本語の表に文が無い 6 桁の番号（分かれていない項の <項>00 も、表に無ければ入る）。"""
    return [c for c in codes6 if not (table['subheadings'].get(c) or {}).get('text')]


def _row(*cols):
    """e-Gov の形を真似た表の行（確かめ用）。列ごとに Sentence の文を並べる。"""
    return {'tag': 'TableRow', 'attr': {}, 'children': [
        {'tag': 'TableColumn', 'attr': {}, 'children': [
            {'tag': 'Sentence', 'attr': {'Num': str(i + 1)}, 'children': [s]} for i, s in enumerate(c if isinstance(c, list) else [c])
        ]} for c in cols]}


def _fixture(rows):
    return {
        'law_info': {'law_id': '143AC0000000054', 'law_num': '明治四十三年法律第五十四号'},
        'revision_info': {'law_revision_id': '143AC0000000054_20260601_508AC0000000005', 'amendment_enforcement_date': '2026-06-01'},
        'law_full_text': {'tag': 'Law', 'attr': {}, 'children': [{'tag': 'LawBody', 'attr': {}, 'children': [
            {'tag': 'AppdxTable', 'attr': {}, 'children': [{'tag': 'TableStruct', 'attr': {}, 'children': [{'tag': 'Table', 'attr': {}, 'children': rows}]}]}]}]},
    }


SP = '　'
FIXTURE_ROWS = [
    _row(['第一部' + SP + '動物（生きているものに限る。）及び動物性生産品', '注', '第一類' + SP + '動物（生きているものに限る。）', '注']),
    _row('〇一・〇一', '馬、ろ馬、ら馬及びヒニー（生きているものに限る。）', ''),
    _row('馬', ''),                                                  # 番号の無い行が 2 列のこともある
    _row('〇一〇一・二一', '純粋種の繁殖用のもの', ''),
    _row('一' + SP + 'サラブレッド種、サラブレッド系種、アラブ種', '無税'),
    _row('〇一・〇五', ['家きん（鶏、あひる、がちよう、七面鳥及びほろほろ鳥で、生きているものに限る。）', '一羽の重量が一八五グラム以下のもの'], SP),   # 項の行の 2 つ目の文が、1 段目のまとめ
    _row('〇一〇五・一一', '鶏（ガルルス・ドメスティクス）', '無税'),
    _row(['第二類' + SP + '肉及び食用のくず肉', '注', '１' + SP + 'この類には、次の物品を含まない。']),
    _row('〇二・〇七', [['家', {'tag': 'Ruby', 'attr': {}, 'children': ['禽', {'tag': 'Rt', 'attr': {}, 'children': ['きん']}]}, '（第〇一・〇五項の家禽に限る。）の肉及び食用のくず肉']], SP),   # ふりがな（Rt）は品名に入れない
    _row(SP, 'がちようのもの', SP),
    _row('〇二〇七・五一', '分割してないもの（生鮮のもの及び冷蔵したものに限る。）', '一一・九％'),
    _row('〇二・一〇', '肉及び食用のくず肉（塩蔵し、塩水漬けし、乾燥し又はくん製したものに限る。）', SP),
    _row('〇二一〇・九九', 'その他のもの', SP),
    _row(SP, '一' + SP + '豚のもの', SP),
    _row(SP, '二' + SP + '牛のもの', SP),
    _row(['第五類' + SP + '動物性生産品（他の類に該当するものを除く。）', '注']),
    _row('〇五・〇一', SP, SP),
    _row('〇五〇一・〇〇', '人髪（加工してないものに限るものとし、洗つてあるかないかを問わない。）及びそのくず', '無税'),
    _row(['第二九類' + SP + '有機化学品', '注']),
    _row('二九・一六', '不飽和非環式モノカルボン酸及び環式モノカルボン酸', SP),
    _row('二九一六・二〇', ['飽和脂環式モノカルボン酸', '芳香族モノカルボン酸並びにその酸無水物'], '三・九％'),   # 号の行の 2 つ目の文が、次のまとめ
    _row('二九一六・三一', '安息香酸並びにその塩及びエステル', '三・九％'),
    _row(['第四九類' + SP + '印刷した書籍、新聞、絵画その他の印刷物並びに手書き文書、タイプ文書、設計図及び図案', '注', '１' + SP + 'この類には、次の物品を含まない。']),
    _row('四九・一一', 'その他の印刷物（印刷した絵画及び写真を含む。）', SP),
    _row('四九一一・一〇', '広告、商業用カタログその他これらに類する物品', '無税'),
    _row(SP, 'その他のもの', SP),
    _row('四九一一・九一', '絵画、デザイン及び写真', '無税'),
    _row('四九一一・九九', 'その他のもの', '無税'),
]


def demo():
    t = parse_law(_fixture(FIXTURE_ROWS))
    assert t['chapters']['49'] == '印刷した書籍、新聞、絵画その他の印刷物並びに手書き文書、タイプ文書、設計図及び図案', t['chapters']
    assert t['chapters']['02'] == '肉及び食用のくず肉'
    assert t['headings']['4911'] == 'その他の印刷物（印刷した絵画及び写真を含む。）'
    assert t['subheadings']['491110'] == {'text': '広告、商業用カタログその他これらに類する物品', 'group': None}
    assert t['subheadings']['491191'] == {'text': '絵画、デザイン及び写真', 'group': 'その他のもの'}
    assert t['subheadings']['491199'] == {'text': 'その他のもの', 'group': 'その他のもの'}
    assert t['headings']['0501'] == '' and t['subheadings']['050100']['text'].startswith('人髪')
    assert t['subheadings']['020751']['group'] == 'がちようのもの'          # 古い仮名づかいのまま
    assert t['headings']['0207'] == '家禽（第〇一・〇五項の家禽に限る。）の肉及び食用のくず肉', t['headings']['0207']
    assert t['subheadings']['021099'] == {'text': 'その他のもの', 'group': None}
    assert not any('豚のもの' in (s['group'] or '') for s in t['subheadings'].values())   # 日本独自の細分（「一　豚のもの」）は入れない
    assert t['chapters']['01'] == '動物（生きているものに限る。）'                       # 部の題名のあとの類の題名
    assert t['subheadings']['010121'] == {'text': '純粋種の繁殖用のもの', 'group': '馬'}
    assert t['headings']['0105'] == '家きん（鶏、あひる、がちよう、七面鳥及びほろほろ鳥で、生きているものに限る。）'
    assert t['subheadings']['010511']['group'] == '一羽の重量が一八五グラム以下のもの'
    assert t['subheadings']['291620'] == {'text': '飽和脂環式モノカルボン酸', 'group': None}
    assert t['subheadings']['291631']['group'] == '芳香族モノカルボン酸並びにその酸無水物'
    assert t['meta'] == {'lawId': '143AC0000000054', 'lawNum': '明治四十三年法律第五十四号', 'enforced': '2026-06-01',
                         'revisionId': '143AC0000000054_20260601_508AC0000000005'}

    # 節ごとの日本語の行（英語の label と同じ「親から先の分」）
    codes = [['02', '05', '49'], ['0207', '0501', '4911'], ['020751', '050100', '491110', '491191', '491199']]
    en = ['MEAT…', 'ANIMAL…', 'PRINTED…', 'Meat…', 'Human hair…', 'Other printed matter…',
          'Of geese: > Not cut in pieces, fresh or chilled', '', 'Trade advertising material…', 'Other: > Pictures…', 'Other: > Other…']
    lines = labels_ja(t, codes, en)
    assert len(lines) == len(en)
    assert lines[2] == t['chapters']['49'] and lines[5] == 'その他の印刷物（印刷した絵画及び写真を含む。）'
    assert lines[4].startswith('人髪') and lines[7] == ''                # 6 桁に分かれていない項: 文は 4 桁の段、6 桁の段は空
    assert lines[6] == 'がちようのもの > 分割してないもの（生鮮のもの及び冷蔵したものに限る。）'
    assert lines[8] == '広告、商業用カタログその他これらに類する物品'
    assert lines[9] == 'その他のもの（広告、商業用カタログその他これらに類する物品以外） > 絵画、デザイン及び写真', lines[9]
    assert lines[10] == 'その他のもの（広告、商業用カタログその他これらに類する物品以外） > その他のもの（絵画、デザイン及び写真以外）', lines[10]
    assert labels_ja(t, [['27'], ['2716'], ['271600']], ['MINERAL…', 'Electrical energy', 'x'])[1:] == ['', '']   # 表に無い番号は空
    assert missing6(t, ['271600', '491191', '050100']) == ['271600']   # 分かれていない項（英語の 6 桁の行は空）でも、表に無ければ報告する
    # 組み立てた文は、表の文と決まったつなぎ（' > '・'（'・'以外）'・'、'・'…'）だけでできている
    pieces = set(t['chapters'].values()) | set(t['headings'].values()) | {x['text'] for x in t['subheadings'].values()} | {x['group'] for x in t['subheadings'].values() if x['group']}
    for line in lines:
        rest = line
        for piece in sorted((x for x in pieces if x), key=len, reverse=True):
            rest = rest.replace(piece, '')
        for joint in (' > ', '以外）', '（', '、', '…'):
            rest = rest.replace(joint, '')
        assert rest == '', (line, rest)
    long = {'meta': {}, 'chapters': {'99': 'x'}, 'headings': {'9999': 'h'}, 'subheadings': {
        '999910': {'text': 'あ' * 300, 'group': None}, '999990': {'text': 'その他のもの', 'group': None}}}
    cut = labels_ja(long, [['99'], ['9999'], ['999910', '999990']], ['x', 'h', 'a', 'b'])[3]
    assert cut == 'その他のもの（' + 'あ' * OTHER_MAX + '…以外）', cut                    # 兄弟の文が長すぎたら切る
    assert _other('その他のもの', ['生きているもの', '生きているもの', '冷凍したもの']) == 'その他のもの（生きているもの、冷凍したもの以外）'  # 同じ品名の兄弟は 1 回だけ

    # 取り直し（update_from）: 関門を通らなければ書かない・同じなら書かない・変われば書く
    import tempfile
    mins = (5, 7, 10)                                                              # フィクスチャの類・項・号の数
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rel = td / 'releases'
        rel.mkdir()
        recs = [{'htsno': h, 'indent': '0'} for h in ('4911.91.20.40', '0501.00.00.00', '2716.00.00.00')]
        with gzip.open(rel / 'SYN2.json.gz', 'wt', encoding='utf-8') as f:
            json.dump({'release': 'SYN2', 'records': recs}, f)
        (rel / 'index.json').write_text(json.dumps([{'name': 'SYN1', 'date': '2026-01-01', 'file': 'missing.json.gz'},
                                                    {'name': 'SYN2', 'date': '2026-02-01', 'file': 'SYN2.json.gz'}]), encoding='utf-8')
        table_path = td / 'hs6_ja.json'
        assert update_from(_fixture(FIXTURE_ROWS), table_path, rel, mins)[0] == 10        # 表が無ければ書く
        before = table_path.read_bytes()
        assert update_from(_fixture(FIXTURE_ROWS), table_path, rel, mins)[0] == 0         # 同じ中身なら書かない
        broken = _fixture([{**r, 'children': r['children'] + [r['children'][-1]]} for r in FIXTURE_ROWS])   # 表の列が 1 つ増えた
        code, msg = update_from(broken, table_path, rel, mins)
        assert code == 2 and '関門' in msg and table_path.read_bytes() == before, msg
        lost = _fixture([r for r in FIXTURE_ROWS if '四九一一・九一' not in json.dumps(r, ensure_ascii=False)] + [_row('九九・九九', '新しい項', ''), _row('九九九九・九九', '新しい号', '')])
        code, msg = update_from(lost, table_path, rel, mins)                              # 数は足りるが、米国の 6 桁で日本語のあるものが減った
        assert code == 2 and '491191' in msg and table_path.read_bytes() == before, msg
        no_group = _fixture([r for r in FIXTURE_ROWS if r != _row('馬', '')])               # まとめの行が読めなくなった（6 桁の数は同じ）
        code, msg = update_from(no_group, table_path, rel, mins)
        assert code == 2 and 'まとめ' in msg and table_path.read_bytes() == before, (code, msg)
        newline = _fixture([_row('四九一一・九一', '絵画、デザイン\n及び写真', '無税') if '四九一一・九一' in json.dumps(r, ensure_ascii=False) else r for r in FIXTURE_ROWS])
        code, msg = update_from(newline, table_path, rel, mins)                           # 品名に改行（一式の行がずれる）
        assert code == 2 and '制御文字' in msg and table_path.read_bytes() == before, (code, msg)
        meta_gone = _fixture(FIXTURE_ROWS)
        meta_gone['revision_info']['amendment_enforcement_date'] = ''
        assert update_from(meta_gone, table_path, rel, mins)[0] == 2                     # 目録の欄が欠けた
        changed = _fixture([_row('四九一一・九一', '絵画、デザイン及び写真（改）', '無税') if '四九一一・九一' in json.dumps(r, ensure_ascii=False) else r for r in FIXTURE_ROWS])
        code, msg = update_from(changed, table_path, rel, mins)
        assert code == 10 and json.loads(table_path.read_text(encoding='utf-8'))['subheadings']['491191']['text'] == '絵画、デザイン及び写真（改）', msg
        assert '2026-06-01' in msg                                                       # 施行日を知らせる
    print('ok')


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'demo':
        return demo()
    if cmd == 'update':
        import argparse
        ap = argparse.ArgumentParser(prog='ja_labels.py update')
        for k in ('--input', '--table', '--releases'):
            ap.add_argument(k, type=Path, required=True)
        a = ap.parse_args(sys.argv[2:])
        code, msg = update_from(json.loads(a.input.read_text(encoding='utf-8')), a.table, a.releases)
        print(msg)
        sys.exit(code)
    if cmd == 'build' and len(sys.argv) == 4:
        table = parse_law(json.loads(Path(sys.argv[2]).read_text(encoding='utf-8')))
        save(table, Path(sys.argv[3]))
        print(json.dumps({k: len(v) for k, v in table.items() if k != 'meta'}, ensure_ascii=False))
        return None
    sys.exit(__doc__)


if __name__ == '__main__':
    main()
