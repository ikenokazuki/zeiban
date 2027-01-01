#!/usr/bin/env python3
"""HTS 改訂自動追従（再学習なし・GPU不要）: 現行バンドルの重みを保ったまま新しい USITC 木へ更新する。

機能:
  1. 新しい USITC JSON / .json.gz から 5 段の正準木・公式ラベル・基本税率・18bit 属性表を再構築
  2. node4 / node4.n: 存続節・単なる番号変更葉は学習済み int4 ベクトルを維持し、新設・分割葉は
     --strategy {parent,encoder,blend} で zero-shot ベクトルを生成
  3. bmx.*: 存続葉の裁定例/学習由来の語彙ポスティングを継承し、新設葉のみ公式テキストから索引追加
  4. 64B 境界整列の zeiban.bin + zeiban.json を生成

使い方:
  python3 hts/rev_update.py demo
  python3 hts/rev_update.py update <src_bundle> <old_hts.json.gz> <new_hts.json.gz> <out_dir> [--strategy blend]
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hts import ctx4, ja_labels as JL, rev_diff as RD, tree as T  # noqa: E402

LEVELS = (2, 4, 6, 8, 10)
NONE = 0xFFFF
HEAD_0101 = 'Live horses, asses, mules and hinnies:'
RX_OTHER = re.compile(r'^other\s*:?$', re.I)
RX_OTHER_PATH = re.compile(r'(?s)(.*? > )?Other \(other than: .*\)(:?)')
OTHER_MAX = 240
JA_TABLE = ROOT / 'hts' / 'ja' / 'hs6_ja.json'   # 日本語の品名の表（関税定率法の別表から。hts/ja_labels.py が作る）

# --- 7 属性（18bit/leaf）抽出ルール（v2: 章タイトル "; PARTS THEREOF" 汚染を除去） ---
ATTRS = ('material', 'construction', 'role', 'gender_age', 'power_type', 'domain_use', 'threshold')
MAT_PATTERNS = [
    ('textile_cotton', re.compile(r'\b(?:of\s+|chiefly\s+of\s+)?cotton\b', re.I)),
    ('textile_wool_silk', re.compile(r'\b(?:of\s+)?(?:wool|fine\s+animal\s+hair|silk|cashmere)\b', re.I)),
    ('textile_manmade', re.compile(r'\b(?:man-?made\s+fibers?|synthetic\s+fibers?|artificial\s+fibers?|polyester|polyamide|nylon|acrylic\s+fibers?|rayon)\b', re.I)),
    ('textile_other', re.compile(r'\b(?:of\s+)?(?:textile\s+materials?|vegetable\s+fibers?|flax|linen|jute|hemp|ramie)\b', re.I)),
    ('plastic', re.compile(r'\b(?:of\s+)?(?:plastics?|polyethylene|polypropylene|polycarbonate|polystyrene|polyvinyl|silicone|\bpvc\b|\babs\b)\b', re.I)),
    ('rubber', re.compile(r'\b(?:of\s+)?(?:rubber|vulcanized|elastomer)\b', re.I)),
    ('leather', re.compile(r'\b(?:of\s+)?(?:leather|composition\s+leather|furskins?)\b', re.I)),
    ('wood_paper', re.compile(r'\b(?:of\s+)?(?:wood|wooden|bamboo|rattan|cork|paper|paperboard|cardboard|pulp)\b', re.I)),
    ('glass_ceramic_stone', re.compile(r'\b(?:of\s+)?(?:glass|ceramic|porcelain|china|stoneware|earthenware|stone|marble|granite|concrete|cement|plaster)\b', re.I)),
    ('metal_precious', re.compile(r'\b(?:of\s+)?(?:precious\s+metal|gold|silver|platinum|clad\s+with\s+precious)\b', re.I)),
    ('metal_steel_iron', re.compile(r'\b(?:of\s+)?(?:iron\s+or\s+steel|stainless\s+steel|cast\s+iron|iron|steel)\b', re.I)),
    ('metal_copper_brass', re.compile(r'\b(?:of\s+)?(?:copper|brass|bronze)\b', re.I)),
    ('metal_aluminum', re.compile(r'\b(?:of\s+)?(?:alumin(?:um|ium))\b', re.I)),
    ('metal_base_other', re.compile(r'\b(?:of\s+)?(?:base\s+metal|nickel|lead|zinc|tin|tungsten|titanium)\b', re.I)),
]
RX_OF_MAT = re.compile(
    r'\b(?:of|chief\s+(?:value|weight)\s+of)\s+(cotton|wool|silk|man-?made\s+fibers?|synthetic\s+fibers?|textile\s+materials?|'
    r'plastics?|rubber|leather|wood|paper|paperboard|glass|ceramic|porcelain|precious\s+metal|iron\s+or\s+steel|'
    r'stainless\s+steel|iron|steel|copper|brass|alumin(?:um|ium)|base\s+metal)\b', re.I,
)
RX_KNIT = re.compile(r'\b(?:knitted\s+or\s+crocheted|knitted|crocheted)\b', re.I)
RX_WOVEN = re.compile(r'\b(?:not\s+knitted|woven)\b', re.I)
RX_NONWOVEN = re.compile(r'\b(?:nonwovens?|felt|wadding)\b', re.I)
RX_OWN1_PARTS = re.compile(r'^\s*parts\b|parts\s+suitable\s+for\s+use|parts\s+and\s+accessories\s+of', re.I)
RX_SUB_PARTS = re.compile(r'\b(?:parts|accessories)\b', re.I)
RX_MENS = re.compile(r"\b(?:men'?s|boys'?)\b", re.I)
RX_WOMENS = re.compile(r"\b(?:women'?s|girls'?)\b", re.I)
RX_BABIES = re.compile(r"\b(?:babies'?|infants'?)\b", re.I)
RX_NON_ELEC = re.compile(r'\b(?:non-?electric(?:al)?|hand-?operated|manual|mechanically\s+operated|internal\s+combustion|spark-ignition|compression-ignition)\b', re.I)
RX_ELEC = re.compile(r'\b(?:electric(?:al)?|electronic|battery|\b\d+(?:\.\d+)?\s*(?:v|w|kw|va|kva|mah|hz)\b|volt(?:age)?|watt|\bac\b|\bdc\b|motor(?:ized)?)\b', re.I)
RX_VAL = re.compile(r'\bvalued\s+(?:not\s+)?(?:over|under)\s+\$|\bvalue\b', re.I)
RX_PCT = re.compile(r'\bcontaining\s+(?:by\s+weight|at\s+least|less\s+than|\d+\s*%)|\bby\s+weight\b', re.I)
RX_SIZE = re.compile(r'\b(?:weighing|diameter|thickness|exceeding\s+\d|not\s+exceeding\s+\d|\d+(?:\.\d+)?\s*(?:mm|cm|m|kg|g|ml|l|liters?|watts?|volts?))\b', re.I)

ATTR_VALUES = {
    'material': ['chemical_food_bio', 'glass_ceramic_stone', 'leather', 'metal_aluminum', 'metal_base_other', 'metal_copper_brass', 'metal_precious', 'metal_steel_iron', 'plastic', 'rubber', 'textile_cotton', 'textile_manmade', 'textile_other', 'textile_wool_silk', 'unspecified', 'wood_paper'],
    'construction': ['knitted_crocheted', 'nonwoven_felt', 'unspecified', 'woven_not_knitted'],
    'role': ['complete_article', 'parts_or_accessories', 'unspecified'],
    'gender_age': ['babies_infants', 'mens_boys', 'unspecified', 'womens_girls'],
    'power_type': ['electric_powered', 'manual_non_electric', 'unspecified'],
    'domain_use': ['apparel_footwear', 'chemical_pharma', 'electronics_it', 'fastener_hardware', 'food_agri', 'furniture_lighting', 'jewelry_watch', 'kitchen_household', 'machinery_industrial', 'medical_optical', 'other_unspecified', 'packaging_container', 'toy_sport_game', 'vehicle_transport'],
    'threshold': ['none', 'pct_composition', 'size_weight_threshold', 'value_threshold'],
}
UNSPEC_NAME = {'threshold': 'none', 'domain_use': 'other_unspecified'}


def _match_material(ch: str, text: str) -> str:
    m_of = RX_OF_MAT.search(text)
    if m_of:
        for lbl, rx in MAT_PATTERNS:
            if rx.search(m_of.group(1)):
                return lbl
    for lbl, rx in MAT_PATTERNS:
        if rx.search(text):
            return lbl
    c = int(ch)
    if c == 39:
        return 'plastic'
    if c == 40:
        return 'rubber'
    if 41 <= c <= 43:
        return 'leather'
    if 44 <= c <= 49:
        return 'wood_paper'
    if c in (50, 51):
        return 'textile_wool_silk'
    if c == 52:
        return 'textile_cotton'
    if c in (54, 55):
        return 'textile_manmade'
    if 53 <= c <= 63:
        return 'textile_other'
    if 68 <= c <= 70:
        return 'glass_ceramic_stone'
    if c == 71:
        return 'metal_precious'
    if c in (72, 73):
        return 'metal_steel_iron'
    if c == 74:
        return 'metal_copper_brass'
    if c == 76:
        return 'metal_aluminum'
    if c in (75, 78, 79, 80, 81, 82, 83):
        return 'metal_base_other'
    if 1 <= c <= 38:
        return 'chemical_food_bio'
    return 'unspecified'


def _match_domain(code10: str, text: str) -> str:
    ch, h4, low = int(code10[:2]), code10[:4], text.lower()
    if h4 in ('3923', '4415', '4819', '7010', '7310', '7612') or 'packing containers' in low or 'boxes, cases, crates' in low:
        return 'packaging_container'
    if h4 in ('7318', '7415', '7616', '8301', '8302') or any(w in low for w in ('screws, bolts', 'nuts', 'washers', 'padlocks', 'hinges')):
        return 'fastener_hardware'
    if h4 in ('3924', '6911', '6912', '7013', '7323', '7615', '8211', '8215') or 'tableware' in low or 'kitchenware' in low:
        return 'kitchen_household'
    if 1 <= ch <= 24:
        return 'food_agri'
    if 25 <= ch <= 38:
        return 'chemical_pharma'
    if 61 <= ch <= 67 or h4.startswith(('4202', '4203')):
        return 'apparel_footwear'
    if ch in (71, 91):
        return 'jewelry_watch'
    if ch == 84:
        return 'machinery_industrial'
    if ch == 85:
        return 'electronics_it'
    if 86 <= ch <= 89:
        return 'vehicle_transport'
    if ch in (90, 92):
        return 'medical_optical'
    if ch == 94:
        return 'furniture_lighting'
    if ch == 95:
        return 'toy_sport_game'
    return 'other_unspecified'


def extract_leaf_attrs_v2(code10: str, t0: str, t1: str, t4: str) -> dict[str, str]:
    ch, ch_i = code10[:2], int(code10[:2])
    own_lv1 = t1[len(t0):].lstrip(' >') if t1.startswith(t0) else t1
    after_lv0 = t4[len(t0):].lstrip(' >') if t4.startswith(t0) else t4
    after_lv1 = t4[len(t1):].lstrip(' >') if t4.startswith(t1) else t4

    material = _match_material(ch, after_lv0)
    if ch in ('60', '61') or RX_KNIT.search(after_lv0):
        construction = 'knitted_crocheted'
    elif ch == '62' or RX_WOVEN.search(after_lv0):
        construction = 'woven_not_knitted'
    elif RX_NONWOVEN.search(after_lv0):
        construction = 'nonwoven_felt'
    else:
        construction = 'unspecified'

    if RX_SUB_PARTS.search(after_lv1) or RX_OWN1_PARTS.search(own_lv1):
        role = 'parts_or_accessories'
    elif 84 <= ch_i <= 95 or ch_i in (42, 64, 65, 66):
        role = 'complete_article'
    else:
        role = 'unspecified'

    has_b, has_m, has_w = bool(RX_BABIES.search(after_lv0)), bool(RX_MENS.search(after_lv0)), bool(RX_WOMENS.search(after_lv0))
    gender_age = 'babies_infants' if (has_b and not (has_m or has_w)) else 'mens_boys' if (has_m and not has_w) else 'womens_girls' if (has_w and not has_m) else 'unspecified'

    if RX_NON_ELEC.search(after_lv0):
        power_type = 'manual_non_electric'
    elif ch == '85' or RX_ELEC.search(after_lv0):
        power_type = 'electric_powered'
    else:
        power_type = 'unspecified'

    domain_use = _match_domain(code10, after_lv0)
    threshold = 'value_threshold' if RX_VAL.search(after_lv0) else 'pct_composition' if RX_PCT.search(after_lv0) else 'size_weight_threshold' if RX_SIZE.search(after_lv0) else 'none'
    return {'material': material, 'construction': construction, 'role': role, 'gender_age': gender_age, 'power_type': power_type, 'domain_use': domain_use, 'threshold': threshold}


def load_usitc_records(path: Path) -> tuple[T.Tree, list[dict]]:
    raw_s = gzip.open(path, 'rt', encoding='utf-8').read() if path.suffix == '.gz' else path.read_text(encoding='utf-8')
    j = json.loads(raw_s)
    recs = j['records'] if isinstance(j, dict) else j
    rel = j.get('release', '') if isinstance(j, dict) else ''
    if not rel:
        rel = path.name.split('.')[0]
    if T.digits(recs[0].get('htsno')) != '0101':
        recs = [{'htsno': '0101', 'indent': '0', 'description': HEAD_0101}] + recs
    return T.parse_export(recs, rel), recs


def node_label(tr: T.Tree, i: int) -> str:
    n = tr.nodes[i]
    if not RX_OTHER.match(n.text.strip()) or n.parent is None:
        return n.text
    sib = [tr.nodes[j].text.rstrip(':').strip() for j in tr.nodes[n.parent].children if j != i]
    sib = '; '.join(dict.fromkeys(s for s in sib if s and not RX_OTHER.match(s)))
    if not sib:
        return n.text
    if len(sib) > OTHER_MAX:
        sib = sib[:OTHER_MAX].rsplit(' ', 1)[0] + ' …'
    return f'Other (other than: {sib})' + (':' if n.text.strip().endswith(':') else '')


def build_canonical_levels(tr: T.Tree, recs: list[dict], chapter_titles: dict[str, str] | None = None) -> dict:
    """chapter_titles: 類の 2 桁 → 題名。USITC の JSON には類の題名が無いので、もとの一式から引き継いだものを渡す。
    題名は、応答に出す文（label）にだけ入れる。新しい葉のベクトルと語の索引を作る文（texts）には入れない
    （入れると、疑似の新設葉 80 葉の 1 位が 0.698 → 0.669 に下がった。2026-12-04 の実測）。"""
    chapter_titles = chapter_titles or {}
    leaves = sorted(tr.leaf_of)
    codes = [sorted({c[:n] for c in leaves}) for n in LEVELS]
    index = [{c: i for i, c in enumerate(cs)} for cs in codes]
    leaf_path = np.asarray([[index[t][c[:n]] for t, n in enumerate(LEVELS)] for c in leaves], np.uint16)
    parent = [[0] * len(codes[0])] + [[index[t - 1][c[:LEVELS[t - 1]]] for c in codes[t]] for t in range(1, len(LEVELS))]
    chains = {c: tr.ancestors(tr.leaf_of[c]) + [tr.leaf_of[c]] for c in leaves}
    node_idx = []
    for t, n in enumerate(LEVELS):
        common = {}
        for c in leaves:
            ch, p = chains[c], c[:n]
            if p not in common:
                common[p] = ch
            else:
                k = 0
                for a, b in zip(common[p], ch):
                    if a != b:
                        break
                    k += 1
                common[p] = common[p][:k]
        node_idx.append([common[p][-1] for p in codes[t]])

    texts = []
    for t in range(len(LEVELS)):
        texts.append([
            ' > '.join(x for x in [tr.nodes[a].text for a in tr.ancestors(j)] + [node_label(tr, j)] if x)
            for j in node_idx[t]
        ])

    labels = []
    for t in range(len(LEVELS)):
        for j, s in enumerate(texts[t]):
            a = [x for x in s.split(' > ') if x]
            b = [x for x in texts[t - 1][parent[t][j]].split(' > ') if x] if t else []     # 類の文は空。'' を 1 つと数えると、項の自分の文が落ちる
            labels.append(' > '.join(x for x in ([] if t else [chapter_titles.get(codes[0][j], '')]) + a[len(b):] if x))

    rec_map = dict(zip((n.idx for n in tr.nodes if n.depth >= 0), recs))
    col = lambda i: tuple(' '.join((rec_map[i].get(k) or '').split()) for k in ('general', 'special', 'other')) if i in rec_map else ('', '', '')
    du = [next((x for x in map(col, [tr.leaf_of[c]] + tr.ancestors(tr.leaf_of[c])[::-1]) if x[0]), ('', '', '')) for c in leaves]
    kinds = sorted(set(du))
    at = {x: i for i, x in enumerate(kinds)}
    leaf_duty = np.asarray([at[x] for x in du], np.uint16)
    # 数量の単位（JSON の units。公式の文字のまま）。税率と同じく、葉の行に無ければ、単位の書いてある一番近い上の行から引く
    unit = lambda i: tuple(' '.join(str(u).split()) for u in (rec_map[i].get('units') or []) if str(u).strip()) if i in rec_map else ()
    un = [next((x for x in map(unit, [tr.leaf_of[c]] + tr.ancestors(tr.leaf_of[c])[::-1]) if x), ()) for c in leaves]
    ukinds = sorted(set(un))
    uat = {x: i for i, x in enumerate(ukinds)}
    leaf_units = np.asarray([uat[x] for x in un], np.uint16)

    leaf_texts_bmx = []
    for s in texts[4]:
        m = RX_OTHER_PATH.fullmatch(s)
        leaf_texts_bmx.append(f"{m[1] or ''}Other{m[2]}" if m else s)

    return {
        'release': tr.release,
        'n_nodes': [len(cs) for cs in codes],
        'leaves': leaves,
        'codes': codes,
        'leaf_path': leaf_path,
        'texts': texts,
        'leaf_texts_bmx': leaf_texts_bmx,
        'label_bytes': '\n'.join(labels).encode('utf-8'),
        'duty_bytes': '\n'.join('\t'.join(x) for x in kinds).encode('utf-8'),
        'leaf_duty': leaf_duty,
        'units_bytes': '\n'.join('\t'.join(x) for x in ukinds).encode('utf-8'),
        'leaf_units': leaf_units,
    }


# 分かれた行を、もとの行から作るときの数（尺の倍率・もとの行と品の近さの平均・点の引き・同じもとから出た行の数〔対数〕ごとの引き）。学習側の裁定で、前からある行を「分かれたばかり」とみなして決めた
KIN_DOCS = (1.0, 0.42, 4.0, 4.5)                                        # 語の文書がある小包（米国）: 跡継ぎだけが、もとの行の文書の語の点を受け取る
KIN_BARE = {3: (0.15, 0.63, 2.0, 2.0), 4: (0.15, 0.63, 3.5, 2.0)}       # 語の文書が無い小包（EU）: 8 桁の段・10 桁の段
KIN_EVEN = (0.25, 0.63, 0.0, 0.0)                                       # 同じ小包で、跡継ぎを決めない分かれ方（Other の行が無い）: どの行も同じ扱い


def heirs(old: T.Tree, new: T.Tree, docs: bool = True) -> dict[str, tuple[str, bool | None, int, int]]:
    """同じ国の改訂で増えた 8・10 桁の番号 → (もとの番号, 跡継ぎか, もとの行と共通の段の数〔文の頭から〕, 同じもとから出た、跡継ぎでない番号の数)。もとの行が無いものは入らない。
    もとの行 = 8 桁は同じ 6 桁、10 桁は同じ 8 桁（8 桁も増えたなら、そのもとの 8 桁）の、消えた行か残っている Other のうち、上の段より下の文がいちばん近いもの。
    狭い行（Other でない行）は、文が近い（珍しい語ほど重く数えて、短いほうの語の半分以上が重なる）ときにだけ、Other より先にもとの行になる。ありふれた語だけが同じ、別の品の行を選ばないため。
    跡継ぎ = もとの行の品の多くが入る行（文が同じで番号だけ替わった行・Other の行〔いくつもあるときは、上の段も Other の行〕。Other が無ければ先の行）。もとの行が残っているなら、その行自身なので、増えた番号の中には無い。
    語の文書が無い小包（docs=False）では、文が同じ行も Other の行も無い分かれ方に、跡継ぎを決めない（跡継ぎか = None）。文書がある小包は、文書を 1 つの行に付けるので、いつも決める。"""
    low = lambda s: ' '.join(s.lower().split()).rstrip(' :')
    common = lambda p, q: next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), min(len(p), len(q)))
    rest = lambda x: 0 if x == 'other' else 1 if x.startswith('other') else 2
    words = lambda x: set(re.findall(r'[a-z]{4,}|[0-9.]*[0-9]', x)) - {'other'}
    seen = collections.Counter(w for n in old.nodes for w in words(low(n.text)))
    weigh = lambda ws: sum(math.log(1 + len(old.nodes) / (1 + seen[w])) for w in ws)

    def near(x: str, y: str) -> float:                                  # 2 つの行の文の近さ（0〜1）
        p, q = words(x), words(y)
        return weigh(p & q) / max(min(weigh(p), weigh(q)), 1e-9)

    def rows(t: T.Tree, n: int) -> dict[str, list[int]]:                # 頭 n 桁の番号 → その下の葉の全部に共通の、行の道筋
        out = {}
        for c in sorted(t.leaf_of):
            p = [*t.ancestors(t.leaf_of[c]), t.leaf_of[c]]
            out[c[:n]] = p[:common(out.get(c[:n], p), p)]
        return out

    out = {}
    for n in (8, 10):
        below, own, above = [], [], {}
        for t in (old, new):
            up, at = rows(t, n - 2), rows(t, n)
            text = lambda p: [low(t.nodes[i].text) for i in p if t.nodes[i].text]
            below.append({c: text(p[len(up[c[:n - 2]]):]) for c, p in at.items()})
            own.append({c: low(t.nodes[p[-1]].text) for c, p in at.items()})
            above = {c: len(text(p)) for c, p in up.items()}
        (A, B), (a, b) = below, own
        kin, born = collections.defaultdict(list), collections.defaultdict(list)
        for o in A:
            kin[o[:n - 2]].append(o)
        for c, p in B.items():
            h = c[:n - 2]
            g = out[h][0] if h in out else h                            # もとの行をさがす場所
            cand = [o for o in kin[g] if g != h or o not in B or rest(a[o]) < 2]
            if c not in A and cand:
                y = b[c] if p else ''                                   # 上の段の行そのもの（1 つにまとまった）なら、文では選ばない
                like = {o: near(a[o], y) for o in cand}
                born[h, max(cand, key=lambda o: (A[o] == p, common(A[o], p), rest(a[o]) < 2 or like[o] >= 0.5, like[o], common(a[o], y), a[o] == 'other'))].append(c)
        for (h, o), cs in born.items():
            main = None if o in B and o[:n - 2] == h else min(cs, key=lambda c: (A[o] != B[c], -common(A[o], B[c]), rest(b[c]), sum(x != 'other' for x in B[c]), len(B[c])))
            even = not docs and main is not None and len(cs) > 1 and A[o] != B[main] and rest(b[main]) == 2
            out |= {c: (o, None if even else c == main, above[h] + common(A[o], B[c]), len(cs) - (main is not None)) for c in cs}
    return out


def split_row(v: np.ndarray, size: float, d: np.ndarray, scale: float, n: int, kin: tuple) -> tuple[np.ndarray, float, float]:
    """もとの行（長さ 1 の向き v・大きさ size）と、行の文と共通の段までの文のベクトルの差 d から、分かれた行（跡継ぎでないもの）の (int4 の節, 大きさ, 足す定数)。
    文から作ったベクトルは、学習したベクトルより問いに近く出るので、差の向きだけを足し、もとの行と品の近さの平均と、数だけの引きで、跡継ぎと比べられる高さにそろえる。"""
    k, mean, off, many = kin
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    x = size * v + k * d
    return quant_int4_vec(x), float(np.linalg.norm(x)), -k * scale * mean * float(d @ v) - off - many * math.log(n)


def unpack_node4(b: np.ndarray) -> np.ndarray:
    out = np.empty((b.shape[0], b.shape[1] * 2), np.int8)
    out[:, 0::2] = (b & 15).astype(np.int8) - 8
    out[:, 1::2] = (b >> 4).astype(np.int8) - 8
    return out


def quant_int4_vec(v: np.ndarray) -> np.ndarray:
    vf = np.asarray(v, dtype=np.float64)
    amax = float(np.max(np.abs(vf)))
    if amax < 1e-12:
        q = np.zeros_like(vf, dtype=np.int8)
        q[0] = 7
        return q
    return np.clip(np.round(vf / (amax / 7.0)), -7, 7).astype(np.int8)


def pack_node4(q_int8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = (q_int8.astype(np.int16) + 8).astype(np.uint8)
    packed = np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4))
    norms = (1.0 / np.maximum(np.sqrt((q_int8.astype(np.float64) ** 2).sum(1)), 1e-12)).astype(np.float32)
    return packed, norms


def rebuild_node4(
    src_dir: Path,
    bman: dict,
    old_sec: dict,
    new_lv: dict,
    diff_obj: dict,
    strategy: str = 'blend',
    wipe_leaves: set[str] | None = None,
    fresh_levels: tuple[int, ...] = (),
    enc_cache: Path | None = None,
    rows: dict[str, tuple[str, bool, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """古い node4 から存続節・改番葉を写し、新設節は strategy={parent,encoder,blend} で生成する。
    rows（heirs）に在る番号は、もとの行から作る: 跡継ぎはもとの行のベクトルのまま、ほかは split_row。足す定数は stats の rows に返す（語の部品の定数に足す）。
    fresh_levels: 番号で引き継がない段（0〜4）。別の国の木（EU の 8・10 桁）のように、同じ番号でも意味が違う段に使う。
    その段の親の平均は、同じ段の古い節のうち頭の 6・4・2 桁が同じものから取る。"""
    wipe_leaves = wipe_leaves or set()
    rows = rows or {}
    old_n = bman['n_nodes']
    old_offs = [0]
    for x in old_n[:-1]:
        old_offs.append(old_offs[-1] + x)
    old_lp = old_sec['leaf_path'].astype(np.int64)
    old_leaves = [bytes(r).decode('ascii') for r in old_sec['leaves']]
    old_q = unpack_node4(old_sec['node4'])

    # old_vecs[t][prefix_code] -> float32 normalized vec / exact int8 q vec
    old_q_map = [{} for _ in range(5)]
    old_u_map = [{} for _ in range(5)]
    for li, c in enumerate(old_leaves):
        for t, dig in enumerate(LEVELS):
            if t == 4 and c in wipe_leaves:
                continue
            p = c[:dig]
            if p not in old_q_map[t]:
                j = old_offs[t] + int(old_lp[li, t])
                qv = old_q[j]
                if t not in fresh_levels:
                    old_q_map[t][p] = qv
                nrm = max(float(np.linalg.norm(qv.astype(np.float64))), 1e-12)
                old_u_map[t][p] = (qv.astype(np.float64) / nrm)

    # 単なる番号変更葉 (old_code -> new_code)
    rename_rev = {} if 4 in fresh_levels else {
        info[0]: old_c
        for old_c, info in diff_obj['remap'].items()
        if info[2] == '番号だけ替わった' and info[0] not in wipe_leaves and old_c not in wipe_leaves
    }

    # 平均用に生き残り子の配下リストを構築（親コード prefix -> unit vectors）
    parent_pools = [collections.defaultdict(list) for _ in range(5)]
    for t in range(5):
        for p, uv in old_u_map[t].items():
            for anc_dig in (8, 6, 4, 2):
                if anc_dig <= len(p):
                    parent_pools[t][p[:anc_dig]].append(uv)
        # 下位の葉もフォールバック用に蓄える
    leaf_pools = collections.defaultdict(list)
    for c, uv in old_u_map[4].items():
        for anc_dig in (8, 6, 4, 2):
            leaf_pools[c[:anc_dig]].append(uv)
    global_mean = np.mean(list(old_u_map[4].values()), axis=0)

    def parent_vec_for(t: int, code: str) -> np.ndarray:
        for anc_dig in ((6, 4, 2) if t in fresh_levels else (8, 6, 4, 2)):
            if anc_dig <= len(code):
                cand = parent_pools[t].get(code[:anc_dig]) or leaf_pools.get(code[:anc_dig])
                if cand:
                    v = np.mean(cand, axis=0)
                    return v / max(float(np.linalg.norm(v)), 1e-12)
        return global_mean / max(float(np.linalg.norm(global_mean)), 1e-12)

    missing = []
    for t in range(5):
        for j, c in enumerate(new_lv['codes'][t]):
            src_c = rename_rev.get(c, c) if t == 4 else c
            if src_c not in old_q_map[t] and not (c in rows and rows[c][1]):
                missing.append((t, j, new_lv['texts'][t][j]))
                if c in rows:                                         # もとの行と共通の段までの文
                    missing.append((t, c, ' > '.join(new_lv['texts'][t][j].split(' > ')[:rows[c][2]])))

    enc_vecs = {}
    if missing and strategy in ('encoder', 'blend'):
        # レベル別に関数をまとめて呼ぶ（モデル読み込み1回のみ）
        sys.path.insert(0, str(ROOT / 'py'))
        import zeiban as ZB
        z = ZB.Zeiban(src_dir)
        r = z.base
        pre = z.g6['text_prefix']
        by_txt = {}
        if enc_cache and Path(enc_cache).exists():                    # 同じ一式・同じ文なら、読んだベクトルを使い回す（EU の 2 万件で 1〜2 時間）
            c = np.load(enc_cache, allow_pickle=False)
            by_txt = dict(zip(json.loads(str(c['texts'])), c['q']))
        for _, _, txt in missing:
            if txt not in by_txt:
                raw = np.asarray(z.gtk.encode(pre + txt).ids, np.int64)
                ids = np.searchsorted(z.gid, raw)
                q = (r['q_w'].astype(np.float64) @ r['state'](ids) + r['q_b']).reshape(5, 256)
                by_txt[txt] = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        if enc_cache:
            np.savez(enc_cache, texts=np.asarray(json.dumps(list(by_txt), ensure_ascii=False)), q=np.stack(list(by_txt.values())))
        for t, j, txt in missing:
            enc_vecs[(t, j)] = by_txt[txt][t]

    total = sum(new_lv['n_nodes'])
    new_q, stretch, made = np.empty((total, 256), dtype=np.int8), np.ones(total), {}
    at = 0
    copied = zeroshot = 0
    for t in range(5):
        for j, c in enumerate(new_lv['codes'][t]):
            src_c = rename_rev.get(c, c) if t == 4 else c
            if c in rows:
                o, main, _, n = rows[c]
                const = 0.0
                if main:
                    new_q[at + j] = old_q_map[t][o]
                    copied += 1
                else:
                    new_q[at + j], stretch[at + j], const = split_row(old_u_map[t][o], 1.0, enc_vecs[(t, j)] - enc_vecs[(t, c)], float(r['scale'][t]), n, KIN_DOCS)
                    zeroshot += 1
                made[c] = [o, main, const]
            elif src_c in old_q_map[t]:
                new_q[at + j] = old_q_map[t][src_c]
                copied += 1
            else:
                if strategy == 'parent':
                    vf = parent_vec_for(t, c)
                elif strategy == 'encoder':
                    vf = enc_vecs[(t, j)]
                else:
                    pv = parent_vec_for(t, c)
                    ev = enc_vecs[(t, j)]
                    vf = 0.5 * pv + 0.5 * ev
                new_q[at + j] = quant_int4_vec(vf)
                zeroshot += 1
        at += len(new_lv['codes'][t])

    packed, norms = pack_node4(new_q)
    return packed, (norms * stretch).astype(np.float32), {'copied_nodes': copied, 'zeroshot_nodes': zeroshot, **({'rows': made} if made else {})}


def bmx_terms(src_dir: Path, bman: dict, tok_term: np.ndarray, n_terms: int):
    """公式の文 → 語の回数（bmx-tokenizer で語に分けて、索引の語の番号へ）の関数。語の区切りは初めて使うときに読む。"""
    tk = None

    def terms(text: str) -> collections.Counter:
        nonlocal tk
        if tk is None:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(src_dir / bman['enc']['bmx_tokenizer']))
            tk.no_padding()
            tk.no_truncation()
        import unicodedata
        lex = ' ' + ' '.join(unicodedata.normalize('NFKC', text).lower().split())
        ids = tk.encode(lex, add_special_tokens=False).ids
        return collections.Counter(int(t) for t in tok_term[ids] if t != NONE and int(t) < n_terms)
    return terms


def b2_pairs(old_leaves: list[str], old_texts: dict[str, str], new_leaves: list[str], new_texts: list[str], terms, same_codes: bool = False) -> list[tuple[int, int]]:
    """古い葉ごとに、頭 6 桁が同じ新しい葉のうち公式の文の語がいちばん重なる 1 つ（同点は木の順の先）→ [(古い葉, 新しい葉)]。頭 6 桁が同じ新しい葉が無い古い葉は入らない。
    same_codes（同じ国の改訂）: 頭 8 桁が同じ新しい葉があれば、その中から選ぶ。同点は Other の葉・文の短い葉を先にする（文書の語の点が、関係のない行に付かないように）。"""
    near = collections.defaultdict(list)
    for ni, c in enumerate(new_leaves):
        near[c[:6]].append(ni)
        near[c[:8]].append(ni)
    other = [same_codes and t.split(' > ')[-1].startswith('Other') for t in new_texts]
    new_set, pairs = {}, []
    for oi, c in enumerate(old_leaves):
        cand = same_codes and near.get(c[:8]) or near.get(c[:6], ())
        if not cand:
            continue
        ow = set(terms(old_texts[c]))
        for ni in cand:
            if ni not in new_set:
                new_set[ni] = set(terms(new_texts[ni]))
        pairs.append((oi, max(cand, key=lambda ni: (len(ow & new_set[ni]), other[ni], same_codes and -len(new_texts[ni]), -ni))))
    return pairs


def rebuild_bmx(
    src_dir: Path,
    bman: dict,
    old_sec: dict,
    new_lv: dict,
    diff_obj: dict,
    wipe_leaves: set[str] | None = None,
    bmx_hs6: str = '',
    old_texts: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """存続葉・改番葉の BMX ポスティングを継承し、新設葉のみ公式文で索引生成して再計算する。
    bmx_hs6（別の国の木。番号で引き継がず、新しい葉の全部に自分の公式の文の語を足す）:
      'b1' = 新しい葉に、頭 6 桁が同じ古い葉の語を全部写す。
      'b2' = 古い葉ごとに、頭 6 桁が同じ新しい葉のうち公式の文の語がいちばん重なる 1 つへ写す（同点は木の順の先。old_texts = 古い葉の公式の文）。"""
    bmx_hs6 = 'b1' if bmx_hs6 is True else (bmx_hs6 or '')
    assert bmx_hs6 in ('', 'b1', 'b2') and (bmx_hs6 != 'b2' or old_texts is not None)
    wipe_leaves = wipe_leaves or set()
    old_leaves = [bytes(r).decode('ascii') for r in old_sec['leaves']]
    old_ptr = old_sec['bmx.ptr'].astype(np.int64)
    old_doc = old_sec['bmx.doc'].astype(np.int64)
    old_tf = old_sec['bmx.tf'].astype(np.float64)
    big = old_sec['bmx.big']
    if len(big):
        old_tf[big[:, 0]] = big[:, 1]
    n_terms = len(old_ptr) - 1
    n_old = len(old_leaves)
    n_new = len(new_lv['leaves'])

    # old_doc -> new_doc 対応表を作る
    old_idx_by_code = {c: i for i, c in enumerate(old_leaves)}
    rename_rev = {
        info[0]: old_c
        for old_c, info in diff_obj['remap'].items()
        if info[2] == '番号だけ替わった' and info[0] not in wipe_leaves and old_c not in wipe_leaves
    }
    old_to_new = np.full(n_old, -1, dtype=np.int64)
    born_new_idxs = []
    for ni, c in enumerate(new_lv['leaves']):
        src_c = rename_rev.get(c, c)
        if src_c not in wipe_leaves and src_c in old_idx_by_code:
            old_to_new[old_idx_by_code[src_c]] = ni
        else:
            born_new_idxs.append(ni)

    terms = bmx_terms(src_dir, bman, old_sec['tok.term'], n_terms)

    # 1. 継承ポスティングの抽出
    all_terms = np.repeat(np.arange(n_terms, dtype=np.int64), np.diff(old_ptr))
    if bmx_hs6:
        new_by6 = collections.defaultdict(list)
        for ni, c in enumerate(new_lv['leaves']):
            new_by6[c[:6]].append(ni)
        if bmx_hs6 == 'b1':     # 古い葉 → 頭 6 桁が同じ新しい葉の全部（1 対多）
            pairs = [(oi, ni) for oi, c in enumerate(old_leaves) for ni in new_by6.get(c[:6], ())]
        else:                   # 古い葉 → 頭 6 桁が同じ新しい葉のうち、公式の文の語がいちばん重なる 1 つ
            pairs = b2_pairs(old_leaves, old_texts, new_lv['leaves'], new_lv['leaf_texts_bmx'], terms)
        po = np.asarray([a for a, _ in pairs], np.int64)
        pn = np.asarray([b for _, b in pairs], np.int64)
        order_o = np.argsort(po, kind='stable')
        po, pn = po[order_o], pn[order_o]
        start = np.searchsorted(po, np.arange(n_old))
        cnt = np.searchsorted(po, np.arange(n_old), side='right') - start
        rep_n = cnt[old_doc]
        src = np.repeat(np.arange(len(old_doc)), rep_n)
        off = np.arange(len(src)) - np.repeat(np.cumsum(rep_n) - rep_n, rep_n)
        keep_d = pn[start[old_doc[src]] + off]
        keep_w = all_terms[src]
        keep_f = old_tf[src]
        born_new_idxs = list(range(n_new))
    else:
        mapped_docs = old_to_new[old_doc]
        keep = mapped_docs >= 0
        keep_d = mapped_docs[keep]
        keep_w = all_terms[keep]
        keep_f = old_tf[keep]

    # 2. 新設葉は公式テキストを bmx-tokenizer で語分割してポスティング生成
    if born_new_idxs:
        add_d, add_w, add_f = [], [], []
        for ni in born_new_idxs:
            for t, tfv in terms(new_lv['leaf_texts_bmx'][ni]).items():
                add_d.append(ni)
                add_w.append(t)
                add_f.append(float(tfv))
        if add_d:
            keep_d = np.concatenate([keep_d, np.asarray(add_d, np.int64)])
            keep_w = np.concatenate([keep_w, np.asarray(add_w, np.int64)])
            keep_f = np.concatenate([keep_f, np.asarray(add_f, np.float64)])

    if bmx_hs6:
        key = keep_w * n_new + keep_d
        uk, inv = np.unique(key, return_inverse=True)
        keep_f = np.bincount(inv, weights=keep_f, minlength=len(uk))
        keep_w, keep_d = uk // n_new, uk % n_new
    # FastIndex と同一の集計・定数計算
    order = np.lexsort((keep_d, keep_w))
    docs_s, terms_s, tf_s = keep_d[order], keep_w[order], keep_f[order]
    ptr = np.searchsorted(terms_s, np.arange(n_terms + 1)).astype(np.uint32)
    dlen = np.bincount(docs_s, weights=tf_s, minlength=n_new).astype(np.uint32)
    avgdl = float(dlen.sum()) / n_new if n_new else 1.0
    df = np.diff(ptr)
    idf = np.log((n_new - df + 0.5) / (df + 0.5) + 1.0)
    p = 1.0 / (1.0 + np.exp(-tf_s))
    ent = np.zeros(n_terms, dtype=np.float64)
    np.add.at(ent, terms_s, -p * np.log(p))
    alpha = max(min(1.5, avgdl / 100.0), 0.5)
    beta = 1.0 / math.log(1.0 + n_new)
    norm1 = math.log(1.0 + (n_new - 0.5) / 1.5) + 1.0
    big_idx = np.flatnonzero(tf_s > 255)
    big_arr = np.stack([big_idx, tf_s[big_idx]], 1).astype(np.uint32) if len(big_idx) else np.zeros((0, 2), dtype=np.uint32)

    return {
        'bmx.ptr': ptr,
        'bmx.doc': docs_s.astype(np.uint16),
        'bmx.tf': np.where(tf_s > 255, 0, tf_s).astype(np.uint8),
        'bmx.big': big_arr,
        'bmx.len': dlen,
        'bmx.idf': idf.astype(np.float64),
        'bmx.ent': ent,
        'bmx.const': np.asarray([avgdl, alpha, beta, norm1], dtype=np.float64),
    }


def build_leaf_attr(new_lv: dict) -> np.ndarray:
    t0_arr, t1_arr, t4_arr = new_lv['texts'][0], new_lv['texts'][1], new_lv['texts'][4]
    val2id = {a: {v: i for i, v in enumerate(ATTR_VALUES[a])} for a in ATTRS}
    shifts, s = {}, 0
    for a in ATTRS:
        shifts[a] = s
        s += max(1, (len(ATTR_VALUES[a]) - 1).bit_length())
    assert s <= 32

    packed = np.zeros(len(new_lv['leaves']), dtype=np.uint32)
    for i, (c, lp) in enumerate(zip(new_lv['leaves'], new_lv['leaf_path'])):
        raw = extract_leaf_attrs_v2(c, t0_arr[int(lp[0])], t1_arr[int(lp[1])], t4_arr[i])
        v32 = 0
        for a in ATTRS:
            v32 |= val2id[a][raw[a]] << shifts[a]
        packed[i] = v32
    return packed


def read_all(man: dict, raw: bytes) -> dict:
    """目録と中身 → 区画の名前 → 並び。配布の形に縮めたコア（hts/pack_core.py）も、もとの区画の名前と並びで返す。"""
    if str(ROOT / 'py') not in sys.path:
        sys.path.insert(0, str(ROOT / 'py'))
    from zeiban import read_sections
    sec = read_sections(man, raw)
    return {k: sec(k) for k in sec.names}


SCALES = re.compile(r'g\.(.+\.s|l\d+\.n_\w+)')          # 行ごとの目盛りと、正規化の重み（合わせて 1.4 MB。仮数を 7 ビットに丸めてあれば 0.3 MB になる）


def zlib_form(name: str, a: np.ndarray) -> tuple[bytes, dict] | None:
    """区画 → zlib で縮めた (中身, 目録の欄)。読み込むときに 1 回だけ全部を展開する。1 割か 4 KB より縮まないものは None。
    読み手の重み（g.*。語の区切りの表と、行ごとの目盛り・正規化の重みは除く）も None: 使う分だけをメモリにマップして読むので、展開すると常駐メモリが増える。
    2 バイト以上の数は、同じ位のバイトを集めて並べた形（shuffle）も試し、小さい方にする。"""
    small = SCALES.fullmatch(name)
    if name.startswith('g.') and not small and not name.startswith(('g.tok.', 'g.emb.ptr')):
        return None
    raw, w = a.tobytes(), a.dtype.itemsize
    form = [(zlib.compress(raw, 9), {})]
    if w > 1:
        form.append((zlib.compress(np.frombuffer(raw, np.uint8).reshape(-1, w).T.tobytes(), 9), {'shuffle': w}))
    z, x = min(form, key=lambda f: len(f[0]))
    if len(z) > 0.9 * len(raw) or len(raw) - len(z) < (256 if small else 4096):
        return None
    return z, {'codec': 'zlib', 'raw': len(raw), **x}


def write_sections(path: Path, S: dict, squeeze: int = 0, coded=()) -> tuple[dict, int, str]:
    """区画を 64 バイトの境界にそろえて書く → (目録の sections, 大きさ, sha256)。squeeze（合わせるコアの format。0 は縮めない）なら、縮む区画を zlib で縮める（zlib_form）。5 からは、番号のベクトルの表を near4（ctx4.py）でも書いて、小さい方にする。もう縮めてある coded の区画は、そのまま書く。目録の dtype・shape は、縮めた区画でももとの並びのもの。"""
    sec, at = {}, 0
    h = hashlib.sha256()
    with open(path, 'wb') as f:
        for name, a in S.items():
            a = np.ascontiguousarray(a)
            pad = -at % 64
            if pad:
                z = b'\0' * pad
                f.write(z)
                h.update(z)
                at += pad
            raw_b, extra = squeeze and name not in coded and zlib_form(name, a) or (a.tobytes(), {})
            if squeeze >= 5 and name in ('node4', 'w.node4') and a.size and len(z := ctx4.near4(a)) < len(raw_b):
                raw_b, extra = z, {'codec': 'near4', 'raw': a.nbytes}
            elif squeeze >= 5 and name == 'node' and a.dtype == np.int8 and len(z := ctx4.near8(a)) < len(raw_b):
                raw_b, extra = z, {'codec': 'near8', 'raw': a.nbytes}
            sec[name] = {'offset': at, 'size': len(raw_b), 'dtype': a.dtype.name, 'shape': list(a.shape), **extra}
            f.write(raw_b)
            h.update(raw_b)
            at += len(raw_b)
    return sec, at, h.hexdigest()


def update_bundle(
    src_dir: Path,
    old_tree_path: Path,
    new_tree_path: Path,
    out_dir: Path,
    strategy: str = 'blend',
    wipe_leaves: set[str] | None = None,
    overwrite: bool = True,
    ja_table: Path = JA_TABLE,
    fresh_levels: tuple[int, ...] = (),
    bmx_hs6: str = '',
    enc_cache: Path | None = None,
) -> dict:
    bman = json.loads((src_dir / 'zeiban.json').read_text(encoding='utf-8'))
    raw_bin = (src_dir / bman['file']).read_bytes()
    old_sec = read_all(bman, raw_bin)
    old_tr, _ = load_usitc_records(old_tree_path)
    new_tr, new_recs = load_usitc_records(new_tree_path)
    diff_obj = RD.diff(old_tr, new_tr)
    old_ch = sorted({bytes(r[:2]).decode('ascii') for r in old_sec['leaves']})
    assert len(old_ch) == bman['n_nodes'][0], '類の数が目録と合わない'
    # label の頭の n_nodes[0] 行が、類の題名。
    # shortcut: 項が 1 つしか無い類は、この行が「題名 > 項の文」になる（いまの関税表には無い）。出てきたら、題名を別の欄で持つ
    titles = dict(zip(old_ch, old_sec['label'].tobytes().decode('utf-8').split('\n')))
    new_lv = build_canonical_levels(new_tr, new_recs, titles)

    node4, node4_n, n4_stats = rebuild_node4(src_dir, bman, old_sec, new_lv, diff_obj, strategy=strategy, wipe_leaves=wipe_leaves, fresh_levels=fresh_levels, enc_cache=enc_cache,
                                             rows=heirs(old_tr, new_tr) if strategy == 'blend' and not fresh_levels and not wipe_leaves else None)
    old_texts = None
    if bmx_hs6 == 'b2':
        old_lv = build_canonical_levels(old_tr, load_usitc_records(old_tree_path)[1], titles)
        old_texts = dict(zip(old_lv['leaves'], old_lv['leaf_texts_bmx']))
    bmx_secs = rebuild_bmx(src_dir, bman, old_sec, new_lv, diff_obj, wipe_leaves=wipe_leaves, bmx_hs6=bmx_hs6, old_texts=old_texts)

    replace_keys = {
        'node4', 'node4.n', 'leaf_path', 'leaves', 'label', 'duty', 'leaf_duty', 'units', 'leaf_units',
        'bmx.ptr', 'bmx.doc', 'bmx.tf', 'bmx.big', 'bmx.len', 'bmx.idf', 'bmx.ent', 'bmx.const',
        'leaf_attr', 'label_ja',
    }
    S = {}
    for k, arr in old_sec.items():
        if k not in replace_keys:
            S[k] = arr
    S['node4'] = node4
    S['node4.n'] = node4_n
    S['leaf_path'] = new_lv['leaf_path']
    S['leaves'] = np.frombuffer(''.join(new_lv['leaves']).encode('ascii'), np.uint8).reshape(-1, 10)
    S['label'] = np.frombuffer(new_lv['label_bytes'], np.uint8)
    # 日本語の品名（2・4・6 桁）。毎回、表から作り直す。表に無い番号は空の行（米国の版の組み立ては止めない）
    jt = json.loads(ja_table.read_text(encoding='utf-8'))
    n3 = sum(new_lv['n_nodes'][:3])
    ja = JL.labels_ja(jt, new_lv['codes'][:3], new_lv['label_bytes'].decode('utf-8').split('\n')[:n3])
    S['label_ja'] = np.frombuffer('\n'.join(ja).encode('utf-8'), np.uint8)
    ja_missing6 = sorted(JL.missing6(jt, new_lv['codes'][2]))
    S['duty'] = np.frombuffer(new_lv['duty_bytes'], np.uint8)
    S['leaf_duty'] = new_lv['leaf_duty']
    S['units'] = np.frombuffer(new_lv['units_bytes'], np.uint8)
    S['leaf_units'] = new_lv['leaf_units']
    S.update(bmx_secs)
    if 'leaf_attr' in old_sec or 'attrSchema' in bman:
        S['leaf_attr'] = build_leaf_attr(new_lv)

    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name in ('zeiban.bin', 'zeiban.json') or not item.is_file():
            continue
        dst = out_dir / item.name
        try:
            os.link(item, dst)
        except OSError:
            shutil.copy2(item, dst)

    sec, at, sha = write_sections(out_dir / 'zeiban.bin', S)

    man = {
        **{k: v for k, v in bman.items() if k not in ('format', 'rawSha256', 'rawBytes')},
        'htsRelease': new_lv['release'],
        'bytes': at,
        'sha256': sha,
        'n_nodes': new_lv['n_nodes'],
        'sections': sec,
    }
    (out_dir / 'zeiban.json').write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {
        'old_release': old_tr.release,
        'new_release': new_tr.release,
        'diff_kind': 'A' if not (diff_obj['born'] or diff_obj['gone'] or diff_obj['text'] or diff_obj['path']) else 'B/C',
        'born_leaves': len(diff_obj['born']),
        'gone_leaves': len(diff_obj['gone']),
        'strategy': strategy,
        **n4_stats,
        'n_nodes': new_lv['n_nodes'],
        'bytes': at,
        'ja_missing6': ja_missing6,
    }


def demo() -> None:
    import tempfile
    from tokenizers import Tokenizer, models, pre_tokenizers

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / 'src'
        out = td / 'out'
        src.mkdir()

        # 合成トークナイザ
        tk = Tokenizer(models.WordLevel({'[UNK]': 0, '▁cotton': 1, '▁plastic': 2, '▁crate': 3}, unk_token='[UNK]'))
        tk.pre_tokenizer = pre_tokenizers.Metaspace()
        tk.save(str(src / 'bmx-tokenizer.json'))

        R = lambda code, text, indent, gen='5%': {'htsno': code, 'description': text, 'indent': indent, 'general': gen, 'special': 'Free', 'other': '30%'}
        old_recs = [
            R('0101', 'Live horses', 0),
            R('0101.21.00', 'Purebred', 1, 'Free'),
            R('0101.29.00', 'Other horses', 1, '4%'),
            R('0101.29.00.10', 'Cotton harness', 2, '4%'),
            R('0101.29.00.90', 'Other', 2, '4%'),
        ]
        new_recs = [
            R('0101', 'Live horses', 0),
            R('0101.21.00', 'Purebred', 1, 'Free'),
            R('0101.29.00', 'Other horses', 1, '4%'),
            R('0101.29.00.15', 'Cotton harness', 2, '4%'),      # 番号だけ替わった (inherited)
            R('0101.29.00.90', 'Other', 2, '4%'),
            R('0102', 'Live bovine animals', 0, 'Free'),         # 新設項・葉 (zeroshot across levels 1..4)
            R('0102.10.00', 'Purebred bovine', 1, 'Free'),
        ]
        (td / 'old.json').write_text(json.dumps({'release': 'SYN1', 'records': old_recs}), encoding='utf-8')
        (td / 'new.json').write_text(json.dumps({'release': 'SYN2', 'records': new_recs}), encoding='utf-8')

        old_tr, _ = load_usitc_records(td / 'old.json')
        lv0 = build_canonical_levels(old_tr, old_recs, {'01': 'LIVE ANIMALS'})
        total0 = sum(lv0['n_nodes'])
        rng = np.random.default_rng(1)
        q0 = rng.integers(-7, 8, size=(total0, 256), dtype=np.int8)
        n4, n4n = pack_node4(q0)
        secs_in = {
            'node4': n4,
            'node4.n': n4n,
            'leaf_path': lv0['leaf_path'],
            'leaves': np.frombuffer(''.join(lv0['leaves']).encode('ascii'), np.uint8).reshape(-1, 10),
            'label': np.frombuffer(lv0['label_bytes'], np.uint8),
            'duty': np.frombuffer(lv0['duty_bytes'], np.uint8),
            'leaf_duty': lv0['leaf_duty'],
            'tok.term': np.array([NONE, 0, 1, 2], dtype=np.uint16),
            'bmx.ptr': np.array([0, 1, 2, 2], dtype=np.uint32),
            'bmx.doc': np.array([1, 2], dtype=np.uint16),
            'bmx.tf': np.array([1, 1], dtype=np.uint8),
            'bmx.big': np.zeros((0, 2), dtype=np.uint32),
            'bmx.len': np.array([0, 1, 1], dtype=np.uint32),
            'bmx.idf': np.array([1.0, 1.0, 1.0], dtype=np.float64),
            'bmx.ent': np.array([0.5, 0.5, 0.0], dtype=np.float64),
            'bmx.const': np.array([1.0, 0.5, 0.7, 2.0], dtype=np.float64),
            'leaf_attr': build_leaf_attr(lv0),
        }
        sec_meta, at = {}, 0
        with open(src / 'zeiban.bin', 'wb') as f:
            for k, a in secs_in.items():
                a = np.ascontiguousarray(a)
                pad = -at % 64
                f.write(b'\0' * pad); at += pad
                raw_b = a.tobytes()
                sec_meta[k] = {'offset': at, 'size': len(raw_b), 'dtype': a.dtype.name, 'shape': list(a.shape)}
                f.write(raw_b); at += len(raw_b)
        bman = {
            'htsRelease': 'SYN1', 'file': 'zeiban.bin', 'bytes': at, 'n_nodes': lv0['n_nodes'],
            'enc': {'bmx_tokenizer': 'bmx-tokenizer.json'}, 'sections': sec_meta,
        }
        (src / 'zeiban.json').write_text(json.dumps(bman), encoding='utf-8')

        # 日本語の品名（6 桁まで）: 小さな表を渡す。新しい木の 0102.10 は表に無い
        jt = td / 'ja.json'
        jt.write_text(json.dumps({'meta': {}, 'chapters': {'01': '動物'}, 'headings': {'0101': '馬', '0102': '牛'}, 'subheadings': {
            '010121': {'text': '純粋種の繁殖用のもの', 'group': None}, '010129': {'text': 'その他のもの', 'group': None}}}, ensure_ascii=False), encoding='utf-8')

        def ja_of(d):
            man = json.loads((d / 'zeiban.json').read_text(encoding='utf-8'))
            b = (d / 'zeiban.bin').read_bytes()
            s = man['sections']['label_ja']
            lines = b[s['offset']:s['offset'] + s['size']].decode('utf-8').split('\n')
            assert len(lines) == sum(man['n_nodes'][:3]), (len(lines), man['n_nodes'])
            s = man['sections']['leaves']
            lv = b[s['offset']:s['offset'] + s['size']].decode('ascii')
            lv = [lv[i:i + 10] for i in range(0, len(lv), 10)]
            return dict(zip([c for n in (2, 4, 6) for c in sorted({x[:n] for x in lv})], lines))

        same = update_bundle(src, td / 'old.json', td / 'old.json', td / 'same', strategy='parent', ja_table=jt)
        before = ja_of(td / 'same')
        assert before == {'01': '動物', '0101': '馬', '010121': '純粋種の繁殖用のもの', '010129': 'その他のもの（純粋種の繁殖用のもの以外）'}, before
        assert same['ja_missing6'] == []

        stats = update_bundle(src, td / 'old.json', td / 'new.json', out, strategy='parent', ja_table=jt)
        after = ja_of(out)
        assert {k: after[k] for k in before} == before and after['0102'] == '牛' and after['010210'] == '', after   # 表に無い 6 桁は空、ほかは前と同じ
        assert stats['ja_missing6'] == ['010210'] == sorted(stats['ja_missing6'])
        # 前に並ぶ節が増え、ある節が消えても、行は番号で付く（label_ja のある一式から作り直す。行の数は同じ）
        moved = [R('0101', 'Live horses', 0), R('0101.10.00', 'Ponies', 1, 'Free'), R('0101.29.00', 'Other horses', 1, '4%'),
                 R('0101.29.00.15', 'Cotton harness', 2, '4%'), R('0101.29.00.90', 'Other', 2, '4%')]
        (td / 'moved.json').write_text(json.dumps({'release': 'SYN3', 'records': moved}), encoding='utf-8')
        update_bundle(td / 'same', td / 'old.json', td / 'moved.json', td / 'moved', strategy='parent', ja_table=jt)
        got = ja_of(td / 'moved')
        assert got == {'01': '動物', '0101': '馬', '010110': '', '010129': before['010129']}, got
        assert stats['new_release'] == 'SYN2' and stats['zeroshot_nodes'] == 4 and stats['n_nodes'][4] == 4, stats
        nman = json.loads((out / 'zeiban.json').read_text(encoding='utf-8'))
        nbin = (out / 'zeiban.bin').read_bytes()
        assert len(nbin) == nman['bytes']
        ls = nman['sections']['leaves']
        new_leaves = [nbin[ls['offset'] + i * 10:ls['offset'] + (i + 1) * 10].decode('ascii') for i in range(4)]
        assert '0101290015' in new_leaves and '0102100000' in new_leaves
        lb = nman['sections']['label']
        labels = nbin[lb['offset']:lb['offset'] + lb['size']].decode('utf-8').split('\n')
        assert labels[0].startswith('LIVE ANIMALS') and labels[1] == 'Live horses', labels[:2]      # 類の題名を引き継ぐ・項の文を落とさない

        # 別の国の木（EU）の形: 8・10 桁は番号が同じでも引き継がない。語は頭 6 桁が同じ古い葉の全部から写し、公式の文の語を足す
        eu = update_bundle(src, td / 'old.json', td / 'old.json', td / 'eu', strategy='parent', ja_table=jt, fresh_levels=(3, 4), bmx_hs6=True)
        assert eu['copied_nodes'] == 4 and eu['zeroshot_nodes'] == 5, eu
        eman = json.loads((td / 'eu' / 'zeiban.json').read_text(encoding='utf-8'))
        ebin = (td / 'eu' / 'zeiban.bin').read_bytes()
        es = lambda k: np.frombuffer(ebin, eman['sections'][k]['dtype'], int(np.prod(eman['sections'][k]['shape'])), eman['sections'][k]['offset'])
        ptr, doc, tf = es('bmx.ptr'), es('bmx.doc'), es('bmx.tf')
        post = {w: list(zip(doc[ptr[w]:ptr[w + 1]].tolist(), tf[ptr[w]:ptr[w + 1]].tolist())) for w in range(len(ptr) - 1)}
        assert post == {0: [(1, 2), (2, 1)], 1: [(1, 1), (2, 1)], 2: []}, post      # cotton は自分の文の分 +1。010121 の葉（0）には何も来ない
        eu2 = update_bundle(src, td / 'old.json', td / 'old.json', td / 'eu2', strategy='parent', ja_table=jt, fresh_levels=(3, 4), bmx_hs6='b2')
        eman = json.loads((td / 'eu2' / 'zeiban.json').read_text(encoding='utf-8'))
        ebin = (td / 'eu2' / 'zeiban.bin').read_bytes()
        ptr, doc, tf = es('bmx.ptr'), es('bmx.doc'), es('bmx.tf')
        post2 = {w: list(zip(doc[ptr[w]:ptr[w + 1]].tolist(), tf[ptr[w]:ptr[w + 1]].tolist())) for w in range(len(ptr) - 1)}
        assert post2 == {0: [(1, 2)], 1: [(1, 1)], 2: []}, post2      # b2: Cotton harness → 同じ文の葉 1。Other（語の重なり 0・同点）→ 木の順の先の葉 1

    # 増えた葉の、もとの葉と跡継ぎ（heirs）
    R = lambda code, text, indent: {'htsno': code, 'description': text, 'indent': indent}
    old = T.parse_export([R('0910', 'Spices', 0), R('0910.30.00', 'Turmeric', 1),
                          R('0910.91.00', 'Mixtures', 1), R('0910.91.00.10', 'Curry', 2), R('0910.91.00.20', 'Of anise', 2), R('0910.91.00.50', 'Other', 2),
                          R('0910.99.00', 'Other', 1), R('0910.99.00.90', 'Other', 2)], 'a')
    new = T.parse_export([R('0910', 'Spices', 0), R('0910.30.00', 'Turmeric', 1), R('0910.30.00.20', 'Certified organic', 2), R('0910.30.00.40', 'Other', 2),
                          R('0910.91.00', 'Mixtures', 1), R('', 'Curry:', 2), R('0910.91.00.12', 'Whole', 3), R('0910.91.00.15', 'Ground', 3), R('0910.91.00.22', 'Of anise', 2), R('0910.91.00.60', 'Of cumin', 2), R('0910.91.00.90', 'Other', 2),
                          R('0910.99.00', 'Other', 1), R('0910.99.00.10', 'Bay leaves', 2), R('0910.99.00.90', 'Other', 2), R('0911', 'New heading', 0), R('0911.10.00', 'New', 1)], 'b')
    assert heirs(old, new) == {
        '0910300020': ('0910300000', False, 2, 1), '0910300040': ('0910300000', True, 2, 1),          # 下の行が無かった 8 桁が分かれた: 跡継ぎは Other
        '0910910012': ('0910910010', True, 3, 1), '0910910015': ('0910910010', False, 3, 1),          # Other の無い分かれ方: 先の行
        '0910910022': ('0910910020', True, 3, 0),                                                     # 番号だけ替わった行
        '0910910060': ('0910910050', False, 2, 1), '0910910090': ('0910910050', True, 3, 1),          # Other から抜き出された行と、番号の替わった Other
        '0910990010': ('0910990090', False, 2, 1)}, heirs(old, new)                                   # もとの Other が残る: 跡継ぎは、その葉自身
    assert heirs(old, old) == {}
    bare = heirs(old, new, docs=False)                                                                # 語の文書が無い小包: Other の無い分かれ方だけ、跡継ぎを決めない
    assert {c: v[:2] for c, v in bare.items() if v != heirs(old, new)[c]} == {'0910910012': ('0910910010', None), '0910910015': ('0910910010', None)}, bare
    # 8 桁が分かれたとき: 新しい 8 桁のもとは同じ 6 桁の中から、その下の 10 桁のもとは、もとの 8 桁の、文が同じ行から
    old = T.parse_export([R('8507', 'Batteries', 0), R('8507.60.00', 'Lithium-ion', 1), R('8507.60.00.20', 'For aircraft', 2), R('8507.60.00.90', 'Other', 2), R('8507.80.00', 'Other', 1)], 'a')
    new = T.parse_export([R('8507', 'Batteries', 0), R('8507.60.00', 'Lithium-ion', 1), R('8507.60.10', 'Cells', 2), R('8507.60.10.20', 'For aircraft', 3), R('8507.60.10.90', 'Other', 3),
                          R('8507.60.90', 'Other', 2), R('8507.60.90.20', 'For aircraft', 3), R('8507.60.90.30', 'For bicycles', 3), R('8507.60.90.90', 'Other', 3), R('8507.80.00', 'Other', 1)], 'b')
    assert heirs(old, new) == {
        '85076010': ('85076000', False, 2, 1), '85076090': ('85076000', True, 2, 1),
        '8507601020': ('8507600020', True, 4, 0), '8507601090': ('8507600090', True, 4, 0),
        '8507609020': ('8507600020', True, 4, 0), '8507609030': ('8507600090', False, 3, 1), '8507609090': ('8507600090', True, 4, 1)}, heirs(old, new)
    # Other の行がいくつもあるとき: 上の段も Other の行が跡継ぎ
    old = T.parse_export([R('7602', 'Scrap', 0), R('7602.00.19', 'Other', 1)], 'a')
    new = T.parse_export([R('7602', 'Scrap', 0), R('', 'Shredded:', 1), R('7602.00.50', 'Clean', 2), R('7602.00.60', 'Other', 2), R('', 'Other:', 1), R('7602.00.70', 'Clean', 2), R('7602.00.80', 'Other', 2)], 'b')
    assert [c for c, v in heirs(old, new).items() if len(c) == 8 and v[1]] == ['76020080'], heirs(old, new)
    # 消えた葉の文書: 同じ国の改訂では同じ 8 桁の中・同点は Other へ
    b2 = lambda **kw: b2_pairs(['0910910030'], {'0910910030': 'Mixtures Of cloves'}, ['0910910010', '0910910080', '0910910090', '0910911010'], ['Mixtures > Curry', 'Mixtures > Seeds > Other', 'Mixtures > Other', 'Mixtures Of cloves'], str.split, **kw)
    assert b2() == [(0, 3)] and b2(same_codes=True) == [(0, 2)], (b2(), b2(same_codes=True))
    print('demo ok')


def main() -> None:
    ap = argparse.ArgumentParser(description='zeiban HTS 改訂自動追従（再学習なしノードベクトル & BMX 更新）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo')
    up = sub.add_parser('update')
    up.add_argument('src_bundle', type=Path)
    up.add_argument('old_tree', type=Path)
    up.add_argument('new_tree', type=Path)
    up.add_argument('out_dir', type=Path)
    up.add_argument('--strategy', choices=('parent', 'encoder', 'blend'), default='blend')
    up.add_argument('--fresh-levels', default='', help='番号で引き継がない桁（例: 8,10。別の国の木に使う）')
    up.add_argument('--bmx-hs6', nargs='?', const='b1', default='', choices=('b1', 'b2'), help='語の索引を頭 6 桁が同じ古い葉から写す（別の国の木に使う）。b1 = 全部から、b2 = 古い葉ごとに語のいちばん重なる 1 つへ')
    up.add_argument('--enc-cache', type=Path, help='節の文を読んだベクトルの写し（.npz）。あれば使い、無ければ作る')
    args = ap.parse_args()
    if args.cmd == 'demo':
        return demo()
    fresh = tuple(LEVELS.index(int(x)) for x in args.fresh_levels.split(',') if x)
    res = update_bundle(args.src_bundle, args.old_tree, args.new_tree, args.out_dir, strategy=args.strategy, fresh_levels=fresh, bmx_hs6=args.bmx_hs6, enc_cache=args.enc_cache)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
