#!/usr/bin/env python3
"""zeiban の任意コンパニオン（標準ライブラリのみ）: 公式 CBP 裁定例・USITC 法定注記の SQLite FTS5 検索。

低確度（confidenceScore < 0.70 等）の確認支援や、候補コードに対応する公式根拠の参照に使う。
サードパーティ依存は不要（標準 Python 3 のみで動作）。

使い方:
  python3 py/zeiban_ref.py demo
  python3 py/zeiban_ref.py search zeiban-ref.sqlite "cotton knitted t-shirt" -n 5
  python3 py/zeiban_ref.py notes zeiban-ref.sqlite 61 62 --query "cotton knitted"
  python3 py/zeiban_ref.py enrich zeiban-ref.sqlite --only-review < pairs.jsonl
"""
import argparse
import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

PAT_TOK = re.compile(r'[a-z0-9]{2,}')
STOP_EN = frozenset({
    'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'was', 'were',
    'been', 'have', 'has', 'had', 'not', 'but', 'or', 'of', 'in', 'to', 'on',
    'at', 'by', 'as', 'an', 'is', 'it', 'its', 'be', 'no', 'if', 'into', 'than',
    'then', 'such', 'other', 'used', 'using', 'made', 'item', 'product', 'goods',
    'articles', 'article', 'title', 'material', 'category', 'description',
})


def query_tokens(text: str, max_terms: int = 10) -> list[str]:
    """入力文から安全な英数字トークン列を取り出す（純数字語・ストップワード除去・重複除去・出現順）。"""
    seen, out = set(), []
    for tok in PAT_TOK.findall((text or '').lower()):
        if tok.isdigit() or tok in STOP_EN or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= max_terms:
            break
    return out


def sanitize_fts_query(text: str, max_terms: int = 10) -> str:
    """FTS5 演算子や構文エラーを防ぐため、英数字語のみを二重引用符で囲んで OR 結合する。"""
    toks = query_tokens(text, max_terms=max_terms)
    if not toks:
        return ''
    return ' OR '.join(f'"{t}"' for t in toks)


def request_query_text(req: dict) -> str:
    """zeiban 入力辞書（name/material/categories/description/text/lex）から検索用テキストを組み立てる。"""
    if isinstance(req.get('lex'), str) and req['lex'].strip():
        return req['lex'].strip()
    parts = []
    for k in ('name', 'material', 'description'):
        v = req.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    cats = req.get('categories')
    if isinstance(cats, list):
        parts.extend(str(c).strip() for c in cats if isinstance(c, str) and c.strip())
    elif isinstance(cats, str) and cats.strip():
        parts.append(cats.strip())
    if parts:
        return ' '.join(parts)
    if isinstance(req.get('text'), str) and req['text'].strip():
        return req['text'].strip()
    return ''


def _cut(text: str, limit: int = 240) -> str:
    s = ' '.join((text or '').split())
    if len(s) <= limit:
        return s
    return s[:limit].rsplit(' ', 1)[0] + '...'


class ZeibanRef:
    """SQLite FTS5 コンパニオン（公式 CBP 裁定例 + USITC 法定注記）の読み取り専用クライアント。"""

    def __init__(self, db_path: str | Path, immutable: bool = True):
        p = Path(db_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f'参照 DB が見つからない: {p}')
        q = '?mode=ro&immutable=1' if immutable else '?mode=ro'
        self.con = sqlite3.connect(p.as_uri() + q, uri=True)
        self.con.row_factory = sqlite3.Row
        self.meta = dict(self.con.execute('SELECT key, value FROM meta').fetchall())

    def close(self) -> None:
        if self.con is not None:
            self.con.close()
            self.con = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def search_precedents(
        self,
        query_text: str,
        limit: int = 5,
        chapter: str | None = None,
        prefixes6: list[str] | None = None,
        digits10_only: bool = False,
    ) -> list[dict]:
        """BM25（FTS5）で公式 CBP 裁定例を検索する（パラメータ化 SQL のみ使用）。"""
        fts_q = sanitize_fts_query(query_text)
        limit = min(int(limit), 100)
        if not fts_q or limit <= 0:
            return []
        where = ['rulings_fts MATCH ?']
        params: list = [fts_q]
        if chapter is not None:
            ch_digits = re.sub(r'\D', '', str(chapter))
            if not ch_digits:
                return []
            ch = ch_digits.zfill(2) if len(ch_digits) <= 2 else ch_digits[:2]
            where.append('r.chapter = ?')
            params.append(ch)
        if prefixes6:
            clean_p6 = list(dict.fromkeys(
                d[:6] for p in prefixes6 if len(d := re.sub(r'\D', '', str(p))) >= 6
            ))[:100]
            if not clean_p6:
                return []
            ph = ','.join('?' for _ in clean_p6)
            where.append(f'r.prefix6 IN ({ph})')
            params.extend(clean_p6)
        if digits10_only:
            where.append('r.code_digits = 10')
        fetch_limit = min(limit * 3, 100)
        params.append(fetch_limit)
        if len(where) == 1:
            sql = (
                'WITH top AS ('
                '  SELECT rowid AS id, bm25(rulings_fts, 2.0, 1.0) AS s '
                '  FROM rulings_fts WHERE rulings_fts MATCH ? '
                '  ORDER BY s ASC, rowid ASC LIMIT ?'
                ') '
                'SELECT r.ruling_number, r.ruling_date, r.hs_code, r.code_digits, '
                'r.product_name, r.product_description, r.source_url, (-top.s) AS rel '
                'FROM top JOIN rulings r ON r.id = top.id '
                'ORDER BY top.s ASC, r.id ASC'
            )
        else:
            sql = (
                'WITH top AS ('
                '  SELECT r.id AS id, bm25(rulings_fts, 2.0, 1.0) AS s '
                '  FROM rulings_fts JOIN rulings r ON r.id = rulings_fts.rowid '
                f' WHERE {" AND ".join(where)} '
                '  ORDER BY s ASC, r.id ASC LIMIT ?'
                ') '
                'SELECT r.ruling_number, r.ruling_date, r.hs_code, r.code_digits, '
                'r.product_name, r.product_description, r.source_url, (-top.s) AS rel '
                'FROM top JOIN rulings r ON r.id = top.id '
                'ORDER BY top.s ASC, r.id ASC'
            )
        rows = self.con.execute(sql, params).fetchall()
        out, seen_pairs = [], set()
        for r in rows:
            pair = (r['ruling_number'], r['hs_code'])
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            out.append({
                'rulingNumber': r['ruling_number'],
                'rulingDate': r['ruling_date'],
                'hsCode': r['hs_code'],
                'codeDigits': int(r['code_digits']),
                'productName': r['product_name'],
                'snippet': _cut(r['product_description'], 240),
                'sourceUrl': r['source_url'],
                'relevanceScore': round(float(r['rel']), 4),
            })
            if len(out) >= limit:
                break
        return out

    def get_legal_notes(self, chapters: list[str], query_text: str = '', max_clauses: int = 4) -> list[dict]:
        """候補の類（chapter）に対応する USITC 章注・部注の主要除外/定義条項を返す。"""
        clean_chs, seen = [], set()
        for c in chapters:
            digits = re.sub(r'\D', '', str(c))
            if digits:
                ch = digits.zfill(2) if len(digits) <= 2 else digits[:2]
                if ch not in seen:
                    seen.add(ch)
                    clean_chs.append(ch)
        if not clean_chs:
            return []
        ph = ','.join('?' for _ in clean_chs)
        ch_rows = {
            r['code']: r
            for r in self.con.execute(
                f"SELECT scope, code, section, title, subheading_notes, exclusion_clauses FROM legal_notes WHERE scope = 'chapter' AND code IN ({ph})",
                clean_chs,
            ).fetchall()
        }
        secs = []
        for ch in clean_chs:
            r = ch_rows.get(ch)
            if r and r['section'] and r['section'] not in secs:
                secs.append(r['section'])
        sec_rows = {}
        if secs:
            sph = ','.join('?' for _ in secs)
            sec_rows = {
                r['code']: r
                for r in self.con.execute(
                    f"SELECT scope, code, section, title, subheading_notes, exclusion_clauses FROM legal_notes WHERE scope = 'section' AND code IN ({sph})",
                    secs,
                ).fetchall()
            }
        qtoks = set(query_tokens(query_text, max_terms=24))
        out = []
        ordered_rows = [ch_rows[ch] for ch in clean_chs if ch in ch_rows] + [sec_rows[s] for s in secs if s in sec_rows]
        for r in ordered_rows:
            clauses = json.loads(r['exclusion_clauses']) if r['exclusion_clauses'] else []
            if qtoks and len(clauses) > max_clauses:
                scored = sorted(
                    enumerate(clauses),
                    key=lambda x: (-len(qtoks & set(PAT_TOK.findall(x[1].lower()))), x[0]),
                )
                picked = [clauses[i] for i, _ in sorted(scored[:max_clauses], key=lambda x: x[0])]
            else:
                picked = clauses[:max_clauses]
            out.append({
                'scope': r['scope'],
                'code': r['code'],
                'section': r['section'],
                'title': r['title'],
                'relevantClauses': picked,
                'subheadingNotes': _cut(r['subheading_notes'], 600) if r['subheading_notes'] else '',
            })
        return out

    def enrich(
        self,
        req: dict,
        pred: dict,
        top_precedents: int = 5,
        only_review: bool = False,
        review_tau: float = 0.70,
    ) -> dict:
        """zeiban の分類応答へ公式裁定例・法定注記コンテキスト（reference 欄）を付与する。"""
        review_rec = float(pred.get('confidenceScore', 0.0)) < review_tau
        if only_review and not review_rec:
            return {**pred, 'reference': {'reviewRecommended': False, 'skipped': True}}

        qtext = request_query_text(req)
        codes = [str(c) for c in (pred.get('codes') or []) if len(str(c)) >= 6]
        cand_p6 = list(dict.fromkeys(c[:6] for c in codes[:5]))
        cand_chs = list(dict.fromkeys(c[:2] for c in codes[:5]))

        precedents = self.search_precedents(qtext, limit=top_precedents)
        cand_prec = self.search_precedents(qtext, limit=top_precedents, prefixes6=cand_p6) if cand_p6 else []
        legal_notes = self.get_legal_notes(cand_chs[:3], query_text=qtext)
        return {
            **pred,
            'reference': {
                'reviewRecommended': review_rec,
                'htsRelease': self.meta.get('hts_release', ''),
                'precedents': precedents,
                'candidatePrecedents': cand_prec,
                'legalNotes': legal_notes,
            },
        }


def demo() -> None:
    assert sanitize_fts_query('Cotton T-Shirt; DROP TABLE rulings;-- "OR" NEAR(a,b) * : ^') == '"cotton" OR "shirt" OR "drop" OR "table" OR "rulings" OR "near"'
    assert sanitize_fts_query('綿のTシャツ 100%') == ''
    assert sanitize_fts_query('M8 bolt 18V 100%') == '"m8" OR "bolt" OR "18v"'

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / 'demo_ref.sqlite'
        con = sqlite3.connect(str(db_p))
        con.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('hts_release', '2026HTSRev22');
        CREATE TABLE rulings (
          id INTEGER PRIMARY KEY, ruling_number TEXT, ruling_date TEXT, hs_code TEXT,
          code_digits INTEGER, prefix6 TEXT, chapter TEXT, product_name TEXT,
          product_description TEXT, source_url TEXT
        );
        CREATE VIRTUAL TABLE rulings_fts USING fts5(product_name, product_description, content='rulings', content_rowid='id', tokenize='porter unicode61');
        INSERT INTO rulings VALUES (1, 'N300001', '2020-05-01', '6109100012', 10, '610910', '61', 'Cotton knit t-shirt', 'Mens 100 percent cotton knitted t-shirt', 'https://example.org/1');
        INSERT INTO rulings VALUES (2, 'N300001', '2020-05-01', '6109100012', 10, '610910', '61', 'Cotton knit t-shirt variant B', 'Mens cotton knitted t-shirt variant B', 'https://example.org/1');
        INSERT INTO rulings VALUES (3, 'N300003', '2021-06-15', '392310', 6, '392310', '39', 'Plastic crate', 'Polypropylene container', 'https://example.org/3');
        INSERT INTO rulings_fts(rulings_fts) VALUES('rebuild');
        CREATE TABLE legal_notes (
          id INTEGER PRIMARY KEY, scope TEXT, code TEXT, section TEXT, title TEXT,
          notes_text TEXT, subheading_notes TEXT, exclusion_clauses TEXT
        );
        INSERT INTO legal_notes VALUES (1, 'chapter', '01', 'I', 'LIVE ANIMALS', 'Notes', '', '["Covers live animals."]');
        INSERT INTO legal_notes VALUES (2, 'section', 'I', 'I', 'LIVE ANIMALS', 'Sec', '', '["Section I note."]');
        INSERT INTO legal_notes VALUES (3, 'chapter', '61', 'XI', 'KNITTED APPAREL', 'Notes', '', '["Applies only to knitted or crocheted articles."]');
        INSERT INTO legal_notes VALUES (4, 'section', 'XI', 'XI', 'TEXTILES', 'Sec notes', '', '["Section XI does not cover plastics of chapter 39."]');
        """)
        con.commit()
        con.close()

        with ZeibanRef(db_p, immutable=False) as ref:
            res = ref.search_precedents('knitted cotton t-shirt', digits10_only=True)
            assert len(res) == 1 and res[0]['rulingNumber'] == 'N300001'
            assert ref.search_precedents('cotton', chapter='XX') == []
            assert ref.search_precedents('"); DROP TABLE rulings; --') == []
            notes1 = ref.get_legal_notes(['1'])
            assert len(notes1) == 2 and notes1[0]['code'] == '01'
            notes = ref.get_legal_notes(['61'], query_text='knitted cotton')
            assert len(notes) == 2 and notes[0]['code'] == '61' and notes[1]['code'] == 'XI'
            pred_hi = {'codes': ['6109100012'], 'confidenceScore': 0.91}
            sk = ref.enrich({'name': 'Cotton knit shirt'}, pred_hi, only_review=True)
            assert sk['reference']['skipped'] is True
            enr = ref.enrich({'name': 'Cotton knit shirt'}, {'codes': ['6109100012'], 'confidenceScore': 0.42}, only_review=True)
            assert enr['reference']['reviewRecommended'] is True and len(enr['reference']['precedents']) == 1
    print('demo ok')


def main() -> None:
    ap = argparse.ArgumentParser(description='zeiban-ref: 公式 CBP 裁定例・USITC 注記 FTS5 検索ヘルパー')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo', help='自己確認テスト')

    sp = sub.add_parser('search', help='公式裁定例をキーワード検索')
    sp.add_argument('db')
    sp.add_argument('query')
    sp.add_argument('-n', '--limit', type=int, default=5)
    sp.add_argument('--chapter')
    sp.add_argument('--digits10', action='store_true')

    np_p = sub.add_parser('notes', help='類番号から USITC 法定注記を取得')
    np_p.add_argument('db')
    np_p.add_argument('chapters', nargs='+')
    np_p.add_argument('--query', default='')

    ep = sub.add_parser('enrich', help='stdin の JSONL に reference 欄を追記')
    ep.add_argument('db')
    ep.add_argument('--only-review', action='store_true')
    ep.add_argument('--tau', type=float, default=0.70)
    ep.add_argument('-n', '--limit', type=int, default=5)

    args = ap.parse_args()
    if args.cmd == 'demo':
        return demo()
    with ZeibanRef(args.db) as ref:
        if args.cmd == 'search':
            print(json.dumps(ref.search_precedents(args.query, limit=args.limit, chapter=args.chapter, digits10_only=args.digits10), ensure_ascii=False, indent=2))
        elif args.cmd == 'notes':
            print(json.dumps(ref.get_legal_notes(args.chapters, query_text=args.query), ensure_ascii=False, indent=2))
        elif args.cmd == 'enrich':
            for line in sys.stdin:
                if not line.strip():
                    continue
                obj = json.loads(line)
                req = obj.get('request', obj)
                pred = obj.get('response', obj)
                print(json.dumps(ref.enrich(req, pred, top_precedents=args.limit, only_review=args.only_review, review_tau=args.tau), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
