# 判例の取り消し・変更の告示（bulletins/）を参照データベース（zeiban-ref.sqlite）と突き合わせて、型で仕分ける。
# 型: A（配布物は変わらない）・B（参照データベースの行を消す）・proposed（予告）・stop（抜き出しが怪しい。人が見る）。
# 使い方: python3 hts/ref_revoke.py demo                                 （通信なしの確かめ）
#         python3 hts/ref_revoke.py plan bulletins zeiban-ref.sqlite      （号ごと・告示ごとの型を JSON で出す）
#         python3 hts/ref_revoke.py apply zeiban-ref.sqlite bulletins out.sqlite   （B の判例の行を消したデータベースを作って確かめる。直すものが無ければ作らない）
import hashlib, json, re, shutil, sqlite3, sys, tempfile
from pathlib import Path

SITE = 'https://www.cbp.gov'
NOT_CLASS = '分類の告示ではない（原産国など）'
NO_ROWS = '参照データベースに該当する判例の行が無い'


def norm(n):
    """公報の判例番号（'NY N330836'・'HQ 962731'）→ 参照データベースの形（'N330836'・'962731'）。"""
    return re.sub(r'\s+', '', re.sub(r'^\s*(?:NY|HQ|PD|DD)\s+', '', n))


def key(bid):
    """号の名前 'v60n28' → (60, 28)。"""
    m = re.fullmatch(r'v(\d+)n(\d+)', bid)
    assert m, f'号の名前の形が違う: {bid}'
    return int(m[1]), int(m[2])


def load_bulletins(d):
    """bulletins/ の v*.json を号の順に読む（index.json は読まない）。各号に 'id' を足す。"""
    out = [{**json.loads(f.read_text(encoding='utf-8')), 'id': f.stem} for f in Path(d).glob('v*.json')]
    return sorted(out, key=lambda b: key(b['id']))


def _stop_reason(n):
    if len(n['rulings']) != n['expected']:
        return f"題の数（{n['expected']}）と抜き出せた判例の数（{len(n['rulings'])}）が合わない"
    if n['kind'] != 'proposed' and n['classification'] and not n['new_rulings'] and not n['holding_codes']:
        return '確定の分類の告示なのに、代わりの判例も結論のコードも取れていない'
    return ''


def plan(bulletins, con):
    """号ごと・告示ごとの型。→ {'bulletins': {号: [告示, ...]}, 'b_latest': B を含む最新の号 or None}。"""
    out, finals = {}, []                                   # finals: (号, その確定の告示の判例番号の集合)。予告の解決に使う
    for b in bulletins:
        out[b['id']] = []
        for n in b['notices']:
            nums = [norm(r['n']) for r in n['rulings']]
            rows = sum(con.execute('SELECT count(*) FROM rulings WHERE ruling_number = ?', (x,)).fetchone()[0] for x in nums)
            stop = _stop_reason(n)
            if stop:
                t, reason = 'stop', stop
            elif n['kind'] == 'proposed':
                t, reason = 'proposed', '予告（まだ確定していない）'
            elif not n['classification']:
                t, reason = 'A', NOT_CLASS
            elif rows == 0:
                t, reason = 'A', NO_ROWS
            else:
                t, reason = 'B', f'参照データベースの {rows} 行を消す'
            if t in ('A', 'B'):
                finals.append((b['id'], set(nums)))
            out[b['id']].append({'type': t, 'reason': reason, 'rows': rows, 'rulings': nums, 'resolved_by': [],
                                 'title': n['title'], 'effective': n['effective'], 'new_rulings': n['new_rulings'],
                                 'holding_codes': n['holding_codes'], 'acts': [r['act'] for r in n['rulings']]})
    for bid, notices in out.items():
        for x in notices:
            if x['type'] == 'proposed':
                later = [(f, s) for f, s in finals if key(f) > key(bid)]
                if x['rulings'] and all(any(r in s for _, s in later) for r in x['rulings']):
                    x['resolved_by'] = sorted({f for f, s in later if s & set(x['rulings'])}, key=key)
    b = [bid for bid, notices in out.items() if any(x['type'] == 'B' for x in notices)]
    return {'bulletins': out, 'b_latest': b[-1] if b else None}


def _rows(con):
    return list(con.execute('SELECT * FROM rulings ORDER BY id'))


def apply(src, bulletins, out):
    """src の参照データベースから、B の告示の判例の行を消したものを out に作って確かめる。→ 報告（Markdown）。B が無ければ None（out は作らない）。"""
    src, out = Path(src), Path(out)
    con0 = sqlite3.connect(f'file:{src}?mode=ro', uri=True)
    p = plan(bulletins, con0)
    bn = [(bid, x) for bid, ns in p['bulletins'].items() for x in ns if x['type'] == 'B']
    if not bn:
        con0.close()
        return None
    nums = sorted({r for _, x in bn for r in x['rulings']})
    per = {r: con0.execute('SELECT count(*) FROM rulings WHERE ruling_number = ?', (r,)).fetchone()[0] for r in nums}
    before = _rows(con0)
    gone = [r for r in before if r[1] in per]               # 1 列目が ruling_number
    gone_ids = {r[0] for r in gone}
    keep = hashlib.sha256(repr([r for r in before if r[0] not in gone_ids]).encode()).hexdigest()
    con0.close()

    out.unlink(missing_ok=True)
    shutil.copyfile(src, out)
    con = sqlite3.connect(out)
    with con:                                                # 1 つのトランザクション
        con.execute('CREATE TABLE IF NOT EXISTS revoked (ruling_number TEXT NOT NULL, act TEXT NOT NULL, new_rulings TEXT NOT NULL, '
                    'holding_codes TEXT NOT NULL, effective TEXT NOT NULL, bulletin TEXT NOT NULL, rows_removed INTEGER NOT NULL)')
        con.executemany('INSERT INTO revoked VALUES (?, ?, ?, ?, ?, ?, ?)',
                        [(r, a, '、'.join(x['new_rulings']), '、'.join(x['holding_codes']), x['effective'], bid, per[r])
                         for bid, x in bn for r, a in zip(x['rulings'], x['acts'])])
        con.executemany('DELETE FROM rulings WHERE ruling_number = ?', [(r,) for r in nums])
        con.execute("INSERT INTO rulings_fts(rulings_fts) VALUES('rebuild')")
        cnt = lambda w: con.execute(f'SELECT count(*) FROM rulings {w}').fetchone()[0]
        meta = {'ruling_count': cnt(''), 'ruling_10d_count': cnt('WHERE code_digits = 10'), 'ruling_6d_count': cnt('WHERE code_digits = 6'),
                'revoked_through': p['b_latest'], 'revoked_count': len(gone)}
        con.executemany('INSERT OR REPLACE INTO meta VALUES (?, ?)', [(k, str(v)) for k, v in meta.items()])
    con.execute('VACUUM')

    # 確かめ
    after = _rows(con)
    assert len(before) - len(after) == len(gone), f'消えた行の数が違う: {len(before) - len(after)} / {len(gone)}'
    assert hashlib.sha256(repr(after).encode()).hexdigest() == keep, '消した判例以外の行が変わった'
    try:
        con.execute("INSERT INTO rulings_fts(rulings_fts) VALUES('integrity-check')")
    except sqlite3.DatabaseError as e:
        raise AssertionError(f'全文検索の表の整合が取れない: {e}') from e
    for r in gone:
        words = re.findall(r'[a-z0-9]{2,}', r[7].lower())[:10]   # 8 列目が product_name
        if words:
            hit = {i for (i,) in con.execute('SELECT rowid FROM rulings_fts WHERE rulings_fts MATCH ?', (' OR '.join(f'"{w}"' for w in words),))}
            assert not hit & gone_ids, f'消した行が検索に出る: {r[1]}'
    got = dict(con.execute('SELECT key, value FROM meta'))
    assert all(got[k] == str(v) for k, v in meta.items()), 'meta の数が表と合わない'
    con.close()

    pages = {b['id']: SITE + b['page'] for b in bulletins if b.get('page')}
    act = {'revoked': '取り消し', 'modified': '変更'}
    lines = [f"# 参照データベースの作り直し（公報 {p['b_latest']} まで）", '',
             f'- 判例の行: {len(before)} → {len(after)}（消した行 {len(gone)}）', '',
             '| 判例 | 告示 | 消した行 | 代わりの判例 | 結論のコード | 効力の日 | 号 |', '|---|---|---|---|---|---|---|']
    for bid, x in bn:
        link = f'[{bid}]({pages[bid]})' if bid in pages else bid
        for r, a in zip(x['rulings'], x['acts']):
            lines.append(f"| {r} | {act.get(a, a)} | {per[r]} | {'、'.join(x['new_rulings']) or 'なし'} | {'、'.join(x['holding_codes']) or 'なし'} | {x['effective'] or 'なし'} | {link} |")
    lines += ['', '- 確かめ: 消えた行の数、ほかの行が変わっていないこと、全文検索の表の整合、消した行が検索に出ないこと、meta の数。',
              '- モデル本体（zeiban.bin）と学習の行は、次の学習し直しのときに外す。']
    return '\n'.join(lines) + '\n'


def _notice(kind, rulings, expected=None, classification=True, new=('HQ H000001',), codes=('0000.00.00',), effective=''):
    return {'kind': kind, 'acts': ['revocation'], 'expected': len(rulings) if expected is None else expected,
            'title': f'{kind.upper()} REVOCATION OF RULING LETTERS', 'classification': classification, 'effective': effective,
            'comments_by': '', 'rulings': [{'n': n, 'act': 'revoked', 'date': ''} for n in rulings],
            'new_rulings': list(new), 'holding_codes': list(codes)}


def _fixture(td, resolved=False):
    """demo 用: 小さな参照データベースと作りものの公報を td に書く。→ (データベースの場所, 公報の場所)。"""
    td = Path(td)
    db = td / 'ref.sqlite'
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    INSERT INTO meta VALUES ('hts_release', '2026HTSRev22'), ('ruling_count', '5'), ('ruling_10d_count', '4'), ('ruling_6d_count', '1');
    CREATE TABLE rulings (
      id INTEGER PRIMARY KEY, ruling_number TEXT NOT NULL, ruling_date TEXT NOT NULL, hs_code TEXT NOT NULL,
      code_digits INTEGER NOT NULL, prefix6 TEXT NOT NULL, chapter TEXT NOT NULL, product_name TEXT NOT NULL,
      product_description TEXT NOT NULL, source_url TEXT NOT NULL
    );
    CREATE VIRTUAL TABLE rulings_fts USING fts5(product_name, product_description, content='rulings', content_rowid='id', tokenize='porter unicode61');
    INSERT INTO rulings VALUES (1, 'N330836', '2023-02-24', '6307909891', 10, '630790', '63', 'acoustic wall panel', 'felt panel with wood veneer', 'https://example.org/1');
    INSERT INTO rulings VALUES (2, 'N319574', '2021-06-02', '3922200000', 10, '392220', '39', 'potty chair', 'plastic potty chair for toddlers', 'https://example.org/2');
    INSERT INTO rulings VALUES (3, 'N319574', '2021-06-02', '3922200000', 10, '392220', '39', 'real feel potty', 'plastic potty with flush sound', 'https://example.org/2');
    INSERT INTO rulings VALUES (4, '962731', '2012-03-01', '381239', 6, '381239', '38', 'antioxidant blend', 'rubber antioxidant preparation', 'https://example.org/4');
    INSERT INTO rulings VALUES (5, 'N300001', '2020-05-01', '6109100012', 10, '610910', '61', 'cotton knit t-shirt', 'mens cotton knitted t-shirt', 'https://example.org/5');
    INSERT INTO rulings_fts(rulings_fts) VALUES('rebuild');
    """)
    con.commit()
    con.close()
    bd = td / 'bulletins'
    bd.mkdir()
    recs = {
        'v60n28': [_notice('final', ['NY N319574', 'NY L83440'], codes=('3924.90.56',), effective='2026-11-15'),
                   _notice('final', ['NY N063923'])],
        'v60n29': [_notice('final', ['NY N33083'])],                                   # 前方一致では当てない
        'v60n38': [_notice('final', ['NY N352477'], classification=False, codes=())],
        'v60n39': [],
        'v60n40': [_notice('proposed', ['NY N330836'], codes=('5603.94.90',))],
        'v60n41': [_notice('final', ['NY N330836', 'NY N300001'], expected=3),          # 題の数と合わない
                   _notice('final', ['NY N300001'], new=(), codes=())],               # コードも代わりの判例も無い
    }
    if resolved:
        recs['v60n42'] = [_notice('final', ['NY N330836'], new=('HQ H332066',), codes=('5603.94.90',))]
    (bd / 'index.json').write_text('[]', encoding='utf-8')
    for bid, notices in recs.items():
        vol, no = key(bid)
        (bd / f'{bid}.json').write_text(json.dumps({'vol': vol, 'no': no, 'date': '', 'page': '', 'notices': notices}), encoding='utf-8')
    return db, bd


def demo():
    assert norm('NY N330836') == 'N330836' and norm(' HQ  962731 ') == '962731' and norm('NY R04119') == 'R04119'
    assert key('v60n28') == (60, 28) and key('v61n02') > key('v60n52')
    with tempfile.TemporaryDirectory() as td:
        db, bd = _fixture(td)
        bl = load_bulletins(bd)
        assert [b['id'] for b in bl] == ['v60n28', 'v60n29', 'v60n38', 'v60n39', 'v60n40', 'v60n41']
        con = sqlite3.connect(db)
        p = plan(bl, con)
        n = p['bulletins']
        assert n['v60n28'][0]['type'] == 'B' and n['v60n28'][0]['rows'] == 2 and n['v60n28'][0]['rulings'] == ['N319574', 'L83440']
        assert n['v60n28'][1]['type'] == 'A' and n['v60n28'][1]['rows'] == 0 and '行が無い' in n['v60n28'][1]['reason']
        assert n['v60n29'][0]['type'] == 'A' and n['v60n29'][0]['rows'] == 0
        assert n['v60n38'][0]['type'] == 'A' and '分類の告示ではない' in n['v60n38'][0]['reason']
        assert n['v60n39'] == []
        assert n['v60n40'][0]['type'] == 'proposed' and n['v60n40'][0]['resolved_by'] == []
        assert n['v60n41'][0]['type'] == 'stop' and n['v60n41'][1]['type'] == 'stop'
        assert p['b_latest'] == 'v60n28'
        con.close()

        out, out2, out_none = Path(td) / 'out.sqlite', Path(td) / 'out2.sqlite', Path(td) / 'none.sqlite'
        r = apply(db, bl, out)
        c2 = sqlite3.connect(out)
        q = lambda s: c2.execute(s).fetchone()[0]
        assert q("SELECT count(*) FROM rulings WHERE ruling_number = 'N319574'") == 0
        assert q("SELECT count(*) FROM rulings") == 3
        assert q("SELECT count(*) FROM rulings WHERE ruling_number = 'N330836'") == 1       # 予告・止まるの告示は当てない
        assert q("SELECT rows_removed FROM revoked WHERE ruling_number = 'N319574'") == 2
        assert q("SELECT holding_codes FROM revoked WHERE ruling_number = 'N319574'") == '3924.90.56'
        assert q("SELECT value FROM meta WHERE key = 'revoked_through'") == 'v60n28'
        assert q("SELECT value FROM meta WHERE key = 'ruling_count'") == '3' and q("SELECT value FROM meta WHERE key = 'ruling_6d_count'") == '1'
        assert q("SELECT count(*) FROM rulings_fts WHERE rulings_fts MATCH 'potty'") == 0  # 消した行の語
        assert q("SELECT count(*) FROM rulings_fts WHERE rulings_fts MATCH 'cotton'") == 1  # 残った行は引ける
        assert 'N319574' in r and '次の学習し直し' in r
        assert apply(db, bl, out2) is not None                                              # 何度回しても同じ中身
        c3 = sqlite3.connect(out2)
        assert list(c2.iterdump()) == list(c3.iterdump())
        c2.close(), c3.close()
        assert apply(db, [b for b in bl if b['id'] != 'v60n28'], out_none) is None and not out_none.exists()
    with tempfile.TemporaryDirectory() as td:
        db, bd = _fixture(td, resolved=True)
        con = sqlite3.connect(db)
        p = plan(load_bulletins(bd), con)
        assert p['bulletins']['v60n40'][0]['resolved_by'] == ['v60n42']
        assert p['bulletins']['v60n42'][0]['type'] == 'B' and p['b_latest'] == 'v60n42'
        con.close()
    print('demo ok')


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'demo':
        demo()
    elif cmd == 'plan' and len(sys.argv) == 4:
        con = sqlite3.connect(f'file:{sys.argv[3]}?mode=ro', uri=True)
        print(json.dumps(plan(load_bulletins(Path(sys.argv[2])), con), ensure_ascii=False, indent=1))
    elif cmd == 'apply' and len(sys.argv) == 5:
        r = apply(Path(sys.argv[2]), load_bulletins(Path(sys.argv[3])), Path(sys.argv[4]))
        print(r if r is not None else '直すものは無い（確定の分類の告示で、参照データベースに当たる判例が無い）')
    else:
        sys.exit(__doc__ or open(__file__, encoding='utf-8').read().split('\nimport')[0])


if __name__ == '__main__':
    main()
