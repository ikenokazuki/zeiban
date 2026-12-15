# 判例の取り消し・変更の告示（bulletins/）を参照データベース（zeiban-ref.sqlite）と突き合わせて、型で仕分ける。
# 型: A（配布物は変わらない）・B（参照データベースの行を消す）・proposed（予告）・stop（抜き出しが怪しい。人が見る）。
# 使い方: python3 hts/ref_revoke.py demo                                 （通信なしの確かめ）
#         python3 hts/ref_revoke.py plan bulletins zeiban-ref.sqlite      （号ごと・告示ごとの型を JSON で出す）
import json, re, sqlite3, sys, tempfile
from pathlib import Path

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
    else:
        sys.exit(__doc__ or open(__file__, encoding='utf-8').read().split('\nimport')[0])


if __name__ == '__main__':
    main()
