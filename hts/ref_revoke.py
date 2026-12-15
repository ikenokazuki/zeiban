# 判例の取り消し・変更の告示（bulletins/）を参照データベース（zeiban-ref.sqlite）と突き合わせて、型で仕分ける。
# 型: A（配布物は変わらない）・B（参照データベースの行を消す）・proposed（予告）・stop（抜き出しが怪しい。人が見る）。
# 使い方: python3 hts/ref_revoke.py demo                                 （通信なしの確かめ）
#         python3 hts/ref_revoke.py plan bulletins zeiban-ref.sqlite      （号ごと・告示ごとの型を JSON で出す）
#         python3 hts/ref_revoke.py apply zeiban-ref.sqlite bulletins out.sqlite   （B の判例の行を消したデータベースを作って確かめる。直すものが無ければ作らない）
#         python3 hts/ref_revoke.py build-check bulletins zeiban-ref.sqlite [--new 'v60n41 v60n42'] [--force] [--published-db 公開済みの sqlite]   （下書きを作るか）
#         python3 hts/ref_revoke.py readme --tag TAG --db 公開した sqlite --notice NOTICE --base-db もとの sqlite README.md README.en.md   （取得の行を合わせる）
#         python3 hts/ref_revoke.py issues bulletins zeiban-ref.sqlite [--published TAG --published-db 公開済みの sqlite] [--draft-url URL] [--dry-run]   （開いている issue を gh で整理する）
import argparse, hashlib, json, re, shutil, sqlite3, subprocess, sys, tempfile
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
    if not n['rulings']:
        return '判例番号を 1 つも抜き出せなかった'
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
            elif not n['classification'] and rows:
                t, reason = 'stop', f'分類の告示ではないと読んだが、参照データベースに該当する行が {rows} ある'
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


HEAD = '公報の見張りの自動の整理（`hts/ref_revoke.py`）:\n\n'
RETRAIN = '- モデル本体（zeiban.bin）と学習の行は、次の学習し直しのときに外す。'
MARK_STOP = '<!-- zeiban-ref:stop -->'
MARK_CLOSED = '<!-- zeiban-ref:closed -->'      # 一度自動で閉じた印。人が開け直したら、もう触らない


def ids_in_title(title):
    """issue の題 '公報 v60n39 v60n40: …' → ['v60n39', 'v60n40']（':' より前だけ）。"""
    return re.findall(r'\bv\d+n\d+\b', title.split(':', 1)[0])


def revoked_numbers(db):
    """参照データベースの表 revoked にある判例番号（その版で外した判例）。表が無ければ空。"""
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    try:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'revoked'").fetchone():
            return set()
        return {r for (r,) in con.execute('SELECT ruling_number FROM revoked')}
    finally:
        con.close()


def _b_done(x, published, revoked):
    return bool(published) and set(x['rulings']) <= revoked


def needs_build(p, new_ids, force, revoked):
    """下書きを作るか: 新しく取った号に B がある（または手で force）、かつ、公開済みの版（revoked）が B の判例を全部は外していない。"""
    b = {r for ns in p['bulletins'].values() for x in ns if x['type'] == 'B' for r in x['rulings']}
    new_b = any(x['type'] == 'B' for i in new_ids for x in p['bulletins'].get(i, []))
    return bool(p['b_latest']) and (new_b or force) and not b <= revoked


def issue_action(ids, p, published=None, revoked=frozenset()):
    """issue に結び付いた号の告示から、('close'|'keep'|'stop', 本文) を決める。
    published は公開済みの -ref- のタグ、revoked はその版が外した判例番号（revoked_numbers）。B は、その版が全部外していれば片付いたとみる。"""
    bl = p['bulletins']
    if not ids or any(i not in bl for i in ids) or not any(bl[i] for i in ids):
        return 'stop', HEAD + '号の記録が無いか、告示が 0 件。人が確かめる。\n'
    ns = [(i, x) for i in ids for x in bl[i]]
    line = lambda i, x, why: f"- {i}「{x['title'][:120]}」: {why}"
    stops = [line(i, x, x['reason']) for i, x in ns if x['type'] == 'stop']
    if stops:
        return 'stop', HEAD + '抜き出しが怪しい告示がある。号の PDF で人が確かめる。\n\n' + '\n'.join(stops) + '\n'
    if any(x['type'] == 'B' and not _b_done(x, published, revoked) for _, x in ns):
        return 'keep', '参照データベースから外した版が、まだ公開されていない'
    if any(x['type'] == 'proposed' and not x['resolved_by'] for _, x in ns):
        return 'keep', '予告の告示が、まだ確定していない'
    out = []
    for i, x in ns:
        why = {'A': x['reason'], 'B': f'参照データベースから外した版を公開した（{published}）',
               'proposed': f"確定の告示 {'、'.join(x['resolved_by'])} に引き継いだ"}[x['type']]
        out.append(line(i, x, why))
    if any(x['type'] == 'B' or x['reason'] == NO_ROWS for _, x in ns):
        out.append(RETRAIN)
    return 'close', HEAD + 'この issue の告示は片付いたので閉じる。\n\n' + '\n'.join(out) + '\n'


def todo(act, body, comments, draft_url, has_b):
    """issue_action の結果と、issue のこれまでのコメント（本文をつないだもの）から、すること [('comment', 本文) | ('close', None)]。"""
    if MARK_CLOSED in comments:
        return []
    if act == 'close':
        return [('comment', body + '\n' + MARK_CLOSED + '\n'), ('close', None)]
    if act == 'stop':
        return [] if MARK_STOP in comments else [('comment', body + '\n' + MARK_STOP + '\n')]
    mark = f'<!-- zeiban-ref:draft:{draft_url} -->'
    if not (draft_url and has_b) or mark in comments:
        return []
    return [('comment', HEAD + f'参照データベースから外した版を、下書きのリリースに置いた: {draft_url}\n\n'
             '公開すると、この issue は自動で閉じ、README の参照データベースの取得の行も自動で直る。\n\n' + mark + '\n')]


def _gh(*args, stdin=None):
    return subprocess.run(['gh', *args], check=True, capture_output=True, text=True, input=stdin).stdout


def issues(bd, db, published=None, published_db=None, draft_url=None, dry=False):
    """見張りが立てた、開いている「公報 …」の issue を整理する（閉じる・止まる理由を書く・下書きの場所を書く）。"""
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    p = plan(load_bulletins(bd), con)
    con.close()
    revoked = revoked_numbers(published_db) if published_db else set()
    lst = _gh('issue', 'list', '--state', 'open', '--author', 'app/github-actions', '--search', '公報 in:title', '--json', 'number,title', '--limit', '100')
    for it in json.loads(lst):
        if not it['title'].startswith('公報 '):
            continue
        n, ids = str(it['number']), ids_in_title(it['title'])
        act, body = issue_action(ids, p, published, revoked)
        comments = _gh('issue', 'view', n, '--json', 'comments', '-q', '.comments[].body')
        has_b = any(x['type'] == 'B' for i in ids for x in p['bulletins'].get(i, []))
        print(f"#{n} {it['title'][:60]} → {act}" + ('' if act == 'close' else f'（{body.splitlines()[-1] if act == "stop" else body}）'))
        for kind, text in todo(act, body, comments, draft_url, has_b):
            if dry:
                print(f'  dry-run: {kind}' + (f'\n{text}' if text else ''))
            elif kind == 'comment':
                _gh('issue', 'comment', n, '--body-file', '-', stdin=text)
            else:
                _gh('issue', 'close', n)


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
        'v60n29': [_notice('final', ['NY N33083']),                                    # 前方一致では当てない
                   _notice('final', [], expected=0),                                    # 判例番号が 1 つも取れない
                   _notice('final', ['NY N300001'], classification=False, codes=())],  # 分類でないと読んだのに行がある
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
        assert n['v60n29'][1]['type'] == 'stop' and n['v60n29'][2]['type'] == 'stop'
        assert n['v60n38'][0]['type'] == 'A' and '分類の告示ではない' in n['v60n38'][0]['reason']
        assert n['v60n39'] == []
        assert n['v60n40'][0]['type'] == 'proposed' and n['v60n40'][0]['resolved_by'] == []
        assert n['v60n41'][0]['type'] == 'stop' and n['v60n41'][1]['type'] == 'stop'
        assert p['b_latest'] == 'v60n28'
        con.close()

        assert ids_in_title('公報 v60n39 v60n40: 判例の取り消し・変更の告示') == ['v60n39', 'v60n40']
        assert ids_in_title('公報 v60n40: v60n41 は題の後ろ') == ['v60n40']
        act, body = issue_action(['v60n38'], p, None)
        assert act == 'close' and '分類の告示ではない' in body and '公報の見張りの自動の整理' in body and '学習し直し' not in body
        assert issue_action(['v60n40'], p, None)[0] == 'keep'                       # 予告・未解決
        assert issue_action(['v60n28'], p, None)[0] == 'keep'                       # B・未公開
        act, body = issue_action(['v60n28'], p, 'v0.6.2-ref-v60n28', {'N319574', 'L83440'})   # B・公開済みの版が外した
        assert act == 'close' and 'v0.6.2-ref-v60n28' in body and '学習し直し' in body
        assert issue_action(['v60n28'], p, 'v0.6.2-ref-v60n45', {'N330836'})[0] == 'keep'   # 公開済みの版は外していない
        assert issue_action(['v60n29'], p, None)[0] == 'stop'
        assert needs_build(p, ['v60n28'], False, set()) and not needs_build(p, [], False, set())
        assert needs_build(p, [], True, set()) and not needs_build(p, [], True, {'N319574', 'L83440'})   # 公開済みの版で足りる
        kinds = lambda t: [k for k, _ in t]
        t = todo('close', 'B', '', None, False)
        assert kinds(t) == ['comment', 'close'] and MARK_CLOSED in t[0][1]
        assert todo('close', 'B', 'x ' + MARK_CLOSED, None, False) == []            # 一度閉じたのを人が開け直した
        assert kinds(todo('stop', 'B', '', None, False)) == ['comment'] and todo('stop', 'B', MARK_STOP, None, False) == []
        t = todo('keep', 'B', '', 'https://u', True)
        assert kinds(t) == ['comment'] and 'https://u' in t[0][1] and todo('keep', 'B', t[0][1], 'https://u', True) == []
        assert todo('keep', 'B', '', 'https://u', False) == [] and todo('keep', 'B', '', None, True) == []
        assert issue_action(['v60n41'], p, None)[0] == 'stop'                       # 件数違い
        assert issue_action(['v60n99'], p, None)[0] == 'stop'                       # 号の記録が無い
        assert issue_action(['v60n39'], p, None)[0] == 'stop'                       # 告示が 0 件
        assert issue_action([], p, None)[0] == 'stop'                               # 題に号が無い
        assert issue_action(['v60n38', 'v60n40'], p, None)[0] == 'keep'             # A と未解決の予告が混じる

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
        assert revoked_numbers(out) == {'N319574', 'L83440'} and revoked_numbers(db) == set()
        assert apply(db, bl, out2) is not None                                              # 何度回しても同じ中身
        c3 = sqlite3.connect(out2)
        assert list(c2.iterdump()) == list(c3.iterdump())
        c2.close(), c3.close()
        assert apply(db, [b for b in bl if b['id'] != 'v60n28'], out_none) is None and not out_none.exists()

        # README の取得の行（out は N319574 の 2 行を消した版。もとは 5 件・残り 3 件）
        notice = Path(td) / 'NOTICE.ref-pack.txt'
        notice.write_text('notice\n', encoding='utf-8')
        jp, en = Path(td) / 'README.md', Path(td) / 'README.en.md'
        a, b = 'a' * 64, 'b' * 64
        url = 'https://github.com/o/r/releases/download/v0.6.2'
        jp_text = (f"さらに **任意の参照コンパニオン（`zeiban-ref.sqlite` `22.0 MB` + 標準ライブラリのみ）** で公開 CBP 裁定例（38,828 件）を検索できる。\n"
                   f"curl -LO {url}/zeiban-ref.sqlite\ncurl -LO {url}/NOTICE.ref-pack.txt\n"
                   f'echo "{a}  zeiban-ref.sqlite" | sha256sum -c\necho "{b}  NOTICE.ref-pack.txt" | sha256sum -c\n'
                   "読み取り専用データベース `zeiban-ref.sqlite`（`22.01 MB`・匿名メモリ増分 `RssAnon +0 KB`）\n"
                   "- **中身**: 非評価用学習側（`2025-10-01` 未満の `38,828` 件、MIT License・評価データ隔離済み）。\n"
                   "（このほか、任意の参照コンパニオン `zeiban-ref.sqlite` が `22.01 MB` で別配布されている。）\n一式は `80.2 MB`。\n")
        en_text = (f"(**`zeiban-ref.sqlite`**, `22.0 MB`) for offline search of public CBP rulings (`38,828`).\n"
                   f"curl -LO {url}/zeiban-ref.sqlite\ncurl -LO {url}/NOTICE.ref-pack.txt\n"
                   f'echo "{a}  zeiban-ref.sqlite" | sha256sum -c\necho "{b}  NOTICE.ref-pack.txt" | sha256sum -c\n'
                   "queries the optional pack `zeiban-ref.sqlite` (`22.01 MB`, `RssAnon +0 KB`).\n"
                   "- **Contents**: + `38,828` non-reserved training rulings (`< 2025-10-01`) from `fklc/x`.\n"
                   "(Optional reference companion `zeiban-ref.sqlite`: `22.01 MB`.)\nThe bundle is `80.2 MB`.\n")
        jp.write_text(jp_text, encoding='utf-8'), en.write_text(en_text, encoding='utf-8')
        tag = 'v9.9.9-ref-v60n28'
        assert readme([jp, en], tag, out, notice, db) == ['README.md', 'README.en.md']
        j, e = jp.read_text(encoding='utf-8'), en.read_text(encoding='utf-8')
        mb = out.stat().st_size / 1e6
        for t in (j, e):
            assert t.count(f'/releases/download/{tag}/') == 2 and '/v0.6.2/' not in t
            assert hashlib.sha256(out.read_bytes()).hexdigest() + '  zeiban-ref.sqlite' in t
            assert hashlib.sha256(notice.read_bytes()).hexdigest() + '  NOTICE.ref-pack.txt' in t
            assert f'`{mb:.1f} MB`' in t and t.count(f'`{mb:.2f} MB`') == 2 and '`80.2 MB`' in t
        assert '公開 CBP 裁定例（3 件）' in j and '（`2025-10-01` 未満の `5` 件から、公報で取り消し・変更された判例 1 件（行 2 件）を除いた `3` 件。MIT License' in j
        assert 'public CBP rulings (`3`)' in e and '+ `3` non-reserved training rulings (`< 2025-10-01`; the `5` training rows minus 2 rows of 1 ruling revoked or modified in the Customs Bulletin)' in e
        assert readme([jp, en], tag, out, notice, db) == []                                 # 何度回しても同じ
        assert readme([jp, en], 'v0.6.2', db, notice, db) == ['README.md', 'README.en.md']  # 消した行が無い版なら、もとの文に戻る
        assert '（`2025-10-01` 未満の `5` 件、MIT License' in jp.read_text(encoding='utf-8') and '(`< 2025-10-01`) from' in en.read_text(encoding='utf-8')
        en.write_text(en_text.replace(f'echo "{a}  zeiban-ref.sqlite" | sha256sum -c\n', ''), encoding='utf-8')   # 書き方が変わった README
        before = jp.read_text(encoding='utf-8')
        try:
            readme([jp, en], tag, out, notice, db)
            raise RuntimeError('止まらなかった')
        except AssertionError:
            pass
        assert jp.read_text(encoding='utf-8') == before                                     # どのファイルも書かない
    with tempfile.TemporaryDirectory() as td:
        db, bd = _fixture(td, resolved=True)
        con = sqlite3.connect(db)
        p = plan(load_bulletins(bd), con)
        assert p['bulletins']['v60n40'][0]['resolved_by'] == ['v60n42']
        assert p['bulletins']['v60n42'][0]['type'] == 'B' and p['b_latest'] == 'v60n42'
        act, body = issue_action(['v60n40'], p, None)
        assert act == 'close' and 'v60n42' in body
        con.close()
    print('demo ok')


def _meta(db):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    try:
        m = dict(con.execute('SELECT key, value FROM meta'))
        has = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'revoked'").fetchone()
        m['_rulings_hit'] = con.execute('SELECT count(DISTINCT ruling_number) FROM revoked WHERE rows_removed > 0').fetchone()[0] if has else 0
        return m
    finally:
        con.close()


def readme(paths, tag, db, notice, base_db):
    """README（日英）の参照データベースの取得の行（URL・sha256）・サイズ・件数を、公開した版（tag・db・notice）に合わせる。
    書き換える場所ごとに見つかる数を決めてあり、1 つでも合わなければ AssertionError で、どのファイルも書かない。→ 書き換えたファイルの名前。"""
    m, base = _meta(db), int(_meta(base_db)['ruling_count'])
    cnt, rows, hit = int(m['ruling_count']), int(m.get('revoked_count', 0)), m['_rulings_hit']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    mb = Path(db).stat().st_size / 1e6
    if rows:
        jp_cnt = f'（`2025-10-01` 未満の `{base:,}` 件から、公報で取り消し・変更された判例 {hit} 件（行 {rows} 件）を除いた `{cnt:,}` 件。MIT License'
        en_cnt = (f"+ `{cnt:,}` non-reserved training rulings (`< 2025-10-01`; the `{base:,}` training rows minus {rows} row{'s' * (rows != 1)} "
                  f"of {hit} ruling{'s' * (hit != 1)} revoked or modified in the Customs Bulletin)")
    else:
        jp_cnt, en_cnt = f'（`2025-10-01` 未満の `{base:,}` 件、MIT License', f'+ `{cnt:,}` non-reserved training rulings (`< 2025-10-01`)'
    common = [(r'(releases/download/)[^/\s]+(/(?:zeiban-ref\.sqlite|NOTICE\.ref-pack\.txt))', lambda x: x[1] + tag + x[2], 2),
              (r'"[0-9a-f]{64}  zeiban-ref\.sqlite"', lambda x: f'"{sha(db)}  zeiban-ref.sqlite"', 1),
              (r'"[0-9a-f]{64}  NOTICE\.ref-pack\.txt"', lambda x: f'"{sha(notice)}  NOTICE.ref-pack.txt"', 1)]
    lang = {'jp': [(r'公開 CBP 裁定例（[\d,]+ 件）', lambda x: f'公開 CBP 裁定例（{cnt:,} 件）', 1),
                   (r'（`2025-10-01` 未満の `[\d,]+` 件.*?MIT License', lambda x: jp_cnt, 1)],
            'en': [(r'public CBP rulings \(`[\d,]+`\)', lambda x: f'public CBP rulings (`{cnt:,}`)', 1),
                   (r'\+ `[\d,]+` non-reserved training rulings \(`< 2025-10-01`[^)]*\)', lambda x: en_cnt, 1)]}
    size = lambda x: f'`{mb:.{len(x[1])}f} MB`'
    out = {}
    for p in map(Path, paths):
        text = p.read_text(encoding='utf-8')
        for pat, rep, want in common + lang['en' if p.name.endswith('.en.md') else 'jp']:
            text, n = re.subn(pat, rep, text)
            assert n == want, f'{p.name}: {pat} が {n} か所（{want} か所のはず）'
        lines, n = text.split('\n'), 0
        for i, line in enumerate(lines):
            if 'zeiban-ref.sqlite' in line and not line.startswith(('curl ', 'echo ')):
                lines[i], k = re.subn(r'`\d+\.(\d+) MB`', size, line)
                n += k
        assert n == 3, f'{p.name}: zeiban-ref.sqlite の行のサイズが {n} か所（3 か所のはず）'
        out[p] = '\n'.join(lines)
    changed = [p for p, t in out.items() if t != p.read_text(encoding='utf-8')]
    for p in changed:
        p.write_text(out[p], encoding='utf-8')
    return [p.name for p in changed]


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
    elif cmd == 'readme':
        ap = argparse.ArgumentParser(prog='ref_revoke.py readme')
        ap.add_argument('paths', nargs='+'), ap.add_argument('--tag', required=True), ap.add_argument('--db', required=True)
        ap.add_argument('--notice', required=True), ap.add_argument('--base-db', required=True)
        a = ap.parse_args(sys.argv[2:])
        print('書き換えた: ' + (' '.join(readme(a.paths, a.tag, a.db, a.notice, a.base_db)) or 'なし'))
    elif cmd in ('issues', 'build-check'):
        ap = argparse.ArgumentParser(prog=f'ref_revoke.py {cmd}')
        ap.add_argument('bulletins'), ap.add_argument('db')
        ap.add_argument('--published'), ap.add_argument('--published-db')
        ap.add_argument('--draft-url'), ap.add_argument('--dry-run', action='store_true')
        ap.add_argument('--new', default=''), ap.add_argument('--force', action='store_true')
        a = ap.parse_args(sys.argv[2:])
        if cmd == 'issues':
            issues(Path(a.bulletins), a.db, a.published, a.published_db, a.draft_url, a.dry_run)
        else:                                              # GITHUB_OUTPUT に足す形で出す
            con = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
            p = plan(load_bulletins(Path(a.bulletins)), con)
            revoked = revoked_numbers(a.published_db) if a.published_db else set()
            print(f"build={'1' if needs_build(p, a.new.split(), a.force, revoked) else ''}\nlatest={p['b_latest'] or ''}")
    else:
        sys.exit(__doc__ or open(__file__, encoding='utf-8').read().split('\nimport')[0])


if __name__ == '__main__':
    main()
