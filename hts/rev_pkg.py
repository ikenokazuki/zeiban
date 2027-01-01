# 改訂の一式（リリース `<もとの版>-hts-<関税表の版>`）を PyPI・npm に出すときの、版の番号と確かめ。標準ライブラリだけ。
#   python3 hts/rev_pkg.py versions v0.6.2-hts-2026HTSRev24   → 1 行の JSON（base・hts・tariff・pypi・npm）
#   python3 hts/rev_pkg.py check 2026HTSRev24                  → 入っている zeiban と zeiban-bundle で、関税表の版と応答の形を確かめる（1 つの一式の版）
#   python3 hts/rev_pkg.py check-pack us 2026HTSRev25          → 入っている zeiban と zeiban-tariff-<国> で、同じく（コアと小包の版。v0.8.0 から）
#   python3 hts/rev_pkg.py next v0.13.1                      → 本体の次の版の番号が、npm に出した改訂の小包より新しいか（古ければ止まる）
#   gh release list --limit 1000 --exclude-drafts --exclude-pre-releases --json tagName -q '.[].tagName' | python3 hts/rev_pkg.py bases
#                                                            → 改訂の小包を作る本体のリリース（JSON）。頭がいちばん新しい本体
#   python3 hts/rev_pkg.py demo
# 版の番号の決まり（関税表の版 YYYY HTS RevNN を、YYYY と 3 桁の NN をつないだ数 n にする。Basic は 000）:
#   PyPI の zeiban-bundle: <もとの版>.post<n>   例 0.6.2.post2026024（もとの版より新しく、次の版より古い。pip は自動で新しいほうを入れる）
#   npm の zeiban:         <もとの版の頭 2 つ>.<n>   例 0.6.2026024（npm の版には「あと付け」が無い。`-hts.<n>` の形はもとの版より古い扱いになり、`^0.6.2` と書いた利用者に届かない）
#   改訂を npm に出したあとの本体の版は、頭 2 つのどちらかを上げる（0.6.3 は 0.6.2026024 より古い。wheels.yml が next で確かめる）
# コアと小包の版（v0.8.0 から）は、改訂で作り直すのが国の小包だけなので、出すのも zeiban-tariff-<国>（PyPI・npm）だけ。番号の決まりは同じ。
#   EU の小包の版は、HMRC の北アイルランド版から取った日の XI-YYYYMMDD（n は YYYYMMDD）。例 v0.8.0-hts-XI-20270101 → 0.8.0.post20270101
import json
import re
import sys

UPDATE_FROM = (0, 14, 0)                                   # update（更新しなくても最新の関税表で答える）が使える、いちばん古い本体
TAG = re.compile(r'^v(\d+\.\d+\.\d+)-hts-((\d{4})HTS(?:Basic|Rev(\d{1,3}))|XI-(20\d{6}))$')


def versions(tag):
    m = TAG.match(tag)
    if not m:
        raise ValueError(f'改訂のリリースのタグの形でない: {tag}（例 v0.6.2-hts-2026HTSRev24・v0.8.0-hts-XI-20270101）')
    base, hts, year, rev, xi = m.groups()
    n = xi or f'{year}{int(rev or 0):03d}'
    return {'base': f'v{base}', 'hts': hts, 'tariff': 'eu' if xi else 'us', 'pypi': f'{base}.post{n}', 'npm': f"{base.rsplit('.', 1)[0]}.{n}"}


def bases(tags):
    """公開ずみのリリースのタグ → 改訂の小包を作る本体。いちばん新しい本体（PyPI・npm にも出す）と、update が使える前の本体の全部（GitHub のリリースにだけ置く）。"""
    num = lambda v: tuple(map(int, v[1:].split('.')))
    core = sorted((t for t in tags if re.fullmatch(r'v\d+\.\d+\.\d+', t)), key=num, reverse=True)
    return core[:1] + [v for v in core[1:] if num(v) >= UPDATE_FROM]


def stale(tag, published):
    """公開済みの版の並びのうち、頭 2 つが tag と同じで、tag より新しいもの（改訂の小包）。"""
    num = lambda v: tuple(map(int, v.split('.')))
    new = num(tag.removeprefix('v'))
    return [v for v in published if re.fullmatch(r'\d+\.\d+\.\d+', v) and num(v)[:2] == new[:2] and num(v) > new]


def next_ok(tag):
    from urllib.request import urlopen
    for t in ('us', 'eu'):
        with urlopen(f'https://registry.npmjs.org/zeiban-tariff-{t}', timeout=60) as r:
            bad = stale(tag, json.load(r)['versions'])
        if bad:
            raise SystemExit(f'{tag} は、npm に出した改訂の小包 zeiban-tariff-{t} {bad[-1]} より古い。頭 2 つのどちらかを上げる')
    print('next ok', tag)


def check(hts):
    """入っている zeiban（実行ファイル入り）と zeiban-bundle の組で、一式が hts の版で、応答の形が整っているか。品ごとの答えの中身は見ない（改訂で変わりうる）。"""
    import os
    import zeiban_bundle
    from zeiban import Zeiban
    man = json.load(open(os.path.join(zeiban_bundle.path(), 'zeiban.json'), encoding='utf-8'))
    assert man['htsRelease'] == hts, f"一式の版が違う: {man['htsRelease']}（期待 {hts}）"
    with Zeiban() as z:
        for req in ({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'}, {'name': 'Stainless steel hex bolt M8'}, {'name': 'メンズ 半袖 Tシャツ', 'material': '綿100%'}):
            r = z.classify(req)
            assert r['htsRelease'] == hts and len(r['codes']) == 5 and all(re.fullmatch(r'\d{10}', c) for c in r['codes']), r['codes']
            assert r['hsCode']['code'] == r['codes'][0] and r['sixDigit'] == r['codes'][0][:6] and 0.0 <= r['sixDigitConfidence'] <= 1.0
            assert isinstance(r['units'], list) and isinstance(r['dutyRate'], dict)
        try:
            z.classify({})
            raise SystemExit('不正な入力がエラーにならない')
        except ValueError:
            pass
    print('check ok', hts)


def check_pack(tariff, hts):
    """入っている zeiban と zeiban-tariff-<国> の組で、小包が hts の版で、応答の形が整っているか（コアと小包の版）。品ごとの答えの中身は見ない。"""
    import os
    from zeiban import Zeiban, tariff_dirs
    found = [d for d in tariff_dirs() if os.path.exists(os.path.join(d, f'tariff-{tariff}.json'))]
    assert found, f'zeiban-tariff-{tariff} が入っていない'
    man = json.load(open(os.path.join(found[0], f'tariff-{tariff}.json'), encoding='utf-8'))
    assert man['htsRelease'] == hts, f"小包の版が違う: {man['htsRelease']}（期待 {hts}）"
    with Zeiban() as z:
        for req in ({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'}, {'name': 'Stainless steel hex bolt M8'}, {'name': 'メンズ 半袖 Tシャツ', 'material': '綿100%'}):
            r = z.classify({**req, 'tariff': tariff})
            assert r['htsRelease'] == hts and r.get('tariff') == tariff and len(r['codes']) == 5 and all(re.fullmatch(r'\d{10}', c) for c in r['codes']), r['codes']
            assert r['hsCode']['code'] == r['codes'][0] and r['sixDigit'] == r['codes'][0][:6] and 0.0 <= r['sixDigitConfidence'] <= 1.0
    print('check ok', tariff, hts)


def demo():
    assert versions('v0.6.2-hts-2026HTSRev24') == {'base': 'v0.6.2', 'hts': '2026HTSRev24', 'tariff': 'us', 'pypi': '0.6.2.post2026024', 'npm': '0.6.2026024'}
    assert versions('v0.8.0-hts-XI-20270101') == {'base': 'v0.8.0', 'hts': 'XI-20270101', 'tariff': 'eu', 'pypi': '0.8.0.post20270101', 'npm': '0.8.20270101'}
    assert versions('v1.10.0-hts-2027HTSBasic')['pypi'] == '1.10.0.post2027000' and versions('v0.6.2-hts-2026HTSRev3')['npm'] == '0.6.2026003'
    for bad in ('v0.6.2', 'v0.6.2-hts-Rev24', '0.6.2-hts-2026HTSRev24', 'v0.6.2-hts-2026HTSRev24; rm -rf /', 'v0.6.2-hts-2026HTSRev1234', 'v0.8.0-hts-XI-2027011', 'v0.8.0-hts-XI-20270101x', 'v0.8.0-hts-xi-20270101'):
        try:
            versions(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    # 並び: 年をまたいでも、改訂が進むほど大きい。もとの版より新しく、次の版より古い
    num = lambda v: tuple(int(x) for x in re.findall(r'\d+', v))
    a, b, c = (versions(t)['pypi'] for t in ('v0.6.2-hts-2026HTSRev9', 'v0.6.2-hts-2026HTSRev24', 'v0.6.2-hts-2027HTSBasic'))
    assert num(a) < num(b) < num(c) and num('0.6.2') < num(a) and num(c)[:3] < num('0.6.3')
    assert stale('v0.13.1', ['0.12.2026024', '0.13.0', '0.13.2026025', '0.13.0-hts.1']) == ['0.13.2026025'] and not stale('v0.14.0', ['0.13.0', '0.13.2026025']) and not stale('v0.13.1', ['0.13.0'])
    revs = ['v0.13.0-hts-2027HTSRev1', 'v0.9.0', 'v0.13.0-ref-v60n42', 'v0.13.0', 'v0.10.0']
    assert bases(revs) == ['v0.13.0'] and bases(['v0.14.0', *revs]) == ['v0.14.0'] and bases(['v0.14.1', 'v0.15.0', 'v0.14.0', *revs]) == ['v0.15.0', 'v0.14.1', 'v0.14.0']
    print('demo ok')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'versions':
        print(json.dumps(versions(sys.argv[2])))
    elif cmd == 'check':
        check(sys.argv[2])
    elif cmd == 'check-pack':
        check_pack(sys.argv[2], sys.argv[3])
    elif cmd == 'next':
        next_ok(sys.argv[2])
    elif cmd == 'bases':
        print(json.dumps(bases(sys.stdin.read().split())))
    elif cmd == 'demo':
        demo()
    else:
        raise SystemExit(__doc__ or '使い方: rev_pkg.py versions <タグ> | check <関税表の版> | check-pack <国> <版> | next <タグ> | bases | demo')
