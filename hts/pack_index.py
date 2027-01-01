# 公開ずみのリリースから、国の小包の一覧 tariffs.json を作る。pip・npm の update（更新しなくても最新の関税表で答える）が、入っている小包より新しいものを探すのに使う。
#   gh api --paginate --slurp 'repos/ikenokazuki/zeiban/releases?per_page=100' | python3 hts/pack_index.py > tariffs.json
#   python3 hts/pack_index.py demo
# 形: {本体のリリース: {国: [{"release": 小包のあるリリース, "sha256": tariff-<国>.json の sha256}, …古い順]}}。古い順 = 本体と一緒に出したもの、そのあとは改訂の番号（rev_pkg.py）の順。
# .github/workflows/tariffs.yml が、いちばん新しい本体のリリースに置く。改訂を取り下げるには、そのリリースを下書きに戻すか消す（利用側は、次に見たときに、その前の小包に戻る）。
# 取り下げたものは、前の一覧から引き継いで、いちばん古いものとして残す（それをパッケージで入れた人も、ほかの小包へ移れるように。並びに無い小包は、自分で作ったものとして、そのまま使われる）。
import json
import re
import sys
from urllib.request import urlopen

from rev_pkg import versions


def index(releases, before):
    out = {}
    nth = lambda r: int(versions(r['tag_name'])['pypi'].split('.post')[1]) if '-hts-' in r['tag_name'] else 0
    for r in sorted((r for r in releases if not r['draft'] and not r['prerelease'] and re.fullmatch(r'v\d+\.\d+\.\d+(-hts-.+)?', r['tag_name'])), key=nth):
        for a in r['assets']:
            pack = re.fullmatch(r'tariff-([a-z0-9]{1,16})\.json', a['name'])
            if pack:
                row = {'release': r['tag_name'], 'sha256': re.fullmatch('sha256:([0-9a-f]{64})', a['digest'])[1]}
                out.setdefault(r['tag_name'].split('-')[0], {}).setdefault(pack[1], []).append(row)
    for core in out:
        for name, rows in out[core].items():
            now = {r['sha256'] for r in rows}
            rows[:0] = [r for r in before.get(core, {}).get(name, []) if r['sha256'] not in now]
    return out


def last(releases):
    """いま置いてある一覧。まだ 1 度も置いていなければ空"""
    put = [a for r in releases if not r['draft'] for a in r['assets'] if a['name'] == 'tariffs.json']
    if not put:
        return {}
    with urlopen(max(put, key=lambda a: a['updated_at'])['browser_download_url'], timeout=60) as f:
        return json.load(f)


def demo():
    rel = lambda tag, *names, **kv: {'tag_name': tag, 'draft': False, 'prerelease': False, 'assets': [{'name': n, 'digest': 'sha256:' + c * 64} for n, c in names], **kv}
    releases = [rel('v1.1.0', ('zeiban.json', 'e'), ('tariff-us.json', 'd'), ('tariffs.json', '3')), rel('v1.0.0-hts-2027HTSRev2', ('tariff-us.json', 'c')),
                rel('v1.0.0-hts-XI-20270102', ('tariff-eu.json', 'f'), ('tariff-eu.bin', '0')), rel('v1.0.0-hts-2026HTSRev24', ('tariff-us.json', 'b')),
                rel('v1.0.0', ('tariff-us.json', 'a'), ('tariff-eu.json', '9')), rel('v1.0.0-ref-v60n1', ('zeiban-ref.sqlite', '1')),
                rel('v1.0.0-hts-2027HTSRev3', ('tariff-us.json', '2'), draft=True)]
    row = lambda tag, c: {'release': tag, 'sha256': c * 64}
    got = index(releases, {})
    assert got == {'v1.0.0': {'us': [row('v1.0.0', 'a'), row('v1.0.0-hts-2026HTSRev24', 'b'), row('v1.0.0-hts-2027HTSRev2', 'c')], 'eu': [row('v1.0.0', '9'), row('v1.0.0-hts-XI-20270102', 'f')]},
                   'v1.1.0': {'us': [row('v1.1.0', 'd')]}}, got
    # 2026HTSRev24 を取り下げた: いちばん古いものとして残る。作り直しても同じ。公開し直せば元の並びに戻る
    left = [r for r in releases if r['tag_name'] != 'v1.0.0-hts-2026HTSRev24']
    less = index(left, got)
    assert less['v1.0.0']['us'] == [row('v1.0.0-hts-2026HTSRev24', 'b'), row('v1.0.0', 'a'), row('v1.0.0-hts-2027HTSRev2', 'c')] and less['v1.0.0']['eu'] == got['v1.0.0']['eu'], less
    assert index(left, less) == less and index(releases, less) == got and index(left, {**got, 'v0.9.0': got['v1.0.0']}) == less
    print('pack_index demo ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['demo']:
        demo()
    else:
        published = sum(json.load(sys.stdin), [])
        json.dump(index(published, last(published)), sys.stdout)
