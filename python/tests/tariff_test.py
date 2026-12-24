# 国の小包の確かめ（リポジトリの python/zeiban を使う）: python python/tests/tariff_test.py <zeiban の実行ファイル> <コアと小包 tariff-*.json・.bin のフォルダ>
# コアだけの答え（6 桁）・入っていない国（MissingTariff）・明示したときだけの取得（手元の HTTP で配り、sha256 を確かめる）・取った小包の使い回し・食い違う中身を拒むこと。
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import zeiban  # noqa: E402
from zeiban import MissingTariff, Zeiban  # noqa: E402

BIN, SRC = sys.argv[1], Path(sys.argv[2])
ITEM = {'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'}
zeiban.find_bin = lambda: BIN
zeiban.tariff_dirs = lambda: []    # 入れた zeiban-tariff-<国> は見ない（ここで確かめるのは、コアのフォルダと取得）
names = sorted(f.name[len('tariff-'):-len('.json')] for f in SRC.glob('tariff-*.json'))
assert len(names) >= 2, names

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    core, serve, rel = tmp / 'core', tmp / 'serve', 'v0-test'
    core.mkdir()
    (serve / rel).mkdir(parents=True)
    shutil.copy(SRC / 'zeiban.bin', core)
    man = json.loads((SRC / 'zeiban.json').read_text(encoding='utf-8'))
    import hashlib
    man['tariffs'] = {n: {'release': rel, 'sha256': hashlib.sha256((SRC / f'tariff-{n}.json').read_bytes()).hexdigest()} for n in names}
    (core / 'zeiban.json').write_text(json.dumps(man), encoding='utf-8')
    for n in names:
        for ext in ('json', 'bin'):
            shutil.copy(SRC / f'tariff-{n}.{ext}', serve / rel)
    os.environ.update({'ZEIBAN_CACHE': str(tmp / 'cache'), 'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1', 'ZEIBAN_TARIFFS': '', 'ZEIBAN_DOWNLOAD': ''})
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), partial(type('Q', (http.server.SimpleHTTPRequestHandler,), {'log_message': lambda *a: None}), directory=str(serve)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    zeiban.PACK_URL = f'http://127.0.0.1:{srv.server_address[1]}/{{release}}/tariff-{{name}}.{{ext}}'

    with Zeiban(core) as z:
        r = z.classify(ITEM)
        assert len(r['codes'][0]) == 6 and r['sixDigit'] == r['codes'][0] and 'tariff' not in r, r     # 小包なし: 6 桁だけ
        try:
            z.classify({**ITEM, 'tariff': names[0]})
            raise SystemExit('a missing pack did not raise')
        except MissingTariff as e:
            assert e.tariff == names[0]
        assert not (tmp / 'cache').exists(), '取得を有効にしていないのに取った'
    with Zeiban(core, download=True) as z:
        r = z.classify({**ITEM, 'tariff': names[0]})
        assert r['tariff'] == names[0] and len(r['hsCode']['code']) == 10, r
        m = z.classify({**ITEM, 'tariff': names})
        assert sorted(m['tariffs']) == names and all((t['sixDigit'], t['sixDigitConfidence']) == (m['sixDigit'], m['sixDigitConfidence']) for t in m['tariffs'].values()), sorted(m)   # 6 桁と確度は、どの国でも同じ
        shirt = lambda **kv: z.classify({'name': ITEM['name'], 'tariff': names, **kv})['tariffs']
        s0, s1 = shirt(), shirt(attrs={'material': 'textile_cotton'})                 # 属性の答えで候補が絞られたら、6 桁の確度も出し直す
        assert all(s0[n]['sixDigitConfidence'] != s1[n]['sixDigitConfidence'] for n in names), names
        assert 'questions' in m and isinstance(m['questions'], list), m
        m2 = z.classify({'name': 'plastic container', 'tariff': names})
        assert len(m2['questions']) == 1, m2
        q = m2['questions'][0]
        opts = q['options']
        assert q['kind'] == 'heading6' and q['digits'] == 6 and 2 <= len(opts) <= 5, q
        assert all(len(o['prefix']) == 6 and o['prefix'].isdigit() and 'label' in o and 'diffLabel' in o and 0.0 < o['probabilityMass'] <= 1.0 and 'dutyRate' not in o for o in opts), q
        assert sum(o['probabilityMass'] for o in opts) <= 1.0 + 1e-9, q
        if 'noneOfThese' in q:
            skipped = set(q['noneOfThese']['skip'])
            m_skip = z.classify({'name': 'plastic container', 'tariff': names, 'skip': list(skipped)})
            if m_skip['questions']:
                assert skipped.isdisjoint({o['prefix'] for o in m_skip['questions'][0]['options']}), m_skip['questions']
        m_pfx = z.classify({'name': 'plastic container', 'tariff': names, 'prefix': opts[0]['prefix']})
        assert m_pfx['questions'] == [] and sorted(m_pfx['tariffs']) == names, m_pfx
        assert z.classify({'name': 'plastic container', 'tariff': [names[0]]})['questions'] == []
        assert z.classify({'name': 'plastic container', 'tariff': names, 'questionMode': 'prefix'})['questions'] == []
        try:
            z.classify(ITEM)                                    # 小包が 2 つ以上: 国を選ぶ
            raise SystemExit('a request without tariff did not raise with two packs')
        except ValueError as e:
            assert not isinstance(e, MissingTariff)
    with Zeiban(core) as z:                                     # 取った小包は、取得を有効にしなくても使う
        assert z.classify({**ITEM, 'tariff': names[0]}) == r
    # 違う版のために取った小包は使わない（目録に留めた sha256 が違う）。重みの違うコアの小包は、手で置いても断る
    other = tmp / 'other'
    other.mkdir()
    shutil.copy(SRC / 'zeiban.bin', other)
    (other / 'zeiban.json').write_text(json.dumps({**man, 'tariffs': {n: {'release': rel, 'sha256': '0' * 64} for n in names}}), encoding='utf-8')
    with Zeiban(other) as z:
        try:
            z.classify({**ITEM, 'tariff': names[0]})
            raise SystemExit('a pack downloaded for another release was used')
        except MissingTariff:
            pass
    pm = json.loads((SRC / f'tariff-{names[0]}.json').read_text(encoding='utf-8'))
    shutil.copy(SRC / pm['file'], other)
    (other / f'tariff-{names[0]}.json').write_text(json.dumps({**pm, 'coreSha256': '0' * 64}), encoding='utf-8')
    with Zeiban(other) as z:
        try:
            z.classify({**ITEM, 'tariff': names[0]})
            raise SystemExit('a pack made for other weights was used')
        except ValueError as e:
            assert not isinstance(e, MissingTariff) and '版が違う' in str(e), e
    shutil.rmtree(tmp / 'cache')
    (serve / rel / f'tariff-{names[1]}.bin').write_bytes(b'\0' * 64)    # 中身が食い違う
    try:
        zeiban.download_tariff(names[1], core)
        raise SystemExit('a tampered pack was accepted')
    except RuntimeError:
        pass
    assert not list((tmp / 'cache').glob(f'*/tariff-{names[1]}.json'))
    srv.shutdown()
print('tariff test ok')
